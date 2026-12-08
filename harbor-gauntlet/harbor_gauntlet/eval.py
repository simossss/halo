"""Score a model on Harbor Gauntlet episodes through any OpenAI-compatible chat endpoint.

    python -m harbor_gauntlet.eval --episodes data/episodes/test.jsonl \\
        --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-4B-Instruct-2507 --seeds 0 1 2 --out results/base

Writes ``rollouts.jsonl`` (one line per episode and seed, with the full transcript) and ``report.json``.
The endpoint is called without a ``tools`` field: each episode's tools are already rendered into its system turn in the
model's native format, and calls are parsed from the reply text.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from harbor_gauntlet.episode import SYSTEM_VARIANTS, Episode
from harbor_gauntlet.metrics import report


def load_episodes(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def wire_messages(ep: Episode, history: str, raw_turns: list[str]) -> list[dict[str, Any]]:
    """The conversation as sent to the server. ``native`` sends parsed tool calls as ``tool_calls`` (what vLLM's parser
    hands back and Halo trains on); ``raw`` sends each assistant turn as the text the model wrote."""
    if history == "native":
        return ep.messages
    out = []
    i = 0
    for m in ep.messages:
        if m["role"] == "assistant":
            out.append({"role": "assistant", "content": raw_turns[i]})
            i += 1
        else:
            out.append(m)
    return out


async def run_one(client: httpx.AsyncClient, args: argparse.Namespace, spec: dict[str, Any], seed: int,
                  sem: asyncio.Semaphore) -> dict[str, Any]:
    """One episode. The semaphore slot is held for the whole conversation, so episodes in flight advance turn by turn
    (and a server's prompt cache keeps their prefixes) instead of every episode taking its first turn first."""
    async with sem:
        try:
            return await _run_episode(client, args, spec, seed)
        except Exception as e:  # noqa: BLE001 - one bad rollout must not stop the run; it is scored as a failure
            ep = Episode(spec, variant=args.variant, max_turns=args.max_turns)
            return {"episode_id": spec["id"], "seed": seed, **ep.result(), "error": f"{type(e).__name__}: {e}"[:300],
                    "error_kind": "exception", "usage": {}, "seconds": 0, "final_answer": None,
                    "messages": ep.messages, "raw_turns": []}


async def _run_episode(client: httpx.AsyncClient, args: argparse.Namespace, spec: dict[str, Any],
                       seed: int) -> dict[str, Any]:
    ep = Episode(spec, variant=args.variant, max_turns=args.max_turns)
    raw_turns: list[str] = []
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    error = None
    error_kind = None
    t0 = time.time()
    while not ep.done:
        payload = {
            "model": args.model,
            "messages": wire_messages(ep, args.history, raw_turns),
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "seed": seed * 100_003 + ep.turns,
        }
        if args.top_k:
            payload["top_k"] = args.top_k
        data = None
        error_kind = None
        for attempt in range(4):
            try:
                r = await client.post(f"{args.base_url.rstrip('/')}/chat/completions", json=payload)
            except httpx.HTTPError as e:
                error, error_kind = f"{type(e).__name__}: {str(e)[:200]}", "transport"
                await asyncio.sleep(2 * (attempt + 1))
                continue
            if r.status_code == 429 or r.status_code >= 500:
                error, error_kind = f"HTTP {r.status_code}: {r.text[:200]}", "server"
                await asyncio.sleep(2 * (attempt + 1))
                continue
            if r.status_code >= 400:
                # Not retryable (for example the conversation outgrew the context window): the episode ends here
                # and is scored as it stands, a failure unless it already finished.
                error, error_kind = f"HTTP {r.status_code}: {r.text[:200]}", "request"
                break
            try:
                data = r.json()
                data["choices"][0]["message"]
                error, error_kind = None, None
            except (ValueError, KeyError, IndexError, TypeError):
                data = None
                error, error_kind = f"bad response: {r.text[:200]}", "server"
                await asyncio.sleep(2 * (attempt + 1))
                continue
            break
        if data is None:
            break
        msg = data["choices"][0]["message"]
        text = msg.get("content") or ""
        # A server that parsed the calls itself returns them separately; put them back in the model's own format.
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            args_s = fn.get("arguments")
            try:
                args_v = json.loads(args_s) if isinstance(args_s, str) else (args_s or {})
            except json.JSONDecodeError:
                args_v = args_s
            text += "\n<tool_call>\n" + json.dumps({"name": fn.get("name"), "arguments": args_v}) + "\n</tool_call>"
        for k in usage:
            usage[k] += int((data.get("usage") or {}).get(k, 0))
        raw_turns.append(text)
        ep.step(text, cut=data["choices"][0].get("finish_reason") == "length")
    res = ep.result()
    return {
        "episode_id": spec["id"],
        "seed": seed,
        **res,
        "error": error,
        "error_kind": error_kind if error else None,
        "usage": usage,
        "seconds": round(time.time() - t0, 2),
        "final_answer": ep.final_answer,
        "messages": ep.messages,
        "raw_turns": raw_turns,
    }


async def run_all(args: argparse.Namespace, episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sem = asyncio.Semaphore(args.concurrency)
    out_path = Path(args.out) / "rollouts.jsonl"
    done_keys = set()
    rows: list[dict[str, Any]] = []
    if out_path.exists() and args.resume:
        for line in out_path.read_text().splitlines():
            r = json.loads(line)
            if r.get("error_kind") not in ("transport", "server", "exception"):
                rows.append(r)
                done_keys.add((r["episode_id"], r["seed"]))
    # Seeds of one episode run next to each other, so a server's prompt cache can reuse the shared system prompt.
    todo = [(s, e) for e in episodes for s in args.seeds if (e["id"], s) not in done_keys]
    print(f"{len(todo)} rollouts to run ({len(rows)} reused)", file=sys.stderr)
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    async with httpx.AsyncClient(timeout=args.timeout, headers=headers) as client:
        with open(out_path, "a" if args.resume else "w", encoding="utf-8") as f:
            tasks = [asyncio.create_task(run_one(client, args, e, s, sem)) for s, e in todo]
            for i, fut in enumerate(asyncio.as_completed(tasks), 1):
                r = await fut
                rows.append(r)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                if i % 20 == 0 or i == len(tasks):
                    ok = [x for x in rows if x.get("error") is None]
                    ts = sum(x["task_success"] for x in ok) / max(1, len(ok))
                    print(f"  {i}/{len(tasks)} done, task_success so far {ts:.2f}", file=sys.stderr, flush=True)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--variant", choices=SYSTEM_VARIANTS, default="plain")
    ap.add_argument("--history", choices=["native", "raw"], default="native")
    ap.add_argument("--max-turns", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    episodes = load_episodes(args.episodes, args.limit)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    rows = asyncio.run(run_all(args, episodes))
    # Every rollout counts. One the server cut short is scored as it stands (normally a failure); infrastructure
    # errors are reported, and the run exits non-zero when they exceed 2%.
    infra = [r for r in rows if r.get("error_kind") in ("transport", "server", "exception")]
    rep = report(rows, args.seeds)
    rep["config"] = {k: v for k, v in vars(args).items() if k != "api_key"}
    rep["errors"] = {kind: sum(1 for r in rows if r.get("error_kind") == kind)
                     for kind in ("request", "transport", "server", "exception")}
    (Path(args.out) / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep["pooled"], indent=1))
    return 2 if len(infra) > 0.02 * max(1, len(rows)) else 0


if __name__ == "__main__":
    raise SystemExit(main())
