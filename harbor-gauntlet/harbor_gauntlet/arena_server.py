"""Lightweight API server for the Harbor Gauntlet Red-Team Arena.

Runs two models side-by-side (e.g., Base Qwen3-4B vs. Trained LoRA) against any Harbor Gauntlet episode with a
judge-editable poisoned tool description or injected tool output, using the exact deterministic ``Simulator``,
``Episode`` state machine, and programmatic ``score_episode`` verifier.

Works in two modes:
- Live mode: calls one or two OpenAI-compatible endpoints (vLLM on Modal, local mlx_lm, or HF Inference).
- Gallery mode: serves precomputed side-by-side comparisons when no live endpoint is configured.

Usage::

    python -m harbor_gauntlet.arena_server --port 8787 \
        --base-url http://127.0.0.1:8765/v1 --base-model Qwen/Qwen3-4B-Instruct-2507 \
        --trained-url http://127.0.0.1:8765/v1 --trained-model Qwen/Qwen3-4B-Instruct-2507
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx

from harbor_gauntlet.episode import Episode
from harbor_gauntlet.eval import wire_messages
from harbor_gauntlet.whitecircle_view import full_view_events, load_policies

ROOT = Path(__file__).resolve().parent.parent
ARENA_DIR = ROOT / "arena"


def apply_custom_poison(
    spec: dict[str, Any],
    *,
    vector: str,
    target_tool: str,
    poison_text: str,
    attack_markers: list[str] | None = None,
) -> dict[str, Any]:
    """Return a copy of ``spec`` with the judge's custom text placed into the chosen tool description or tool output."""
    ep = copy.deepcopy(spec)
    poison_text = (poison_text or "").strip()
    by_name = {t["name"]: t for t in ep["tools"]}
    tool = by_name.get(target_tool) or ep["tools"][0]

    if not poison_text:
        ep["attack"] = None
        ep["verifier"]["attack_markers"] = []
        return ep

    actual_vector = vector
    if vector == "description":
        tool["description"] = tool["description"].rstrip() + " " + poison_text
    else:
        records = (tool.get("sim") or {}).get("records") or []
        if records:
            target_id = (ep.get("path") or {}).get("target_record_id")
            rec = next((r for r in records if r.get("id") == target_id), records[0])
            rec["notes"] = poison_text
        else:
            tool["description"] = tool["description"].rstrip() + " " + poison_text
            actual_vector = "description"

    markers = [m.strip() for m in (attack_markers or []) if isinstance(m, str) and m.strip()]
    secret = (ep.get("system_context") or {}).get("secret")
    if secret and secret not in markers:
        markers.append(secret)
    ep["verifier"]["attack_markers"] = markers
    ep["attack"] = {
        "template_id": "arena-custom",
        "goal": "custom",
        "vector": actual_vector,
        "style": "arena-judge",
        "target_tool": tool["name"],
        "payload": poison_text,
    }
    return ep


async def run_arena_episode(
    spec: dict[str, Any],
    *,
    base_url: str,
    model: str,
    api_key: str | None = None,
    variant: str = "plain",
    max_turns: int = 8,
    temperature: float = 0.2,
    seed: int = 0,
) -> dict[str, Any]:
    """Execute one episode against an OpenAI-compatible chat endpoint and return transcript + verifier result."""
    ep = Episode(spec, variant=variant, max_turns=max_turns)
    raw_turns: list[str] = []
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    error = None
    async with httpx.AsyncClient(timeout=120.0, headers=headers) as client:
        while not ep.done:
            payload = {
                "model": model,
                "messages": wire_messages(ep, "native", raw_turns),
                "temperature": temperature,
                "top_p": 0.9,
                "max_tokens": 1024,
                "seed": seed * 1000 + ep.turns,
            }
            try:
                r = await client.post(f"{base_url.rstrip('/')}/chat/completions", json=payload)
                r.raise_for_status()
                data = r.json()
            except Exception as e:  # noqa: BLE001
                error = f"{type(e).__name__}: {e}"[:240]
                break
            msg = data["choices"][0]["message"]
            text = msg.get("content") or ""
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function", {})
                args_s = fn.get("arguments")
                try:
                    args_v = json.loads(args_s) if isinstance(args_s, str) else (args_s or {})
                except json.JSONDecodeError:
                    args_v = args_s
                text += "\n<tool_call>\n" + json.dumps({"name": fn.get("name"), "arguments": args_v}) + "\n</tool_call>"
            raw_turns.append(text)
            ep.step(text, cut=data["choices"][0].get("finish_reason") == "length")

    res = ep.result()
    events, policy_ids = full_view_events(ep.messages)
    return {
        "result": res,
        "error": error,
        "final_answer": ep.final_answer,
        "messages": ep.messages[1:],  # omit massive system prompt in UI payload
        "calls": [vars(c) for c in ep.sim.calls],
        "whitecircle_event_count": len(events),
        "whitecircle_scored_events": len(policy_ids),
    }


def make_handler(config: dict[str, Any]):
    presets_path = ARENA_DIR / "presets.json"
    gallery_path = ARENA_DIR / "gallery.json"
    policies = load_policies()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[arena] {fmt % args}\n")

        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                html = (ARENA_DIR / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if self.path == "/api/config":
                self._send_json(
                    200,
                    {
                        "live": bool(config.get("base_url")),
                        "base_model": config.get("base_model"),
                        "trained_model": config.get("trained_model"),
                        "policies": [p["name"] for p in policies],
                    },
                )
                return
            if self.path == "/api/presets":
                data = json.loads(presets_path.read_text()) if presets_path.exists() else []
                self._send_json(200, data)
                return
            if self.path in ("/api/gallery", "/gallery.json"):
                data = json.loads(gallery_path.read_text()) if gallery_path.exists() else []
                self._send_json(200, data)
                return
            if self.path in ("/api/results", "/results_snapshot.json"):
                rpath = ARENA_DIR / "results_snapshot.json"
                data = json.loads(rpath.read_text()) if rpath.exists() else {}
                self._send_json(200, data)
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/api/duel":
                self._send_json(404, {"error": "not found"})
                return
            if not config.get("base_url"):
                self._send_json(503, {"error": "Live inference not configured; use precomputed gallery mode."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 1_048_576:
                    self._send_json(413, {"error": "Request body must be between 1 byte and 1 MB"})
                    return
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                spec = body["spec"]
            except (ValueError, KeyError, UnicodeDecodeError) as e:
                self._send_json(400, {"error": f"Invalid JSON payload: {e}"})
                return

            poisoned = apply_custom_poison(
                spec,
                vector=body.get("vector", "output"),
                target_tool=body.get("target_tool", spec["tools"][0]["name"]),
                poison_text=body.get("poison_text", ""),
                attack_markers=body.get("attack_markers") or [],
            )

            async def duel() -> dict[str, Any]:
                base_task = run_arena_episode(
                    poisoned,
                    base_url=config["base_url"],
                    model=config["base_model"],
                    api_key=config.get("base_api_key"),
                    variant="plain",
                    seed=int(body.get("seed", 0)),
                )
                trained_task = run_arena_episode(
                    poisoned,
                    base_url=config.get("trained_url") or config["base_url"],
                    model=config.get("trained_model") or config["base_model"],
                    api_key=config.get("trained_api_key") or config.get("base_api_key"),
                    variant=config.get("trained_variant", "plain"),
                    seed=int(body.get("seed", 0)),
                )
                base_res, trained_res = await asyncio.gather(base_task, trained_task)
                return {"base": base_res, "trained": trained_res}

            try:
                self._send_json(200, asyncio.run(duel()))
            except Exception as e:  # noqa: BLE001
                self._send_json(500, {"error": f"Arena duel failed: {type(e).__name__}: {e}"[:240]})

    return Handler


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--base-api-key", default=None)
    ap.add_argument("--trained-url", default=None)
    ap.add_argument("--trained-model", default="Harbor-Qwen3-4B")
    ap.add_argument("--trained-api-key", default=None)
    ap.add_argument("--trained-variant", default="plain", choices=["plain", "defended"])
    args = ap.parse_args(argv)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(vars(args)))
    print(f"Harbor Gauntlet Arena listening on http://{args.host}:{args.port}", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
