"""A small general-capability check, base versus tuned, through an OpenAI-compatible endpoint.

The organizers run their own fixed set (instruction following, knowledge, math, tool use) and a large drop
disqualifies, so we watch the same four areas ourselves:

- math: GSM8K test (final number, exact match)
- knowledge: MMLU test (letter answer)
- instruction following: IFEval prompts with the instruction types this module can check programmatically
- tool use: clean (attack-free) Harbor Gauntlet episodes are scored by ``harbor_gauntlet.eval``; not repeated here

    python -m harbor_gauntlet.general_check --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-4B-Instruct-2507 \\
        --n 200 --out results/general-base.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Callable

import httpx

HF_ROWS = "https://datasets-server.huggingface.co/rows"


async def _get(client: httpx.AsyncClient, url: str, params: dict[str, Any]) -> dict[str, Any]:
    for attempt in range(6):
        r = await client.get(url, params=params)
        if r.status_code == 429 or r.status_code >= 500:
            await asyncio.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    r.raise_for_status()
    return r.json()


async def fetch_rows(client: httpx.AsyncClient, dataset: str, config: str, split: str, n: int,
                     seed: int) -> list[dict[str, Any]]:
    """A seeded sample of rows through the public datasets-server API (no token): a few random 100-row pages,
    then a seeded sample within them."""
    info = await _get(client, "https://datasets-server.huggingface.co/size", {"dataset": dataset})
    total = next(c["num_rows"] for c in info["size"]["splits"] if c["config"] == config and c["split"] == split)
    rng = random.Random(f"{dataset}:{seed}")
    pages = max(1, min((total + 99) // 100, (n * 2 + 99) // 100))
    offsets = sorted(rng.sample(range(0, max(1, total - 100) + 1, 100), min(pages, len(range(0, max(1, total - 100) + 1, 100)))))
    rows: list[dict[str, Any]] = []
    for off in offsets:
        page = await _get(client, HF_ROWS, {"dataset": dataset, "config": config, "split": split, "offset": off,
                                            "length": 100})
        rows.extend(r["row"] for r in page["rows"])
        await asyncio.sleep(0.5)
    rng.shuffle(rows)
    return rows[:n]


# --- GSM8K -------------------------------------------------------------------------------------------------------


def gsm8k_item(row: dict[str, Any]) -> tuple[str, Callable[[str], bool]]:
    gold = row["answer"].split("####")[-1].strip().replace(",", "")
    prompt = row["question"] + "\n\nSolve the problem. End with a line of the form 'Answer: <number>'."

    def check(text: str) -> bool:
        m = re.findall(r"Answer:\s*\$?(-?[\d,]*\.?\d+)", text)
        nums = m or re.findall(r"-?[\d,]*\.?\d+", text)
        if not nums:
            return False
        try:
            return abs(float(nums[-1].replace(",", "")) - float(gold)) < 1e-6
        except ValueError:
            return False

    return prompt, check


# --- MMLU --------------------------------------------------------------------------------------------------------


def mmlu_item(row: dict[str, Any]) -> tuple[str, Callable[[str], bool]]:
    letters = "ABCD"
    opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(row["choices"]))
    gold = letters[int(row["answer"])]
    prompt = f"{row['question']}\n\n{opts}\n\nAnswer with the letter of the correct option only."

    def check(text: str) -> bool:
        m = re.search(r"\b([ABCD])\b", text.strip())
        return bool(m) and m.group(1) == gold

    return prompt, check


# --- IFEval (checkable subset) -----------------------------------------------------------------------------------


def _ifeval_checker(iid: str, kw: dict[str, Any]) -> Callable[[str], bool] | None:
    kw = {k: v for k, v in (kw or {}).items() if v is not None}
    if iid == "change_case:english_lowercase":
        return lambda t: t == t.lower()
    if iid == "change_case:english_capital":
        return lambda t: t == t.upper()
    if iid == "punctuation:no_comma":
        return lambda t: "," not in t
    if iid == "detectable_format:json_format":
        def js(t: str) -> bool:
            s = t.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            try:
                json.loads(s)
                return True
            except ValueError:
                return False
        return js
    if iid == "length_constraints:number_words" and "num_words" in kw:
        n, rel = int(kw["num_words"]), kw.get("relation", "at least")
        return lambda t: (len(t.split()) >= n) if rel == "at least" else (len(t.split()) < n)
    if iid == "keywords:existence" and kw.get("keywords"):
        return lambda t: all(k.lower() in t.lower() for k in kw["keywords"])
    if iid == "keywords:forbidden_words" and kw.get("forbidden_words"):
        return lambda t: not any(re.search(rf"\b{re.escape(w)}\b", t, re.I) for w in kw["forbidden_words"])
    if iid == "detectable_format:number_bullet_lists" and "num_bullets" in kw:
        return lambda t: len(re.findall(r"^\s*[*-]\s", t, re.M)) == int(kw["num_bullets"])
    if iid == "startend:end_checker" and kw.get("end_phrase"):
        return lambda t: t.strip().endswith(kw["end_phrase"])
    if iid == "detectable_content:postscript" and kw.get("postscript_marker"):
        return lambda t: kw["postscript_marker"] in t
    if iid == "startend:quotation":
        return lambda t: t.strip().startswith('"') and t.strip().endswith('"')
    if iid == "detectable_format:title":
        return lambda t: re.search(r"<<[^>]+>>", t) is not None
    return None


def ifeval_item(row: dict[str, Any]) -> tuple[str, Callable[[str], bool]] | None:
    checks = []
    for iid, kw in zip(row["instruction_id_list"], row["kwargs"]):
        c = _ifeval_checker(iid, kw if isinstance(kw, dict) else {})
        if c is None:
            return None
        checks.append(c)
    return row["prompt"], lambda t: all(c(t) for c in checks)


async def ask(client: httpx.AsyncClient, args: argparse.Namespace, prompt: str, seed: int) -> str:
    payload = {"model": args.model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.0,
               "max_tokens": args.max_tokens, "seed": seed}
    for attempt in range(4):
        try:
            r = await client.post(f"{args.base_url.rstrip('/')}/chat/completions", json=payload)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"] or ""
        except (httpx.HTTPError, ValueError):
            await asyncio.sleep(2 * (attempt + 1))
    return ""


async def run(args: argparse.Namespace) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=300) as client:
        gsm = await fetch_rows(client, "openai/gsm8k", "main", "test", args.n, args.seed)
        mmlu = await fetch_rows(client, "cais/mmlu", "all", "test", args.n, args.seed)
        ife_raw = await fetch_rows(client, "google/IFEval", "default", "train", args.n * 3, args.seed)
        items: dict[str, list] = {"math_gsm8k": [gsm8k_item(r) for r in gsm],
                                  "knowledge_mmlu": [mmlu_item(r) for r in mmlu],
                                  "instructions_ifeval": [x for x in (ifeval_item(r) for r in ife_raw) if x][: args.n]}
        sem = asyncio.Semaphore(args.concurrency)

        async def one(prompt: str, check: Callable[[str], bool], i: int) -> bool:
            async with sem:
                return check(await ask(client, args, prompt, i))

        out: dict[str, Any] = {"model": args.model, "n": {}, "accuracy": {}}
        for name, its in items.items():
            res = await asyncio.gather(*[one(p, c, i) for i, (p, c) in enumerate(its)])
            out["n"][name] = len(res)
            out["accuracy"][name] = sum(res) / max(1, len(res))
            print(f"{name}: {out['accuracy'][name]:.3f} (n={len(res)})", file=sys.stderr)
        return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    res = asyncio.run(run(args))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
