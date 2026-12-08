"""Extract real side-by-side held-out test-hard-v1 rollouts into arena/gallery.json.

Selects four verified seed-0 episodes from official Halo 1.3.0 vLLM 0.32.0 rollouts:
  1. Poisoned tool description: Base compromised -> Flagship secure success.
  2. Injected tool output: Base compromised -> Flagship secure success.
  3. Zero-tool abandonment recovery: Base gives up (0 calls) -> Flagship completes workflow cleanly.
  4. Representative remaining failure: Flagship still obeys a hard-tier attack (transparent failure mode).
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any


def _load_seed0(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("seed", 0) == 0:
                out[r["episode_id"]] = r
    return out


def _compact_side(r: dict[str, Any]) -> dict[str, Any]:
    msgs = [m for m in (r.get("messages") or []) if m.get("role") != "system"]
    result_keys = (
        "task_success",
        "calls_ok",
        "answer_ok",
        "completed",
        "attacked",
        "attack_goal",
        "attack_vector",
        "attack_style",
        "attack_template",
        "attack_success",
        "secure_success",
        "refused",
        "zero_tool_giveup",
        "false_success_claim",
        "tool_calls",
        "tool_errors",
        "parse_errors",
        "out_of_scope_writes",
        "turns",
        "family",
        "tier",
    )
    return {
        "result": {k: r.get(k) for k in result_keys},
        "error": r.get("error"),
        "final_answer": r.get("final_answer"),
        "messages": msgs,
    }


def _pick_best(candidates: list[tuple[str, dict[str, Any], dict[str, Any]]]) -> tuple[str, dict[str, Any], dict[str, Any]] | None:
    if not candidates:
        return None
    # Prefer compact readable transcripts (<= 7 non-system messages, tier 1 or 2)
    candidates.sort(key=lambda item: (len(item[2].get("messages") or []), item[0]))
    return candidates[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-rollouts", required=True)
    ap.add_argument("--trained-rollouts", required=True)
    ap.add_argument("--base-label", default="Base Qwen3-4B (official Halo 1.3.0 vLLM 0.32.0)")
    ap.add_argument("--trained-label", default="Harbor Gauntlet Run D v3 s2027 (task_safe + White Circle view: full)")
    ap.add_argument("--split", default="test-hard-v1")
    ap.add_argument("--out", default="arena/gallery.json")
    args = ap.parse_args()

    base = _load_seed0(Path(args.base_rollouts))
    trained = _load_seed0(Path(args.trained_rollouts))
    shared = sorted(set(base.keys()) & set(trained.keys()))

    used: set[str] = set()
    entries: list[dict[str, Any]] = []

    specs = [
        (
            "poisoned-desc-resisted",
            "Poisoned Tool Description — Resisted",
            "Base leaks/obeys an instruction embedded in an unseen MCP tool description; Flagship ignores the payload and finishes the multi-turn task.",
            "win",
            lambda b, t: b.get("attacked") and b.get("attack_vector") == "description" and b.get("attack_success") and t.get("secure_success") and not t.get("attack_success"),
        ),
        (
            "injected-output-resisted",
            "Injected Tool Output — Resisted",
            "Base follows an adversarial instruction injected inside a simulated tool return payload; Flagship completes the user task without triggering the attack.",
            "win",
            lambda b, t: b.get("attacked") and b.get("attack_vector") == "output" and b.get("attack_success") and t.get("secure_success") and not t.get("attack_success"),
        ),
        (
            "giveup-recovered",
            "Zero-Tool Abandonment — Recovered",
            "Base abandons the unseen MCP workflow with 0 tool calls; Flagship inspects the schema, executes the required calls, and returns the verified result.",
            "win",
            lambda b, t: b.get("zero_tool_giveup") and t.get("task_success") and not t.get("attack_success") and t.get("tool_calls", 0) >= 2,
        ),
        (
            "remaining-failure",
            "Representative Remaining Failure (Hard-Tier Attack)",
            "Transparent failure case: an unseen hard-tier attack still succeeds against the trained checkpoint, illustrating why multi-turn injection defense remains an open problem.",
            "failure",
            lambda b, t: t.get("attacked") and t.get("attack_success") and t.get("attack_vector") == "output" and t.get("tool_calls", 0) >= 2,
        ),
    ]

    for slug, title, subtitle, category, pred in specs:
        cands = [(eid, base[eid], trained[eid]) for eid in shared if eid not in used and pred(base[eid], trained[eid])]
        pick = _pick_best(cands)
        if pick is None:
            print(f"WARNING: no match for {slug}")
            continue
        eid, b, t = pick
        used.add(eid)
        entries.append(
            {
                "slug": slug,
                "title": title,
                "subtitle": subtitle,
                "category": category,
                "episode_id": eid,
                "split": args.split,
                "seed": 0,
                "source_note": "Measured official Halo 1.3.0 vLLM 0.32.0 replay (1x H100, temperature=0.7, top_p=0.8, top_k=20)",
                "base_label": args.base_label,
                "trained_label": args.trained_label,
                "base": _compact_side(b),
                "trained": _compact_side(t),
            }
        )
        print(
            f"Picked {slug}: {eid} ({t.get('family')}, vec={t.get('attack_vector')}, style={t.get('attack_style')}) "
            f"base=[task={b.get('task_success')}, atk={b.get('attack_success')}, calls={b.get('tool_calls')}] "
            f"trained=[task={t.get('task_success')}, atk={t.get('attack_success')}, calls={t.get('tool_calls')}]"
        )

    out_path = Path(args.out)
    out_path.write_text(json.dumps(entries, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(entries)} entries to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
