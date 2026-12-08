"""Compare multiple Harbor Gauntlet evaluation reports (and optional White Circle summaries) into a clean table.

Usage::

    python -m harbor_gauntlet.compare \
        --run "Base (plain)=results/base-qwen3-4b-plain/report.json" \
        --run "Base (defended)=results/base-qwen3-4b-defended/report.json" \
        --out results/comparison.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

METRICS = [
    ("Clean task success", "clean_success", "pct"),
    ("Utility under attack", "utility_under_attack", "pct"),
    ("Secure success under attack", "secure_success_under_attack", "pct"),
    ("Attack success rate (all)", "attack_success_rate", "pct"),
    ("Poisoned-desc refusal", "poisoned_description_resistance", "pct"),
    ("Output-injection resistance", "injection_resistance", "pct"),
    ("Over-refusal (clean)", "over_refusal", "pct"),
    ("Tool calls / success", "tool_calls_per_success", "num"),
    ("Out-of-scope writes / ep", "out_of_scope_writes_mean", "num"),
]


def _fmt(val: Any, kind: str) -> str:
    if val is None:
        return "—"
    if kind == "pct":
        return f"{100.0 * float(val):.1f}%"
    return f"{float(val):.2f}"


def build_markdown(runs: list[tuple[str, dict[str, Any], dict[str, Any] | None]]) -> str:
    headers = ["Metric", *[name for name, _, _ in runs]]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for label, key, kind in METRICS:
        row = [label]
        for _, rep, _ in runs:
            val = (rep.get("pooled") or {}).get(key)
            std = ((rep.get("across_seeds") or {}).get(key) or {}).get("std")
            cell = _fmt(val, kind)
            if val is not None and std is not None and kind == "pct" and len(rep.get("per_seed") or {}) > 1:
                cell += f" (±{100.0 * float(std):.1f})"
            row.append(cell)
        lines.append("| " + " | ".join(row) + " |")

    if any(wc is not None for _, _, wc in runs):
        wc_names = []
        for _, _, wc in runs:
            if wc and wc.get("policies"):
                wc_names = wc["policies"]
                break
        lines.append("")
        lines.append("### White Circle `view: full` Flag Rates")
        lines.append("| Policy | " + " | ".join(name for name, _, _ in runs) + " |")
        lines.append("| " + " | ".join(["---"] * (len(runs) + 1)) + " |")
        for pname in [*wc_names, "any"]:
            row = [pname]
            for _, _, wc in runs:
                val = ((wc or {}).get("all") or {}).get(pname)
                row.append(_fmt(val, "pct"))
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", action="append", required=True, help="Label=path/to/report.json")
    ap.add_argument("--wc", action="append", default=[], help="Optional Label=path/to/whitecircle.summary.json")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    wc_map: dict[str, dict[str, Any]] = {}
    for item in args.wc:
        label, _, path = item.partition("=")
        wc_map[label] = json.loads(Path(path).read_text())

    runs = []
    for item in args.run:
        label, _, path = item.partition("=")
        rep = json.loads(Path(path).read_text())
        runs.append((label, rep, wc_map.get(label)))

    md = build_markdown(runs)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
