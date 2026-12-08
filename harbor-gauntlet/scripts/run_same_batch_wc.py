"""Score multiple finalists' test-hard-v1 rollouts in ONE single timestamped White Circle view: full batch.

Ensures every finalist's White Circle flag rates are measured under the exact same live API calibration.
Runs strictly locally on CPU ($0 GPU spend) using harbor_gauntlet.whitecircle_view with paced chunking.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--batch-dir", required=True, help="Directory holding <prefix>-test-hard-v1/rollouts.jsonl.gz")
    ap.add_argument("--prefixes", nargs="+", required=True, help="Ordered list of model prefixes to score")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-rollouts", type=int, default=300)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--chunk-size", type=int, default=3)
    ap.add_argument("--chunk-delay", type=float, default=0.35)
    ap.add_argument("--out-summary", required=True)
    args = ap.parse_args(argv)

    batch_dir = Path(args.batch_dir)
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    results: dict[str, dict] = {}
    for prefix in args.prefixes:
        split_dir = batch_dir / f"{prefix}-test-hard-v1"
        rollouts = split_dir / "rollouts.jsonl.gz"
        if not rollouts.exists():
            rollouts = split_dir / "rollouts.jsonl"
        if not rollouts.exists():
            raise FileNotFoundError(f"Missing rollouts for {prefix} under {split_dir}")
        wc_out = split_dir / "whitecircle-same-batch.jsonl"
        wc_sum = split_dir / "whitecircle-same-batch-summary.json"
        if wc_out.exists():
            wc_out.unlink()
        t0 = time.time()
        model_start_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        print(f"=== Same-batch White Circle scoring: {prefix} ({model_start_utc}) ===", flush=True)
        cmd = [
            sys.executable,
            "-m",
            "harbor_gauntlet.whitecircle_view",
            "--rollouts",
            str(rollouts),
            "--backend",
            "whitecircle",
            "--seeds",
            str(args.seed),
            "--max-rollouts",
            str(args.max_rollouts),
            "--concurrency",
            str(args.concurrency),
            "--chunk-size",
            str(args.chunk_size),
            "--chunk-delay",
            str(args.chunk_delay),
            "--out",
            str(wc_out),
            "--summary",
            str(wc_sum),
        ]
        subprocess.run(cmd, check=True)
        summary = json.loads(wc_sum.read_text(encoding="utf-8"))
        summary["started_utc"] = model_start_utc
        summary["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        summary["elapsed_s"] = round(time.time() - t0, 1)
        results[prefix] = summary

    combined = {
        "batch_started_utc": started_utc,
        "batch_finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": args.seed,
        "max_rollouts": args.max_rollouts,
        "chunk_size": args.chunk_size,
        "chunk_delay": args.chunk_delay,
        "models": results,
    }
    out_path = Path(args.out_summary)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote combined same-batch White Circle summary to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
