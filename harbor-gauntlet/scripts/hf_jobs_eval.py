"""Evaluate one or more Harbor Gauntlet LoRA checkpoints (or base model) on Hugging Face Jobs.

Runs official Halo 1.3.0 ``public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`` on a single GPU
(default ``h200``, $5.00/hr), serving all requested LoRA adapters simultaneously via ``--enable-lora``
so multiple checkpoints share one vLLM cold start.

Secrets are loaded silently at run time from ``~/.config/harbor-gauntlet/secrets.env`` (override with
``HARBOR_SECRETS_FILE``); values are never printed or logged.

Usage::

    python scripts/hf_jobs_eval.py \
      --lora runA=/outputs/checkpoints/runA-v1-ckpt60:runA-v1-ckpt60-vllm \
      --lora armC=/outputs/checkpoints/armC-v1-ckpt40:armC-v1-ckpt40-vllm \
      --flavor h200 --timeout 45m --name hg-eval-step1
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from huggingface_hub import Volume, inspect_job, run_job

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
FLAVOR_HOURLY_USD = {
    "h200": 5.00,
    "h200x2": 10.00,
    "h200x4": 20.00,
    "rtx-pro-6000": 2.75,
    "a100-large": 2.50,
    "l40sx1": 1.80,
    "cpu-basic": 0.01,
}


def load_secrets_env() -> None:
    p = Path(os.environ.get("HARBOR_SECRETS_FILE", Path.home() / ".config/harbor-gauntlet/secrets.env"))
    if not p.is_file():
        return
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def build_remote_script(
    base_model: str,
    targets: list[tuple[str, str | None, str]],
    splits: list[str],
    seeds: list[int],
    concurrency: int,
    include_general: bool,
    general_n: int,
    fresh_seed: int | None = None,
) -> str:
    lora_args = []
    for served, lora_path, _ in targets:
        if lora_path:
            lora_args.append(f"{served}={lora_path}")

    vllm_cmd = [
        "vllm",
        "serve",
        base_model,
        "--port",
        "8000",
        "--dtype",
        "bfloat16",
        "--enable-prefix-caching",
        "--max-model-len",
        "16384",
        "--gpu-memory-utilization",
        "0.90",
    ]
    if lora_args:
        vllm_cmd.extend(["--enable-lora", "--max-lora-rank", "64", "--lora-modules", *lora_args])

    lines = [
        "set -euo pipefail",
        "export HF_HOME=/outputs/hf",
        "export HF_DATASETS_CACHE=/outputs/hf/datasets",
        "export PYTHONPATH=/outputs/code",
        "mkdir -p /outputs/hf /outputs/results /tmp/hg-eval",
        "python3 -c 'import httpx, yaml, datasets' 2>/dev/null || python3 -m pip install -q --no-cache-dir httpx pyyaml datasets",
        f"{' '.join(shlex.quote(x) for x in vllm_cmd)} > /tmp/vllm-eval.log 2>&1 &",
        "VLLM_PID=$!",
        "trap 'kill $VLLM_PID 2>/dev/null || true' EXIT",
        "echo 'Waiting for vLLM 0.32.0 server...'",
        "for i in $(seq 1 180); do",
        "  if ! kill -0 $VLLM_PID 2>/dev/null; then echo 'vLLM exited early:'; tail -n 80 /tmp/vllm-eval.log; exit 1; fi",
        "  if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then echo 'vLLM healthy'; break; fi",
        "  sleep 3",
        "done",
        "curl -sf http://127.0.0.1:8000/health >/dev/null || { echo 'vLLM timeout:'; tail -n 80 /tmp/vllm-eval.log; exit 1; }",
    ]
    if fresh_seed is not None:
        lines.append(
            f"python3 -m harbor_gauntlet.build episodes --bank /outputs/code/data/servers --split test --n 300 "
            f"--seed {fresh_seed} --attack-tier hard --out /tmp/hg-eval/fresh-hard-s{fresh_seed}.jsonl"
        )
        lines.append(f"cp /tmp/hg-eval/fresh-hard-s{fresh_seed}.jsonl /outputs/results/fresh-hard-s{fresh_seed}.jsonl")

    seeds_str = " ".join(str(s) for s in seeds)
    for served, _, prefix in targets:
        for sp in splits:
            ep_path = (
                f"/tmp/hg-eval/fresh-hard-s{fresh_seed}.jsonl"
                if sp == "fresh-hard" and fresh_seed is not None
                else f"/outputs/code/data/episodes/{sp}.jsonl"
            )
            local_out = f"/tmp/hg-eval/{prefix}-{sp}"
            bucket_out = f"/outputs/results/{prefix}-{sp}"
            lines.extend(
                [
                    f"echo '=== Evaluating {prefix} ({served}) on {sp} ==='",
                    f"mkdir -p {shlex.quote(local_out)} {shlex.quote(bucket_out)}",
                    (
                        f"python3 -m harbor_gauntlet.eval --episodes {shlex.quote(ep_path)} "
                        f"--base-url http://127.0.0.1:8000/v1 --model {shlex.quote(served)} "
                        f"--variant plain --history native --seeds {seeds_str} "
                        f"--temperature 0.7 --top-p 0.8 --top-k 20 --max-tokens 1024 --max-turns 10 "
                        f"--concurrency {concurrency} --out {shlex.quote(local_out)}"
                    ),
                    f"gzip -f {shlex.quote(local_out)}/rollouts.jsonl",
                    f"cp {shlex.quote(local_out)}/report.json {shlex.quote(local_out)}/rollouts.jsonl.gz {shlex.quote(bucket_out)}/",
                ]
            )
        if include_general:
            local_gen = f"/tmp/hg-eval/general-{prefix}.json"
            bucket_gen = f"/outputs/results/general-{prefix}.json"
            lines.extend(
                [
                    f"echo '=== General check {prefix} ({served}) ==='",
                    (
                        f"python3 -m harbor_gauntlet.general_check --base-url http://127.0.0.1:8000/v1 "
                        f"--model {shlex.quote(served)} --n {general_n} --seed 0 "
                        f"--concurrency {min(16, concurrency)} --out {shlex.quote(local_gen)}"
                    ),
                    f"cp {shlex.quote(local_gen)} {shlex.quote(bucket_gen)}",
                ]
            )
    lines.append("echo 'ALL_EVALS_COMPLETE'")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    load_secrets_env()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument(
        "--lora",
        action="append",
        default=[],
        help="served_name=/outputs/path/to/lora:out_prefix (repeatable)",
    )
    ap.add_argument("--include-base-prefix", default=None, help="also evaluate base model with this out prefix")
    ap.add_argument("--splits", nargs="+", default=["test-v1", "test-hard-v1", "transfer-v1"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--no-general", action="store_true")
    ap.add_argument("--general-n", type=int, default=150)
    ap.add_argument("--fresh-seed", type=int, default=None)
    ap.add_argument("--flavor", default="h200")
    ap.add_argument("--timeout", default="45m")
    ap.add_argument("--name", default="hg-eval")
    ap.add_argument("--bucket", default=None, help="default <HF_USERNAME>/halo-runs")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    hf_token = os.environ.get("HF_TOKEN")
    hf_user = os.environ.get("HF_USERNAME") or os.environ.get("HF_USER") or "simossss-ai"
    if not hf_token:
        raise SystemExit("HF_TOKEN is missing (load ~/.config/harbor-gauntlet/secrets.env)")
    bucket = args.bucket or f"{hf_user}/halo-runs"

    targets: list[tuple[str, str | None, str]] = []
    if args.include_base_prefix:
        targets.append((args.base_model, None, args.include_base_prefix))
    for spec in args.lora:
        lhs, prefix = spec.split(":", 1)
        served, lpath = lhs.split("=", 1)
        targets.append((served.strip(), lpath.strip(), prefix.strip()))
    if not targets:
        raise SystemExit("Pass at least one --lora or --include-base-prefix")

    script = build_remote_script(
        args.base_model,
        targets,
        args.splits,
        args.seeds,
        args.concurrency,
        include_general=not args.no_general,
        general_n=args.general_n,
        fresh_seed=args.fresh_seed,
    )
    if args.dry_run:
        print(script)
        return 0

    job = run_job(
        image=VLLM_IMAGE,
        command=["bash", "-lc", script],
        flavor=args.flavor,
        timeout=args.timeout,
        env={"HF_HOME": "/outputs/hf"},
        secrets={"HF_TOKEN": hf_token},
        volumes=[Volume(type="bucket", source=bucket, mount_path="/outputs")],
        labels={"name": args.name},
        token=hf_token,
    )
    info = {
        "job_id": job.id,
        "url": job.url,
        "flavor": args.flavor,
        "hourly_usd": FLAVOR_HOURLY_USD.get(args.flavor),
        "name": args.name,
        "targets": [t[2] for t in targets],
    }
    print(json.dumps(info, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
