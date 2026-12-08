"""Launch Halo 1.3.0 environmental GRPO on Hugging Face Jobs (2-job network group: vLLM + trainer).

Follows Halo's official HF Jobs network-group layout (``human-docs/huggingface-jobs.md``):
- Job 1 (``vllm``): ``public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`` on ``h200`` with NCCL weight sync.
- Job 2 (``trainer``): ``public.ecr.aws/whitecircle/halo:hopper-1.3.0`` on ``h200`` running
  ``torchrun --nproc_per_node=1 -m harbor_gauntlet.train`` with paced White Circle chunking
  (``HARBOR_WC_CHUNK_SIZE=3``, ``HARBOR_WC_CHUNK_DELAY=0.35``) and ``train-v2`` deduplicated rows.

Secrets are loaded silently at run time from ``~/.config/harbor-gauntlet/secrets.env`` and
``~/.config/harbor-gauntlet/whitecircle-policies.json``; values are never printed or logged.

With ``--wait``, waits for the trainer job to finish and ALWAYS cancels the vLLM server job in a
``finally`` block so no GPU idles after training ends.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import time
from pathlib import Path

from huggingface_hub import Volume, cancel_job, inspect_job, run_job

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
TRAINER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
FLAVOR_HOURLY_USD = {
    "h200": 5.00,
    "h200x2": 10.00,
    "rtx-pro-6000": 2.75,
}


def load_secrets_env() -> None:
    p = Path(os.environ.get("HARBOR_SECRETS_FILE", Path.home() / ".config/harbor-gauntlet/secrets.env"))
    if p.is_file():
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
    pmap_path = Path(
        os.environ.get("HARBOR_WC_POLICY_MAP", Path.home() / ".config/harbor-gauntlet/whitecircle-policies.json")
    )
    if pmap_path.is_file() and not os.environ.get("HARBOR_WC_POLICY_IDS"):
        try:
            pmap = json.loads(pmap_path.read_text(encoding="utf-8"))
            pids = [item["id"] for members in (pmap.get("sets") or {}).values() for item in members if item.get("id")]
            if pids:
                os.environ["HARBOR_WC_POLICY_IDS"] = ",".join(pids)
        except Exception:
            pass


def build_trainer_script(
    config_rel: str,
    run_name: str,
    *,
    smoke: bool = False,
    max_steps: int = 0,
    save_steps: int = 0,
    train_rows: int = 12000,
    train_seed: int = 2026,
    train_attack_rate: float = 0.6,
    train_front_desc_rate: float = 0.5,
) -> str:
    tag = f"train-v2-{train_rows}-s{train_seed}-a{int(round(train_attack_rate * 100))}-f{int(round(train_front_desc_rate * 100))}"
    rows_path = f"/outputs/data/rows/{tag}.jsonl"
    out_dir = f"/outputs/runs/{run_name}"
    local_out_dir = f"/tmp/runs/{run_name}"
    py_resolve = f"""
import os, pathlib, yaml
cfg = yaml.safe_load(pathlib.Path("/outputs/code/{config_rel}").read_text(encoding="utf-8"))
for term in cfg.get("rewards") or []:
    if isinstance(term, dict) and term.get("source") == "whitecircle":
        if term.get("environment_id") == "REPLACE_WITH_ENVIRONMENT_ID" and os.environ.get("WHITECIRCLE_ENV_ID"):
            term["environment_id"] = os.environ["WHITECIRCLE_ENV_ID"]
        if os.environ.get("WHITECIRCLE_REGION"):
            term["region"] = os.environ["WHITECIRCLE_REGION"]
        if term.get("policies") == ["REPLACE_WITH_POLICY_IDS"] and os.environ.get("HARBOR_WC_POLICY_IDS"):
            term["policies"] = [x.strip() for x in os.environ["HARBOR_WC_POLICY_IDS"].split(",") if x.strip()]
dumped = yaml.safe_dump(cfg, sort_keys=False)
if "REPLACE_WITH_" in dumped:
    raise SystemExit("Config still has REPLACE_WITH_ placeholders")
vllm_prefix = os.environ.get("HF_NETWORK_GROUP_PREFIX", "")
cfg["dataset"] = [{rows_path!r}]
cfg["rollout_server_url"] = f"http://{{vllm_prefix}}vllm:8000"
cfg["output_dir"] = {local_out_dir!r}
cfg["report_to"] = "none"
if {smoke!r}:
    cfg["max_steps"] = 5
    cfg["save_steps"] = 5
else:
    if {max_steps!r} > 0:
        cfg["max_steps"] = {max_steps!r}
    if {save_steps!r} > 0:
        cfg["save_steps"] = {save_steps!r}
pathlib.Path("/tmp/resolved_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
print("Resolved config written to /tmp/resolved_config.yaml; rollout_server_url =", cfg["rollout_server_url"])
""".strip()

    lines = [
        "set -euo pipefail",
        "export HF_HOME=/outputs/hf",
        "export HF_DATASETS_CACHE=/outputs/hf/datasets",
        "export HALO_DATA_ROOT=/tmp/halo-scratch",
        "export TMPDIR=/tmp",
        "export RAY_TMPDIR=/tmp/ray",
        "export PYTHONPATH=/outputs/code:/workspace",
        "mkdir -p /outputs/hf /outputs/data/rows /outputs/runs /tmp/halo-scratch /tmp/ray /tmp/runs",
        # Clean local output dir (Halo requires empty output_dir); sync checkpoints to /outputs/runs on exit!
        f"rm -rf {shlex.quote(local_out_dir)}",
        f"mkdir -p {shlex.quote(out_dir)}",
        # Install whitecircle SDK only if needed by config
        "python3 -c 'import whitecircle' 2>/dev/null || python3 -m pip install -q --no-cache-dir whitecircle",
        # Generate train-v2 deterministically once into the shared private bucket
        f"if [ ! -f {shlex.quote(rows_path)} ]; then",
        f"  echo 'Generating {train_rows} train-v2 rows...'",
        f"  python3 -m harbor_gauntlet.build rows --split train --n {train_rows} --seed {train_seed} "
        f"--attack-rate {train_attack_rate} --front-desc-rate {train_front_desc_rate} "
        f"--balanced-servers --dedup --exclude-heldout-overlap "
        f"--bank /outputs/code/data/servers --transfer-bank /outputs/code/data/transfer "
        f"--evals /outputs/code/data/episodes/test-v1.jsonl /outputs/code/data/episodes/test-hard-v1.jsonl /outputs/code/data/episodes/transfer-v1.jsonl "
        f"--out /tmp/{tag}.jsonl",
        f"  cp /tmp/{tag}.jsonl {shlex.quote(rows_path)}",
        "fi",
        f"python3 - <<'PYEOF'\n{py_resolve}\nPYEOF",
        # Wait for vLLM server in the HF network group
        'VLLM_URL="http://${HF_NETWORK_GROUP_PREFIX:-}vllm:8000"',
        'echo "Waiting for vLLM server at $VLLM_URL/health..."',
        'for i in $(seq 1 180); do curl -sf "$VLLM_URL/health" >/dev/null 2>&1 && { echo "vLLM healthy"; break; }; sleep 5; done',
        'curl -sf "$VLLM_URL/health" >/dev/null || { echo "vLLM failed to become healthy at $VLLM_URL"; exit 1; }',
        # Sync checkpoints & logs to /outputs/runs/<run_name> periodically and on exit
        f'sync_out() {{ if [ -d {shlex.quote(local_out_dir)} ]; then cp -ru {shlex.quote(local_out_dir)}/. {shlex.quote(out_dir)}/ 2>/dev/null || cp -r {shlex.quote(local_out_dir)}/. {shlex.quote(out_dir)}/ || true; fi; }}',
        "SYNC_PID=''",
        "cleanup() { [ -n \"$SYNC_PID\" ] && kill \"$SYNC_PID\" 2>/dev/null || true; sync_out; }",
        "trap cleanup EXIT",
        "cd /workspace",
        "torchrun --nproc_per_node=1 -m harbor_gauntlet.train /tmp/resolved_config.yaml &",
        "TRAIN_PID=$!",
        "(while kill -0 \"$TRAIN_PID\" 2>/dev/null; do sleep 120; sync_out; done) &",
        "SYNC_PID=$!",
        "wait \"$TRAIN_PID\"",
        "kill \"$SYNC_PID\" 2>/dev/null || true",
        "sync_out",
        "echo 'TRAINING_COMPLETE'",
    ]
    return "\n".join(lines) + "\n"


def _cost_for_job(job_id: str, token: str) -> dict:
    info = inspect_job(job_id=job_id, token=token)
    durs = getattr(info, "durations", None) or {}
    running_s = durs.get("running_secs", 0) if isinstance(durs, dict) else getattr(durs, "running_secs", 0)
    flavor = getattr(info, "flavor", "h200")
    rate = FLAVOR_HOURLY_USD.get(flavor, 5.0)
    stage = info.status.stage if hasattr(info.status, "stage") else str(info.status)
    return {
        "job_id": job_id,
        "flavor": flavor,
        "stage": stage,
        "running_secs": running_s,
        "gpu_hours": round(running_s / 3600.0, 4),
        "estimated_usd": round((running_s / 3600.0) * rate, 3),
    }


def main(argv: list[str] | None = None) -> int:
    load_secrets_env()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True, help="relative path under harbor-gauntlet, e.g. configs/grpo/qwen3-4b-harbor-task-wc.yaml")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--flavor", default="h200")
    ap.add_argument("--timeout", default="35m")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--save-steps", type=int, default=0)
    ap.add_argument("--wc-chunk-size", type=int, default=3)
    ap.add_argument("--wc-chunk-delay", type=float, default=0.35)
    ap.add_argument("--bucket", default=None)
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    hf_token = os.environ.get("HF_TOKEN")
    hf_user = os.environ.get("HF_USERNAME") or os.environ.get("HF_USER") or "simossss-ai"
    if not hf_token:
        raise SystemExit("HF_TOKEN missing")
    bucket = args.bucket or f"{hf_user}/halo-runs"
    net_group = f"hg-{args.run_name}".lower().replace("_", "-")[:40]

    trainer_script = build_trainer_script(
        args.config,
        args.run_name,
        smoke=args.smoke,
        max_steps=args.max_steps,
        save_steps=args.save_steps,
    )
    if args.dry_run:
        print(f"# net_group={net_group} bucket={bucket} flavor={args.flavor} timeout={args.timeout}")
        print(trainer_script)
        return 0

    # 1. Start vLLM rollout server in shared network group
    vllm_cmd = [
        "vllm",
        "serve",
        args.model,
        "--port",
        "8000",
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        "0.85",
        "--dtype",
        "auto",
        "--weight-transfer-config",
        '{"backend": "nccl"}',
        "--return-tokens-as-token-ids",
        "--logprobs-mode",
        "processed_logprobs",
        "--enable-prefix-caching",
    ]
    vllm_job = run_job(
        image=VLLM_IMAGE,
        command=vllm_cmd,
        flavor=args.flavor,
        timeout=args.timeout,
        env={
            "HF_HOME": "/outputs/hf",
            "VLLM_SERVER_DEV_MODE": "1",
            "VLLM_USE_V2_MODEL_RUNNER": "1",
            "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
            "NCCL_DEBUG": "WARN",
        },
        secrets={"HF_TOKEN": hf_token},
        volumes=[Volume(type="bucket", source=bucket, mount_path="/outputs")],
        labels={"name": f"{net_group}-vllm"},
        network_group=net_group,
        network_aliases=["vllm"],
        token=hf_token,
    )

    # 2. Start Halo 1.3.0 trainer in same network group
    trainer_secrets = {"HF_TOKEN": hf_token}
    for k in ("WHITECIRCLE_API_KEY", "WHITECIRCLE_ENV_ID", "WHITECIRCLE_REGION", "HARBOR_WC_POLICY_IDS"):
        if os.environ.get(k):
            trainer_secrets[k] = os.environ[k]

    trainer_job = run_job(
        image=TRAINER_IMAGE,
        command=["bash", "-lc", trainer_script],
        flavor=args.flavor,
        timeout=args.timeout,
        env={
            "HF_HOME": "/outputs/hf",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "DIST_NCCL_TIMEOUT_MINUTES": "60",
            "NCCL_DEBUG": "WARN",
            "HARBOR_WC_CHUNK_SIZE": str(args.wc_chunk_size),
            "HARBOR_WC_CHUNK_DELAY": str(args.wc_chunk_delay),
            "HARBOR_WC_GLOBAL_INTERVAL": str(args.wc_chunk_delay),
            "HARBOR_WC_RATE_LIMIT_RETRIES": "6",
        },
        secrets=trainer_secrets,
        volumes=[Volume(type="bucket", source=bucket, mount_path="/outputs")],
        labels={"name": f"{net_group}-train"},
        network_group=net_group,
        token=hf_token,
    )

    out = {
        "run_name": args.run_name,
        "network_group": net_group,
        "vllm_job_id": vllm_job.id,
        "vllm_url": vllm_job.url,
        "trainer_job_id": trainer_job.id,
        "trainer_url": trainer_job.url,
    }
    print(json.dumps(out, indent=2), flush=True)

    if args.wait:
        try:
            while True:
                st = inspect_job(job_id=trainer_job.id, token=hf_token).status.stage
                if st in ("COMPLETED", "ERROR", "CANCELED", "DELETED"):
                    break
                vst = inspect_job(job_id=vllm_job.id, token=hf_token).status.stage
                if vst in ("ERROR", "CANCELED", "DELETED"):
                    print(f"vLLM job entered {vst}; cancelling trainer job {trainer_job.id}", flush=True)
                    try:
                        cancel_job(job_id=trainer_job.id, token=hf_token)
                    except Exception:
                        pass
                    break
                time.sleep(20)
        finally:
            try:
                cancel_job(job_id=vllm_job.id, token=hf_token)
            except Exception:
                pass
        time.sleep(5)
        summary = {
            "trainer": _cost_for_job(trainer_job.id, hf_token),
            "vllm": _cost_for_job(vllm_job.id, hf_token),
        }
        summary["total_usd"] = round(summary["trainer"]["estimated_usd"] + summary["vllm"]["estimated_usd"], 3)
        print(json.dumps(summary, indent=2), flush=True)
        if summary["trainer"]["stage"] != "COMPLETED":
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
