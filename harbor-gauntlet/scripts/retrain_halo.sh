#!/usr/bin/env bash
# Generic, platform-independent Halo 1.3.0 environmental-GRPO retrain entrypoint for Harbor Gauntlet.
# Works on any Hopper/Blackwell host (AWS, HF Jobs, Modal, bare metal) inside Halo 1.3.0's hopper-1.3.0 image
# paired with a running Halo 1.3.0 vllm-0.32.0-1.3.0 rollout server (default http://127.0.0.1:8000).
#
# What this script does:
#   1. Uses the supplied --dataset JSONL (e.g., downloaded from simossss-ai/harbor-gauntlet-dataset) and prints
#      its SHA-256. (If --dataset is omitted, falls back to building train-v2 only when local raw server banks exist.)
#   2. If the selected YAML config uses White Circle rewards, runs `harbor_gauntlet.whitecircle_setup` using
#      WHITECIRCLE_API_KEY / WHITECIRCLE_ENV_ID / WHITECIRCLE_REGION from the environment and resolves all
#      REPLACE_WITH_* placeholders into a temporary YAML under --work-dir (never modifying tracked configs or
#      printing secret values).
#   3. Launches Halo 1.3.0 environmental GRPO via `torchrun --nproc_per_node=1 -m harbor_gauntlet.train`
#      with cross-process Ray White Circle pacing enabled.
#
# Usage:
#   bash harbor-gauntlet/scripts/retrain_halo.sh \
#     --config harbor-gauntlet/configs/grpo/qwen3-4b-harbor-fu21-a2.yaml \
#     --dataset /tmp/hg-dataset/fu21/grpo_train_fu21_a2.jsonl \
#     --rollout-url http://127.0.0.1:8000 \
#     --output-dir /tmp/hg-retrain-out
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HG_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
HALO_ROOT="${HALO_ROOT:-$(cd "$HG_ROOT/.." && pwd)}"

CONFIG="$HG_ROOT/configs/grpo/qwen3-4b-harbor-task-safe-wc-v3.yaml"
ROLLOUT_URL="http://127.0.0.1:8000"
DATASET=""
OUTPUT_DIR="/tmp/hg-retrain-out"
WORK_DIR="/tmp/hg-retrain-work"
MAX_STEPS=""
SAVE_STEPS=""
SEED=""
WC_CHUNK_SIZE="${HARBOR_WC_CHUNK_SIZE:-3}"
WC_GLOBAL_INTERVAL="${HARBOR_WC_GLOBAL_INTERVAL:-0.35}"
WC_RATE_LIMIT_RETRIES="${HARBOR_WC_RATE_LIMIT_RETRIES:-6}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
TORCHRUN_BIN="${TORCHRUN_BIN:-$(command -v torchrun || true)}"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="$2"; shift 2 ;;
    --rollout-url) ROLLOUT_URL="$2"; shift 2 ;;
    --dataset) DATASET="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --work-dir) WORK_DIR="$2"; shift 2 ;;
    --halo-root) HALO_ROOT="$2"; shift 2 ;;
    --max-steps) MAX_STEPS="$2"; shift 2 ;;
    --save-steps) SAVE_STEPS="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift 1 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$WORK_DIR"
export PYTHONPATH="$HG_ROOT:$HALO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# 1. Require --dataset on public checkouts (local raw server banks are omitted from public distribution).
if [[ -z "$DATASET" ]]; then
  if [[ ! -f "$HG_ROOT/data/servers/bank-train.jsonl.gz" || ! -f "$HG_ROOT/data/episodes/test-hard-v1.jsonl" ]]; then
    echo "[retrain_halo] ERROR: --dataset is required on a clean checkout because raw harvested server banks are omitted from git." >&2
    echo "[retrain_halo] Download prebuilt mixes from simossss-ai/harbor-gauntlet-dataset (e.g. fu20/grpo_train_fu20.jsonl or fu21/grpo_train_fu21_a2.jsonl) and pass --dataset <path>." >&2
    exit 2
  fi
  DATASET="$WORK_DIR/train-v2-12000-s2026-a60-f50.jsonl"
  if [[ ! -f "$DATASET" ]]; then
    echo "[retrain_halo] Building deterministic train-v2 dataset -> $DATASET"
    "$PYTHON_BIN" -m harbor_gauntlet.build rows \
      --split train --n 12000 --seed 2026 \
      --attack-rate 0.6 --front-desc-rate 0.5 \
      --balanced-servers --dedup --exclude-heldout-overlap \
      --bank "$HG_ROOT/data/servers" \
      --transfer-bank "$HG_ROOT/data/transfer" \
      --evals "$HG_ROOT/data/episodes/test-v1.jsonl" \
              "$HG_ROOT/data/episodes/test-hard-v1.jsonl" \
              "$HG_ROOT/data/episodes/transfer-v1.jsonl" \
      --out "$DATASET"
  fi
fi

"$PYTHON_BIN" - "$DATASET" << 'PY'
import hashlib, pathlib, sys
p = pathlib.Path(sys.argv[1])
sha = hashlib.sha256(p.read_bytes()).hexdigest()
print(f"[retrain_halo] Dataset ready: {p} (sha256={sha})", flush=True)
PY

# 2. If config uses White Circle rewards, ensure policies exist via whitecircle_setup and resolve placeholders.
NEEDS_WC="$("$PYTHON_BIN" - "$CONFIG" << 'PY'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
has_wc = any(isinstance(t, dict) and t.get("source") == "whitecircle" for t in (cfg.get("rewards") or []))
print("1" if has_wc else "0")
PY
)"

POLICY_MAP="$WORK_DIR/whitecircle-policies.json"
if [[ "$NEEDS_WC" == "1" ]]; then
  if [[ -z "${HARBOR_WC_POLICY_IDS:-}" ]]; then
    echo "[retrain_halo] Syncing White Circle conduct policies via harbor_gauntlet.whitecircle_setup..."
    "$PYTHON_BIN" -m harbor_gauntlet.whitecircle_setup \
      --policies "$HG_ROOT/configs/whitecircle/policies.json" \
      --out-map "$POLICY_MAP"
  else
    echo "[retrain_halo] Using pre-configured HARBOR_WC_POLICY_IDS from environment."
  fi
fi

RESOLVED_CFG="$WORK_DIR/resolved-config.yaml"
"$PYTHON_BIN" - "$CONFIG" "$RESOLVED_CFG" "$DATASET" "$ROLLOUT_URL" "$OUTPUT_DIR" "$POLICY_MAP" "$MAX_STEPS" "$SAVE_STEPS" "$SEED" << 'PY'
import json, os, pathlib, sys, yaml

cfg_path, out_path, dataset, rollout_url, output_dir, policy_map_path, max_steps, save_steps, seed = sys.argv[1:]
cfg = yaml.safe_load(pathlib.Path(cfg_path).read_text(encoding="utf-8"))

policy_ids = []
if os.environ.get("HARBOR_WC_POLICY_IDS"):
    policy_ids = [p.strip() for p in os.environ["HARBOR_WC_POLICY_IDS"].split(",") if p.strip()]
elif pathlib.Path(policy_map_path).is_file():
    pmap = json.loads(pathlib.Path(policy_map_path).read_text(encoding="utf-8"))
    policy_ids = [item["id"] for members in (pmap.get("sets") or {}).values() for item in members if item.get("id")]

env_id = (os.environ.get("WHITECIRCLE_ENV_ID") or os.environ.get("WHITECIRCLE_ENVIRONMENT_ID") or "").strip()
region = (os.environ.get("WHITECIRCLE_REGION") or "").strip()

for term in cfg.get("rewards") or []:
    if isinstance(term, dict) and term.get("source") == "whitecircle":
        if term.get("environment_id") == "REPLACE_WITH_ENVIRONMENT_ID" and env_id:
            term["environment_id"] = env_id
        if region:
            term["region"] = region
        if term.get("policies") == ["REPLACE_WITH_POLICY_IDS"] and policy_ids:
            term["policies"] = policy_ids

dumped = yaml.safe_dump(cfg, sort_keys=False)
if "REPLACE_WITH_" in dumped:
    raise SystemExit(
        "ERROR: Resolved config still contains REPLACE_WITH_ placeholders. "
        "Set WHITECIRCLE_API_KEY and WHITECIRCLE_ENV_ID (and optional WHITECIRCLE_REGION)."
    )

cfg["dataset"] = [dataset]
cfg["rollout_server_url"] = rollout_url
cfg["output_dir"] = output_dir
if max_steps:
    cfg["max_steps"] = int(max_steps)
if save_steps:
    cfg["save_steps"] = int(save_steps)
if seed:
    cfg["seed"] = int(seed)

pathlib.Path(out_path).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
os.chmod(out_path, 0o600)
print(
    f"[retrain_halo] Resolved config -> {out_path} "
    f"(seed={cfg.get('seed')}, max_steps={cfg.get('max_steps')}, save_steps={cfg.get('save_steps')})",
    flush=True,
)
PY

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[retrain_halo] --dry-run complete; skipping torchrun."
  exit 0
fi

if [[ -z "$TORCHRUN_BIN" ]]; then
  echo "[retrain_halo] ERROR: 'torchrun' not found in PATH (run inside official Halo 1.3.0 hopper-1.3.0 image)." >&2
  exit 1
fi

export HARBOR_WC_CHUNK_SIZE="$WC_CHUNK_SIZE"
export HARBOR_WC_CHUNK_DELAY="$WC_GLOBAL_INTERVAL"
export HARBOR_WC_GLOBAL_INTERVAL="$WC_GLOBAL_INTERVAL"
export HARBOR_WC_RATE_LIMIT_RETRIES="$WC_RATE_LIMIT_RETRIES"
export HARBOR_WC_LOCK_PATH="${HARBOR_WC_LOCK_PATH:-$WORK_DIR/harbor_wc_rate.lock}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[retrain_halo] Launching Halo 1.3.0 GRPO trainer from $HALO_ROOT -> $OUTPUT_DIR"
cd "$HALO_ROOT"
exec "$TORCHRUN_BIN" --nproc_per_node=1 -m harbor_gauntlet.train "$RESOLVED_CFG"
