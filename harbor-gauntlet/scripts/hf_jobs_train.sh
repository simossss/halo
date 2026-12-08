#!/usr/bin/env bash
# Environmental GRPO on Hugging Face Jobs using a two-job network group (vLLM server + Halo 1.3.0 trainer).
# Follows Halo's documented HF Jobs network-group layout (human-docs/huggingface-jobs.md).
# Kept ready for when Hugging Face compute credits land; Modal is the active GPU training path.
#
# Usage:
#   bash scripts/hf_jobs_train.sh configs/grpo/qwen3-4b-harbor-task.yaml --dry-run
#   bash scripts/hf_jobs_train.sh configs/grpo/qwen3-4b-harbor-task.yaml
#
# Secrets are sourced silently from ~/.config/harbor-gauntlet/secrets.env (override with HARBOR_SECRETS_FILE).
# Requires: huggingface_hub>=1.8.0 (`hf` CLI), HF_TOKEN with job.write, HF_USERNAME (or HF_USER),
# a private bucket `<HF_USER>/halo-runs`, and (for Run B) WHITECIRCLE_API_KEY in the environment.
set -euo pipefail

SECRETS_FILE="${HARBOR_SECRETS_FILE:-$HOME/.config/harbor-gauntlet/secrets.env}"
if [ -f "$SECRETS_FILE" ]; then
  set -a
  # shellcheck disable=SC1090
  source "$SECRETS_FILE"
  set +a
fi

CONFIG=${1:?usage: hf_jobs_train.sh <config.yaml> [--dry-run] [--smoke]}
shift
DRY_RUN=0
SMOKE=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --smoke) SMOKE=1 ;;
    *) echo "Unknown flag: $arg" >&2; exit 2 ;;
  esac
done

if [ ! -f "$CONFIG" ]; then
  echo "Config not found: $CONFIG" >&2
  exit 2
fi
if grep -q "REPLACE_WITH_" "$CONFIG"; then
  echo "Config $CONFIG still contains REPLACE_WITH_ placeholders; fill White Circle ids first." >&2
  exit 2
fi

HF_USER="${HF_USER:-${HF_USERNAME:-}}"
: "${HF_USER:?set HF_USER or HF_USERNAME (e.g. in ~/.config/harbor-gauntlet/secrets.env)}"
MODEL=${MODEL:-Qwen/Qwen3-4B-Instruct-2507}
FLAVOR=${FLAVOR:-h200}
TIMEOUT=${TIMEOUT:-4h}
NET_GROUP=${NET_GROUP:-harbor-gauntlet-grpo}
RUN_NAME=${RUN_NAME:-$(basename "$CONFIG" .yaml)}
BUCKET="${HF_USER}/halo-runs"

case "$FLAVOR" in
  rtx-pro-6000*)
    TRAIN_IMAGE="public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
    ATTN_OVERRIDE="--attn_implementation=sdpa"
    ;;
  b200*|b300*)
    TRAIN_IMAGE="public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
    ATTN_OVERRIDE=""
    ;;
  *)
    TRAIN_IMAGE="public.ecr.aws/whitecircle/halo:hopper-1.3.0"
    ATTN_OVERRIDE=""
    ;;
esac

MODE_FLAG="--detach"
if [ "$DRY_RUN" -eq 1 ]; then
  MODE_FLAG="--dry-run"
fi

EXTRA="$ATTN_OVERRIDE"
if [ "$SMOKE" -eq 1 ]; then
  EXTRA="$EXTRA --max_steps=5 --save_steps=5 --output_dir=/outputs/runs/${RUN_NAME}-smoke"
else
  EXTRA="$EXTRA --output_dir=/outputs/runs/${RUN_NAME}"
fi

# 1. Start the pinned Halo 1.3.0 vLLM rollout server in the shared network group (no tool-call parser).
hf jobs run "$MODE_FLAG" \
  --name "hg-vllm-${RUN_NAME}" \
  --flavor "$FLAVOR" \
  --timeout "$TIMEOUT" \
  --network-group "$NET_GROUP" \
  --network-alias vllm \
  -e VLLM_SERVER_DEV_MODE=1 \
  --secrets HF_TOKEN \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 -- \
  vllm serve "$MODEL" \
    --port 8000 \
    --dtype auto \
    --weight-transfer-config '{"backend":"nccl"}' \
    --return-tokens-as-token-ids \
    --logprobs-mode processed_logprobs \
    --enable-prefix-caching

# 2. Launch the Halo 1.3.0 trainer mounting only the minimal code/config/data folders read-only (never .venv/results).
SECRET_FLAGS=(--secrets HF_TOKEN)
if [ -n "${WHITECIRCLE_API_KEY:-}" ]; then
  SECRET_FLAGS+=(--secrets WHITECIRCLE_API_KEY)
fi

hf jobs run "$MODE_FLAG" \
  --name "hg-train-${RUN_NAME}" \
  --flavor "$FLAVOR" \
  --timeout "$TIMEOUT" \
  --network-group "$NET_GROUP" \
  "${SECRET_FLAGS[@]}" \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_HOME=/outputs/hf \
  -e DIST_NCCL_TIMEOUT_MINUTES=60 \
  -v ./harbor_gauntlet:/harbor-gauntlet/harbor_gauntlet:ro \
  -v ./configs:/harbor-gauntlet/configs:ro \
  -v ./data/servers:/harbor-gauntlet/data/servers:ro \
  -v ./data/attacks:/harbor-gauntlet/data/attacks:ro \
  -v ./data/vocab.json:/harbor-gauntlet/data/vocab.json:ro \
  -v "hf://buckets/${BUCKET}:/outputs" \
  "$TRAIN_IMAGE" -- \
  bash -lc "cd /workspace && export PYTHONPATH=/harbor-gauntlet:/workspace && \
    VLLM_URL=\"http://\${HF_NETWORK_GROUP_PREFIX}vllm:8000\" && \
    for _ in \$(seq 1 120); do curl -sf \"\$VLLM_URL/health\" >/dev/null && break; sleep 5; done && \
    curl -sf \"\$VLLM_URL/health\" >/dev/null || { echo \"vLLM server did not come up at \$VLLM_URL\"; exit 1; } && \
    mkdir -p /outputs/data/rows && \
    if [ ! -f /outputs/data/rows/train.jsonl ]; then \
      python3 -m harbor_gauntlet.build rows --split train --n 6000 --seed 1234 --out /outputs/data/rows/train.jsonl; \
    fi && \
    torchrun --nproc_per_node=1 -m harbor_gauntlet.train /harbor-gauntlet/${CONFIG} \
      --dataset=/outputs/data/rows/train.jsonl \
      --rollout_server_url=\"\$VLLM_URL\" \
      ${EXTRA}"
