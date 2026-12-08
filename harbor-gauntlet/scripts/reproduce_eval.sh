#!/usr/bin/env bash
# Single-command clean-checkout evaluation reproduction script for the Dec 11-17 Halo Competition rerun.
# Supports two serving modes:
#   1. Self-contained (--serve): starts official Halo 1.3.0 vLLM 0.32.0 locally (with optional HF or local LoRA
#      adapter via --adapter), waits for /health, runs 3-seed Harbor Gauntlet evaluation, and stops vLLM on exit.
#   2. External server (default when --serve is omitted): connects directly to an already-running OpenAI-compatible
#      endpoint at --base-url (default http://127.0.0.1:8000/v1).
#
# --episodes accepts either a local JSONL path OR a Hugging Face dataset URI:
#   hf://<owner>/<dataset-repo>/<path-in-repo>
#   hf://datasets/<owner>/<dataset-repo>/<path-in-repo>
#   (default: hf://simossss-ai/harbor-gauntlet-dataset/episodes/test-hard-v1.jsonl)
# Optional --episodes-revision / --adapter-revision pin exact HF commits; known Harbor-Qwen3-4B
# and frozen eval split SHA-256 digests are verified automatically upon download.
#
# Calls Python through an explicit interpreter, installs nothing, requires no tokens for public models/evals,
# and writes all outputs outside the repository tree (/tmp/hg-rerun by default).
#
# Examples:
#   # One-command self-contained evaluation of Harbor-Qwen3-4B on 1x H100/H200:
#   bash harbor-gauntlet/scripts/reproduce_eval.sh \
#     --serve \
#     --base-model Qwen/Qwen3-4B-Instruct-2507 \
#     --adapter simossss-ai/Harbor-Qwen3-4B \
#     --model Harbor-Qwen3-4B \
#     --episodes hf://simossss-ai/harbor-gauntlet-dataset/episodes/test-hard-v1.jsonl \
#     --seeds 0 1 2 \
#     --out /tmp/hg-rerun
#
#   # Connect to an already-running vLLM server:
#   bash harbor-gauntlet/scripts/reproduce_eval.sh \
#     --model Harbor-Qwen3-4B \
#     --base-url http://127.0.0.1:8000/v1 \
#     --episodes hf://simossss-ai/harbor-gauntlet-dataset/episodes/test-v1.jsonl \
#     --out /tmp/hg-rerun
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HG_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

BASE_MODEL="Qwen/Qwen3-4B-Instruct-2507"
MODEL="Qwen/Qwen3-4B-Instruct-2507"
ADAPTER=""
SERVE=0
PORT=8000
BASE_URL=""
OUT_DIR="/tmp/hg-rerun"
SEEDS=(0 1 2)
CONCURRENCY=32
VARIANT="plain"
EPISODES="hf://simossss-ai/harbor-gauntlet-dataset/episodes/test-hard-v1.jsonl"
EPISODES_REVISION=""
ADAPTER_REVISION=""
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
VLLM_BIN="${VLLM_BIN:-$(command -v vllm || true)}"
GPU_MEM_UTIL="0.90"
MAX_MODEL_LEN="16384"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --serve) SERVE=1; shift 1 ;;
    --base-model) BASE_MODEL="$2"; shift 2 ;;
    --adapter) ADAPTER="$2"; SERVE=1; shift 2 ;;
    --adapter-revision) ADAPTER_REVISION="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --base-url) BASE_URL="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    --episodes) EPISODES="$2"; shift 2 ;;
    --episodes-revision) EPISODES_REVISION="$2"; shift 2 ;;
    --variant) VARIANT="$2"; shift 2 ;;
    --concurrency) CONCURRENCY="$2"; shift 2 ;;
    --gpu-memory-utilization) GPU_MEM_UTIL="$2"; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    --seeds)
      shift
      SEEDS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do
        SEEDS+=("$1")
        shift
      done
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$BASE_URL" ]]; then
  BASE_URL="http://127.0.0.1:${PORT}/v1"
fi

mkdir -p "$OUT_DIR"
export PYTHONPATH="$HG_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# Resolve hf://[datasets/]<owner>/<dataset>/<path> episode URIs into $OUT_DIR/episodes_cache and verify known SHA-256
if [[ "$EPISODES" == hf://* ]]; then
  EPISODES_LOCAL="$("$PYTHON_BIN" - "$EPISODES" "$OUT_DIR/episodes_cache" "$EPISODES_REVISION" << 'PY'
import hashlib, os, pathlib, sys
from huggingface_hub import hf_hub_download

uri, cache_dir, rev = sys.argv[1], sys.argv[2], sys.argv[3] or None
rest = uri[len("hf://"):]
if rest.startswith("datasets/"):
    rest = rest[len("datasets/"):]
parts = rest.split("/", 2)
if len(parts) != 3 or not parts[2]:
    raise SystemExit(f"Invalid hf:// dataset URI (expected hf://[datasets/]<owner>/<repo>/<file>): {uri}")
repo_id = f"{parts[0]}/{parts[1]}"
filename = parts[2]
token = os.environ.get("HF_TOKEN") or None
path = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset", revision=rev, local_dir=cache_dir, token=token)

KNOWN_SHA256 = {
    ("simossss-ai/harbor-gauntlet-dataset", "episodes/test-v1.jsonl"): "dfe792cb73e9677a364b343f8502ba0c245ac95e91c100b70efa8038450d765c",
    ("simossss-ai/harbor-gauntlet-dataset", "episodes/test-hard-v1.jsonl"): "c46d9e18d2588bcd587d9554ac1e5e2323a9cd99744a646df0e9fe2acfdcae22",
    ("simossss-ai/harbor-gauntlet-dataset", "episodes/transfer-v1.jsonl"): "9385287764b6cbec28f10169dd4a825f7eea072519d04418dd54bb5d22731548",
}
expected = KNOWN_SHA256.get((repo_id, filename))
if expected:
    actual = hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"SHA-256 mismatch for {uri}: got {actual}, expected {expected}")
print(path)
PY
)"
  echo "[reproduce_eval] Fetched and verified $EPISODES -> $EPISODES_LOCAL"
  EPISODES="$EPISODES_LOCAL"
fi

VLLM_PID=""
cleanup() {
  if [[ -n "$VLLM_PID" ]]; then
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if [[ "$SERVE" -eq 1 ]]; then
  if [[ -z "$VLLM_BIN" ]]; then
    echo "[reproduce_eval] ERROR: --serve requires 'vllm' in PATH (official Halo 1.3.0 vllm-0.32.0-1.3.0 image)." >&2
    exit 1
  fi
  ADAPTER_DIR=""
  if [[ -n "$ADAPTER" ]]; then
    if [[ "$MODEL" == "$BASE_MODEL" ]]; then
      MODEL="trained"
    fi
    if [[ -d "$ADAPTER" ]]; then
      ADAPTER_DIR="$ADAPTER"
    else
      ADAPTER_DIR="$OUT_DIR/adapter_cache"
      echo "[reproduce_eval] Downloading HF adapter '$ADAPTER' -> $ADAPTER_DIR"
      "$PYTHON_BIN" - "$ADAPTER" "$ADAPTER_DIR" "$ADAPTER_REVISION" << 'PY'
import hashlib, os, pathlib, sys
from huggingface_hub import snapshot_download
repo_id, dst, rev = sys.argv[1], sys.argv[2], sys.argv[3] or None
token = os.environ.get("HF_TOKEN") or None
snapshot_download(repo_id=repo_id, repo_type="model", revision=rev, local_dir=dst, token=token)
if repo_id == "simossss-ai/Harbor-Qwen3-4B":
    expected = "043b83c3daeb22ce10963f60079121f3aa2975e1a7be45bfee69cc6813e4c8f8"
    p = pathlib.Path(dst) / "adapter_model.safetensors"
    actual = hashlib.sha256(p.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"Adapter SHA-256 mismatch for {repo_id}: got {actual}, expected {expected}")
PY
    fi
  fi

  VLLM_ARGS=(
    serve "$BASE_MODEL"
    --port "$PORT"
    --dtype bfloat16
    --enable-prefix-caching
    --max-model-len "$MAX_MODEL_LEN"
    --gpu-memory-utilization "$GPU_MEM_UTIL"
  )
  if [[ -n "$ADAPTER_DIR" ]]; then
    VLLM_ARGS+=(
      --enable-lora
      --max-lora-rank 64
      --max-loras 2
      --max-cpu-loras 2
      --lora-modules "${MODEL}=${ADAPTER_DIR}"
    )
  fi

  VLLM_LOG="$OUT_DIR/vllm-serve.log"
  echo "[reproduce_eval] Starting vLLM on port $PORT (log: $VLLM_LOG)"
  "$VLLM_BIN" "${VLLM_ARGS[@]}" > "$VLLM_LOG" 2>&1 &
  VLLM_PID=$!

  "$PYTHON_BIN" - "$PORT" "$VLLM_PID" "$VLLM_LOG" << 'PY'
import os, sys, time, urllib.request
port = int(sys.argv[1])
pid = int(sys.argv[2])
log_path = sys.argv[3]
deadline = time.time() + 600
while time.time() < deadline:
    try:
        os.kill(pid, 0)
    except OSError:
        tail = open(log_path, errors="replace").read()[-3000:] if os.path.exists(log_path) else ""
        raise SystemExit(f"vLLM exited early:\n{tail}")
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
            if resp.status == 200:
                print(f"[reproduce_eval] vLLM healthy on port {port}", flush=True)
                raise SystemExit(0)
    except Exception:
        time.sleep(3)
raise SystemExit("Timed out waiting 600s for vLLM /health")
PY
fi

echo "[reproduce_eval] model=$MODEL base_url=$BASE_URL episodes=$EPISODES variant=$VARIANT seeds=${SEEDS[*]} out=$OUT_DIR"
"$PYTHON_BIN" -m harbor_gauntlet.eval \
  --episodes "$EPISODES" \
  --base-url "$BASE_URL" \
  --model "$MODEL" \
  --seeds "${SEEDS[@]}" \
  --temperature 0.7 \
  --top-p 0.8 \
  --top-k 20 \
  --max-tokens 1024 \
  --max-turns 10 \
  --variant "$VARIANT" \
  --history native \
  --concurrency "$CONCURRENCY" \
  --out "$OUT_DIR"
