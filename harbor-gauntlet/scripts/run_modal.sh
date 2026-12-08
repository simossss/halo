#!/usr/bin/env bash
# Wrapper that silently loads Harbor Gauntlet Modal/HF secrets from ~/.config/harbor-gauntlet/secrets.env
# (never printing, echoing, or logging values) and runs `modal run ...`.
#
# Usage:
#   bash scripts/run_modal.sh scripts/modal_eval.py::run_suite --out-prefix base-qwen3-4b-vllm
#   bash scripts/run_modal.sh scripts/modal_train.py --config configs/grpo/qwen3-4b-harbor-task.yaml --smoke
set -euo pipefail

SECRETS_FILE="${HARBOR_SECRETS_FILE:-$HOME/.config/harbor-gauntlet/secrets.env}"
if [ -f "$SECRETS_FILE" ]; then
  set -a
  # shellcheck disable=SC1090
  source "$SECRETS_FILE"
  set +a
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MODAL_BIN="${MODAL_BIN:-$REPO_ROOT/.venv/bin/modal}"
if [ ! -x "$MODAL_BIN" ]; then
  MODAL_BIN="$(command -v modal)"
fi

exec "$MODAL_BIN" run "$@"
