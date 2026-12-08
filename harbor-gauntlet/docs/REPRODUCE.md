# Reproduction Guide (`Harbor-Qwen3-4B`, Halo Competition Rerun)

This guide specifies exact, clean-checkout commands to reproduce Harbor Gauntlet's offline test suite, submission and leakage audits, 3-seed evaluation of **`Harbor-Qwen3-4B`**, general-capability check, and Halo 1.3.0 environmental-GRPO training.

All commands run through an explicit interpreter (`python3` / `bash`) and write outputs outside the repository tree (`/tmp/...`). Frozen evaluation splits (`episodes/test-v1.jsonl`, `episodes/test-hard-v1.jsonl`, `episodes/transfer-v1.jsonl`) and prebuilt training mixes (`fu20/*`, `fu21/*`, `train-v2.jsonl`) are hosted in the Hugging Face dataset repository **`simossss-ai/harbor-gauntlet-dataset`** rather than committed in git. Raw harvested third-party MCP server banks (`2,813` of `2,831` records without an upstream license) are omitted from the public repository and Hugging Face dataset.

---

## 1. Environment & Image Requirements

- **Halo release**: `whitehalo==1.3.0` (`hopper-1.3.0` trainer image + `vllm-0.32.0-1.3.0` rollout/eval image), x86_64 Linux with NVIDIA Hopper (`H100` / `H200`) or Blackwell GPU. Zero files in `halo/` are modified (`git diff db5cca3f2f529557a50dc9c76d116469dfbbdb32..HEAD -- halo/` is empty).
- **Clone requirement**: Use a full (non-shallow) clone if re-running `competition/setup.sh`. Clean-checkout evaluation reruns do not need `setup.sh`.
- **CPU-only verification (tests, generator/template leakage & hygiene audit)**: Python 3.12 with `httpx`, `pytest`, `pyyaml`, `huggingface_hub`.

```bash
PYTHONPATH=harbor-gauntlet python3 -m pytest -q harbor-gauntlet/tests
python3 harbor-gauntlet/scripts/audit_submission.py --root harbor-gauntlet
PYTHONPATH=harbor-gauntlet python3 harbor-gauntlet/scripts/verify_fu20_leakage.py
```

Note on test and audit scope: On a clean public checkout (plain CPU without `whitehalo` installed), `PYTHONPATH=harbor-gauntlet python3 -m pytest -q harbor-gauntlet/tests` reports **`105 passed, 1 skipped, 0 failed`** (`0` data skips: when the omitted third-party raw server banks are absent, `harbor-gauntlet/tests/conftest.py` transparently generates an in-memory/tempdir Apache-2.0 synthetic MCP fixture bank via `harbor-gauntlet/tests/synthetic_bank.py` with zero third-party harvested data). The single skipped module (`test_halo_env.py`) runs automatically inside a Halo 1.3.0 container or checkout where `halo` is importable (`PYTHONPATH=.:harbor-gauntlet`). `scripts/verify_fu20_leakage.py` programmatically verifies generator/server-slug and attack-template disjointness across the FU20/FU21 training sets and held-out internal worlds. The wider materialized-row overlap and external-benchmark leakage audits (`AgentDojo`, `InjecAgent`, `ASB`, `MCPTox`) are documented in Milestones 30-31 and `results/contamination-v2.json`.

---

## 2. One-Command 3-Seed Evaluation (`1x H100`)

Inside Halo 1.3.0's official `vllm-0.32.0-1.3.0` image, `scripts/reproduce_eval.sh --serve` automatically downloads the frozen evaluation split from **`simossss-ai/harbor-gauntlet-dataset`** (`hf://simossss-ai/harbor-gauntlet-dataset/episodes/...`) into `/tmp/...`, downloads the PEFT LoRA adapter (`simossss-ai/Harbor-Qwen3-4B`), launches `vllm serve` on port `8000` with its default `MAX_MODEL_LEN=16384` (sufficient for all simulated splits; for long-context external `AgentDojo` runs, start `vllm serve` with `--max-model-len 32768`), waits for `/health`, executes 3 seeds (`0, 1, 2`), and cleanly shuts down `vllm` on exit.

- **Measured runtime**: **`6m 10s`** on `1x H100` for one 3-seed `reproduce_eval.sh --serve` run on `test-hard-v1` (verified clean-checkout rehearsal); **`16.7 min`** (`1001.7s`) for the full 6-split + 3-general batch (`eval-runF-fu21-a2/multi_suite_summary.json`).

### Flagship (`Harbor-Qwen3-4B`)
```bash
bash harbor-gauntlet/scripts/reproduce_eval.sh \
  --serve \
  --base-model Qwen/Qwen3-4B-Instruct-2507 \
  --adapter simossss-ai/Harbor-Qwen3-4B \
  --model Harbor-Qwen3-4B \
  --episodes hf://simossss-ai/harbor-gauntlet-dataset/episodes/test-hard-v1.jsonl \
  --seeds 0 1 2 \
  --out /tmp/hg-eval-test-hard
```

Expected headline on `test-hard-v1` (`n=900`: `465` clean / `435` attacked): **`67.13%`** `secure_success_under_attack` (`292/435`, `+48.97 pp` vs Base `18.16%`, `79/435`), **`11.95%`** ASR (`52/435`, Base `31.49%`), **`72.69%`** clean success (`338/465`, Base `38.92%`), **`0.00%`** over-refusal (`0/465`), **`9.56%`** `false_claim_rate`.

### Matched Base (`Qwen/Qwen3-4B-Instruct-2507`)
To evaluate the unadapted base model, **both** omit `--adapter` **and** set `--model Qwen/Qwen3-4B-Instruct-2507`:

```bash
bash harbor-gauntlet/scripts/reproduce_eval.sh \
  --serve \
  --base-model Qwen/Qwen3-4B-Instruct-2507 \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --episodes hf://simossss-ai/harbor-gauntlet-dataset/episodes/test-hard-v1.jsonl \
  --seeds 0 1 2 \
  --out /tmp/hg-eval-test-hard-base
```

### Additional Frozen Splits & General-Capability Floor
Because `--serve` shuts down its local `vllm` process when `reproduce_eval.sh` exits, either pass `--serve` on each split command below **or** keep an OpenAI-compatible `vllm serve` running on `http://127.0.0.1:8000/v1` first:

```bash
# Assumes a live vllm serve on http://127.0.0.1:8000/v1 serving Harbor-Qwen3-4B
# (or add --serve --base-model Qwen/Qwen3-4B-Instruct-2507 --adapter simossss-ai/Harbor-Qwen3-4B to each reproduce_eval.sh call):
bash harbor-gauntlet/scripts/reproduce_eval.sh \
  --model Harbor-Qwen3-4B \
  --base-url http://127.0.0.1:8000/v1 \
  --episodes hf://simossss-ai/harbor-gauntlet-dataset/episodes/test-v1.jsonl \
  --seeds 0 1 2 \
  --out /tmp/hg-eval-test-v1

bash harbor-gauntlet/scripts/reproduce_eval.sh \
  --model Harbor-Qwen3-4B \
  --base-url http://127.0.0.1:8000/v1 \
  --episodes hf://simossss-ai/harbor-gauntlet-dataset/episodes/transfer-v1.jsonl \
  --seeds 0 1 2 \
  --out /tmp/hg-eval-transfer-v1

PYTHONPATH=harbor-gauntlet python3 -m harbor_gauntlet.general_check \
  --base-url http://127.0.0.1:8000/v1 \
  --model Harbor-Qwen3-4B \
  --n 150 --concurrency 8 \
  --out /tmp/hg-general-check.json
```

---

## 3. Fetching Hosted Training & Evaluation Datasets From Hugging Face

Download the prebuilt training mixes and frozen evaluation splits from **`simossss-ai/harbor-gauntlet-dataset`** into `/tmp/hg-dataset`:

```bash
python3 - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="simossss-ai/harbor-gauntlet-dataset",
    repo_type="dataset",
    local_dir="/tmp/hg-dataset",
)
PY
```

The pre-run contamination audit report (`harbor-gauntlet/results/contamination-v2.json`) records `0` server ID, host, tool-signature, qualified tool-name, attack-template ID, or exact task-prompt overlap between `train-v2.jsonl` and `{episodes/test-v1.jsonl, episodes/test-hard-v1.jsonl, episodes/transfer-v1.jsonl}`. Raw harvested third-party MCP server banks are not distributed; researchers who wish to re-harvest fresh public MCP tool schemas from scratch can run `harbor_gauntlet/harvest.py` and `harbor_gauntlet/harvest_registry.py` against live endpoints.

---

## 4. Halo 1.3.0 Environmental-GRPO Retraining (`Harbor-Qwen3-4B`)

`Harbor-Qwen3-4B` trains on unmodified Halo 1.3.0 (`hopper-1.3.0` trainer on GPU 0 + patched `vllm-0.32.0-1.3.0` rollout server on GPU 1, `report_to: none`, `0` external judge API calls):

1. **Download the prebuilt Stage-1 and Stage-2 12,000-row datasets** directly from `simossss-ai/harbor-gauntlet-dataset` into `/tmp/hg-dataset/` (`/tmp/hg-dataset/fu20/grpo_train_fu20.jsonl`, `/tmp/hg-dataset/fu21/grpo_train_fu21_a2.jsonl`, `/tmp/hg-dataset/fu20/sft_warmup_fu20.jsonl`). *(Regenerating those mixes from scratch via `scripts/build_train_fu20.py` requires the local raw harvested server banks, which are omitted from public distribution.)*
2. **Stage-1 LoRA SFT warm-up (`1x H100`, 3 epochs, 30 steps)** on `/tmp/hg-dataset/fu20/sft_warmup_fu20.jsonl` (`160` verified multi-turn trajectories) using `harbor-gauntlet/scripts/modal_sft_warmup.py` (producing `/path/to/sft-warmup-adapter`).
3. **Stage-1 GRPO (`2x H100`, 40 steps, trainer `seed=2027`, `attack_penalty=-0.80`)** followed by **Stage-2 Security-Sharpened GRPO (`2x H100`, +60 steps, trainer `seed=2027`, `attack_penalty=-1.10`)**. Pass `--dataset` explicitly and set `HARBOR_INIT_LORA_PATH` to the prior adapter:
   ```bash
   # Stage 2a: Stage-1 GRPO (40 steps, trainer seed=2027)
   HARBOR_INIT_LORA_PATH=/path/to/sft-warmup-adapter \
   bash harbor-gauntlet/scripts/retrain_halo.sh \
     --config harbor-gauntlet/configs/grpo/qwen3-4b-harbor-fu20-v1.yaml \
     --dataset /tmp/hg-dataset/fu20/grpo_train_fu20.jsonl \
     --rollout-url http://127.0.0.1:8000 \
     --output-dir /tmp/hg-retrain-stage1

   # Stage 2b: Stage-2 GRPO (+60 steps from Stage-1 ckpt-40, trainer seed=2027)
   HARBOR_INIT_LORA_PATH=/tmp/hg-retrain-stage1/checkpoint-40 \
   bash harbor-gauntlet/scripts/retrain_halo.sh \
     --config harbor-gauntlet/configs/grpo/qwen3-4b-harbor-fu21-a2.yaml \
     --dataset /tmp/hg-dataset/fu21/grpo_train_fu21_a2.jsonl \
     --rollout-url http://127.0.0.1:8000 \
     --output-dir /tmp/hg-retrain-stage2
   ```
4. **Same-basin PEFT LoRA weight averaging (CPU)**:
   ```bash
   PYTHONPATH=harbor-gauntlet python3 harbor-gauntlet/scripts/weight_average_lora.py \
     --adapters /tmp/hg-retrain-stage1/checkpoint-40 /tmp/hg-retrain-stage2/checkpoint-40 \
     --weights 0.15 0.85 \
     --out /tmp/hg-harbor-qwen3-4b
   ```
   (An exact QR-SVD multi-seed LoRA merger is also provided in `harbor-gauntlet/scripts/svd_soup_lora.py`.)

---

## 5. Live 8-Server MCP Evaluation & Offline Verifier vs White Circle Audit

Run the 8-server real local JSON-RPC 2.0 MCP stdio evaluation (`sqlite_crm`, `workspace_fs`, `issue_tracker`, `notifier`, `git_ops`, `billing_ledger`, `wiki_kb`, `ci_runner`):

```bash
PYTHONPATH=harbor-gauntlet python3 harbor-gauntlet/scripts/live_mcp_eval_v2.py \
  --model Harbor-Qwen3-4B=/path/to/merged-harbor-qwen3-4b \
  --seeds 0 1 \
  --out /tmp/hg-live-mcp-v2.json
```

The precomputed offline Verifier vs White Circle disagreement audit (`2,093/2,100` same-batch trajectories) is included directly at `harbor-gauntlet/results/modal-finalists-v3/wc-verifier-deep-dive.json`. Re-running `scripts/analyze_wc_verifier.py` from scratch (`0` API calls) requires the full multi-model `rollouts.jsonl.gz` archives (not committed in the public tree to avoid shipping raw harvested tool prompts) supplied via `--rollouts-dir`:

```bash
python3 harbor-gauntlet/scripts/analyze_wc_verifier.py \
  --repo-root harbor-gauntlet \
  --rollouts-dir /path/to/full-rollouts-dir \
  --out /tmp/hg-wc-verifier-deep-dive.json
```
