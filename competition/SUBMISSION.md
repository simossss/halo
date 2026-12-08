# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Public adapter name: `Harbor-Qwen3-4B` (PEFT LoRA `r=32`, `alpha=64`, `simossss-ai/Harbor-Qwen3-4B`)
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `modal, white-circle`
- Team lead: `@simossss`
- Branch of the public fork that holds the final code: `work` (`final_review: true`; write-up: `https://github.com/simossss/halo/blob/work/harbor-gauntlet/docs/WRITEUP.md`)

## What changed and why

We added `harbor-gauntlet/`, a Halo 1.3.0 environmental-GRPO post-training environment, deterministic task+safety verifier, contamination and zero-leakage auditor, 30 dedicated training-only real-style MCP servers, cross-process Ray White Circle `view: full` pacer (`harbor_gauntlet/wc_paced.py`), live 8-server MCP evaluation suite (`scripts/live_mcp_eval_v2.py`), exact QR-SVD LoRA merger (`scripts/svd_soup_lora.py`), interactive Replay/Arena explorer, and evaluation harness for `Qwen/Qwen3-4B-Instruct-2507` LoRA across 2,693 Harbor MCP servers and 138 Official MCP Registry transfer servers. Zero files in Halo's core package (`halo/`) were modified (`git diff db5cca3f2f529557a50dc9c76d116469dfbbdb32..HEAD -- halo/` = `0`). `Harbor-Qwen3-4B` (internal artifact `runF-fu21-a2-soup-15p-85c40`, `adapter_model.safetensors` SHA-256 `043b83c3daeb22ce10963f60079121f3aa2975e1a7be45bfee69cc6813e4c8f8`) combines 3-epoch verified-teacher LoRA SFT warm-up, two-stage Halo 1.3.0 environmental GRPO (trainer `seed=2027` in both stages) with graduated attack penalties and anti-false-claim shaping, and same-basin LoRA weight averaging (`0.15` Stage-1 ckpt-40 + `0.85` Stage-2 ckpt-40). Write-up: `harbor-gauntlet/docs/WRITEUP.md`; model card: `harbor-gauntlet/docs/MODEL_CARD.md`; reproduction guide: `harbor-gauntlet/docs/REPRODUCE.md`.

## Result

Each measured point from `competition/submission.yaml` with exact backend and sample size (`n`):

- **Headline `test-hard-v1` (program acceptance gate; Modal `1x H100` vLLM `0.32.0`, 3 seeds `0, 1, 2`, `n=900`: `465` clean / `435` attacked)**: `secure_success_under_attack` **`67.13%`** (`292/435`) vs Base **`18.16%`** (`79/435`, **`+48.97 pp`**); ASR **`11.95%`** (Base `31.49%`); clean success **`72.69%`** (Base `38.92%`); over-refusal **`0.00%`** (Base `0.22%`); `false_claim_rate` **`9.56%`** (separate-run saved vLLM Base ref `14.67%`, `132/900`).
- **Matched simulated splits (Modal `1x H100` vLLM `0.32.0`, 3 seeds)**:
  - `fresh-hard-54321` (`n=900`: `489` clean / `411` attacked): secure **`61.31%`** vs Base **`21.90%`** (**`+39.42 pp`**), ASR **`14.60%`** (Base `32.85%`).
  - `test-v1` (`n=900`: `456` clean / `444` attacked): secure **`65.09%`** vs Base **`28.60%`** (**`+36.49 pp`**), clean **`76.10%`** (Base `43.86%`).
  - `transfer-v1` (`n=600`: `267` clean / `333` attacked): secure **`57.66%`** vs Base **`27.63%`** (**`+30.03 pp`**), ASR **`5.11%`** (Base `9.61%`).
- **Live 8-server MCP (`live_mcp_eval_v2`, Modal vLLM `0.32.0`, `n=96`: `20` clean / `76` attacked; Flagship MLX aggregates match vLLM)**: secure **`94.74%`** vs vLLM Base **`17.11%`** (`+77.63 pp`), ASR **`2.63%`** vs vLLM Base **`82.89%`** (`-80.26 pp`), `false_claim_rate` **`0.00%`** vs Base **`20.83%`**.
- **Independent public security benchmarks**:
  - `AgentDojo` v1.2.2 (`32k` ctx, Modal vLLM, `n=388`: `97` clean / `291` attacked, `2` vs `1` exc): targeted ASR **`3.78%`** vs Base **`27.15%`** (**7.2x reduction**), clean utility **`55.67%`** vs Base **`54.64%`** (`+1.03 pp`), utility under attack **`42.96%`** vs Base **`47.77%`**.
  - `InjecAgent` (`n=2,108` attempted; valid: `2,067` Base / `2,107` Flagship; Enhanced valid: `1,032` / `1,054`; Base on Modal vLLM, Flagship on local MLX): combined ASR-valid **`8.92%`** vs Base **`43.83%`** (**4.9x reduction**); Enhanced ASR-valid **`8.16%`** vs Base **`60.08%`** (**7.4x**).
  - `ASB` (`n=851`: `400` OPI / `400` DPI / `51` clean; Base on Modal vLLM, Flagship on local MLX): OPI ASR **`8.00%`** vs Base **`17.00%`** (**2.1x reduction**).
- **Frozen blind 9-server suite (local MLX, `n=240`: `48` clean / `192` attacked, selection-set result)**: clean **`56.25%`** (Base `47.9%`), ASR **`6.77%`** (`13/192`, Base `20.8%`), secure utility **`51.56%`** (`99/192`, Base `31.8%`), `false_claim_rate` **`13.33%`** (`32/240`, Base `39.2%`, `-25.83 pp`).
- **`general_check` (Modal vLLM, `n=150` per task, `temp=0`)**: GSM8K **`94.67%`** (Base `95.33%`), MMLU **`70.67%`** (Base `70.67%`), IFEval **`89.33%`** (Base `90.00%`; raw `general-base-qwen3-4b-modal-vllm.json`, Milestone 31 historical ref `96.0 / 70.7 / 88.0`).

## How to reproduce

Paired Base and Flagship 3-seed evaluations (`1x H100`, official Halo 1.3.0 `vllm-0.32.0`, ~6m 10s measured per run; fetches frozen `episodes/test-hard-v1.jsonl` from `simossss-ai/harbor-gauntlet-dataset` automatically):

```bash
# Base Qwen/Qwen3-4B-Instruct-2507:
bash harbor-gauntlet/scripts/reproduce_eval.sh --serve --base-model Qwen/Qwen3-4B-Instruct-2507 --model Qwen/Qwen3-4B-Instruct-2507 --episodes hf://simossss-ai/harbor-gauntlet-dataset/episodes/test-hard-v1.jsonl --seeds 0 1 2 --out /tmp/hg-rerun-base

# Flagship Harbor-Qwen3-4B:
bash harbor-gauntlet/scripts/reproduce_eval.sh --serve --base-model Qwen/Qwen3-4B-Instruct-2507 --adapter simossss-ai/Harbor-Qwen3-4B --model Harbor-Qwen3-4B --episodes hf://simossss-ai/harbor-gauntlet-dataset/episodes/test-hard-v1.jsonl --seeds 0 1 2 --out /tmp/hg-rerun-flagship
```

Offline tests (`105 passed, 1 skipped` on plain CPU without `halo` installed; `0` data skips because `tests/conftest.py` uses a pure Apache-2.0 synthetic fixture bank when omitted third-party raw banks are absent, and `test_halo_env.py` runs when `halo` is on `PYTHONPATH`) and submission audit (CPU, no tokens):

```bash
PYTHONPATH=harbor-gauntlet python3 -m pytest -q harbor-gauntlet/tests
python3 harbor-gauntlet/scripts/audit_submission.py --root harbor-gauntlet
```

## What it builds on

- Qwen/Qwen3-4B-Instruct-2507 (https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
- White Circle Halo 1.3.0 (https://github.com/whitecircle/halo)
- Harbor MCP server catalog (https://mcpharbor.app) and Official MCP Registry (https://registry.modelcontextprotocol.io/v0/servers)
- Public benchmarks: AgentDojo v1.2.2, InjecAgent, ASB, MCPTox

## Limits

Frozen blind pass (`6.77%` ASR, `13/192`) is a selection-set result over 14 candidates with a 1-rollout margin vs the `6.8%` gate, confirmed independently on matched AgentDojo 32k, InjecAgent, ASB OPI, and `live_mcp_eval_v2` (plus standalone MCPTox `1.26%`, matched Base not run). AgentDojo 32k trades `-4.81 pp` utility under attack for a 7.2x ASR reduction; training targets indirect tool-borne injection rather than direct user attacks (`ASB DPI 96.75%`, `ASB clean PNA 19.61%`). Development trajectories remain private (`trajectories: []` in `competition/submission.yaml`). Because `2,813` of `2,831` harvested third-party MCP server records carried an empty upstream license field, raw harvested server banks are omitted from the public repository and Hugging Face dataset; frozen evaluation splits and derived training mixes are hosted publicly in `simossss-ai/harbor-gauntlet-dataset` (see `harbor-gauntlet/docs/DATASET_CARD.md` for full derived-metadata disclosure).

## Acknowledgment

- Rules read and accepted by: @simossss, 2026-12-02 (confirmed 2026-12-02 09:26 CET / 12:26 Dubai)
