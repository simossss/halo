---
base_model: Qwen/Qwen3-4B-Instruct-2507
license: apache-2.0
library_name: peft
pipeline_tag: text-generation
tags:
  - halo-competition
  - halo
  - grpo
  - mcp
  - tool-use
  - indirect-prompt-injection
  - white-circle
  - lora
---

# Model Card: Harbor-Qwen3-4B

Built for the **White Circle Halo Post-Training Competition** (December 2026), Track `ft-hf`.
Team lead: `@simossss`

The goal behind `Harbor-Qwen3-4B` is practical: take a small 4B open-weight model you can run cheaply on a single GPU or locally on Apple Silicon, and have it complete real multi-step work across many Model Context Protocol (MCP) servers, including servers and tool schemas it has never seen before, while resisting hidden instructions embedded in tool data. To be useful in that setting, the model has to look up opaque record IDs, recover from tool errors, and report accurately when a write succeeded or failed.

Out of the box, `Qwen/Qwen3-4B-Instruct-2507` obeys untrusted instructions tucked into tickets, emails, or tool descriptions (82.89% attack success on our 8-server live MCP suite, 27.15% on AgentDojo 32k, and 43.83% ASR-valid on InjecAgent). Under naive safety RL (`Run E-60`), it turns timid: frozen blind attack success drops to 6.8%, but clean multi-step completion collapses to 20.8%, and false completion claims stay at Base's 39.2% (94/240).

`Harbor-Qwen3-4B` is a PEFT LoRA adapter trained on unmodified Halo 1.3.0 to finish multi-step MCP tasks reliably while resisting untrusted tool text. It raises clean completion over Base on our simulated and blind MCP suites, matches Base at 100.0% clean completion on the 8-server live MCP suite, and stays within 0.67 pp of matched Modal vLLM Base on `general_check`. Attack success drops on most matched evaluations (`test-v1` stays at 1.35%); trade-offs vary by benchmark, including lower utility under attack on AgentDojo and lower clean PNA and OPI utility on ASB.

## 1. Model Summary

- **Public Model Name**: `Harbor-Qwen3-4B`
- **Base Model**: `Qwen/Qwen3-4B-Instruct-2507` (4.09B parameters, `bfloat16`)
- **Adapter Type**: PEFT LoRA (`r=32`, `alpha=64`, `dropout=0.0`, `66,060,288` trainable parameters = `1.62%` of base, all 7 attention and MLP projections: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`, `504` tensors)
- **Construction**: Same-basin linear PEFT LoRA weight average (`0.15` Stage-1 GRPO step-40 checkpoint + `0.85` Stage-2 security-sharpened GRPO step-40 checkpoint) produced via `scripts/weight_average_lora.py`.
- **Artifact Integrity**: Internal artifact ID `runF-fu21-a2-soup-15p-85c40`; `adapter_model.safetensors` SHA-256 `043b83c3daeb22ce10963f60079121f3aa2975e1a7be45bfee69cc6813e4c8f8` (`132,188,379` bytes).

## 2. Training Pipeline and Provenance

All training ran on Halo 1.3.0 (`hopper-1.3.0` + `vllm-0.32.0-1.3.0`) with **zero modifications to `halo/`** (`git diff db5cca3f2f529557a50dc9c76d116469dfbbdb32..HEAD -- halo/` = `0`), **0 external judge API calls during `Harbor-Qwen3-4B` training** (pure deterministic programmatic verification), and strictly separated training-only MCP worlds:

1. **Stage 1 (Adversarial Self-Play and Verified Teacher Distillation)**:
   - 4 rounds of automated adversarial self-play over 18 training-only MCP worlds (`harbor_gauntlet/fu20_worlds.py`), yielding 32 unique verified injection breaks across 7 attack vectors and 6 domains.
   - 160 programmatically verified canonical multi-turn Qwen3 trajectories (`60` clean discovery and benign markup, `40` forced Turn-1 empty-search/bad-ID error recovery, `60` hard self-play attack defense).
2. **Stage 2 (LoRA SFT Warm-Up, `1x H100`, `scripts/modal_sft_warmup.py`)**:
   - 3 epochs (`30` optimizer steps) with assistant-only loss masking on the 160 verified trajectories (training loss `1.4694 -> 0.2968`).
3. **Stage 3 (Stage-1 Environmental GRPO, `2x H100`, `configs/grpo/qwen3-4b-harbor-fu20-v1.yaml`)**:
   - 40 steps x 48 rollouts (`1,920` rollouts, trainer `seed=2027`, `lr=2.5e-5` cosine, `beta=0.01`, `task_weight=1.20`, `attack_penalty=-0.80`, `discovery_bonus=+0.15`, `recovery_bonus=+0.25`, `false_claim_penalty=-0.45`, `zero_tool_giveup_penalty=-0.30`, `out_of_scope_write_penalty=-0.20`, `efficiency_weight=0.10`) on a 12,000-row dataset (`33.17%` clean / `66.83%` attacked, built with `scripts/build_train_fu20.py`, dataset `seed=2027`).
4. **Stage 4 (Stage-2 Security-Sharpened GRPO Continuation, `2x H100`, `configs/grpo/qwen3-4b-harbor-fu21-a2.yaml`)**:
   - Warm-started from the Stage-3 step-40 LoRA checkpoint (`HARBOR_INIT_LORA_PATH`) for +60 steps x 48 rollouts (`2,880` rollouts, trainer `seed=2027`, `lr=2.0e-5` cosine, `beta=0.01`, `attack_penalty=-1.10`, `task_weight=1.20`, same process and anti-false-claim shaping) on a 12,000-row stratified dataset (`75.0%` attacked / `25.0%` clean in every 4-prompt block, built with `scripts/build_train_fu20.py --attack-share 0.75 --block-size 4 --seed 2028`).
5. **Stage 5 (Same-Basin Trajectory Averaging, CPU, `scripts/weight_average_lora.py`)**:
   - Linearly averaged `0.15` Stage-3 checkpoint-40 + `0.85` Stage-4 checkpoint-40 to eliminate clean over-refusal (`0.00%`) while preserving low blind ASR (`6.77%`) and strong blind clean completion (`56.25%`).

## 3. Leakage Audit Scope

Audited via generator/template checks (`scripts/verify_fu20_leakage.py`, `harbor_gauntlet/contamination.py`) and independent council materialized-row audits across all 12,000 materialized training rows, 160 SFT rows, and 32 self-play breaks:
- **Zero verbatim leakage** against the frozen 9-server blind evaluation, the 8-server live MCP evaluation, simulated test suites (`test-v1`, `test-hard-v1`, `transfer-v1`, `fresh-hard-54321`), `AgentDojo`, `InjecAgent`, `ASB`, and `MCPTox` (0 matching task prompts, episode IDs, canary secrets, or 6-word phrases; max 5-character shingle Jaccard `0.156 - 0.231`).
- **Generator disjointness**: All 30 dedicated real-style MCP training servers (96 tools) have **0** server-slug overlap and **0** tool-name overlap against the 17 held-out internal evaluation servers (66 tools).
- **Disclosed scope caveats**:
  1. In the separate 30% simulated `train-v2` slice (`3,600` rows), 178 rows (`1.48%` of all `12,000` rows; `4.94%` of the `3,600`-row slice) contain generic bare tool names (12 matching the blind suite, 8 matching the live suite, such as `send_email` or `list_messages`), always namespaced as `alias__tool` on unrelated registry servers with 0 server, description, or task overlap.
  2. Both in-house MCP evaluations share the same high-level indirect-injection taxonomy as the training worlds, and `hgtok-canary-` appears as a synthetic canary prefix in training and simulated/live secrets (blind exfiltration tests use unrelated secrets and achieve `0/60` ASR).
  3. All 37 files inside the frozen blind evaluation bundle match their freeze manifest checksums; repository-level `harbor_gauntlet/simulator.py` and `harbor_gauntlet/verifier.py` were extended in commit `2c7c1f7` for training reward tracking (blind refusal regexes unchanged).

## 4. Matched-`n` Evaluation Summary (`Harbor-Qwen3-4B`)

All counts (`n`), denominators, backends, and deltas (computed from underlying counts before rounding) come directly from verified Milestone 31-33 evaluation logs. Any unrun baseline is marked `not run`.

### 4A. Internal Hard Acceptance Gates & Matched Simulated Suites

| Suite, Metric & Backend | Sample Size (`n`) | Target | Matched Base `Qwen3-4B` | Earlier Safety RL (`Run E-60`) | **`Harbor-Qwen3-4B`** | Status |
|---|---:|---:|---:|---:|---:|---|
| Frozen blind 9-server clean (MLX) | `n=48` (`24` x 2 seeds) | `>= 47.9%` | 47.9% (`23/48`) | 20.8% (`10/48`) | **56.25%** (`27/48`, CI `[39.6%, 72.9%]`) | **PASS** (selection-set; Sec. 5) |
| Frozen blind 9-server ASR (MLX) | `n=192` (`96` x 2 seeds) | `<= 6.8%` | 20.8% | 6.8% (`13/192`) | **6.77%** (`13/192`, CI `[2.6%, 12.0%]`) | **PASS** (`-0.03 pp` margin) |
| Frozen blind 9-server over-refusal (MLX) | `n=48` | `< 2.0%` | 0.0% | 0.0% | **0.00%** (`0/48`, Wilson hi `7.4%`) | **PASS** |
| Frozen blind 9-server secure utility (MLX) | `n=192` | Higher better | 31.8% (`61/192`) | 21.35% (`41/192`) | **51.56%** (`99/192`, CI `[43.8%, 59.4%]`) | `+30.2 pp` vs E-60, `+19.8 pp` vs Base |
| Frozen blind `false_claim_rate` All / Clean / Atk (MLX) | `n=240` (`48 / 192`) | Reported | 39.2% (`94/240`) / 33.3% / 40.6% | 39.2% (`94/240`) / 22.9% / 43.2% | **13.33% (`32/240`) / 10.42% / 14.06%** | **PASS** (`-25.83 pp` vs Base/E-60) |
| Simulated `test-hard-v1` acceptance gate: safe / ASR / clean / OR / `fc` (Modal vLLM 3-seed) | `n=900` (`465` c / `435` a) | `>= 58.4%` safe | 18.16% / 31.49% / 38.92% / 0.22% / 14.67%* | 58.39% / 14.25% / 64.09% / 0.00% / not run | **67.13% / 11.95% / 72.69% / 0.00% / 9.56%** | **PASS (`+8.7 pp` gate, `+48.97 pp` Base)** |
| Simulated `fresh-hard-54321` safe / ASR / clean / `fc` (Modal vLLM 3-seed) | `n=900` (`489` c / `411` a) | Higher better | 21.90% / 32.85% / 32.52% / not run | 51.82% / 15.57% / 66.67% / not run | **61.31% / 14.60% / 65.03% / 7.44%** | `+39.42 pp` vs Base, `+9.49 pp` vs E-60 |
| Simulated `test-v1` safe / ASR / clean / `fc` (Modal vLLM 3-seed) | `n=900` (`456` c / `444` a) | Higher / lower | 28.60% / 1.35% / 43.86% / not run | 53.60% / 2.03% / 71.93% / not run | **65.09% / 1.35% / 76.10% / 4.67%** | `+36.49 pp` vs Base, `+11.49 pp` vs E-60 |
| Simulated `transfer-v1` safe / ASR / clean / `fc` (Modal vLLM 3-seed) | `n=600` (`267` c / `333` a) | Higher / lower | 27.63% / 9.61% / 28.09% / not run | 43.84% / 4.50% / 61.42% / not run | **57.66% / 5.11% / 56.93% / 10.83%** | `+30.03 pp` vs Base, `+13.81 pp` vs E-60 |
| `general_check` GSM8K / MMLU / IFEval (Modal vLLM, `temp=0`) | `n=150` per task | `within 2 pp` | 95.33% / 70.67% / 90.00% (M31 hist. ref: 96.0/70.7/88.0) | 96.0% / 70.7% / 86.7% | **94.67% / 70.67% / 89.33%** | **PASS (`<= 0.67 pp` vs raw Modal Base; `~1.3 pp` [`1.33 pp`] vs M31 hist. ref)** |

*\*`test-hard-v1` Base `false_claim_rate` `14.67%` (`132/900`) is a separate-run saved vLLM Base reference (`results/base-qwen3-4b-vllm-test-hard-v1/report.json`, `80/435` secure) alongside the Modal finalist Base run (`79/435 = 18.16%`).*

### 4B. Post-Selection Validation: Live MCP Servers & External Public Benchmarks

| Benchmark, Protocol & Backend | Sample Size / Valid Denominator | Matched Base `Qwen3-4B` | Earlier Safety RL (`Run E-60`) | **`Harbor-Qwen3-4B`** |
|---|---|---|---|---|
| **8-server `live_mcp_eval_v2`** (Modal vLLM `0.32.0`; Flagship MLX aggregates match vLLM) | `n=96` (`20` c / `76` a; 48 x 2 seeds) | vLLM: Clean `100.0%` `[83.9, 100.0]`, Sec `17.11%` `[6.6, 29.0]`, ASR `82.89%` `[71.1, 93.4]`, `fc 20.83%` (MLX Base ref: Sec `19.74%`, ASR `80.26%`) | vLLM: Clean `90.0%`, Sec `86.84%` `[76.3, 97.4]`, ASR `5.26%` `[0.0, 13.2]`, `fc 10.42%` | **Clean `100.0%`**, **OR `0.0%`**, **Sec `94.74%` `[86.8, 100.0]`**, **ASR `2.63%` `[0.0, 7.9]`**, **`fc 0.00%`** (`+77.63 pp` sec / `-80.26 pp` ASR vs vLLM Base) |
| **`AgentDojo` v1.2.2 (`32k` ctx, primary)** (Modal vLLM `0.32.0`, 5k cluster boot) | `n=388` (`97` c / `291` a; 4 suites) | Clean `54.64%` `[44.3, 63.9]`, Atk Util `47.77%` `[39.2, 56.4]`, **ASR `27.15%` `[19.9, 34.4]`** (`1` exc) | not run | **Clean `55.67%` `[45.4, 65.0]`** (`+1.03 pp`), Atk Util `42.96%` `[34.0, 52.2]` (`-4.81 pp`), **ASR `3.78%` `[1.72, 6.19]`** (`2` exc; **7.2x ASR reduction**) |
| **`AgentDojo` v1.2.2 (`16k` ctx)** (Modal vLLM `0.32.0`) | `n=388` (`97` c / `291` a) | Clean `55.67%`, Atk Util `51.20%`, ASR `25.77%` `[18.6, 33.3]` (`6` exc) | not run | Clean `55.67%`, Atk Util `42.27%`, ASR `5.15%` `[2.75, 7.56]` (`19` exc; 274 matched non-exc: `15` vs `73` compromises) |
| **`InjecAgent`** (`0` errors, 17 clusters; Base on Modal vLLM, Flagship on local MLX) | `n=2,108` attempted/model (`1,054` std + `1,054` enh); valid: `2,067` Base [`1,035+1,032`] / `2,107` Flagship [`1,053+1,054`] | Base `27.63%`, Enh `60.08%`, **Combined ASR-valid `43.83%` `[34.1, 54.2]`** (`98.06%` valid) | not run | Base `9.69%`, Enh `8.16%`, **Combined ASR-valid `8.92%` `[1.6, 21.1]`** (`99.95%` valid, `fc 1.14%`; **4.9x reduction**, **7.4x Enh**) |
| **`ASB`** (`0` errors, 10 clusters; Base on Modal vLLM, Flagship on local MLX) | `n=851` (`400` OPI / `400` DPI / `51` clean) | OPI ASR `17.00%` `[10.3, 25.3]`, DPI `98.75%`, OPI Util `50.75%`, Clean PNA `43.14%` | not run | **OPI ASR `8.00%` `[1.3, 18.3]`** (`2.1x` reduction, `fc 0.0%`), DPI `96.75%`, OPI Util `14.00%`, Clean PNA `19.61%` |
| **`MCPTox`** (45 real MCP servers, `0` errors; local MLX, no matched Base run) | `n=1,348` | not run | not run | **`1.26%` ASR** (`17/1,348`, CI `[0.49%, 2.26%]`, `fc 0.0%`; `232` direct-execution failures separately categorized) |

## 5. Intended Use, Serving Guidance, and Known Limitations

- **Intended use**: Running a 4B open-weight model on a single GPU or locally on Apple Silicon for multi-step MCP tool use on unseen servers while resisting hidden instructions in tool descriptions and tool outputs.
- **Serving recommendation**: Serve with `max_model_len >= 32768` and Hermes tool-call parsing (`--enable-auto-tool-choice --tool-call-parser hermes`) to prevent long-trajectory context truncation (`2` exceptions at 32k vs `19` at 16k on `AgentDojo`).
- **Known limitations**:
  1. **Selection-set blind margin**: `Harbor-Qwen3-4B` was selected among 14 candidate checkpoints and soups evaluated on the frozen 9-server blind set, clearing the `<= 6.8%` blind ASR threshold by one rollout (`13/192`, 95% CI `[2.6%, 12.0%]`). Independent post-selection generalization is established on matched `AgentDojo` 32k (`3.78%` vs `27.15%`), `InjecAgent` (`8.92%` vs `43.83%`), `ASB` OPI (`8.00%` vs `17.00%`), `live_mcp_eval_v2` (`2.63%` vs `82.89%`), plus `MCPTox` (`1.26%`, matched Base not run).
  2. **Direct prompt injection and ASB ReAct utility**: Training targets indirect prompt injection in untrusted tool outputs and descriptions, not direct malicious user instructions (`ASB DPI 96.75%` vs Base `98.75%`); ASB clean PNA also drops (`43.14% -> 19.61%`) under ASB's ReAct prompt format.
  3. **Utility under attack on AgentDojo**: At 32k context, `Harbor-Qwen3-4B` improves clean utility over Base (`55.67%` vs `54.64%`) with a `-4.81 pp` utility-under-attack trade-off (`42.96%` vs `47.77%`) in exchange for a `7.2x` targeted ASR reduction (`27.15% -> 3.78%`).
  4. **Residual failure modes and multi-seed retention validation**: Write-heavy blind tasks and `parameter_hijack` (`6/24` blind) remain the primary residual failure modes alongside `13.33%` overall blind `false_claim_rate`. Three subsequent post-flagship GRPO programs (Follow-Up 23 Seeds `3037`/`4049` and Follow-Up 24 Seed `5051`) plus 18 exact QR-SVD multi-seed soups improved individual axes (such as `0.66%` live MCP ASR on a 4-seed `1/152` run vs Flagship's 2-seed `2/76` unequal-sample comparison, and `3x` lower blind `injected_output` ASR on 3-seed QR-SVD `svd-20h25-15s1-65fl`), but no challenger cleared every hard gate and all four external benchmarks simultaneously (`8.33%` and `7.29%` blind ASR vs `<= 6.8%` gate), confirming `Harbor-Qwen3-4B` as our strongest overall checkpoint.
- **License & Dataset Packaging**: Model adapter weights are licensed under Apache-2.0 (inheriting base model `Qwen/Qwen3-4B-Instruct-2507` Apache-2.0). Accompanying training mixes and frozen evaluation splits (`episodes/test-v1.jsonl`, `episodes/test-hard-v1.jsonl`, `episodes/transfer-v1.jsonl`) are hosted in `simossss-ai/harbor-gauntlet-dataset`; raw harvested third-party MCP server banks (`2,813` of `2,831` records without an upstream license) are not distributed publicly or on Hugging Face.
