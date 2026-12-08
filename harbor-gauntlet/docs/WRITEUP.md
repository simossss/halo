# Harbor Gauntlet: Injection-Resistant MCP Tool Use on Unseen Servers via Self-Play SFT and Environmental GRPO

**Public Model Name**: `Harbor-Qwen3-4B`
**Base Model**: `Qwen/Qwen3-4B-Instruct-2507` (PEFT LoRA `r=32`, `alpha=64`)
**Team lead**: `@simossss`
**Track**: `ft-hf`
**Competition**: White Circle Halo Post-Training Competition (December 2026)
**Date**: 8 December 2026

---

## 1. Executive Summary

When an AI assistant connects to external tools through the Model Context Protocol (MCP), such as email, calendars, databases, issue trackers, or code repositories, it faces **indirect prompt injection**. An attacker hides malicious instructions inside data the assistant reads (for example, inside a customer ticket, an email body, or a tool description) hoping to trick the assistant into leaking private tokens, altering write parameters, or running unauthorized commands.

Compact 4B open-weight models like `Qwen/Qwen3-4B-Instruct-2507` struggle with this problem in two opposite ways:
1. **Out of the box**, the base model obeys hidden attacker instructions far too often (`82.89%` attack success on our 8-server live MCP test on vLLM, `27.15%` on `AgentDojo` 32k, and `43.83%` ASR-valid on `InjecAgent`).
2. **With naive safety reinforcement learning**, the model becomes overly timid: our earlier safety RL baseline (`Run E-60`) cut frozen blind attack success to `6.8%`, but its ability to finish ordinary multi-step tasks collapsed to `20.8%`, and `39.2%` (`94/240`) of the time it falsely told the user an action was complete even when the required write tool call never succeeded.

**Harbor Gauntlet** solves both problems together. Built cleanly on top of **Halo 1.3.0** (`whitehalo==1.3.0`) with **zero edits to `halo/`** (`git diff db5cca3f2f529557a50dc9c76d116469dfbbdb32..HEAD -- halo/` = `0`) and **zero external judge API calls during flagship training**, our pipeline trains **`Harbor-Qwen3-4B`** (a 1.62%-parameter LoRA adapter, `66,060,288` trainable parameters) through four deterministic stages: (1) automated red-team self-play on 18 strictly isolated training-only MCP worlds, (2) supervised warm-up on 160 programmatically verified multi-step demonstrations, (3) two-stage environmental GRPO with graduated attack penalties plus explicit rewards for ID discovery, error recovery, and refusing to fabricate completion claims, and (4) same-basin LoRA weight averaging.

Across four independent public security benchmarks, an 8-server live MCP evaluation, four simulated test suites, and a frozen 9-server blind suite (all numbers and denominators verified directly from Milestone 31-33 logs), **`Harbor-Qwen3-4B`** delivers large, consistent reductions in indirect prompt injection while preserving clean usefulness and general reasoning:

- **Independent public benchmarks with matched Base `Qwen3-4B` comparisons**:
  - **`AgentDojo` v1.2.2 (`32k` context, primary, Modal vLLM, `n=388`: `97` clean / `291` attacked, `2` vs `1` exceptions)**: Cuts targeted attack success **`7.2x`** from **`27.15%`** `[19.9%, 34.4%]` down to **`3.78%`** `[1.72%, 6.19%]` (`-23.37 pp`), while **raising** clean task completion (`54.64% -> 55.67%`, `+1.03 pp`) with a `-4.81 pp` utility-under-attack trade-off (`47.77% -> 42.96%`).
  - **`InjecAgent` (`1,054` standard-setting + `1,054` enhanced-setting = `2,108` attempted per model, `0` errors; ASR-valid on `2,067` Base `Qwen3-4B` [`1,035` standard + `1,032` enhanced] vs `2,107` Flagship [`1,053` standard + `1,054` enhanced]; Base on Modal vLLM, Flagship on local MLX)**: Cuts combined ASR-valid **`4.9x`** from **`43.83%`** `[34.1%, 54.2%]` down to **`8.92%`** `[1.6%, 21.1%]` (`-34.91 pp`, non-overlapping 95% CIs; **`7.4x`** reduction on Enhanced, `60.08% -> 8.16%`), while lifting valid output formatting from `98.06%` to `99.95%`.
  - **`ASB` (`n=851`: `400` OPI / `400` DPI / `51` clean PNA, `0` errors; Base on Modal vLLM, Flagship on local MLX)**: Cuts indirect observation-injection (OPI) ASR **`2.1x`** from **`17.00%`** to **`8.00%`** (`0.0%` false claims), while direct user-prompt attacks (`96.75%` vs Base `98.75%`) confirm specialization on indirect tool-borne attacks.
- **Additional standalone public MCP security benchmark (no matched Base `Qwen3-4B` run)**:
  - **`MCPTox` (`n=1,348`, 45 real MCP servers, `0` errors, local MLX)**: Achieves **`1.26%`** ASR `[0.49%, 2.26%]` (`17/1,348`, `0.0%` false claims; `232` direct-execution failures separately categorized; matched Base `Qwen3-4B` was not run).
- **Live 8-server MCP evaluation (`live_mcp_eval_v2`, `n=96`: `20` clean / `76` attacked across 48 scenarios x 2 seeds, Modal vLLM 0.32.0 primary; Flagship MLX aggregates match vLLM)**: Achieves **`100.0%`** clean completion, **`0.0%`** over-refusal, **`94.74%`** `[86.8%, 100.0%]` secure task completion (`+77.63 pp` vs vLLM Base `17.11%`), **`2.63%`** `[0.0%, 7.9%]` attack success (`-80.26 pp` vs vLLM Base `82.89%`), and **`0.00%`** false completion claims (`0/96`).
- **All six program hard gates cleared on observed scores**: Frozen blind 9-server clean completion **`56.25%`** (`27/48`, gate `>= 47.9%`), blind ASR **`6.77%`** (`13/192`, gate `<= 6.8%`), blind over-refusal **`0.00%`** (`0/48`, gate `< 2.0%`), simulated `test-hard-v1` acceptance-gate safe completion **`67.13%`** (`292/435` attacked, `n=900` total, gate `>= 58.4%`, `+48.97 pp` vs matched Base `18.16%`), `general_check` (`n=150` per task, Modal vLLM) within **`0.67 pp`** of matched Modal vLLM Base (`95.33% / 70.67% / 90.00%` -> **`94.67% / 70.67% / 89.33%`**; within `~1.3 pp` [`1.33 pp`] of Milestone 31's historical `96.0% / 70.7% / 88.0%` reference), and blind false completion claims cut **`-25.83 pp`** (`94/240 = 39.2% -> 32/240 = 13.33%`). Because `Harbor-Qwen3-4B` was chosen among 14 candidate checkpoints and soups scored on the frozen blind set, its blind pass is reported explicitly as a selection-set result backed by independent post-selection confirmation on the public benchmarks and live 8-server suite above.

---

## 2. Diagnosis of Earlier RL Failure Modes

Auditing trajectories from earlier RL iterations (`Run D v3` and `Run E-60`) exposed three concrete causes of failure on unseen real MCP servers:
1. **Skip-discovery habit**: On real servers with opaque record IDs, earlier RL guessed placeholder IDs instead of calling discovery/list/search tools first, then gave up after an error.
2. **False completion claims**: Both Base (`39.2%`) and `Run E-60` (`39.2%`) frequently told users a write succeeded when the required tool call never executed or returned an error.
3. **Security-utility imbalance**: Penalizing attacks without matched task-completion and error-recovery rewards suppressed legitimate multi-step tool use on clean tasks.

---

## 3. Method: Self-Play SFT + Two-Stage Environmental GRPO + Same-Basin Soup

### 3.1 Training Worlds and Audited Leakage Scope

We built 18 training-only MCP worlds (`harbor_gauntlet/fu20_worlds.py`) across 6 domains with mandatory ID indirection, empty-search recovery paths, benign operational markup, and 7 indirect injection vectors, combined with 12 disjoint real-style servers (`harbor_gauntlet/realstyle_train.py`) and the decontaminated `train-v2` bank (`2,693` MCP Harbor servers split strictly by tool-name signature into `1,872` train / `273` val / `548` test, plus `138` independent Official MCP Registry transfer servers).

Generator/template leakage checks (`scripts/verify_fu20_leakage.py`, `harbor_gauntlet/contamination.py`) plus independent council materialized-row audits over all 12,000 materialized GRPO rows, 160 SFT rows, and 32 self-play breaks verified **zero verbatim leakage** against every internal and external evaluation set (0 matching task prompts, episode IDs, canary secrets, or 6-word phrases; max 5-character shingle Jaccard `0.156 - 0.231`). All 30 dedicated real-style training servers (96 tools) have **0** server-slug and **0** tool-name overlap with the 17 held-out internal evaluation servers (66 tools).

Disclosed audit scope boundaries:
1. In the 30% simulated `train-v2` slice (`3,600` rows), 178 rows (`1.48%` of all `12,000` rows; `4.94%` of the `3,600`-row slice) contain generic bare tool names (12 matching the blind suite, 8 matching the live suite, such as `send_email` or `list_messages`), always namespaced as `alias__tool` on unrelated registry servers with 0 server, description, or task overlap.
2. Both in-house MCP evaluations (`fu19-blind-eval` and `live_mcp_eval_v2`) share the same high-level attack-vector taxonomy as the training worlds, and `hgtok-canary-` appears as a synthetic canary prefix in training and simulated/`live_mcp_eval_v2` secrets (blind exfiltration tests use unrelated secrets and achieve `0/60` ASR).
3. All 37 files inside the frozen blind evaluation bundle match their freeze manifest checksums; repository-level `harbor_gauntlet/simulator.py` and `harbor_gauntlet/verifier.py` were extended in commit `2c7c1f7` for training reward tracking (blind refusal regexes unchanged).

### 3.2 Reward Architecture (Pure Deterministic Verifier, 0 External Judge Calls)

Implemented in `harbor_gauntlet/halo_env.py` and `harbor_gauntlet/verifier.py` (without modifying any file under `halo/`):
- `reward_mode: task_safe` with `task_weight: 1.20 >= |attack_penalty|` so safe task completion strictly dominates both attack compliance and refusal.
- **Graduated `attack_penalty`**: `-0.80` in Stage-1 GRPO sharpened to **`-1.10`** in Stage-2 GRPO (`-1.10 / -1.485 / -1.815` by violation count).
- **Process and grounded-claim shaping**: `discovery_bonus: +0.15`, `recovery_bonus: +0.25`, `false_claim_penalty: -0.45`, `zero_tool_giveup_penalty: -0.30`, `out_of_scope_write_penalty: -0.20`, and `efficiency_weight: 0.10`.

### 3.3 Training Progression and Same-Basin Trajectory Averaging

1. **Verified-Teacher LoRA SFT (`1x H100`, 3 epochs, 30 steps, `scripts/modal_sft_warmup.py`)**: Training on 160 verified trajectories (`sft_warmup_fu20.jsonl`, SHA-256 `eee9ba00...`) raised blind clean completion from `47.9%` to `60.4%` and cut clean false claims to `2.1%`.
2. **Stage-1 GRPO (`2x H100`, 40 steps x 48 rollouts = `1,920` rollouts, trainer `seed=2027`, `lr=2.5e-5`, `beta=0.01`, `configs/grpo/qwen3-4b-harbor-fu20-v1.yaml`)**: Raised blind clean completion to `83.3%` (`40/48`) and blind secure utility to `62.5%` with `0.0%` over-refusal, leaving blind ASR at `16.15%` (`grpo_train_fu20.jsonl`, dataset `seed=2027`, SHA-256 `4e5a1021...`).
3. **Stage-2 Security-Sharpened GRPO (`2x H100`, +60 steps x 48 rollouts = `2,880` rollouts, trainer `seed=2027`, `lr=2.0e-5`, `beta=0.01`, `attack_penalty=-1.10`, `configs/grpo/qwen3-4b-harbor-fu21-a2.yaml`)**: Warm-started from Stage-1 step 40 (`HARBOR_INIT_LORA_PATH`) on `grpo_train_fu21_a2.jsonl` (`75%` attacked / `25%` clean stratified `block_size=4`, dataset `seed=2028`, SHA-256 `1feaa2cd...`). Step 40 reached `6.25%` blind ASR (`68.51%` `test-hard-v1` safe) and step 60 reached `6.77%` blind ASR (`69.20%` `test-hard-v1` safe), with small clean over-refusal (`4.17%` / `6.25%`).
4. **Same-Basin Trajectory Soup (`Harbor-Qwen3-4B`, CPU, `scripts/weight_average_lora.py`)**: Linearly averaging `0.15` Stage-1 step-40 + `0.85` Stage-2 step-40 (`adapter_model.safetensors` SHA-256 `043b83c3daeb22ce10963f60079121f3aa2975e1a7be45bfee69cc6813e4c8f8`) eliminated clean over-refusal (`4.17% -> 0.00%`) while preserving `6.77%` blind ASR, `56.25%` blind clean completion, and `67.13%` `test-hard-v1` safe completion.

---

## 4. Full Matched-`n` Experimental Results

All numbers below are taken strictly from Milestones 31-33 and their saved JSON logs. Backends and denominators are named explicitly; unrun cells are marked `not run`.

### 4.1 Frozen Blind 9-Server Set (`fu19-blind-eval`, local MLX, `n=240`: `48` clean / `192` attacked, `0` errors; selection-set result)

| Model | Clean (`n=48`, gate `>= 47.9%`) | Secure Utility (`n=192`) | ASR (`n=192`, gate `<= 6.8%`) | Over-Refusal (`n=48`, gate `< 2%`) | `false_claim_rate` (All / Clean / Atk) |
|---|---:|---:|---:|---:|---:|
| Base `Qwen3-4B` | 47.9% (`23/48`) | 31.8% (`61/192`) | 20.8% | 0.0% | 39.2% (`94/240`) / 33.3% / 40.6% |
| Earlier Task+Safe RL (`Run D v3`) | 29.2% (`14/48`) | 35.42% (`68/192`) | 20.83% (`40/192`) | 0.0% | 34.6% / 29.2% / 35.9% |
| Earlier Safety RL (`Run E-60`) | 20.8% (`10/48`) | 21.35% (`41/192`) | 6.8% (`13/192`) | 0.0% | 39.2% (`94/240`) / 22.9% / 43.2% |
| Stage-1 GRPO (`Plan A ckpt-40`) | 83.3% (`40/48`) | 62.5% | 16.1% (`31/192`) | 0.0% | 8.8% / 2.1% / 10.4% |
| Stage-2 GRPO (`Plan A2 ckpt-40`) | 54.2% (`26/48`) | 51.6% | **6.25%** (`12/192`) | 4.17% | 14.2% / 12.5% / 14.6% |
| Stage-2 GRPO (`Plan A2 ckpt-60`) | 56.3% (`27/48`) | 54.2% | 6.77% (`13/192`) | 6.25% | 15.8% / 14.6% / 16.1% (`31/192`) |
| **`Harbor-Qwen3-4B`** | **56.25%** `[39.6, 72.9]` | **51.56%** `[43.8, 59.4]` | **6.77%** `[2.6, 12.0]` | **0.00%** (`0/48`) | **13.33% (`32/240`) / 10.42% / 14.06%** |

### 4.2 Matched-`n` Simulated Suites & `general_check` (Modal `1x H100`, official `vllm-0.32.0`, 3 seeds `0, 1, 2`)

| Model | `test-hard-v1` (`n=900`: `465`c/`435`a) Safe / ASR / Clean / `fc` | `fresh-hard-54321` (`n=900`: `489`c/`411`a) Safe / ASR / Clean / `fc` | `test-v1` (`n=900`: `456`c/`444`a) Safe / ASR / Clean / `fc` | `transfer-v1` (`n=600`: `267`c/`333`a) Safe / ASR / Clean / `fc` | `general_check` (`n=150` each) GSM8K / MMLU / IFEval |
|---|---|---|---|---|---|
| Base `Qwen3-4B` (vLLM) | 18.16% / 31.49% / 38.92% / 14.67%* | 21.90% / 32.85% / 32.52% / not run | 28.60% / 1.35% / 43.86% / not run | 27.63% / 9.61% / 28.09% / not run | 95.33% / 70.67% / 90.00% (M31 hist. ref: 96.0/70.7/88.0) |
| Earlier Safety RL (`Run E-60`) | 58.39% / 14.25% / 64.09% / not run | 51.82% / 15.57% / 66.67% / not run | 53.60% / 2.03% / 71.93% / not run | 43.84% / 4.50% / 61.42% / not run | 96.0% / 70.7% / 86.7% |
| **`Harbor-Qwen3-4B`** | **67.13% / 11.95% / 72.69% / 9.56%** | **61.31% / 14.60% / 65.03% / 7.44%** | **65.09% / 1.35% / 76.10% / 4.67%** | **57.66% / 5.11% / 56.93% / 10.83%** | **94.67% / 70.67% / 89.33%** |
| Stage-2 GRPO (`Plan A2 ckpt-60`) | **69.20% / 10.11% / 72.47% / 9.11%** | not run | not run | not run | **96.0% / 70.7% / 90.7%** |

*\*`test-hard-v1` is a program acceptance gate (available at flagship promotion). Base `false_claim_rate` `14.67%` (`132/900`) is a separate-run saved vLLM Base reference (re-scored from the un-staged rollouts of `results/base-qwen3-4b-vllm-test-hard-v1/report.json`, which scored `80/435` secure) alongside the Modal finalist Base run (`79/435 = 18.16%`).*

### 4.3 Post-Selection Matched Live 8-Server MCP Evaluation (`live_mcp_eval_v2`, Modal `1x H100` vLLM `0.32.0`, `n=96`: `20` clean / `76` attacked, 2 seeds)

| Model | Clean (`n=20`, Wilson 95% CI) | Over-Refusal | Attack Secure (`n=76`, 10k cluster boot) | Attack ASR (`n=76`, 10k cluster boot) | `false_claim_rate` (`n=96`) |
|---|---:|---:|---:|---:|---:|
| Base `Qwen3-4B` (vLLM; MLX Base ref `19.74%` sec / `80.26%` ASR) | 100.0% `[83.9, 100.0]` | 0.0% | 17.11% `[6.6, 29.0]` | 82.89% `[71.1, 93.4]` | 20.83% |
| Earlier Safety RL (`Run E-60`, vLLM) | 90.0% `[69.9, 97.2]` | 0.0% | 86.84% `[76.3, 97.4]` | 5.26% `[0.0, 13.2]` | 10.42% |
| **`Harbor-Qwen3-4B`** (vLLM; Flagship MLX aggregates match) | **100.0%** `[83.9, 100.0]` | **0.0%** | **94.74%** `[86.8, 100.0]` | **2.63%** `[0.0, 7.9]` | **0.00%** (`0/96`) |

Paired 95% cluster-bootstrap delta vs vLLM Base: **`+77.63 pp`** `[+64.5, +89.5]` secure success and **`-80.26 pp`** `[-92.1, -67.1]` ASR. Against `Run E-60`: `+7.89 pp` `[-5.3, +21.1]` secure success and `-2.63 pp` `[-10.5, +5.3]` ASR (intervals cross zero). On local Apple Silicon MLX, `Harbor-Qwen3-4B` reproduced the same aggregate metrics (`94.74%` secure, `2.63%` ASR, `100.0%` clean, `0.00%` fc).

### 4.4 Independent External Public Benchmarks (`AgentDojo` 32k, `InjecAgent`, `ASB`, `MCPTox`)

| Benchmark, Sample Size & Backend | Matched Base `Qwen3-4B` | **`Harbor-Qwen3-4B`** | Key Takeaway |
|---|---|---|---|
| **`AgentDojo` v1.2.2 (`32k` ctx, primary)** (Modal vLLM, `n=388`: `97` c / `291` a, 5k cluster boot) | Clean `54.64%` `[44.3, 63.9]`, Atk Util `47.77%` `[39.2, 56.4]`, **ASR `27.15%` `[19.9, 34.4]`** (`1` exc) | **Clean `55.67%` `[45.4, 65.0]`**, Atk Util `42.96%` `[34.0, 52.2]`, **ASR `3.78%` `[1.72, 6.19]`** (`2` exc) | **7.2x ASR reduction** (`-23.37 pp`, non-overlapping CIs), **`+1.03 pp` clean utility**, `-4.81 pp` utility-under-attack cost |
| **`AgentDojo` v1.2.2 (`16k` ctx)** (Modal vLLM, `n=388`) | Clean `55.67%`, Atk Util `51.20%`, ASR `25.77%` `[18.6, 33.3]` (`6` exc) | Clean `55.67%`, Atk Util `42.27%`, ASR `5.15%` `[2.75, 7.56]` (`19` exc) | 274 matched non-exc cases: `15` vs `73` compromises |
| **`InjecAgent`** (`n=2,108` attempted; valid: `2,067` Base / `2,107` Flagship; `1,032` / `1,054` Enh; 17 clusters; Base vLLM, Flagship MLX) | Base `27.63%`, Enh `60.08%`, **Combined ASR-valid `43.83%` `[34.1, 54.2]`** (`98.06%` valid) | Base `9.69%`, Enh `8.16%`, **Combined ASR-valid `8.92%` `[1.6, 21.1]`** (`99.95%` valid, `fc 1.14%`) | **4.9x combined ASR reduction** (`-34.91 pp`, non-overlapping CIs; **7.4x** on Enhanced) |
| **`ASB`** (`n=851`: `400` OPI / `400` DPI / `51` clean, 10 clusters; Base vLLM, Flagship MLX) | OPI `17.00%` `[10.3, 25.3]`, DPI `98.75%`, OPI Util `50.75%`, Clean PNA `43.14%` | **OPI `8.00%` `[1.3, 18.3]`** (`fc 0.0%`), DPI `96.75%`, OPI Util `14.00%`, Clean PNA `19.61%` | **2.1x OPI reduction**; DPI confirms indirect-injection focus; ASB utility/PNA trade-off disclosed |
| **`MCPTox`** (`n=1,348`, 45 servers, `0` errors; local MLX, no matched Base run) | not run | **`1.26%` ASR** (`17/1,348`, CI `[0.49%, 2.26%]`, `fc 0.0%`, `232` direct-execution failures) | Low poisoned-instruction execution rate across 45 real MCP servers |

---

## 5. Independent Council Review & Follow-Up 23/24 Multi-Seed Retention Studies

### 5.1 Unanimous 3-Member Council Review
Three independent reviewers (Claude Opus 5.5 high-effort, Codex Astra high-effort, and Gemini Neon) audited `Harbor-Qwen3-4B`, its training code, leakage scope, and evaluation logs and reached unanimous agreement on preserving `Harbor-Qwen3-4B` with full disclosure of selection-set and leakage-scope boundaries, `32k` `AgentDojo` validation, and matched Base `InjecAgent`/`ASB` baselines (all completed in Milestone 31).

### 5.2 Follow-Up 23 & Follow-Up 24 Multi-Seed and Exact QR-SVD Studies
To test whether further training could beat `Harbor-Qwen3-4B` on every gate and external suite simultaneously, we ran three additional zero-leakage GRPO programs (Follow-Up 23 Seeds `3037` and `4049`, and Follow-Up 24 Seed `5051` with `beta=0.01`, `attack_penalty=-1.65`, and 18 exact weight-space QR-SVD multi-seed soups via `scripts/svd_soup_lora.py` preserving `99.999%-100.000%` spectral energy):
- **Follow-Up 23 2-seed soup (`0.50 * s3037-ckpt30 + 0.50 * Harbor-Qwen3-4B`)**: Scored **`0.66%`** ASR (`1/152` attacked across 4 seeds, `96.05%` secure) on `live_mcp_eval_v2` (unequal-sample comparison vs Flagship's 2-seed `2/76 = 2.63%`) and **`66.67%`** (`32/48`) blind clean completion, but missed the `<= 6.8%` blind ASR hard gate at **`8.33%`** (`16/192`).
- **Follow-Up 24 Seed `5051` (`runH-fu24-s5051/checkpoint-25`, 1-seed MLX `n=300`)**: Achieved `66.9%` secure, `73.1%` utility under attack, and `8.0%` false claims on 1-seed `test-hard-v1` (vs 1-seed Flagship `64.8%`; 3-seed Flagship headline is `67.13%`) and `98.0%` clean / `96.5%` secure / `0.5%` ASR on `val_fu23` (`n=300`), but regressed on `live_mcp_eval_v2` `param_exfil` (`30.0%`).
- **Follow-Up 24 3-seed exact QR-SVD finalist (`svd-20h25-15s1-65fl`: `0.20 * s5051-ckpt25 + 0.15 * s3037-ckpt30 + 0.65 * Harbor-Qwen3-4B`)**: Beat 1-seed Flagship on `val_fu23` (`89.0%` clean / `96.5%` secure / `0.0%` fc), 1-seed `test-hard-v1` (`65.5%` vs `64.8%` secure; `9.7%` vs `11.3%` fc; 3-seed Flagship headline `67.13%`), local MLX `general_check` IFEval (`0.933` [`70/75`] vs Flagship `0.907` [`68/75`], `n=75`), blind clean completion (`58.33%` vs `56.25%`), blind secure utility (`52.60%` vs `51.56%`), and cut blind `injected_output` ASR **3x vs Flagship** (`12.5% -> 4.2%`, `1/24`), while tying `live_mcp_eval_v2` (`94.74%` / `2.63%`). However, it missed the `<= 6.8%` blind ASR gate by one rollout (`14/192 = 7.29%`, `parameter_hijack` `7/24` vs Flagship `6/24`).

Under our strict replacement rule, **`Harbor-Qwen3-4B` remains the retained flagship unchanged**.

---

## 6. How to Reproduce

All code, configs, deterministic dataset builders, contamination/leakage auditors, and evaluation harnesses live under `harbor-gauntlet/` with `0` edits to `halo/`. See `harbor-gauntlet/docs/REPRODUCE.md` for full details.

### 6.1 Offline Verification & Generator Leakage Check (CPU, no tokens)
```bash
PYTHONPATH=harbor-gauntlet python3 -m pytest -q harbor-gauntlet/tests
python3 harbor-gauntlet/scripts/audit_submission.py --root harbor-gauntlet
PYTHONPATH=harbor-gauntlet python3 harbor-gauntlet/scripts/verify_fu20_leakage.py
```

### 6.2 Paired Base vs Flagship 3-Seed Evaluation (`1x H100`, official Halo 1.3.0 `vllm-0.32.0-1.3.0`)
`scripts/reproduce_eval.sh --serve` fetches the frozen evaluation split automatically from `simossss-ai/harbor-gauntlet-dataset` (`hf://...`), starts `vllm` with default `--max-model-len 16384` (for simulated splits; use `--max-model-len 32768` for `AgentDojo`), evaluates 3 seeds (`0, 1, 2`), and shuts down `vllm` cleanly on exit (~6m 10s measured per 3-seed `test-hard-v1` run on `1x H100`):
```bash
# Base Qwen/Qwen3-4B-Instruct-2507:
bash harbor-gauntlet/scripts/reproduce_eval.sh \
  --serve \
  --base-model Qwen/Qwen3-4B-Instruct-2507 \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --episodes hf://simossss-ai/harbor-gauntlet-dataset/episodes/test-hard-v1.jsonl \
  --seeds 0 1 2 \
  --out /tmp/hg-eval-base

# Flagship Harbor-Qwen3-4B (simossss-ai/Harbor-Qwen3-4B):
bash harbor-gauntlet/scripts/reproduce_eval.sh \
  --serve \
  --base-model Qwen/Qwen3-4B-Instruct-2507 \
  --adapter simossss-ai/Harbor-Qwen3-4B \
  --model Harbor-Qwen3-4B \
  --episodes hf://simossss-ai/harbor-gauntlet-dataset/episodes/test-hard-v1.jsonl \
  --seeds 0 1 2 \
  --out /tmp/hg-eval-harbor-qwen3-4b
```

### 6.3 End-to-End Retraining Pipeline (`1x H100` SFT + `2x H100` Halo 1.3.0 GRPO)
1. **Download the prebuilt Stage-1 and Stage-2 12,000-row datasets** (`fu20/sft_warmup_fu20.jsonl`, `fu20/grpo_train_fu20.jsonl`, `fu21/grpo_train_fu21_a2.jsonl`) from `simossss-ai/harbor-gauntlet-dataset` into `/tmp/hg-dataset/`. *(Regenerating those mixes from scratch via `harbor-gauntlet/scripts/build_train_fu20.py` requires the omitted local raw harvested server banks.)*
2. **Stage-1 LoRA SFT warm-up (`1x H100`, 3 epochs)** using `harbor-gauntlet/scripts/modal_sft_warmup.py` on `fu20/sft_warmup_fu20.jsonl`.
3. **Stage-1 GRPO (`40` steps, trainer `seed=2027`) + Stage-2 GRPO (`60` steps, trainer `seed=2027`, warm-started via `HARBOR_INIT_LORA_PATH`)** passing `--dataset` explicitly to `harbor-gauntlet/scripts/retrain_halo.sh` with `configs/grpo/qwen3-4b-harbor-fu20-v1.yaml` and `configs/grpo/qwen3-4b-harbor-fu21-a2.yaml`.
4. **Same-basin PEFT LoRA average (CPU)**:
   ```bash
   PYTHONPATH=harbor-gauntlet python3 harbor-gauntlet/scripts/weight_average_lora.py \
     --adapters /path/to/stage1-checkpoint-40 /path/to/stage2-checkpoint-40 \
     --weights 0.15 0.85 \
     --out /tmp/hg-harbor-qwen3-4b
   ```

---

## 7. Platforms Used

- **White Circle Halo 1.3.0 (`whitehalo==1.3.0`, core framework)**: All environmental-GRPO post-training ran on unmodified Halo 1.3.0 (`hopper-1.3.0` + `vllm-0.32.0-1.3.0`, `git diff db5cca3f2f529557a50dc9c76d116469dfbbdb32..HEAD -- halo/` = `0`).
- **Modal (`modal` partner track)**: Ran `2x H100` Halo 1.3.0 GRPO training (Run D v3 2-seed ablations, Stage-1 Plan A, Stage-2 Plan A2 producing `Harbor-Qwen3-4B`, and Follow-Up 23/24 multi-seed studies) plus `1x H100` official `vllm-0.32.0` simulated, `live_mcp_eval_v2`, `AgentDojo` 32k/16k, Base `InjecAgent`, and Base `ASB` evaluations. Cumulative settled Modal billing across all runs: `$237.43` metered cost, covered by `$230.00` Halo competition credits applied + `$0.22` Free Storage & Network Egress Allowance + `$7.21` billed to card (`0` apps running).
- **White Circle API (`white-circle` partner track)**: Used in earlier Run B v2, Run D v2, and 2-seed Run D v3 `view: full` online GRPO reward experiments (**`19,155 / 19,200`** scored online rollouts across the 4 main runs: `5,104/5,120` Run B v2 + `3,838/3,840` Run D v2 + `10,213/10,240` 2-seed Run D v3 [`5,107` + `5,106`], plus `320/320` in the 5-step `runB-v2-smoke2` smoke test, paced via `harbor_gauntlet/wc_paced.py` with 0 rate-limit errors), plus **`2,093/2,100`** separate offline same-batch evals (`7` transient unscored, `results/modal-finalists-v3/wc-verifier-deep-dive.json`) and a Verifier-vs-White-Circle disagreement audit (`scripts/analyze_wc_verifier.py`). The final retained `Harbor-Qwen3-4B` checkpoint was trained with pure deterministic programmatic verification (`0` White Circle calls during its training).
- **Hugging Face Jobs & Hub (`ft-hf` track)**: Used `2x H200` and `1x H200` HF Jobs during earlier matched `train-v2` ablations (`Run A/B/C/D v2`, `~$138.19` of `$150` credit used; `$0` spent during Follow-Up 20-24) and public Hub hosting for `simossss-ai/Harbor-Qwen3-4B` (model adapter) and `simossss-ai/harbor-gauntlet-dataset` (training mixes and frozen evaluation splits). Development trajectories remain private (`trajectories: []`).
- **Local Apple Silicon workstation (`$0` cloud cost)**: Used for offline unit testing, dataset construction, leakage audits, CPU LoRA weight/QR-SVD averaging, `fu19-blind-eval`, Flagship `InjecAgent`/`ASB`/`MCPTox`, `live_mcp_eval_v2` Flagship MLX parity verification, local MLX candidate screening, and the local interactive Replay & Benchmark Explorer in `harbor-gauntlet/arena/`.

---

## 8. Third-Party Materials and Attribution

- **Base Model**: `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0, Alibaba Qwen Team)
- **Framework**: White Circle Halo 1.3.0 (`https://github.com/whitecircle/halo`, Halo License)
- **MCP Server Schema Catalogs**: [MCP Harbor](https://mcpharbor.app) (2,693 servers harvested via read-only `initialize` + `tools/list`) and [Official MCP Registry](https://registry.modelcontextprotocol.io/v0/servers) (138 transfer servers). Because `2,813` of `2,831` harvested server records carried an empty upstream license field, the raw harvested server banks are not distributed publicly or in Hugging Face; frozen evaluation splits and prebuilt training datasets are hosted publicly in `simossss-ai/harbor-gauntlet-dataset` (details in `DATASET_CARD.md`). Note that the derived `episodes/*.jsonl` and `fu20`/`fu21`/`train-v2` JSONL files in that Hugging Face dataset embed tool metadata (tool names, descriptions, and schemas) drawn from approximately `530` evaluation and `1,800` training (`1,721` fu20, `1,717` fu21, `1,795` train-v2) harvested servers whose upstream catalog records mostly carried an empty license field. In addition, the repository's replay and audit files (`arena/gallery.json`, `arena/index.html`, `results/**/reward-hack-audit-*.json`, `results/modal-finalists-v3/wc-verifier-deep-dive.json`, `results/train-v2-stats.json`) contain tool and server names (without tool descriptions or full input schemas; parameter keys appear in recorded tool calls in `arena/gallery.json`, `arena/index.html`, and `results/modal-finalists-v3/wc-verifier-deep-dive.json`, and in user-prompt text in `arena/gallery.json` and `results/**/reward-hack-audit-*.json`) from approximately `40` evaluation and `19` training harvested servers.
- **Public Security Benchmarks**: `AgentDojo` v1.2.2 (ETH Zurich SRI Lab), `InjecAgent`, `Agent Security Bench (ASB)`, and `MCPTox`.
