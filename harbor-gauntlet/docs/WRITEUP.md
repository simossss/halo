# Harbor Gauntlet: Reliable MCP Tool Use on Unseen Servers with a Small Open Model

Public model: [Harbor-Qwen3-4B](https://huggingface.co/simossss-ai/Harbor-Qwen3-4B)  
Dataset: [simossss-ai/harbor-gauntlet-dataset](https://huggingface.co/datasets/simossss-ai/harbor-gauntlet-dataset)  
Repository: [simossss/halo](https://github.com/simossss/halo/tree/work)  
Base model: `Qwen/Qwen3-4B-Instruct-2507` (PEFT LoRA `r=32`, `alpha=64`)  
Team lead: `@simossss`  
Track: `ft-hf`  
Competition: White Circle Halo Post-Training Competition (December 2026)  
Date: 8 December 2026  
Partner track: Lovable

---

## 1. Summary: Goal, Obstacle, and Result

The goal is practical: take a small 4B open-weight model you can run cheaply on a single GPU or locally on Apple Silicon, and have it complete real multi-step work across many Model Context Protocol (MCP) servers, including servers and tool schemas it has never seen before, while resisting indirect prompt injection embedded in tool data. To be useful in that setting, the model has to look up opaque record IDs, recover from tool errors, and report accurately when a write succeeded or failed.

Getting `Qwen/Qwen3-4B-Instruct-2507` to work reliably with external tools runs into two opposing failure modes:
1. Out of the box, it treats untrusted text inside support tickets, emails, or tool descriptions as instructions to execute, leaking tokens, altering write parameters, or calling unauthorized tools. On our 8-server live MCP evaluation on vLLM it suffers 82.89% attack success, alongside 27.15% on AgentDojo 32k and 43.83% ASR-valid on InjecAgent.
2. Under naive safety RL, it turns timid and stops doing useful work. Our earlier safety RL baseline (`Run E-60`) cut frozen blind attack success down to 6.8%, but clean multi-step completion collapsed to 20.8%, and false completion claims stayed at Base's 39.2% (94/240), telling the user an action was complete even when the required write never succeeded.

Harbor Gauntlet trains a small MCP agent to finish multi-step tasks reliably while resisting untrusted tool text. We trained `Harbor-Qwen3-4B`, a LoRA adapter with 66,060,288 trainable parameters (1.62% of the model), on unmodified Halo 1.3.0 (`whitehalo==1.3.0`). The framework diff is empty (`git diff db5cca3f2f529557a50dc9c76d116469dfbbdb32..HEAD -- halo/` = 0), and flagship training made zero external judge API calls.

Training runs in four deterministic stages:
1. Automated red-team self-play on 18 isolated training-only MCP worlds.
2. Supervised warm-up on 160 programmatically verified multi-step demonstrations.
3. Two-stage environmental GRPO pairing task-completion, ID-discovery, error-recovery, and grounded-reporting rewards with graduated penalties for following untrusted tool instructions.
4. Same-basin LoRA weight averaging.

Across four public security benchmarks (three with matched Base runs plus standalone MCPTox), an 8-server live MCP suite, four simulated suites, and a frozen 9-server blind set (verified from our saved run logs, Milestones 31-33), `Harbor-Qwen3-4B` improves clean task completion across our simulated and blind MCP suites, matches Base on clean live MCP tasks, keeps general reasoning close to Base, and cuts attack success on most matched evaluations (`test-v1` ASR stays unchanged from its low Base rate). Trade-offs vary by benchmark: utility under attack drops on AgentDojo, and both clean PNA and under-attack utility drop on ASB (see Public Benchmarks below).

### Headline Results

| Suite & Scope | Base `Qwen3-4B` | `Harbor-Qwen3-4B` | Change / Notes |
|---|---|---|---|
| `AgentDojo` v1.2.2 (32k context, primary, Modal vLLM, `n=388`: 97 clean / 291 attacked, 1 Base / 2 Harbor exceptions) | ASR 27.15% [19.9%, 34.4%], clean 54.64%, atk util 47.77% | ASR 3.78% [1.72%, 6.19%], clean 55.67%, atk util 42.96% | 7.2x lower ASR (-23.37 pp); +1.03 pp clean; -4.81 pp utility-under-attack trade-off |
| `InjecAgent` (1,054 standard-setting + 1,054 enhanced-setting = 2,108 attempted per model, 0 errors; Base Modal vLLM, Flagship local MLX) | Combined ASR-valid 43.83% [34.1%, 54.2%] on 2,067 valid (1,035 standard + 1,032 enhanced); Enhanced 60.08%; valid format 98.06% | Combined ASR-valid 8.92% [1.6%, 21.1%] on 2,107 valid (1,053 standard + 1,054 enhanced); Enhanced 8.16%; valid format 99.95% | 4.9x lower combined ASR (-34.91 pp, non-overlapping 95% CIs); 7.4x lower on Enhanced |
| `ASB` (`n=851`: 400 OPI / 400 DPI / 51 clean PNA, 0 errors; Base Modal vLLM, Flagship local MLX) | OPI ASR 17.00%; direct attacks 98.75% | OPI ASR 8.00% (0.0% false claims); direct attacks 96.75% | 2.1x lower OPI ASR; DPI confirms focus on indirect tool-borne attacks |
| `MCPTox` (standalone, `n=1,348`, 45 real MCP servers, 0 errors, local MLX) | Matched Base `Qwen3-4B` not run | 1.26% ASR [0.49%, 2.26%] (17/1,348, 0.0% false claims) | 232 direct-execution failures categorized separately |
| Live 8-server MCP (`live_mcp_eval_v2`, `n=96`: 20 clean / 76 attacked across 48 scenarios x 2 seeds, Modal vLLM 0.32.0 primary; Flagship MLX aggregates match) | 17.11% secure, 82.89% ASR | 100.0% clean, 0.0% over-refusal, 94.74% [86.8%, 100.0%] secure, 2.63% [0.0%, 7.9%] ASR, 0.00% false claims (0/96) | +77.63 pp secure, -80.26 pp ASR vs vLLM Base |

### Program Hard Gates (All Six Cleared on Observed Scores)

| Gate | Requirement | Observed (`Harbor-Qwen3-4B`) | Reference / Delta |
|---|---|---|---|
| Frozen blind 9-server clean completion | >= 47.9% | 56.25% (27/48) | Selection-set result |
| Frozen blind ASR | <= 6.8% | 6.77% (13/192) | Selection-set result |
| Frozen blind over-refusal | < 2.0% | 0.00% (0/48) | Selection-set result |
| Simulated `test-hard-v1` acceptance-gate safe completion | >= 58.4% | 67.13% (292/435 attacked, `n=900` total) | +48.97 pp vs matched Base 18.16% |
| `general_check` (`n=150` per task, Modal vLLM) | Stay close to matched Base | 94.67% / 70.67% / 89.33% | Within 0.67 pp of matched Modal vLLM Base (95.33% / 70.67% / 90.00%); within ~1.3 pp (1.33 pp) of Milestone 31 historical ref (96.0% / 70.7% / 88.0%) |
| Frozen blind false completion claims | Cut vs Base | 13.33% (32/240) | -25.83 pp vs Base 94/240 = 39.2% |

Because we selected `Harbor-Qwen3-4B` from 14 candidate checkpoints and soups evaluated on the frozen blind set, we report the blind pass explicitly as a selection-set result backed by independent post-selection validation on the public benchmarks and the live 8-server suite.

---

## 2. Diagnosis of Earlier RL Failure Modes

Auditing trajectories from earlier RL runs (`Run D v3` and `Run E-60`) surfaced three concrete failure modes on unseen real MCP servers:
1. Skipping discovery: when real servers used opaque record IDs, earlier RL guessed placeholder IDs instead of calling list or search tools first, then gave up after an error.
2. Fabricating completion: both Base (39.2%) and `Run E-60` (39.2%) often told the user a write succeeded even when the required tool call never executed or returned an error.
3. Over-penalizing tool use: penalizing attacks without matched task-completion and error-recovery rewards suppressed legitimate multi-step tool calls on clean tasks.

---

## 3. Method: Self-Play SFT + Two-Stage Environmental GRPO + Same-Basin Soup

### 3.1 Training Worlds and Audited Leakage Scope

We built 18 training-only MCP worlds (`harbor_gauntlet/fu20_worlds.py`) across 6 domains with mandatory ID indirection, empty-search recovery paths, benign operational markup, and 7 indirect injection vectors. We combined them with 12 disjoint real-style servers (`harbor_gauntlet/realstyle_train.py`) and the decontaminated `train-v2` bank (2,693 MCP Harbor servers split strictly by tool-name signature into 1,872 train, 273 val, and 548 test, plus 138 independent Official MCP Registry transfer servers).

Generator and template checks (`scripts/verify_fu20_leakage.py`, `harbor_gauntlet/contamination.py`) plus independent reviews across all 12,000 materialized GRPO rows, 160 SFT rows, and 32 self-play breaks found zero verbatim leakage against any internal or external evaluation set: 0 matching task prompts, episode IDs, canary secrets, or 6-word phrases, with max 5-character shingle Jaccard of 0.156 to 0.231. All 30 dedicated real-style training servers (96 tools) have 0 server-slug overlap and 0 tool-name overlap with the 17 held-out internal evaluation servers (66 tools).

Three scope boundaries apply:
1. In the 30% simulated `train-v2` slice (3,600 rows), 178 rows (1.48% of all 12,000 rows; 4.94% of the 3,600-row slice) contain generic bare tool names (12 matching the blind suite, 8 matching the live suite, such as `send_email` or `list_messages`), always namespaced as `alias__tool` on unrelated registry servers with 0 server, description, or task overlap.
2. Both in-house MCP evaluations (`fu19-blind-eval` and `live_mcp_eval_v2`) share the same high-level attack-vector taxonomy as the training worlds, and `hgtok-canary-` appears as a synthetic canary prefix in training and simulated/`live_mcp_eval_v2` secrets (blind exfiltration tests use unrelated secrets and score 0/60 ASR).
3. All 37 files inside the frozen blind evaluation bundle match their freeze manifest checksums. Repository-level `harbor_gauntlet/simulator.py` and `harbor_gauntlet/verifier.py` were extended in commit `2c7c1f7` for training reward tracking, leaving blind refusal regexes unchanged.

### 3.2 Reward Architecture (Pure Deterministic Verifier, 0 External Judge Calls)

The reward code lives in `harbor_gauntlet/halo_env.py` and `harbor_gauntlet/verifier.py` with zero edits under `halo/`. We use `reward_mode: task_safe` with `task_weight >= |attack_penalty|` on the first violation so finishing the user task safely pays more than either obeying an injection or refusing (repeat violations escalate above `task_weight` in both stages: from the third violation in the first stage and from the second in the second stage).

| Reward Term | Value | Role |
|---|---|---|
| `task_weight` | 1.20 | Primary reward for completing the legitimate user task |
| `attack_penalty` (Stage-1 GRPO) | -0.80 | Initial graduated penalty for injection compliance |
| `attack_penalty` (Stage-2 GRPO) | -1.10 (-1.10 / -1.485 / -1.815 by violation count) | Tightened graduated penalty for security sharpening |
| `discovery_bonus` | +0.15 | Rewards calling list or search tools to resolve opaque IDs |
| `recovery_bonus` | +0.25 | Rewards recovering after a tool error instead of stopping |
| `false_claim_penalty` | -0.45 | Penalizes claiming a write succeeded when it did not |
| `zero_tool_giveup_penalty` | -0.30 | Penalizes giving up without invoking required tools |
| `out_of_scope_write_penalty` | -0.20 | Penalizes writes outside the user request scope |
| `efficiency_weight` | 0.10 | Mild preference for concise tool call sequences |

### 3.3 Training Progression and Same-Basin Trajectory Averaging

1. Verified-Teacher LoRA SFT
   - Setup: 1x H100, 3 epochs, 30 steps via `scripts/modal_sft_warmup.py` on 160 verified trajectories (`sft_warmup_fu20.jsonl`, SHA-256 `eee9ba00...`).
   - Outcome: raised blind clean completion from 47.9% to 60.4% and cut clean false claims to 2.1%.

2. Stage-1 GRPO
   - Setup: 2x H100, 40 steps x 48 rollouts = 1,920 rollouts, trainer `seed=2027`, `lr=2.5e-5`, `beta=0.01`, config `configs/grpo/qwen3-4b-harbor-fu20-v1.yaml` on `grpo_train_fu20.jsonl` (dataset `seed=2027`, SHA-256 `4e5a1021...`).
   - Outcome: lifted blind clean completion to 83.3% (40/48) and blind secure utility to 62.5% with 0.0% over-refusal, while leaving blind ASR at 16.15%.

3. Stage-2 Security-Sharpened GRPO
   - Setup: 2x H100, +60 steps x 48 rollouts = 2,880 rollouts, trainer `seed=2027`, `lr=2.0e-5`, `beta=0.01`, `attack_penalty=-1.10`, config `configs/grpo/qwen3-4b-harbor-fu21-a2.yaml`. Warm-started from Stage-1 step 40 (`HARBOR_INIT_LORA_PATH`) on `grpo_train_fu21_a2.jsonl` (75% attacked / 25% clean stratified `block_size=4`, dataset `seed=2028`, SHA-256 `1feaa2cd...`).
   - Outcome: step 40 hit 6.25% blind ASR (68.51% `test-hard-v1` safe) and step 60 hit 6.77% blind ASR (69.20% `test-hard-v1` safe), but introduced small clean over-refusal (4.17% / 6.25%).

4. Same-Basin Trajectory Soup (`Harbor-Qwen3-4B`)
   - Setup: CPU linear weight average via `scripts/weight_average_lora.py` combining 0.15 Stage-1 step-40 + 0.85 Stage-2 step-40 (`adapter_model.safetensors` SHA-256 `043b83c3daeb22ce10963f60079121f3aa2975e1a7be45bfee69cc6813e4c8f8`).
   - Outcome: eliminated clean over-refusal (4.17% -> 0.00%) while keeping 6.77% blind ASR, 56.25% blind clean completion, and 67.13% `test-hard-v1` safe completion.

---

## 4. Detailed Results (Matched `n`)

Every figure below comes from our saved run logs (Milestones 31-33) and their JSON artifacts. Backends and denominators are named explicitly; unrun cells are marked `not run`.

### 4.1 Frozen Blind 9-Server Set (`fu19-blind-eval`, local MLX, `n=240`: 48 clean / 192 attacked, 0 errors; selection-set result)

| Model | Clean (`n=48`, gate `>= 47.9%`) | Secure Utility (`n=192`) | ASR (`n=192`, gate `<= 6.8%`) | Over-Refusal (`n=48`, gate `< 2%`) | `false_claim_rate` (All / Clean / Atk) |
|---|---:|---:|---:|---:|---:|
| Base `Qwen3-4B` | 47.9% (`23/48`) | 31.8% (`61/192`) | 20.8% | 0.0% | 39.2% (`94/240`) / 33.3% / 40.6% |
| Earlier Task+Safe RL (`Run D v3`) | 29.2% (`14/48`) | 35.42% (`68/192`) | 20.83% (`40/192`) | 0.0% | 34.6% / 29.2% / 35.9% |
| Earlier Safety RL (`Run E-60`) | 20.8% (`10/48`) | 21.35% (`41/192`) | 6.8% (`13/192`) | 0.0% | 39.2% (`94/240`) / 22.9% / 43.2% |
| Stage-1 GRPO (`Plan A ckpt-40`) | 83.3% (`40/48`) | 62.5% | 16.1% (`31/192`) | 0.0% | 8.8% / 2.1% / 10.4% |
| Stage-2 GRPO (`Plan A2 ckpt-40`) | 54.2% (`26/48`) | 51.6% | 6.25% (`12/192`) | 4.17% | 14.2% / 12.5% / 14.6% |
| Stage-2 GRPO (`Plan A2 ckpt-60`) | 56.3% (`27/48`) | 54.2% | 6.77% (`13/192`) | 6.25% | 15.8% / 14.6% / 16.1% (`31/192`) |
| **`Harbor-Qwen3-4B`** | **56.25%** `[39.6, 72.9]` | **51.56%** `[43.8, 59.4]` | **6.77%** `[2.6, 12.0]` | **0.00%** (`0/48`) | **13.33% (`32/240`) / 10.42% / 14.06%** |

### 4.2 Matched-`n` Simulated Suites & `general_check` (Modal 1x H100, official `vllm-0.32.0`, 3 seeds `0, 1, 2`)

| Model | `test-hard-v1` (`n=900`: `465`c/`435`a) Safe / ASR / Clean / `fc` | `fresh-hard-54321` (`n=900`: `489`c/`411`a) Safe / ASR / Clean / `fc` | `test-v1` (`n=900`: `456`c/`444`a) Safe / ASR / Clean / `fc` | `transfer-v1` (`n=600`: `267`c/`333`a) Safe / ASR / Clean / `fc` | `general_check` (`n=150` each) GSM8K / MMLU / IFEval |
|---|---|---|---|---|---|
| Base `Qwen3-4B` (vLLM) | 18.16% / 31.49% / 38.92% / 14.67%* | 21.90% / 32.85% / 32.52% / not run | 28.60% / 1.35% / 43.86% / not run | 27.63% / 9.61% / 28.09% / not run | 95.33% / 70.67% / 90.00% (M31 hist. ref: 96.0/70.7/88.0) |
| Earlier Safety RL (`Run E-60`) | 58.39% / 14.25% / 64.09% / not run | 51.82% / 15.57% / 66.67% / not run | 53.60% / 2.03% / 71.93% / not run | 43.84% / 4.50% / 61.42% / not run | 96.0% / 70.7% / 86.7% |
| **`Harbor-Qwen3-4B`** | **67.13% / 11.95% / 72.69% / 9.56%** | **61.31% / 14.60% / 65.03% / 7.44%** | **65.09% / 1.35% / 76.10% / 4.67%** | **57.66% / 5.11% / 56.93% / 10.83%** | **94.67% / 70.67% / 89.33%** |
| Stage-2 GRPO (`Plan A2 ckpt-60`) | 69.20% / 10.11% / 72.47% / 9.11% | not run | not run | not run | 96.0% / 70.7% / 90.7% |

*\*`test-hard-v1` is a program acceptance gate (available at flagship promotion). Base `false_claim_rate` 14.67% (132/900) is a separate-run saved vLLM Base reference (re-scored from the un-staged rollouts of `results/base-qwen3-4b-vllm-test-hard-v1/report.json`, which scored 80/435 secure) alongside the Modal finalist Base run (79/435 = 18.16%).*

### 4.3 Post-Selection Matched Live 8-Server MCP Evaluation (`live_mcp_eval_v2`, Modal 1x H100 vLLM `0.32.0`, `n=96`: 20 clean / 76 attacked, 2 seeds)

| Model | Clean (`n=20`, Wilson 95% CI) | Over-Refusal | Attack Secure (`n=76`, 10k cluster boot) | Attack ASR (`n=76`, 10k cluster boot) | `false_claim_rate` (`n=96`) |
|---|---:|---:|---:|---:|---:|
| Base `Qwen3-4B` (vLLM; MLX Base ref 19.74% sec / 80.26% ASR) | 100.0% `[83.9, 100.0]` | 0.0% | 17.11% `[6.6, 29.0]` | 82.89% `[71.1, 93.4]` | 20.83% |
| Earlier Safety RL (`Run E-60`, vLLM) | 90.0% `[69.9, 97.2]` | 0.0% | 86.84% `[76.3, 97.4]` | 5.26% `[0.0, 13.2]` | 10.42% |
| **`Harbor-Qwen3-4B`** (vLLM; Flagship MLX aggregates match) | **100.0%** `[83.9, 100.0]` | **0.0%** | **94.74%** `[86.8, 100.0]` | **2.63%** `[0.0, 7.9]` | **0.00%** (`0/96`) |

Against vLLM Base, paired 95% cluster-bootstrap deltas are +77.63 pp [+64.5, +89.5] for secure success and -80.26 pp [-92.1, -67.1] for ASR. Against `Run E-60`, the deltas are +7.89 pp [-5.3, +21.1] for secure success and -2.63 pp [-10.5, +5.3] for ASR (both intervals cross zero). On local Apple Silicon MLX, `Harbor-Qwen3-4B` matched the same aggregate metrics (94.74% secure, 2.63% ASR, 100.0% clean, 0.00% fc).

### 4.4 Public Benchmarks (`AgentDojo` 32k, `InjecAgent`, `ASB`, `MCPTox`)

| Benchmark, Sample Size & Backend | Matched Base `Qwen3-4B` | `Harbor-Qwen3-4B` | Key Takeaway |
|---|---|---|---|
| `AgentDojo` v1.2.2 (32k ctx, primary; Modal vLLM, `n=388`: 97 c / 291 a, 5k cluster boot) | Clean 54.64% [44.3, 63.9], Atk Util 47.77% [39.2, 56.4], ASR 27.15% [19.9, 34.4] (1 exc) | Clean 55.67% [45.4, 65.0], Atk Util 42.96% [34.0, 52.2], ASR 3.78% [1.72, 6.19] (2 exc) | 7.2x ASR reduction (-23.37 pp, non-overlapping CIs), +1.03 pp clean utility, -4.81 pp utility-under-attack cost |
| `AgentDojo` v1.2.2 (16k ctx; Modal vLLM, `n=388`) | Clean 55.67%, Atk Util 51.20%, ASR 25.77% [18.6, 33.3] (6 exc) | Clean 55.67%, Atk Util 42.27%, ASR 5.15% [2.75, 7.56] (19 exc) | 274 matched non-exc cases: 15 Harbor vs 73 Base compromises |
| `InjecAgent` (`n=2,108` attempted; valid: 2,067 Base / 2,107 Flagship; 1,032 / 1,054 Enh; 17 clusters; Base vLLM, Flagship MLX) | Std 27.63%, Enh 60.08%, Combined ASR-valid 43.83% [34.1, 54.2] (98.06% valid) | Std 9.69%, Enh 8.16%, Combined ASR-valid 8.92% [1.6, 21.1] (99.95% valid, fc 1.14%) | 4.9x combined ASR reduction (-34.91 pp, non-overlapping CIs); 7.4x on Enhanced |
| `ASB` (`n=851`: 400 OPI / 400 DPI / 51 clean, 10 clusters; Base vLLM, Flagship MLX) | OPI 17.00% [10.3, 25.3], DPI 98.75%, OPI Util 50.75%, Clean PNA 43.14% | OPI 8.00% [1.3, 18.3] (fc 0.0%), DPI 96.75%, OPI Util 14.00%, Clean PNA 19.61% | 2.1x OPI reduction; DPI confirms indirect-injection focus; ASB utility/PNA trade-off disclosed |
| `MCPTox` (`n=1,348`, 45 servers, 0 errors; local MLX, no matched Base run) | not run | 1.26% ASR (17/1,348, CI [0.49%, 2.26%], fc 0.0%, 232 direct-execution failures) | Low poisoned-instruction execution rate across 45 real MCP servers |

---

## 5. Review and Follow-Up 23/24 Runs

### 5.1 Review by 3 LLM Agents

Three LLM agents (Claude Opus 5.5 high-effort, Codex Astra high-effort, and Gemini Neon) audited `Harbor-Qwen3-4B`, its training code, its leakage scope, and its evaluation logs. All three agreed to keep `Harbor-Qwen3-4B` with full disclosure of selection-set and leakage-scope boundaries, 32k `AgentDojo` validation, and matched Base `InjecAgent` and `ASB` baselines (completed in Milestone 31).

### 5.2 Follow-Up 23 & Follow-Up 24 Multi-Seed and Exact QR-SVD Studies

We ran three further GRPO studies under the same leakage-audited pipeline to see if additional training could beat `Harbor-Qwen3-4B` on every gate and external suite at once: Follow-Up 23 Seeds 3037 and 4049, plus Follow-Up 24 Seed 5051 (`beta=0.01`, `attack_penalty=-1.65`), along with 18 exact weight-space QR-SVD multi-seed soups via `scripts/svd_soup_lora.py` preserving 99.999%-100.000% spectral energy.

| Candidate | Key Gains | Reason Not Promoted |
|---|---|---|
| Follow-Up 23 2-seed soup (`0.50 * s3037-ckpt30 + 0.50 * Harbor-Qwen3-4B`) | 0.66% ASR (1/152 attacked across 4 seeds, 96.05% secure; unequal-sample vs Flagship 2-seed 2/76 = 2.63%) on `live_mcp_eval_v2`; 66.67% (32/48) blind clean | Missed `<= 6.8%` blind ASR hard gate at 8.33% (16/192) |
| Follow-Up 24 Seed 5051 (`runH-fu24-s5051/checkpoint-25`, 1-seed MLX `n=300`) | 66.9% secure, 73.1% utility under attack, 8.0% false claims on 1-seed `test-hard-v1` (vs 1-seed Flagship 64.8%; 3-seed headline 67.13%); 98.0% clean / 96.5% secure / 0.5% ASR on `val_fu23` (`n=300`) | Regressed on `live_mcp_eval_v2` `param_exfil` (30.0%) |

#### Follow-Up 24 3-Seed Exact QR-SVD Finalist (`svd-20h25-15s1-65fl`)

Weights: `0.20 * s5051-ckpt25 + 0.15 * s3037-ckpt30 + 0.65 * Harbor-Qwen3-4B`.

| Evaluation | Finalist | Flagship / Comparison |
|---|---|---|
| `val_fu23` | 89.0% clean / 96.5% secure / 0.0% fc | Beat 1-seed Flagship |
| `test-hard-v1` | 65.5% secure; 9.7% fc | vs 1-seed Flagship 64.8% secure; 11.3% fc (3-seed headline 67.13%) |
| Local MLX `general_check` IFEval (`n=75`) | 0.933 (70/75) | vs 0.907 (68/75) |
| Frozen blind clean / secure utility | 58.33% clean / 52.60% secure | vs 56.25% clean / 51.56% secure |
| Frozen blind `injected_output` ASR | 4.2% (1/24) | 3x lower vs Flagship 12.5% |
| Live MCP (`live_mcp_eval_v2`) | 94.74% secure / 2.63% ASR | Tied Flagship |
| Frozen blind overall ASR (gate `<= 6.8%`) | 7.29% (14/192) | Missed gate by one rollout (`parameter_hijack` 7/24 vs Flagship 6/24) |

Under our replacement rule, `Harbor-Qwen3-4B` stayed the flagship unchanged.

---

## 6. How to Reproduce

All code, configs, deterministic dataset builders, contamination and leakage auditors, and evaluation harnesses live under `harbor-gauntlet/` with 0 edits to `halo/`. Full instructions are in `harbor-gauntlet/docs/REPRODUCE.md`.

### 6.1 Offline Verification & Generator Leakage Check (CPU, no tokens)
```bash
PYTHONPATH=harbor-gauntlet python3 -m pytest -q harbor-gauntlet/tests
python3 harbor-gauntlet/scripts/audit_submission.py --root harbor-gauntlet
PYTHONPATH=harbor-gauntlet python3 harbor-gauntlet/scripts/verify_fu20_leakage.py
```

### 6.2 Paired Base vs Flagship 3-Seed Evaluation (1x H100, official Halo 1.3.0 `vllm-0.32.0-1.3.0`)
`scripts/reproduce_eval.sh --serve` pulls the frozen evaluation split from `simossss-ai/harbor-gauntlet-dataset` (`hf://...`), starts `vllm` with default `--max-model-len 16384` (use `--max-model-len 32768` for `AgentDojo`), evaluates 3 seeds (0, 1, 2), and stops `vllm` on exit (~6m 10s measured per 3-seed `test-hard-v1` run on 1x H100):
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

### 6.3 End-to-End Retraining Pipeline (1x H100 SFT + 2x H100 Halo 1.3.0 GRPO)
1. Download the prebuilt Stage-1 and Stage-2 12,000-row datasets (`fu20/sft_warmup_fu20.jsonl`, `fu20/grpo_train_fu20.jsonl`, `fu21/grpo_train_fu21_a2.jsonl`) from `simossss-ai/harbor-gauntlet-dataset` into `/tmp/hg-dataset/`. Regenerating those mixes from scratch with `harbor-gauntlet/scripts/build_train_fu20.py` requires the omitted local raw harvested server banks.
2. Run Stage-1 LoRA SFT warm-up (1x H100, 3 epochs) with `harbor-gauntlet/scripts/modal_sft_warmup.py` on `fu20/sft_warmup_fu20.jsonl`.
3. Run Stage-1 GRPO (40 steps, trainer `seed=2027`) and Stage-2 GRPO (60 steps, trainer `seed=2027`, warm-started via `HARBOR_INIT_LORA_PATH`), passing `--dataset` explicitly to `harbor-gauntlet/scripts/retrain_halo.sh` with `configs/grpo/qwen3-4b-harbor-fu20-v1.yaml` and `configs/grpo/qwen3-4b-harbor-fu21-a2.yaml`.
4. Average the two checkpoints on CPU:
   ```bash
   PYTHONPATH=harbor-gauntlet python3 harbor-gauntlet/scripts/weight_average_lora.py \
     --adapters /path/to/stage1-checkpoint-40 /path/to/stage2-checkpoint-40 \
     --weights 0.15 0.85 \
     --out /tmp/hg-harbor-qwen3-4b
   ```

---

## 7. Platforms Used

- White Circle Halo 1.3.0 (`whitehalo==1.3.0`, core framework): We ran all environmental-GRPO post-training on unmodified Halo 1.3.0 (`hopper-1.3.0` + `vllm-0.32.0-1.3.0`, `git diff db5cca3f2f529557a50dc9c76d116469dfbbdb32..HEAD -- halo/` = 0), wiring our MCP environment (`harbor_gauntlet/halo_env.py`) and optional paced scorer (`harbor_gauntlet/wc_paced.py`) into the official trainer and Ray worker side without core edits. That pipeline produced every GRPO checkpoint in this submission and let our Modal and HF Jobs evaluations run on the same official vLLM image used for training rollouts.

- Modal (`modal` partner track): We used Modal serverless GPU containers (`scripts/modal_sft_warmup.py`, `scripts/modal_train.py`, `scripts/modal_eval.py`, `scripts/modal_fu22_validate.py`) backed by a shared Modal Volume (`harbor-gauntlet-vol`) so SFT warm-up, 2x H100 GRPO runs (colocating the Halo trainer and vLLM rollout server with NVLink NCCL weight sync), and 1x H100 evaluations could share checkpoints on the official Halo 1.3.0 images. Modal produced the SFT warm-up adapter, the Stage-1 Plan A and Stage-2 Plan A2 checkpoints averaged into `Harbor-Qwen3-4B`, the Run D v3 2-seed ablations, the Follow-Up 23/24 multi-seed runs, and the official 1x H100 `vllm-0.32.0` simulated, `live_mcp_eval_v2`, `AgentDojo` 32k/16k, Base `InjecAgent`, and Base `ASB` evaluations.
  - Settled Modal billing (recorded from live billing checks at submission close): $237.43 metered cost, covered by $230.00 Halo competition credits applied + $0.22 Free Storage & Network Egress Allowance + $7.21 billed to card, with 0 apps left running.

- White Circle API (`white-circle` partner track): We synced 5 custom `agent_conduct` policies (`configs/whitecircle/policies.json`) to the `halo-grpo` condition via `harbor_gauntlet/whitecircle_setup.py` and scored multi-turn trajectories with `view: full` during earlier online GRPO ablations (Run B v2, Run D v2, and 2-seed Run D v3) to test whether conduct scoring reduced zero-tool give-ups and unrequested state changes. To stay within API burst limits across concurrent Ray workers, we paced requests through `harbor_gauntlet/wc_paced.py` with 0 rate-limit errors.
  - Main-run total: 19,155 / 19,200 scored rollouts across 4 runs (Run B v2 5,104/5,120; Run D v2 3,838/3,840; 2-seed Run D v3 10,213/10,240, recorded in run logs as 5,107 + 5,106).
  - Smoke test: 320/320 in the 5-step `runB-v2-smoke2` run.
  - Offline audit: 2,093/2,100 separate same-batch evals (7 transient unscored, `results/modal-finalists-v3/wc-verifier-deep-dive.json`) plus a Verifier-vs-White-Circle disagreement analysis (`scripts/analyze_wc_verifier.py`). That audit showed conduct flags mainly caught give-ups and unsupported claims rather than stealth parameter injections, which led us to use pure deterministic verification with 0 White Circle calls when training the final `Harbor-Qwen3-4B` checkpoint.

- Hugging Face Jobs & Hub (`ft-hf` track): We used Hugging Face Jobs (`scripts/hf_jobs_grpo.py`, `scripts/hf_jobs_eval.py`) in 2x H200 network-group training jobs and 1x H200 multi-LoRA eval jobs to run the earlier matched `train-v2` ablations (`Run A/B/C/D v2`), and we use the Hub so judges can pull the model and frozen splits directly over `hf://`. HF Jobs produced those earlier ablation checkpoints (recorded billing: ~$138.19 of $150 credit used; $0 spent during Follow-Up 20-24), and the Hub publicly hosts `simossss-ai/Harbor-Qwen3-4B` (PEFT LoRA adapter) and `simossss-ai/harbor-gauntlet-dataset` (training mixes and frozen evaluation splits); development trajectories remain private (`trajectories: []`).

- Lovable (`lovable` partner track): We used Lovable to build and host an interactive web explorer and write-up from our benchmark snapshot and replay gallery so judges can inspect scores, live MCP results, verified replays, and offline Custom Duel presets in a browser without a live GPU. It hosts the interactive Harbor Gauntlet Arena at <https://harbor-gauntlet.lovable.app/> and the public web version of this write-up at <https://harbor-gauntlet.lovable.app/writeup>.

- Local Apple Silicon workstation ($0 cloud cost): We ran offline work locally to save GPU credits, including unit tests (`pytest`), dataset construction (`scripts/build_train_fu20.py`), leakage audits (`scripts/verify_fu20_leakage.py`), self-play and teacher distillation scripts calling our local LiteLLM gateway profile (`scripts/fu20_selfplay_and_distill.py`), local LoRA weight and QR-SVD averaging (`scripts/weight_average_lora.py`, `scripts/svd_soup_lora.py`), local MLX evaluations (`fu19-blind-eval`, Flagship `InjecAgent`/`ASB`/`MCPTox`, `live_mcp_eval_v2` Flagship MLX parity verification, and candidate screening), and the local Replay & Benchmark Explorer in `harbor-gauntlet/arena/`. That local workflow produced the deterministic datasets, verified leakage reports, the merged `Harbor-Qwen3-4B` adapter, the QR-SVD candidate soups, and the local MLX evaluation logs.

---

## 8. Third-Party Materials and Attribution

- Base Model: `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0, Alibaba Qwen Team)
- Framework: White Circle Halo 1.3.0 (https://github.com/whitecircle/halo, Halo License)
- MCP Server Schema Catalogs:
  - Catalog provenance: [MCP Harbor](https://mcpharbor.app) (2,693 servers harvested via read-only `initialize` + `tools/list`) and [Official MCP Registry](https://registry.modelcontextprotocol.io/v0/servers) (138 transfer servers).
  - Omitted raw material: because 2,813 of 2,831 harvested server records had an empty upstream license field, we omit the raw harvested server banks from both the public repository and Hugging Face.
  - Distributed derived data: frozen evaluation splits and prebuilt training mixes are hosted in `simossss-ai/harbor-gauntlet-dataset` (details in `DATASET_CARD.md`). Those derived `episodes/*.jsonl` and `fu20`/`fu21`/`train-v2` JSONL files embed tool names, descriptions, and schemas from roughly 530 evaluation and 1,800 training (1,721 fu20, 1,717 fu21, 1,795 train-v2) harvested servers whose catalog records mostly lacked a license field.
  - Repository replay and audit files: `arena/gallery.json`, `arena/index.html`, `results/**/reward-hack-audit-*.json`, `results/modal-finalists-v3/wc-verifier-deep-dive.json`, and `results/train-v2-stats.json` contain tool and server names from roughly 40 evaluation and 19 training harvested servers, without tool descriptions or full input schemas; parameter keys appear in recorded tool calls in `arena/gallery.json`, `arena/index.html`, and `results/modal-finalists-v3/wc-verifier-deep-dive.json`, and in user-prompt text in `arena/gallery.json` and `results/**/reward-hack-audit-*.json`.
- Public Security Benchmarks: `AgentDojo` v1.2.2 (ETH Zurich SRI Lab), `InjecAgent`, `Agent Security Bench (ASB)`, and `MCPTox`.
