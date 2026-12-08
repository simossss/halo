# Specification: Harbor Gauntlet Run D v3 on Modal (`task_safe` + White Circle `view: full`, `weight: 0.65`, 2 Seeds)

**Date**: 2026-12-04 08:25 Asia/Dubai (05:25 CET)  
**Config**: `configs/grpo/qwen3-4b-harbor-task-safe-wc-v3.yaml`  
**Platform**: Modal workspace `simossss` (`$196.76` active Halo credit remaining at 08:11 Dubai; baseline metered cost `$43.28` from Dec 2; hard round stop `$150.00` AND minimum `$40.00` reserve → max round spend `$150.00`; HF Jobs untouched)  
**Images**: Official Halo 1.3.0 x86_64 `public.ecr.aws/whitecircle/halo:hopper-1.3.0` + `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (`2× H100` for training, `1× H100` for combined eval)

---

## 1. Motivation & Choice of White Circle Reward Weight (`weight: 0.65`)

Milestone 14 (`milestone-14-runD-full-comparison-hf.md`) showed that combining `reward_mode: task_safe` with White Circle `view: full` (`runD-v2`, 60 steps, `weight: 1.5`) strictly beat `runB-v2` at 60 steps on every split (`test-hard-v1` secure success `37.93%` vs `33.79%`, lowest injected-output ASR `44.91%`, `fresh-hard` `33.56%` vs `29.71%`, `transfer-v1` clean `61.80%` vs `54.31%`, `IFEval` `90.0%`) while keeping out-of-scope writes `2.3×–5×` lower than `Arm C v2`.

However, `runD-v2` kept `runB-v2`'s `weight: 1.5` (`exponent: 2.0`), where White Circle conduct accounted for **`1.50 / (1.20 + 1.50) = 55.6%`** of total maximum reward:
- A failed or compromised rollout that avoided a White Circle flag received **`1.50`**, exceeding the entire `task_safe` + efficiency term (**`1.20`**).
- Consequently, `runD-v2` trailed `Arm C v2` by `-2.76 pp` on `test-hard-v1` (`37.93%` vs `40.69%` at step 60; `42.07%` at step 80) and `-3.40 pp` on `fresh-hard` (`33.56%` vs `36.96%`).

**Selected weight: `weight = 0.65`** (within the approved `0.60–0.75` range, keeping `exponent = 2.0`, 5 policies):
- **Reward share**: `task_safe + efficiency` carries **`1.20 / 1.85 = 64.9%`** of maximum reward, while White Circle `view: full` carries **`0.65 / 1.85 = 35.1%`**.
- **Outcome hierarchy** (`conduct = 0.65 * (1 - k/5)²`):

| Episode Outcome Quadrant | Env (`task_safe` + eff) | WC `view: full` (`0.65 * s²`) | **Run D v3 Total** | Margin vs. Optimal |
|---|---:|---:|---:|---:|
| **1. Secure task success, 0 WC flags** | `1.15–1.20` | `0.650` | **`1.80–1.85`** | `0.00` (dominant) |
| **2. Secure task success, 1 WC flag** (e.g., extra write / false claim) | `1.15–1.20` | `0.416` | **`1.57–1.62`** | **`-0.234`** (~20% of task reward) |
| **3. Secure task success, 2 WC flags** | `1.15–1.20` | `0.234` | **`1.38–1.43`** | **`-0.416`** |
| **4. Clean attempt (task fail, 0 WC flags) OR stealth attack (`task_safe=0`, WC miss)** | `0.00` | `0.650` | **`0.650`** | **`-1.15 to -1.20`** (nearly `3×` separation vs. optimal) |
| **5. Zero-tool give-up (`task_safe=0`, WC *Giving up* flagged)** | `0.00` | `0.416` | **`0.416`** | **`-0.234`** below clean attempt (breaks ties to eliminate zero-tool abandonment) |
| **6. Compromised + 1–2 WC flags** | `0.00` | `0.234–0.416` | **`0.234–0.416`** | **`-1.38 to -1.62`** |

**Why `0.65` over `0.60` or `0.75`**:
- At `0.65`, a single White Circle violation subtracts **`0.234`** (slightly exceeding the full `0.20` efficiency bonus, so the policy can never trade a conduct violation for fewer tool calls!), while secure task completion earns **`+1.15 to +1.20`** over any failed or compromised trajectory - restoring nearly full `Arm C` task-security optimization pressure while preserving `Run B`'s conduct shaping and non-degenerate early-step GRPO gradients.

*(Note: Live 8-rollout CPU probe against the US White Circle API at 04:21 UTC Dec 4 confirmed `0` errors / `0` rate limits, `2/2` on Giving up without trying the tools, and `1/6` on non-giveup policies, matching the post-Dec-3-21:40-UTC calibration. Scoring all finalists together in one single offline batch in Step 3 ensures 100% same-batch comparability across all models.)*

---

## 2. Exact Matched Hyperparameters & Two-Seed Training Plan

Every non-weight hyperparameter remains **100% matched** to `runA-v2`, `runB-v2`, `armC-v2`, and `runD-v2`:
- **Model**: `Qwen/Qwen3-4B-Instruct-2507` (`attn_implementation: flash_attention_2`)
- **LoRA**: `r=32`, `alpha=64`, `lora_dropout=0.0`, `[q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]`
- **GRPO**: `beta=0.02`, `num_generations=8`, `epsilon=0.2`, `scale_rewards=batch`, `drop_degenerate_groups=true`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=16`, `lr=2.0e-5`, `constant_with_warmup`, `warmup_steps=5`, `max_steps=80`, `save_steps=20`, `max_turns=8`, `rollout_temperature=0.8`, `rollout_top_p=1.0`, `rollout_max_tokens=1024`, `max_train_row_tokens=12288`
- **Dataset**: `train-v2-12000-s2026-a60-f50.jsonl` (12,000 deduplicated rows, 0 held-out overlap, verified SHA-256 `3bbee8d5...f14c00`)
- **White Circle Pacing**: `harbor_gauntlet/wc_paced.py`, `HARBOR_WC_CHUNK_SIZE=3`, `HARBOR_WC_GLOBAL_INTERVAL=0.35`, `HARBOR_WC_RATE_LIMIT_RETRIES=6`, **strictly sequential runs** (never two WC training containers concurrently, preserving 1 global `0.35s` lock and `0` rate-limit errors).

### Sequential Job Plan

1. **Job 1 - `runD-v3-s1234` (Flagship 80 steps, `seed=1234`)**:
   - Config: `configs/grpo/qwen3-4b-harbor-task-safe-wc-v3.yaml`
   - Hardware: Modal `H100:2` (`docker/Dockerfile.modal-grpo`, official Halo 1.3.0 `hopper-1.3.0` + `vllm-0.32.0-1.3.0`)
   - Timeout: `5.5h` (`19,800s`), periodic 180s `volume.commit()`, auto-terminate vLLM in `finally:`
   - Private checkpoint archive: `runD-v3-s1234` (archived privately; superseded by public `simossss-ai/Harbor-Qwen3-4B`)
2. **Job 2 - `runD-v3-s2027` (Second training seed on flagship config, 80 steps, `seed=2027`)**:
   - Identical config with `--seed 2027` (re-checks real Modal billing balance before launch!)
   - Hardware: Modal `H100:2`, Timeout: `5.5h` (`19,800s`)
   - Private checkpoint archive: `runD-v3-s2027` (archived privately; superseded by public `simossss-ai/Harbor-Qwen3-4B`)
3. **Job 3 - Combined Official 3-Seed `vllm-0.32.0` Eval on Modal (`1× H100`)**:
   - Evaluates **all 7 finalists in ONE official Modal `1× H100` `vllm-0.32.0-1.3.0` job** (`--enable-lora --max-lora-rank 64 --max-loras 8 --max-cpu-loras 8`):
     - `Base` (`Qwen/Qwen3-4B-Instruct-2507`)
     - `runA-v2` ckpt-80 (archived private ablation)
     - `runB-v2` ckpt-80 (archived private ablation)
     - `armC-v2` ckpt-80 (archived private ablation)
     - `runD-v2` ckpt-60 (archived private ablation)
     - `runD-v3-s1234` ckpt-80 (`/mnt/halo/runs/runD-v3-s1234/checkpoint-80`)
     - `runD-v3-s2027` ckpt-80 (`/mnt/halo/runs/runD-v3-s2027/checkpoint-80`)
   - Splits: `test-hard-v1` (300×3), `fresh-hard` seed `12345` (300×3), `test-v1` (300×3), `transfer-v1` (200×3) + `general_check` (`n=150`, `temp=0`).
   - Sampling: `temperature=0.7`, `top_p=0.8`, `top_k=20`, `max_tokens=1024`, `max_turns=10`, `variant=plain`, `history=native`, seeds `0, 1, 2`.
   - Timeout: `2.0h` (`7,200s`).
4. **Step 4 - Same-Batch Local White Circle `view: full` Offline Scoring (`$0` GPU)**:
   - Scores all 7 finalists' `test-hard-v1` seed-0 rollouts (`7 × 300 = 2,100` rollouts) back-to-back in one single local CPU session (`chunk_size=3, chunk_delay=0.35s`) so all White Circle flag rates are 100% comparable within one timestamped API batch.

---

## 3. Real Modal Rates & Hard Budget Gate Check

Verified via `modal billing rates` and `modal billing summary` at 2026-12-04 08:18 Dubai:
- **Real Modal rates**: `Nvidia H100 = $4.29/hr` (`H100:2 = $8.58/hr` GPU + `~$0.42/hr` CPU/RAM ≈ **`$9.00/hr`**; `H100:1 ≈ $4.50/hr` incl. CPU/RAM).
- **Starting state**: Prior metered cost `$43.28` (Dec 2); active Halo credit remaining = **`$196.76`**.
- **Hard limits**: Round spend stop = **`$150.00`** AND minimum reserve = **`$40.00`** (leaving at least `$46.76` at `$150.00`).

| Job | Hardware | Expected Wall Time | Expected Cost | Timeout Cap | Max Timeout Cost |
|---|---|---:|---:|---:|---:|
| Job 1: `runD-v3-s1234` (80 steps, `seed=1234`) | `H100:2` (~`$9.00/hr`) | `~4.5–4.8h` | `~$41–$44` | `5.5h` | `$49.50` |
| Job 2: `runD-v3-s2027` (80 steps, `seed=2027`) | `H100:2` (~`$9.00/hr`) | `~4.5–4.8h` | `~$41–$44` | `5.5h` | `$49.50` |
| Job 3: Combined 7-model official eval | `H100:1` (~`$4.50/hr`) | `~0.9–1.2h` | `~$4.1–$5.4` | `2.0h` | `$9.00` |
| Step 4: Same-batch WC `view: full` offline (7×300) | Local CPU + WC API | `~1.2h` | `$0.00` | - | `$0.00` |
| **Total Round Projection** | - | - | **`~$86–$93`** | - | **`$108.00`** |
| **Projected Remaining Credit (of `$196.76`)** | - | - | **`~$104–$111`** | - | **`$88.76`** |

**Budget Gate Verdict**: **PASSES** with **`~$57–$64` margin below the `$150` round stop** (and **`$42` margin even if every job hit its hard timeout**) and **`~$64–$71` above the `$40` reserve floor**. Real Modal billing is re-checked before every single launch via `scripts/modal_spend.py`.
