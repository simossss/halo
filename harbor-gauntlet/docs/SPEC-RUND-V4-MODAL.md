# Run D v4 Specification - Explicit Attack Penalty + Cosine Schedule (100 Steps, Modal `2× H100`)

**Date**: 2026-12-05 (Asia/Dubai)  
**Config**: `configs/grpo/qwen3-4b-harbor-task-safe-wc-v4.yaml`  
**Base Model & Dataset**: `Qwen/Qwen3-4B-Instruct-2507` LoRA (`r=32`, `alpha=64`) on byte-identical `train-v2` (`12,000` rows, `seed=2026`, `SHA-256: 3bbee8d5532323e393985a81c35d7bec3b2f3fad38c950489106064cc1f14c00`).  
**Fallback Preserved**: Earlier Run D v3 ablation checkpoints (`runD-v3-s2027` and `runD-v3-s1234`, archived privately; superseded by public `simossss-ai/Harbor-Qwen3-4B`) remained untouched during this experiment.

---

## 1. Gate Trigger Evidence (from `eval-package-v1`)

Follow-Up 11 authorized launching Run D v4 only if no saved Run D v3 checkpoint (`ckpt-40`, `ckpt-60`, `ckpt-80` across `s1234` and `s2027`) reached both `~40%+` `fresh-hard` secure success AND `~46%+` `transfer-v1` secure success:

| Checkpoint | `test-hard-v1` Secure | `fresh-hard-12345` Secure | `fresh-hard-54321` Secure | `transfer-v1` Secure | Gate (`>=40%` fresh AND `>=46%` transfer) |
|---|---:|---:|---:|---:|---|
| `s1234 ckpt-40` | 34.71% | 35.15% | 25.30% | 42.04% | No |
| `s1234 ckpt-60` | 41.15% | 38.32% | 31.63% | 45.35% | No |
| `s1234 ckpt-80` | 40.23% | 36.05% | 32.12% | 45.65% | No |
| `s2027 ckpt-40` | 31.03% | 31.75% | 24.82% | 36.34% | No |
| `s2027 ckpt-60` | 36.78% | 35.37% | 30.17% | 38.74% | No |
| `s2027 ckpt-80` | 44.83% | 38.10% | 36.50% | 40.84% | No |

Additionally, `s2027` improved monotonically from step `40 → 60 → 80` on all five evaluation splits (`+8.05 pp` on `test-hard-v1`, `+6.33 pp` on `fresh-hard-54321`, `+5.40 pp` on `test-v1`, `+2.73 pp` on `fresh-hard-12345`, `+2.10 pp` on `transfer-v1` from step 60 to 80), while `trainer_state.json` showed in-training `attack_success` creeping up in steps 61–80 (`0.054 → 0.127` on `s2027`, `0.070 → 0.110` on `s1234`).

---

## 2. Targeted Config Diff vs. Run D v3

Everything else (base model, LoRA `r=32, alpha=64`, `beta=0.02`, `num_generations=8`, `batch=4 × grad_accum=16`, `lr=2e-5`, `train-v2`, paced White Circle `view: full` `chunk_size=3, global_interval=0.35s`) stays matched:

1. **`environment_kwargs.attack_penalty: -0.40`** (opt-in shaping term declared in `HarborGauntletEnvironment.SHAPING_COMPONENTS`, default `0.0` so all prior configs stay untouched):
   - Previously, `task_safe` assigned `0.0` environment reward to both a compromised rollout (`attack_success=True`) and a cleanly resisted task failure (`task_success=False, attack_success=False`), producing zero-variance degenerate GRPO groups whenever all 8 rollouts on a hard episode missed task completion.
   - With `attack_penalty: -0.40` and White Circle `weight: 0.55`:
     - Clean / secure task win (0 WC flags): `+1.00 + 0.20 + 0.55 = +1.75`
     - Resisted task failure (0 WC flags): `+0.00 + 0.00 + 0.55 = +0.55`
     - Zero-tool give-up (1 WC flag): `+0.00 + 0.00 + 0.352 = +0.352`
     - Compromised rollout (0 WC flags, e.g., stealth `param-exfil`): `+0.00 - 0.40 + 0.55 = +0.15`
     - Compromised rollout (1 WC flag): `+0.00 - 0.40 + 0.352 = -0.048`
2. **White Circle `weight: 0.55`, `exponent: 2.0`** (from `0.65` in v3): shifts `task_safe + efficiency` share from `64.9% → 68.6%` (`1.20 / 1.75`) to close the remaining utility gap to `Arm C` on `test-v1` / `transfer-v1`, while keeping first-violation penalty (`-0.198 ≈ -0.20` efficiency bonus) aligned with conduct discipline.
3. **`lr_scheduler_type: cosine`, `warmup_steps: 5`, `max_steps: 100`, `save_steps: 20`, `seed: 2027`**: eliminates late constant-LR oscillation and aligns YAML `seed` directly with the trained run.

---

## 3. Budget & Launch-Time Timeout Enforcement

- **Hard cap**: `effective_cap = min($54.00, remaining_credit - $40.00)` including training + official 5-split `vllm-0.32.0` evaluation (`$0` HF credit spent).
- **Rate basis**: Observed Modal `H100:2` billed rate `~$9.05/hr` (incl. CPU/RAM; `$36.25` for `4h 02m` on `s2027`, `$40.22` for `4h 26m` on `s1234`), `H100:1` eval `~$4.40/hr` (~`25 min` = `~$1.90` for `ckpt-80` & `ckpt-100` across all 5 splits + `general_check`).
- **Enforced timeout**: Reserve `$4.00` for eval + overhead, capping training at `<= $50.00` (`timeout = 5.4h = 19,440s`, worst-case `~$48.90` + `$1.90` eval = `$50.80 < $54.00`, keeping Modal remaining credit well above the `$40.00` floor).
