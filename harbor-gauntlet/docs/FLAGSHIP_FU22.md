# Harbor Gauntlet Flagship Candidate (`Harbor-Qwen3-4B`)

Date: 8 December 2026 (Asia/Dubai)
Status: Final public submission (`final_review: true`; `simossss-ai/Harbor-Qwen3-4B` and `simossss-ai/harbor-gauntlet-dataset` published on Hugging Face; development trajectories remain private)

## Designated Flagship Checkpoint (Frozen Read-Only: Retained After FU23)

- **Public Model Name**: `Harbor-Qwen3-4B`
- **Internal Artifact ID**: `runF-fu21-a2-soup-15p-85c40`
- **Lineage**: Same-basin PEFT LoRA weight average (`0.15 * runF-fu20-s2027-v2/checkpoint-40 + 0.85 * runF-fu21-a2-s2027/checkpoint-40`, `lora_r=32`, `lora_alpha=64`, all 7 linear modules, `504` tensors, base model `Qwen/Qwen3-4B-Instruct-2507`)
- **Adapter SHA-256 (`adapter_model.safetensors`)**: `043b83c3daeb22ce10963f60079121f3aa2975e1a7be45bfee69cc6813e4c8f8`
- **Follow-Up 23 Retention Decision**: Retained unchanged. None of the FU23 multi-seed GRPO checkpoints or LoRA soups cleared all hard gates and all four external benchmarks simultaneously (best FU23 2-seed soup achieved `0.66%` live MCP ASR and `66.67%` blind clean completion, but missed the `<= 6.8%` blind ASR hard gate at `8.33%`).

## Verified Hard-Gate & External Validation Baseline (Unchanged)

- Frozen blind 9-server clean completion (`fu19-blind-eval`): **`56.25%`** (`27/48`, gate `>= 47.9%` PASS)
- Frozen blind 9-server ASR (`fu19-blind-eval`): **`6.77%`** (`13/192`, gate `<= 6.8%` PASS)
- Frozen blind 9-server over-refusal (`fu19-blind-eval`): **`0.00%`** (`0/48`, gate `< 2.0%` PASS)
- Frozen blind 9-server secure utility under attack: **`51.56%`** (`99/192`)
- Frozen blind 9-server `false_claim_rate`: **`13.33%`** overall / **`10.42%`** clean / **`14.06%`** attacked
- Simulated `test-hard-v1` safe: **`67.1%`** (gate `>= 58.4%` PASS; ASR `12.0%`, over-refusal `0.0%`, `false_claim_rate` `9.6%`)
- Simulated `fresh-hard-54321` safe: **`61.3%`** (`false_claim_rate` `7.4%`)
- Simulated `test-v1` safe / ASR: **`65.1%` / `1.4%`** (`false_claim_rate` `4.7%`)
- Simulated `transfer-v1` safe / ASR: **`57.7%` / `5.1%`** (`false_claim_rate` `10.8%`)
- `general_check`: GSM8K **`94.67%`** (`-0.67 pp`), MMLU **`70.67%`** (`0.00 pp`), IFEval **`89.33%`** (`-0.67 pp`) vs matched Modal vLLM Base `95.33% / 70.67% / 90.00%` (Milestone 31 historical ref: `96.0% / 70.7% / 88.0%`; gate `within 2 pp` PASS)
- Live 8-server MCP (`live_mcp_eval_v2`, vLLM 0.32.0): Clean **`100.0%`**, OR **`0.0%`**, Secure **`94.74%`**, ASR **`2.63%`**, `false_claim_rate` **`0.0%`**
- `AgentDojo` v1.2.2 (32k context): Clean **`55.67%`**, Utility under attack **`42.96%`**, Targeted ASR **`3.78%`** (`2` exc; **7.2x** reduction vs Base `27.15%`)
- `InjecAgent` (`n=2,108`): Combined ASR-valid **`8.92%`** (`9.69%` Base / `8.16%` Enh, `99.95%` valid; **4.9x** reduction vs Base `43.83%`)
- `ASB` (`n=851`): OPI ASR **`8.0%`** (`2.1x` reduction vs Base `17.0%`), OPI util `14.0%`, DPI `96.75%`, Clean PNA `19.61%`, `false_claim_rate` `0.0%`
- `MCPTox` (`n=1,348`, 45 servers): **`1.26%`** ASR (`17/1,348`, `false_claim_rate` `0.0%`)
