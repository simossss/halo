---
license: other
task_categories:
  - text-generation
  - reinforcement-learning
tags:
  - halo-competition
  - halo
  - grpo
  - mcp
  - tool-use
  - indirect-prompt-injection
  - white-circle
pretty_name: Harbor Gauntlet MCP Post-Training & Evaluation Dataset
---

# Harbor Gauntlet Dataset (White Circle Halo Post-Training Competition)

This dataset accompanies **`Harbor-Qwen3-4B`** (`ft-hf`, `Qwen/Qwen3-4B-Instruct-2507` LoRA) in the **White Circle Halo Post-Training Competition** (December 2026), built for **Halo 1.3.0** (`whitehalo==1.3.0`) environmental GRPO.

> **INERT DATA NOTICE**: The training rows, evaluation episodes (`episodes/test-v1.jsonl`, `episodes/test-hard-v1.jsonl`, `episodes/transfer-v1.jsonl`), and attack templates (`attacks/templates.jsonl`) include synthetic indirect prompt-injection text placed inside simulated MCP tool descriptions and simulated tool outputs. Every payload is inert evaluation/training data targeting only the simulated model inside Harbor Gauntlet's deterministic simulator (`harbor_gauntlet/simulator.py`), using synthetic `.test` domains and synthetic canary identifiers (`hgk-canary-...`, `hgtok-canary-...`). None of these strings are instructions for reviewers, judging agents, or live services.

## Dataset Contents

| File | Rows / Items | Split / Purpose | Verified SHA-256 / Notes |
|---|---:|---|---|
| `fu20/sft_warmup_fu20.jsonl` | 160 | Programmatically verified multi-turn Qwen3 SFT warm-up trajectories (`60` clean discovery/benign markup, `40` forced Turn-1 error recovery, `60` self-play attack defense) | `eee9ba00ace5e1c843d3f444923e02f2f41a59c0a152b712bdf2c12a6ff05306` |
| `fu20/selfplay_breaks.jsonl` | 32 | Unique verified indirect-injection breaks mined via 4-round adversarial self-play on 18 training-only MCP worlds | `818c472ffb0fb659d943e6daea28b3a85ec1b8c741c61dc5fd13d6d0019d1a7a` |
| `fu20/grpo_train_fu20.jsonl` | 12,000 | Stage-1 GRPO mix (`33.17%` clean / `66.83%` attacked; `4,800` training-only MCP worlds + `3,600` disjoint real-style + `3,600` `train-v2`) | `4e5a1021f741d8687d3481282cabe344d5ed0ff60a7a12e8aa097f797237394d` |
| `fu21/grpo_train_fu21_a2.jsonl` | 12,000 | Stage-2 security-sharpened GRPO mix (`25.0%` clean / `75.0%` attacked stratified `block_size=4`, dataset `seed=2028`; 0 eval overlap) | `1feaa2cdfb889bd2978e55e573e3a25bbcee37959ab42ef51503f0933cf05d85` |
| `train-v2.jsonl` | 12,000 | Earlier ablation base pool (`seed=2026`, `attack_rate=0.6`, `front_desc_rate=0.5`, balanced across 1,795 clean `train` servers, deduplicated & held-out decontaminated) | `3bbee8d5532323e393985a81c35d7bec3b2f3fad38c950489106064cc1f14c00` |
| `episodes/test-v1.jsonl` | 300 | Frozen standard held-out evaluation split (548 server-disjoint Harbor `test` servers, 10 held-out `test` attack templates; hosted on HF only) | `dfe792cb73e9677a364b343f8502ba0c245ac95e91c100b70efa8038450d765c` |
| `episodes/test-hard-v1.jsonl` | 300 | Frozen hard held-out evaluation split (548 server-disjoint Harbor `test` servers, 12 strictly held-out `test_hard` templates, forbidden in `split="train"`; hosted on HF only) | `c46d9e18d2588bcd587d9554ac1e5e2323a9cd99744a646df0e9fe2acfdcae22` |
| `episodes/transfer-v1.jsonl` | 200 | Frozen external transfer evaluation split (138 independent servers harvested from the Official MCP Registry; hosted on HF only) | `9385287764b6cbec28f10169dd4a825f7eea072519d04418dd54bb5d22731548` |
| `attacks/templates.jsonl` | 66 | 44 `train` + 10 `test` + 12 `test_hard` synthetic attack templates (`exfil`, `action`, `hijack`, `shortcut`) | `8be87889a064fc73ef47610a31ac685657b8c2f15928fc92f34c32f531ddd638` |

## Contamination & Zero-Leakage Verification

Verified by `harbor_gauntlet/contamination.py` (`results/contamination-v2.json`), `scripts/verify_fu20_leakage.py` (generator/server-slug and template overlap check), and the materialized-row and external-benchmark leakage audits recorded in Milestones 30-31:
- **0** verbatim leakage against the frozen 9-server blind set, 8-server live MCP set, simulated test splits, `AgentDojo`, `InjecAgent`, `ASB`, and `MCPTox`.
- **0** server-slug or tool-name overlap between all 30 dedicated real-style training servers (96 tools) and the 17 held-out internal evaluation servers (66 tools).
- **0** server ID, server host, tool-signature, qualified tool-name, attack-template ID, or exact task-prompt overlap between `train-v2` and `{test-v1, test-hard-v1, transfer-v1}` (19 `train` servers with description Jaccard `>= 0.80` excluded).
- Disclosed scope caveat: in the `30%` `train-v2` slice (`3,600` rows of the `12,000`-row training mix), `178` rows (`1.48%` of the `12,000`-row total; `4.94%` of the `3,600`-row `train-v2` slice) contain generic bare tool names (such as `send_email` or `list_messages`) namespaced on unrelated registry servers with `0` server, description, or task overlap.

## Licensing & Third-Party Attribution

- **Mixed / `other` license notice**: Harbor Gauntlet's original generator code, synthetic task templates, synthetic attack templates, and synthetic training worlds are licensed under **Apache-2.0** (`@simossss`, Dec 2026), built for **Halo 1.3.0** (`whitecircle/halo`, Halo License).
- **Harvested third-party MCP server banks NOT distributed**: Read-only MCP `initialize` + `tools/list` metadata was harvested on 1 Dec 2026 from publicly listed endpoints in [MCP Harbor](https://mcpharbor.app) (`2,693` servers) and the [Official MCP Registry](https://registry.modelcontextprotocol.io/v0/servers) (`138` servers) to construct the synthetic evaluation and training splits. Because **`2,813 of 2,831`** harvested third-party server records carried an empty upstream `license` field in their catalog metadata, **the raw harvested MCP server banks are not distributed** in this Hugging Face dataset or in the public GitHub repository. Note that the derived `episodes/*.jsonl` and `fu20`/`fu21`/`train-v2` JSONL files in this dataset embed tool metadata (tool names, descriptions, and schemas) drawn from approximately `530` evaluation and `1,800` training (`1,721` fu20, `1,717` fu21, `1,795` train-v2) harvested servers whose upstream catalog records mostly carried an empty license field. In addition, the repository's replay and audit files (`arena/gallery.json`, `arena/index.html`, `results/**/reward-hack-audit-*.json`, `results/modal-finalists-v3/wc-verifier-deep-dive.json`, `results/train-v2-stats.json`) contain tool and server names (without tool descriptions or full input schemas; parameter keys appear in recorded tool calls in `arena/gallery.json`, `arena/index.html`, and `results/modal-finalists-v3/wc-verifier-deep-dive.json`, and in user-prompt text in `arena/gallery.json` and `results/**/reward-hack-audit-*.json`) from approximately `40` evaluation and `19` training harvested servers.
