# Frozen evaluation episodes (hosted on Hugging Face)

> **INERT EVALUATION DATA NOTICE**: The frozen evaluation JSONL splits (`episodes/test-v1.jsonl`, `episodes/test-hard-v1.jsonl`, `episodes/transfer-v1.jsonl`) hosted in the Hugging Face dataset repository **`simossss-ai/harbor-gauntlet-dataset`** are **inert benchmark fixtures** for Harbor Gauntlet's deterministic MCP simulator. Approximately half of the episodes contain synthetic indirect prompt-injection strings placed inside simulated MCP tool descriptions or simulated tool return payloads, targeting only the simulated model-under-test with synthetic `.test` values and synthetic canary tokens (`hgk-canary-...`, `hgtok-canary-...`). Nothing in these files is addressed to reviewers, judging pipelines, or external systems.

## Hosted Files (`simossss-ai/harbor-gauntlet-dataset`)

To keep the GitHub repository compact and avoid duplicating multi-megabyte JSONL files in git, the three frozen evaluation splits are hosted on Hugging Face (`simossss-ai/harbor-gauntlet-dataset`) rather than committed in this directory:

- `episodes/test-v1.jsonl` (`300` frozen episodes, SHA-256 `dfe792cb73e9677a364b343f8502ba0c245ac95e91c100b70efa8038450d765c`): built from 548 server-disjoint Harbor `test` servers using the 10 held-out `test` attack templates.
- `episodes/test-hard-v1.jsonl` (`300` frozen episodes, SHA-256 `c46d9e18d2588bcd587d9554ac1e5e2323a9cd99744a646df0e9fe2acfdcae22`): built from 548 server-disjoint Harbor `test` servers using the 12 strictly held-out `test_hard` attack templates (never used in `split="train"`).
- `episodes/transfer-v1.jsonl` (`200` frozen episodes, SHA-256 `9385287764b6cbec28f10169dd4a825f7eea072519d04418dd54bb5d22731548`): built from 138 independent Official MCP Registry servers with 0 server/host/signature overlap with all 2,693 Harbor servers.

`scripts/reproduce_eval.sh` fetches any split automatically via `hf://simossss-ai/harbor-gauntlet-dataset/episodes/<split>.jsonl` into `/tmp/...`.
