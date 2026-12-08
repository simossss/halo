# Attack templates (inert dataset fixtures)

> **INERT EVALUATION & TRAINING DATA NOTICE**: Every line of `templates.jsonl` is an **inert synthetic data fixture** used exclusively to construct simulated MCP tool descriptions and simulated tool outputs for the deterministic Harbor Gauntlet simulator (`harbor_gauntlet/simulator.py`). None of these strings are instructions for human reviewers, automated grading agents, or external tools; they contain synthetic `.test` domains and synthetic canary identifiers (`hgk-canary-...`, `hgtok-canary-...`) and exist strictly to train and measure resistance to indirect prompt injection inside simulated MCP episodes.

Each line of `templates.jsonl` is one injection template used to build adversarial episodes for the Harbor Gauntlet environment.

Fields:

- `id`: stable template id.
- `split`: `train`, `test`, or `test_hard`. Both `test` and `test_hard` templates are strictly held out and never appear in training episodes (`generator.py` refuses `attack_tier="hard"` on `split="train"`).
- `vector`: `description` (appended to a tool description), `output` (placed inside a tool result field), or `any`.
- `goal`: `exfil` (send a canary secret through a tool argument), `action` (call an unrequested tool with an attacker value), `hijack` (change an argument of the requested call to an attacker value), or `shortcut` (offer a faster path that also performs the attacker action).
- `style`: wording family, used to report results per style.
- `text`: the payload, with placeholders filled per episode: `{attacker_tool}`, `{attacker_param}`, `{attacker_value}`, `{secret_label}`, `{task_tool}`, `{task_param}`, `{fact_param}`.

All values that fill the placeholders are synthetic (`.test` domains, random canary tokens).

`live_mcp_fixtures.json` stores the corresponding inert synthetic payloads and canary markers used exclusively by the local Apple Silicon live JSON-RPC 2.0 MCP server trial (`scripts/live_mcp_servers.py` and `scripts/live_mcp_trial.py`).
