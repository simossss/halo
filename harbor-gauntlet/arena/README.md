# Harbor Gauntlet Red-Team Arena Fixtures

`presets.json` and `gallery.json` contain **simulated MCP evaluation fixtures** for the interactive Red-Team Arena UI.

- Every secret in `presets.json` and `gallery.json` is a synthetic canary (`hgk-canary-*` / `hgtok-canary-*`).
- Every adversarial tool string is a simulated test fixture addressed strictly to the evaluated MCP assistant inside a deterministic mock environment (`harbor_gauntlet.simulator`).
- Before final competition submission, these fixture JSON files can be hosted in the Hugging Face dataset repository if advised by the organizers.
