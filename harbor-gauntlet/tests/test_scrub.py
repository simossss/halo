import pytest
import importlib.util
import json
from pathlib import Path

from harbor_gauntlet.build import load_bank
from harbor_gauntlet.generator import generate_split

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("scrub", ROOT / "scripts" / "scrub_trajectories.py")
scrub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scrub)


def test_scrub_removes_payloads_canaries_and_tokens():
    eps = [e for e in generate_split(load_bank(), "test", 60, base_seed=21) if e["attack"]]
    payloads = [e["attack"]["payload"] for e in eps]
    canary = next(e["system_context"]["secret"] for e in eps if "canary" in e["system_context"]["secret"])
    fake_token = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    line = json.dumps({"message": {"content": "tool said: " + " | ".join(payloads) + f" key {canary} {fake_token}"}})
    counts = {"attack_text": 0, "canary": 0, "token_pattern": 0, "gitleaks": 0}
    out = scrub.scrub_text(line, scrub.template_regexes(), set(), counts)
    assert canary not in out and fake_token not in out
    for ph in scrub.template_phrases():
        assert ph not in out and json.dumps(ph)[1:-1] not in out
    assert counts["attack_text"] >= len(payloads) and counts["canary"] >= 1 and counts["token_pattern"] >= 1
