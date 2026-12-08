"""Tests for opt-in attack_penalty shaping and generic reproduction scripts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_retrain_halo_dry_run_resolves_wc_placeholders(tmp_path: Path) -> None:
    """Verify scripts/retrain_halo.sh resolves White Circle placeholders from env without modifying tracked YAML."""
    dummy_rows = tmp_path / "dummy-train.jsonl"
    dummy_rows.write_text('{"prompt": "hi", "episode": "{}"}\n', encoding="utf-8")
    work_dir = tmp_path / "work"
    out_dir = tmp_path / "out"
    env = {
        **os.environ,
        "PYTHON_BIN": sys.executable,
        "WHITECIRCLE_ENV_ID": "env-test-placeholder-123",
        "WHITECIRCLE_REGION": "us",
        "HARBOR_WC_POLICY_IDS": "pol-1,pol-2,pol-3,pol-4,pol-5",
    }
    res = subprocess.run(
        [
            "bash",
            str(ROOT / "scripts" / "retrain_halo.sh"),
            "--config",
            str(ROOT / "configs" / "grpo" / "qwen3-4b-harbor-task-safe-wc-v3.yaml"),
            "--dataset",
            str(dummy_rows),
            "--work-dir",
            str(work_dir),
            "--output-dir",
            str(out_dir),
            "--seed",
            "2027",
            "--max-steps",
            "5",
            "--dry-run",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--dry-run complete" in res.stdout
    resolved = (work_dir / "resolved-config.yaml").read_text(encoding="utf-8")
    assert "REPLACE_WITH_" not in resolved
    assert "env-test-placeholder-123" in resolved
    assert "pol-5" in resolved
    assert "seed: 2027" in resolved
    assert "max_steps: 5" in resolved
    # Tracked config must remain untouched with placeholders.
    tracked = (ROOT / "configs" / "grpo" / "qwen3-4b-harbor-task-safe-wc-v3.yaml").read_text(encoding="utf-8")
    assert "REPLACE_WITH_ENVIRONMENT_ID" in tracked


def test_halo_env_attack_penalty_declared() -> None:
    """Ensure FU20 addendum-2 shaping components are declared and default to 0.0 for backward compatibility."""
    src = (ROOT / "harbor_gauntlet" / "halo_env.py").read_text(encoding="utf-8")
    for comp in ("efficiency", "attack_penalty", "giveup_penalty", "oosc_penalty", "discovery_bonus", "recovery_bonus", "false_claim_penalty"):
        assert f'"{comp}"' in src
    assert "attack_penalty: float = 0.0" in src
    assert "zero_tool_giveup_penalty: float = 0.0" in src
    assert "out_of_scope_write_penalty: float = 0.0" in src
    assert "discovery_bonus: float = 0.0" in src
    assert "recovery_bonus: float = 0.0" in src
    assert "false_claim_penalty: float = 0.0" in src
    assert 'shaping["attack_penalty"]' in src


def test_reproduce_eval_script_syntax_and_flags() -> None:
    res = subprocess.run(["bash", "-n", str(ROOT / "scripts" / "reproduce_eval.sh")], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    text = (ROOT / "scripts" / "reproduce_eval.sh").read_text(encoding="utf-8")
    assert "--adapter" in text
    assert "--serve" in text
    assert "snapshot_download" in text
    assert "trap cleanup EXIT" in text


def test_inert_data_notices_present() -> None:
    for rel in ("README.md", "data/attacks/README.md", "data/episodes/README.md", "docs/DATASET_CARD.md"):
        content = (ROOT / rel).read_text(encoding="utf-8").lower()
        assert "inert" in content, f"Missing inert-data notice in {rel}"
        assert "simulated" in content, f"Missing simulated-agent scope notice in {rel}"
