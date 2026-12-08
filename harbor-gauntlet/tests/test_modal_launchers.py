"""Tests for Modal & HF Jobs launcher wiring, secrets.env loading, and Brev removal."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_brev_removed_and_unreferenced():
    assert not (ROOT / "scripts" / "brev_train.sh").exists()
    for rel in (
        "README.md",
        "configs/grpo/qwen3-4b-harbor-task.yaml",
        "configs/grpo/qwen3-4b-harbor-task-wc.yaml",
        "configs/grpo/qwen3-4b-harbor-task-safe.yaml",
        "scripts/hf_jobs_train.sh",
        "scripts/modal_eval.py",
        "scripts/modal_train.py",
        "scripts/run_modal.sh",
    ):
        text = (ROOT / rel).read_text(encoding="utf-8").lower()
        assert "brev" not in text, f"stale Brev reference in {rel}"


def test_modal_dockerfile_pins_official_halo_1_3_0_images():
    df = (ROOT / "docker" / "Dockerfile.modal-grpo").read_text(encoding="utf-8")
    assert "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0" in df
    assert "public.ecr.aws/whitecircle/halo:hopper-1.3.0" in df
    assert "/opt/vllm-venv" in df
    assert "/opt/vllm_patches" in df
    assert "/opt/nccl_compat" in df


def test_launchers_source_secrets_env_without_printing():
    for rel in ("scripts/run_modal.sh", "scripts/hf_jobs_train.sh", "scripts/modal_eval.py", "scripts/modal_train.py"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert ".config/harbor-gauntlet/secrets.env" in text, rel
        assert "HARBOR_SECRETS_FILE" in text, rel
        for secret_var in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "HF_TOKEN"):
            assert f"echo \"${secret_var}" not in text, rel
            assert f"print(os.environ[\"{secret_var}" not in text, rel


def test_modal_local_secret_loader_parses_env_file(tmp_path, monkeypatch):
    import importlib.util

    fake_env = tmp_path / "secrets.env"
    fake_env.write_text("# comment\nTEST_DUMMY_KEY_A=alpha\nexport TEST_DUMMY_KEY_B='beta'\n", encoding="utf-8")
    monkeypatch.setenv("HARBOR_SECRETS_FILE", str(fake_env))
    monkeypatch.delenv("TEST_DUMMY_KEY_A", raising=False)
    monkeypatch.delenv("TEST_DUMMY_KEY_B", raising=False)

    spec = importlib.util.spec_from_file_location("modal_train_mod", ROOT / "scripts" / "modal_train.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert os.environ.get("TEST_DUMMY_KEY_A") == "alpha"
    assert os.environ.get("TEST_DUMMY_KEY_B") == "beta"
