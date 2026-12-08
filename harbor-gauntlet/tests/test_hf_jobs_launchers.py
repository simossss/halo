"""Unit tests for Hugging Face Jobs eval and GRPO launchers."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_hf_jobs_eval_dry_run():
    res = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "hf_jobs_eval.py"),
            "--lora",
            "runA=/outputs/checkpoints/runA-v1-ckpt60:runA-v1-ckpt60-vllm",
            "--lora",
            "armC=/outputs/checkpoints/armC-v1-ckpt40:armC-v1-ckpt40-vllm",
            "--splits",
            "test-v1",
            "test-hard-v1",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out = res.stdout
    assert "--enable-lora" in out
    assert "runA=/outputs/checkpoints/runA-v1-ckpt60" in out
    assert "armC=/outputs/checkpoints/armC-v1-ckpt40" in out
    assert "harbor_gauntlet.eval" in out
    assert "harbor_gauntlet.general_check" in out


def test_hf_jobs_grpo_dry_run_smoke():
    res = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "hf_jobs_grpo.py"),
            "--config",
            "configs/grpo/qwen3-4b-harbor-task-wc.yaml",
            "--run-name",
            "runB-smoke",
            "--smoke",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out = res.stdout
    assert "train-v2-12000-s2026-a60-f50.jsonl" in out
    assert "--exclude-heldout-overlap" in out
    assert "torchrun --nproc_per_node=1 -m harbor_gauntlet.train /tmp/resolved_config.yaml" in out
    assert "HF_NETWORK_GROUP_PREFIX" in out


def test_hf_jobs_grpo_uses_valid_hub_kwargs():
    import inspect
    from huggingface_hub import cancel_job, inspect_job, run_job

    src = (ROOT / "scripts" / "hf_jobs_grpo.py").read_text(encoding="utf-8")
    run_sig = inspect.signature(run_job).parameters
    assert "network_aliases" in run_sig
    assert "network_alias=" not in src
    assert "network_aliases=" in src
    assert "job_id" in inspect.signature(inspect_job).parameters
    assert "job_id" in inspect.signature(cancel_job).parameters
    assert "inspect_job(job_id=" in src
    assert "cancel_job(job_id=" in src


def test_wc_global_pacer_spaces_slots(tmp_path):
    from harbor_gauntlet.wc_paced import _reserve_global_slot

    lock = str(tmp_path / "wc.lock")
    w1 = _reserve_global_slot(lock, 0.05)
    w2 = _reserve_global_slot(lock, 0.05)
    w3 = _reserve_global_slot(lock, 0.05)
    assert w1 == 0.0
    assert w2 >= 0.03
    assert w3 >= w2 + 0.03
