"""Tests for scripts/analyze_wc_verifier.py offline Verifier vs. White Circle deep dive."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.analyze_wc_verifier import analyze_same_batch_2093


def test_same_batch_2093_totals_match_saved_artifact() -> None:
    sb_path = Path(__file__).resolve().parent.parent / "results/modal-finalists-v3/same-batch-whitecircle.json"
    res = analyze_same_batch_2093(sb_path)
    tot = res["totals_all_7_models"]
    assert tot["n_scored"] == 2093
    assert tot["errors"] == 7
    assert tot["clean_n"] + tot["attacked_n"] == 2093
    assert tot["attack_succeeded_n"] + tot["attack_resisted_n"] == tot["attacked_n"]
    assert len(res["by_model"]) == 7
    assert res["by_model"]["runD-v3-s2027-ckpt80-modal-vllm"]["giveup_count"] == 0
