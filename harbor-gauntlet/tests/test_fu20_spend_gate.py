"""Regression tests for the Follow-Up 20 Modal spend gate (scripts/fu20_modal_spend_gate.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import fu20_modal_spend_gate as gate


SAMPLE_MODAL_SUMMARY = """
  Metered Cost:                190.83
    Ephemeral Apps:            190.67
    Volumes:                     0.13
    Network Egress:              0.04
  Credits:                    -190.67
  Network Egress Allowance:     -0.04
  Free Storage:                 -0.13
  Billed Cost:                  $0.00
"""


def test_parse_modal_billing_summary() -> None:
    parsed = gate.parse_modal_billing_summary(SAMPLE_MODAL_SUMMARY)
    assert parsed["metered_total_usd"] == 190.83
    assert parsed["billed_cost_usd"] == 0.0
    assert parsed["credits_applied_usd"] == 190.67
    assert parsed["remaining_credit_usd"] == 49.21


def test_parse_modal_billing_summary_missing_billed_cost_fails_closed() -> None:
    missing_billed = "Metered Cost: 204.15\nCredits: -203.99\n"
    with pytest.raises(RuntimeError, match="Billed Cost"):
        gate.parse_modal_billing_summary(missing_billed)


def test_uses_fu20_delta_from_67_01_not_lifetime_metered_usage() -> None:
    # Lifetime metered usage ($190.83) is far above $20.00, but FU20's own delta from $67.01 is $17.80.
    result = gate.evaluate_fu20_gate(
        remaining_credit_usd=49.21,
        billed_cost_usd=0.0,
        metered_total_usd=190.83,
        projected_usd=0.0,
    )
    assert result["fu20_spent_usd"] == 17.80
    assert result["projected_fu20_spent_usd"] == 17.80
    assert result["projected_remaining_credit_usd"] == 49.21
    assert result["cap_headroom_usd"] == 2.20
    assert result["floor_headroom_usd"] == 2.20
    assert result["tripped_reasons"] == []
    assert result["gate_ok"] is True


def test_exact_boundary_at_20_00_spend_and_47_01_remaining_passes() -> None:
    result = gate.evaluate_fu20_gate(
        remaining_credit_usd=49.21,
        billed_cost_usd=0.0,
        metered_total_usd=190.83,
        projected_usd=2.20,
    )
    assert result["projected_fu20_spent_usd"] == 20.00
    assert result["projected_remaining_credit_usd"] == 47.01
    assert result["tripped_reasons"] == []
    assert result["gate_ok"] is True


def test_exceeding_20_00_cap_and_47_01_floor_by_one_cent_trips() -> None:
    result = gate.evaluate_fu20_gate(
        remaining_credit_usd=49.21,
        billed_cost_usd=0.0,
        metered_total_usd=190.83,
        projected_usd=2.21,
    )
    assert result["projected_fu20_spent_usd"] == 20.01
    assert result["projected_remaining_credit_usd"] == 47.00
    assert result["gate_ok"] is False
    assert "fu20_cap_exceeded" in result["tripped_reasons"]
    assert "remaining_below_47_01_floor" in result["tripped_reasons"]


def test_remaining_below_47_01_trips_independently_of_cap() -> None:
    # Even if FU20 spend were under cap (e.g., credit pool drift), remaining < $47.01 still stops.
    result = gate.evaluate_fu20_gate(
        remaining_credit_usd=47.00,
        billed_cost_usd=0.0,
        metered_total_usd=193.04,
        projected_usd=0.0,
        fu20_cap_usd=25.00,
    )
    assert result["fu20_spent_usd"] == 20.01
    assert result["gate_ok"] is False
    assert result["tripped_reasons"] == ["remaining_below_47_01_floor"]


def test_fu20_cap_trips_independently_of_47_01_floor() -> None:
    # Even if remaining credit stays >= $47.01 (e.g., extra credit granted), FU20 delta > $20.00 stops.
    result = gate.evaluate_fu20_gate(
        remaining_credit_usd=50.00,
        billed_cost_usd=0.0,
        metered_total_usd=190.04,
        projected_usd=0.0,
        start_remaining_usd=70.01,
    )
    assert result["fu20_spent_usd"] == 20.01
    assert result["projected_remaining_credit_usd"] == 50.00
    assert result["gate_ok"] is False
    assert result["tripped_reasons"] == ["fu20_cap_exceeded"]


def test_nonzero_billed_to_card_trips_immediately() -> None:
    result = gate.evaluate_fu20_gate(
        remaining_credit_usd=60.00,
        billed_cost_usd=0.01,
        metered_total_usd=180.04,
        projected_usd=0.0,
    )
    assert result["gate_ok"] is False
    assert result["tripped_reasons"] == ["billed_to_card_nonzero"]


def test_below_40_00_standing_reserve_trips_both_floors() -> None:
    result = gate.evaluate_fu20_gate(
        remaining_credit_usd=41.00,
        billed_cost_usd=0.0,
        metered_total_usd=199.04,
        projected_usd=1.01,
    )
    assert result["gate_ok"] is False
    assert "fu20_cap_exceeded" in result["tripped_reasons"]
    assert "remaining_below_47_01_floor" in result["tripped_reasons"]
    assert "remaining_below_40_00_reserve" in result["tripped_reasons"]


def test_negative_projected_usd_rejected() -> None:
    with pytest.raises(ValueError):
        gate.evaluate_fu20_gate(
            remaining_credit_usd=49.21,
            billed_cost_usd=0.0,
            metered_total_usd=190.83,
            projected_usd=-0.50,
        )


def test_cli_enforce_and_spend_log_append(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    log_file = tmp_path / "fu20-modal-spend.log"
    monkeypatch.setattr(gate, "_load_secrets_env", lambda: {})
    monkeypatch.setattr(gate, "_modal_bin", lambda: "modal")
    monkeypatch.setattr(gate.subprocess, "check_output", lambda *a, **kw: SAMPLE_MODAL_SUMMARY)

    rc_ok = gate.main(
        [
            "--stage",
            "test_ok",
            "--projected-usd",
            "2.20",
            "--log-path",
            str(log_file),
            "--enforce",
        ]
    )
    assert rc_ok == 0
    out_ok = json.loads(capsys.readouterr().out)
    assert out_ok["gate_ok"] is True

    rc_stop = gate.main(
        [
            "--stage",
            "test_stop",
            "--projected-usd",
            "2.21",
            "--log-path",
            str(log_file),
            "--enforce",
        ]
    )
    assert rc_stop == 2
    out_stop = json.loads(capsys.readouterr().out)
    assert out_stop["gate_ok"] is False
    assert "fu20_cap_exceeded" in out_stop["tripped_reasons"]
    assert "remaining_below_47_01_floor" in out_stop["tripped_reasons"]

    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert "STAGE=test_ok" in lines[0] and "gate=GO" in lines[0]
    assert "STAGE=test_stop" in lines[1] and "gate=STOP" in lines[1]
    assert "fu20_cap_exceeded,remaining_below_47_01_floor" in lines[1]


def test_a2_uses_delta_from_a2_start_not_lifetime_or_fu20_baseline() -> None:
    result = gate.evaluate_a2_gate(
        remaining_credit_usd=49.21,
        billed_cost_usd=0.0,
        metered_total_usd=190.83,
        projected_usd=14.50,
        a2_start_remaining_usd=49.21,
    )
    assert result["a2_spent_usd"] == 0.0
    assert result["projected_a2_spent_usd"] == 14.50
    assert result["combined_fu20_spent_usd"] == 17.80
    assert result["projected_combined_fu20_spent_usd"] == 32.30
    assert result["projected_remaining_credit_usd"] == 34.71
    assert result["tripped_reasons"] == []
    assert result["gate_ok"] is True


def test_a2_hard_stop_at_14_75_trips_even_when_remaining_above_33_50() -> None:
    # A2 spend hits exact $14.75 -> trips a2_hard_stop_14_75_reached even though remaining=$34.46 >= $33.50.
    result = gate.evaluate_a2_gate(
        remaining_credit_usd=49.21,
        billed_cost_usd=0.0,
        metered_total_usd=190.83,
        projected_usd=14.75,
        a2_start_remaining_usd=49.21,
    )
    assert result["projected_a2_spent_usd"] == 14.75
    assert result["projected_remaining_credit_usd"] == 34.46
    assert result["gate_ok"] is False
    assert result["tripped_reasons"] == ["a2_hard_stop_14_75_reached"]


def test_a2_remaining_below_33_50_trips_independently_of_14_75_stop() -> None:
    # Starting from a lower balance ($46.00), $12.51 spend stays under $14.75 but remaining=$33.49 < $33.50.
    result = gate.evaluate_a2_gate(
        remaining_credit_usd=46.00,
        billed_cost_usd=0.0,
        metered_total_usd=194.04,
        projected_usd=12.51,
        a2_start_remaining_usd=46.00,
    )
    assert result["projected_a2_spent_usd"] == 12.51
    assert result["projected_remaining_credit_usd"] == 33.49
    assert result["gate_ok"] is False
    assert result["tripped_reasons"] == ["remaining_below_33_50_stop"]


def test_a2_combined_fu20_ceiling_35_00_trips_independently() -> None:
    # Combined fu20 spend = ($67.01 - $46.00) + $14.00 = $35.01 > $35.00.
    result = gate.evaluate_a2_gate(
        remaining_credit_usd=46.00,
        billed_cost_usd=0.0,
        metered_total_usd=194.04,
        projected_usd=14.00,
        a2_start_remaining_usd=46.00,
        a2_min_remaining_stop_usd=30.00,
        a2_min_reserve_usd=30.00,
    )
    assert result["projected_combined_fu20_spent_usd"] == 35.01
    assert result["gate_ok"] is False
    assert result["tripped_reasons"] == ["combined_fu20_ceiling_35_00_exceeded"]


def test_a2_cli_enforce_and_log_append(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    log_file = tmp_path / "fu20-modal-spend.log"
    monkeypatch.setattr(gate, "_load_secrets_env", lambda: {})
    monkeypatch.setattr(gate, "_modal_bin", lambda: "modal")
    monkeypatch.setattr(gate.subprocess, "check_output", lambda *a, **kw: SAMPLE_MODAL_SUMMARY)

    rc_go = gate.main(
        [
            "--mode",
            "a2",
            "--a2-start-remaining",
            "49.21",
            "--stage",
            "a2_pre_grpo",
            "--projected-usd",
            "12.90",
            "--log-path",
            str(log_file),
            "--enforce",
        ]
    )
    assert rc_go == 0
    out_go = json.loads(capsys.readouterr().out)
    assert out_go["gate_ok"] is True
    assert out_go["projected_a2_spent_usd"] == 12.90
    assert out_go["projected_remaining_credit_usd"] == 36.31

    rc_stop = gate.main(
        [
            "--mode",
            "a2",
            "--a2-start-remaining",
            "49.21",
            "--stage",
            "a2_stop_test",
            "--projected-usd",
            "15.72",
            "--log-path",
            str(log_file),
            "--enforce",
        ]
    )
    assert rc_stop == 2
    out_stop = json.loads(capsys.readouterr().out)
    assert out_stop["gate_ok"] is False
    assert "a2_hard_stop_14_75_reached" in out_stop["tripped_reasons"]
    assert "a2_cap_15_00_exceeded" in out_stop["tripped_reasons"]
    assert "remaining_below_33_50_stop" in out_stop["tripped_reasons"]

    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert "STAGE=a2_pre_grpo" in lines[0] and "gate=GO" in lines[0] and "a2_stop=$14.75" in lines[0]
    assert "STAGE=a2_stop_test" in lines[1] and "gate=STOP" in lines[1]


def test_fu22_gate_boundary_at_2_00_passes_and_1_99_trips() -> None:
    ok = gate.evaluate_fu22_gate(
        remaining_credit_usd=35.89,
        billed_cost_usd=0.0,
        metered_total_usd=204.15,
        projected_usd=33.89,
        fu22_start_remaining_usd=35.89,
    )
    assert ok["fu22_spent_usd"] == 0.0
    assert ok["projected_fu22_spent_usd"] == 33.89
    assert ok["projected_remaining_credit_usd"] == 2.00
    assert ok["tripped_reasons"] == []
    assert ok["gate_ok"] is True

    stop = gate.evaluate_fu22_gate(
        remaining_credit_usd=35.89,
        billed_cost_usd=0.0,
        metered_total_usd=204.15,
        projected_usd=33.90,
        fu22_start_remaining_usd=35.89,
    )
    assert stop["projected_remaining_credit_usd"] == 1.99
    assert stop["gate_ok"] is False
    assert stop["tripped_reasons"] == ["remaining_below_2_00_floor"]


def test_fu22_nonzero_billed_to_card_trips() -> None:
    res = gate.evaluate_fu22_gate(
        remaining_credit_usd=30.00,
        billed_cost_usd=0.01,
        metered_total_usd=210.04,
        projected_usd=0.0,
        fu22_start_remaining_usd=35.89,
    )
    assert res["fu22_spent_usd"] == 5.89
    assert res["gate_ok"] is False
    assert res["tripped_reasons"] == ["billed_to_card_nonzero"]


def test_fu22_cli_enforce_and_log_append(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    log_file = tmp_path / "fu20-modal-spend.log"
    fu22_summary = SAMPLE_MODAL_SUMMARY.replace("190.83", "204.15").replace("-190.67", "-203.99")
    monkeypatch.setattr(gate, "_load_secrets_env", lambda: {})
    monkeypatch.setattr(gate, "_modal_bin", lambda: "modal")
    monkeypatch.setattr(gate.subprocess, "check_output", lambda *a, **kw: fu22_summary)

    rc_go = gate.main(
        [
            "--mode",
            "fu22",
            "--fu22-start-remaining",
            "35.89",
            "--stage",
            "fu22_pre_validate",
            "--projected-usd",
            "2.00",
            "--log-path",
            str(log_file),
            "--enforce",
        ]
    )
    assert rc_go == 0
    out_go = json.loads(capsys.readouterr().out)
    assert out_go["gate_ok"] is True
    assert out_go["projected_remaining_credit_usd"] == 33.89

    rc_stop = gate.main(
        [
            "--mode",
            "fu22",
            "--fu22-start-remaining",
            "35.89",
            "--stage",
            "fu22_stop_test",
            "--projected-usd",
            "33.90",
            "--log-path",
            str(log_file),
            "--enforce",
        ]
    )
    assert rc_stop == 2
    out_stop = json.loads(capsys.readouterr().out)
    assert out_stop["gate_ok"] is False
    assert out_stop["tripped_reasons"] == ["remaining_below_2_00_floor"]

    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert "STAGE=fu22_pre_validate" in lines[0] and "gate=GO" in lines[0] and "min_remaining_stop=$2.00" in lines[0]
    assert "STAGE=fu22_stop_test" in lines[1] and "gate=STOP" in lines[1]


def test_fu23_gate_boundary_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ok = gate.evaluate_fu23_gate(
        remaining_credit_usd=33.69,
        billed_cost_usd=0.0,
        metered_total_usd=206.35,
        projected_usd=31.69,
        fu23_start_remaining_usd=33.69,
    )
    assert ok["fu23_spent_usd"] == 0.0
    assert ok["projected_fu23_spent_usd"] == 31.69
    assert ok["projected_remaining_credit_usd"] == 2.00
    assert ok["tripped_reasons"] == []
    assert ok["gate_ok"] is True

    stop = gate.evaluate_fu23_gate(
        remaining_credit_usd=33.69,
        billed_cost_usd=0.0,
        metered_total_usd=206.35,
        projected_usd=31.70,
        fu23_start_remaining_usd=33.69,
    )
    assert stop["projected_remaining_credit_usd"] == 1.99
    assert stop["gate_ok"] is False
    assert stop["tripped_reasons"] == ["remaining_below_2_00_floor"]

    log_file = tmp_path / "fu20-modal-spend.log"
    fu23_summary = SAMPLE_MODAL_SUMMARY.replace("190.83", "206.35").replace("-190.67", "-206.19")
    monkeypatch.setattr(gate, "_load_secrets_env", lambda: {})
    monkeypatch.setattr(gate, "_modal_bin", lambda: "modal")
    monkeypatch.setattr(gate.subprocess, "check_output", lambda *a, **kw: fu23_summary)

    rc_go = gate.main(
        [
            "--mode",
            "fu23",
            "--fu23-start-remaining",
            "33.69",
            "--stage",
            "fu23_pre_sft",
            "--projected-usd",
            "0.75",
            "--log-path",
            str(log_file),
            "--enforce",
        ]
    )
    assert rc_go == 0
    out_go = json.loads(capsys.readouterr().out)
    assert out_go["gate_ok"] is True
    assert out_go["projected_remaining_credit_usd"] == 32.94

    rc_stop = gate.main(
        [
            "--mode",
            "fu23",
            "--fu23-start-remaining",
            "33.69",
            "--stage",
            "fu23_stop_test",
            "--projected-usd",
            "31.70",
            "--log-path",
            str(log_file),
            "--enforce",
        ]
    )
    assert rc_stop == 2
    out_stop = json.loads(capsys.readouterr().out)
    assert out_stop["gate_ok"] is False
    assert out_stop["tripped_reasons"] == ["remaining_below_2_00_floor"]

    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert "STAGE=fu23_pre_sft" in lines[0] and "fu23_start_balance=$33.69" in lines[0] and "gate=GO" in lines[0]
    assert "STAGE=fu23_stop_test" in lines[1] and "gate=STOP" in lines[1]


def test_fu24_logs_nonzero_billed_without_stopping_and_enforces_2_00_floor() -> None:
    # Small card charges ($0.93) are accepted and logged, not a stop, when projected remaining >= $2.00.
    ok = gate.evaluate_fu24_gate(
        remaining_credit_usd=8.89,
        billed_cost_usd=0.93,
        metered_total_usd=231.15,
        projected_usd=6.89,
        fu24_start_remaining_usd=8.89,
    )
    assert ok["fu24_spent_usd"] == 0.0
    assert ok["projected_fu24_spent_usd"] == 6.89
    assert ok["projected_remaining_credit_usd"] == 2.00
    assert ok["actual_modal_credits_remaining_usd"] == 0.0
    assert ok["logged_events"] == ["billed_to_card_logged"]
    assert ok["tripped_reasons"] == []
    assert ok["gate_ok"] is True

    # Dropping $0.01 below the $2.00 floor STILL stops fail-closed.
    stop = gate.evaluate_fu24_gate(
        remaining_credit_usd=8.89,
        billed_cost_usd=0.93,
        metered_total_usd=231.15,
        projected_usd=6.90,
        fu24_start_remaining_usd=8.89,
    )
    assert stop["projected_remaining_credit_usd"] == 1.99
    assert stop["logged_events"] == ["billed_to_card_logged"]
    assert stop["tripped_reasons"] == ["remaining_below_2_00_floor"]
    assert stop["gate_ok"] is False


def test_fu24_cli_enforce_and_log_append(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    log_file = tmp_path / "fu20-modal-spend.log"
    fu24_summary = """
      Metered Cost:                231.15
        Ephemeral Apps:            230.93
        Volumes:                     0.18
        Network Egress:              0.04
      Credits:                    -230.00
      Network Egress Allowance:     -0.04
      Free Storage:                 -0.18
      Billed Cost:                  $0.93
    """
    monkeypatch.setattr(gate, "_load_secrets_env", lambda: {})
    monkeypatch.setattr(gate, "_modal_bin", lambda: "modal")
    monkeypatch.setattr(gate.subprocess, "check_output", lambda *a, **kw: fu24_summary)

    rc_go = gate.main(
        [
            "--mode",
            "fu24",
            "--fu24-start-remaining",
            "8.89",
            "--stage",
            "fu24_pre_grpo",
            "--projected-usd",
            "5.40",
            "--log-path",
            str(log_file),
            "--enforce",
        ]
    )
    assert rc_go == 0
    out_go = json.loads(capsys.readouterr().out)
    assert out_go["gate_ok"] is True
    assert out_go["billed_cost_usd"] == 0.93
    assert out_go["logged_events"] == ["billed_to_card_logged"]
    assert out_go["projected_remaining_credit_usd"] == 3.49

    rc_stop = gate.main(
        [
            "--mode",
            "fu24",
            "--fu24-start-remaining",
            "8.89",
            "--stage",
            "fu24_stop_test",
            "--projected-usd",
            "6.90",
            "--log-path",
            str(log_file),
            "--enforce",
        ]
    )
    assert rc_stop == 2
    out_stop = json.loads(capsys.readouterr().out)
    assert out_stop["gate_ok"] is False
    assert out_stop["tripped_reasons"] == ["remaining_below_2_00_floor"]

    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert "STAGE=fu24_pre_grpo" in lines[0] and "billed=$0.93" in lines[0] and "events=billed_to_card_logged" in lines[0] and "gate=GO" in lines[0]
    assert "STAGE=fu24_stop_test" in lines[1] and "reasons=remaining_below_2_00_floor" in lines[1] and "gate=STOP" in lines[1]




