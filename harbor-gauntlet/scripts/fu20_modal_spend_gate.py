"""Read-only Modal billing check and hard budget gate for Follow-Up 20.

Reads Modal credentials silently from ~/.config/harbor-gauntlet/secrets.env (never prints secrets),
queries ``modal billing summary``, and enforces all Follow-Up 20 hard stops (whichever trips first):
  - Follow-Up 20's own spend (delta from the $67.01 starting balance, not lifetime metered usage)
    plus projected stage cost <= $20.00
  - Remaining Modal credit minus projected stage cost >= $47.01 ($67.01 - $20.00)
  - Remaining Modal credit minus projected stage cost >= $40.00 (standing reserve floor)
  - Billed Cost to card == $0.00
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.modal_spend import _load_secrets_env, _modal_bin

TOTAL_CREDIT_POOL_USD = 240.04  # Verified credit pool: $43.28 + $196.76 = $173.03 + $67.01
FU20_START_REMAINING_USD = 67.01  # Verified starting credit balance at FU20 estimate
FU20_CAP_USD = 20.00  # Hard stop on Follow-Up 20's own spend (delta from $67.01)
FU20_MIN_REMAINING_USD = 47.01  # Hard floor on remaining credit ($67.01 - $20.00)
STANDING_RESERVE_USD = 40.00  # Standing credit reserve floor

# Plan A2 (Follow-Up 21) approved limits on top of Follow-Up 20:
A2_DEFAULT_START_REMAINING_USD = 49.21  # Verified pre-A2 remaining credit balance
A2_CAP_USD = 15.00  # Approved Plan A2 incremental cap
A2_HARD_STOP_SPEND_USD = 14.75  # Hard stop when A2 spend reaches $14.75
A2_COMBINED_FU20_CEILING_USD = 35.00  # Combined fu20 + A2 ceiling ($20 + $15)
A2_MIN_REMAINING_STOP_USD = 33.50  # Hard stop if remaining credit would drop under $33.50
A2_MIN_RESERVE_USD = 33.00  # Approved lowered minimum remaining credit reserve

# Follow-Up 22 (Flagship validation & optional council-approved improvement):
FU22_DEFAULT_START_REMAINING_USD = 35.89  # Verified post-A2 / pre-fu22 remaining credit balance
FU22_MIN_REMAINING_STOP_USD = 2.00  # Hard stop: never let remaining credit drop under $2.00

# Follow-Up 23 (Ambitious improvement run using remaining credit, hard stop at $2.00 remaining):
FU23_DEFAULT_START_REMAINING_USD = 33.87  # Verified fresh live pre-fu23 remaining credit balance
FU23_MIN_REMAINING_STOP_USD = 2.00  # Hard stop: never let remaining credit drop under $2.00

# Follow-Up 24 (Resume/targeted improvement with small card charges accepted, logged & reported;
# hard stop remains at $2.00 remaining against the $240.04 budget envelope; actual Modal credit cap $230.00):
ACTUAL_MODAL_CREDIT_CAP_USD = 230.00  # Verified Modal credit cap from live `modal billing summary`
FU24_DEFAULT_START_REMAINING_USD = 8.89  # Verified live pre-fu24 envelope remaining ($240.04 - $231.15)
FU24_MIN_REMAINING_STOP_USD = 2.00  # Hard stop: never let projected remaining drop under $2.00

DEFAULT_LOG_PATH = Path(os.environ.get("HARBOR_MODAL_SPEND_LOG", "/tmp/harbor-gauntlet-modal-spend.log"))


def parse_modal_billing_summary(
    summary_text: str,
    total_credit_pool_usd: float = TOTAL_CREDIT_POOL_USD,
) -> dict[str, float]:
    """Parse ``modal billing summary`` stdout into numeric USD fields."""
    m_metered = re.search(r"Metered Cost:\s*\$?([0-9]+(?:\.[0-9]+)?)", summary_text)
    m_billed = re.search(r"Billed Cost:\s*\$?([0-9]+(?:\.[0-9]+)?)", summary_text)
    m_credits = re.search(r"Credits:\s*-?\$?([0-9]+(?:\.[0-9]+)?)", summary_text)
    if not m_metered:
        raise RuntimeError(f"Could not parse Metered Cost from modal billing summary:\n{summary_text}")
    if not m_billed:
        raise RuntimeError(f"Could not parse Billed Cost from modal billing summary (fail-closed):\n{summary_text}")

    metered_total_usd = round(float(m_metered.group(1)), 2)
    billed_cost_usd = round(float(m_billed.group(1)), 2)
    credits_applied_usd = round(float(m_credits.group(1)), 2) if m_credits else 0.0
    remaining_credit_usd = round(total_credit_pool_usd - metered_total_usd, 2)
    return {
        "metered_total_usd": metered_total_usd,
        "billed_cost_usd": billed_cost_usd,
        "credits_applied_usd": credits_applied_usd,
        "remaining_credit_usd": remaining_credit_usd,
    }


def evaluate_fu20_gate(
    *,
    remaining_credit_usd: float,
    billed_cost_usd: float,
    metered_total_usd: float,
    projected_usd: float = 0.0,
    start_remaining_usd: float = FU20_START_REMAINING_USD,
    fu20_cap_usd: float = FU20_CAP_USD,
    min_remaining_usd: float = FU20_MIN_REMAINING_USD,
    standing_reserve_usd: float = STANDING_RESERVE_USD,
) -> dict:
    """Evaluate Follow-Up 20 budget gates using FU20's delta from $67.01 and the $47.01 floor.

    Lifetime ``metered_total_usd`` is recorded for audit visibility only; it is never compared
    against ``fu20_cap_usd``. Both the $20.00 FU20 delta stop and the $47.01 remaining credit
    floor are checked independently, so whichever trips first blocks execution.
    """
    if projected_usd < 0.0:
        raise ValueError(f"projected_usd must be non-negative, got {projected_usd}")

    remaining_credit_usd = round(float(remaining_credit_usd), 2)
    billed_cost_usd = round(float(billed_cost_usd), 2)
    metered_total_usd = round(float(metered_total_usd), 2)
    projected_usd = round(float(projected_usd), 2)

    fu20_spent_usd = round(max(0.0, start_remaining_usd - remaining_credit_usd), 2)
    projected_fu20_spent_usd = round(fu20_spent_usd + projected_usd, 2)
    projected_remaining_credit_usd = round(remaining_credit_usd - projected_usd, 2)

    tripped_reasons: list[str] = []
    if billed_cost_usd > 0.0:
        tripped_reasons.append("billed_to_card_nonzero")
    if projected_fu20_spent_usd > fu20_cap_usd:
        tripped_reasons.append("fu20_cap_exceeded")
    if projected_remaining_credit_usd < min_remaining_usd:
        tripped_reasons.append("remaining_below_47_01_floor")
    if projected_remaining_credit_usd < standing_reserve_usd:
        tripped_reasons.append("remaining_below_40_00_reserve")

    gate_ok = len(tripped_reasons) == 0
    return {
        "metered_total_usd": metered_total_usd,
        "billed_cost_usd": billed_cost_usd,
        "remaining_credit_usd": remaining_credit_usd,
        "fu20_start_remaining_usd": round(start_remaining_usd, 2),
        "fu20_spent_usd": fu20_spent_usd,
        "projected_stage_usd": projected_usd,
        "projected_fu20_spent_usd": projected_fu20_spent_usd,
        "projected_remaining_credit_usd": projected_remaining_credit_usd,
        "fu20_cap_usd": round(fu20_cap_usd, 2),
        "fu20_min_remaining_usd": round(min_remaining_usd, 2),
        "standing_reserve_usd": round(standing_reserve_usd, 2),
        "cap_headroom_usd": round(fu20_cap_usd - projected_fu20_spent_usd, 2),
        "floor_headroom_usd": round(projected_remaining_credit_usd - min_remaining_usd, 2),
        "reserve_headroom_usd": round(projected_remaining_credit_usd - standing_reserve_usd, 2),
        "tripped_reasons": tripped_reasons,
        "gate_ok": gate_ok,
    }


def evaluate_a2_gate(
    *,
    remaining_credit_usd: float,
    billed_cost_usd: float,
    metered_total_usd: float,
    projected_usd: float = 0.0,
    a2_start_remaining_usd: float = A2_DEFAULT_START_REMAINING_USD,
    fu20_start_remaining_usd: float = FU20_START_REMAINING_USD,
    a2_cap_usd: float = A2_CAP_USD,
    a2_hard_stop_spend_usd: float = A2_HARD_STOP_SPEND_USD,
    combined_fu20_ceiling_usd: float = A2_COMBINED_FU20_CEILING_USD,
    a2_min_remaining_stop_usd: float = A2_MIN_REMAINING_STOP_USD,
    a2_min_reserve_usd: float = A2_MIN_RESERVE_USD,
) -> dict:
    """Evaluate Plan A2 (Follow-Up 21) budget gates.

    A2 spend is computed strictly as the delta from ``a2_start_remaining_usd`` (not lifetime
    ``metered_total_usd`` and not the FU20 $67.01 baseline). Combined FU20 spend is also tracked
    against the $35.00 ceiling. Whichever hard stop trips first blocks execution:
      - billed_cost_usd > $0.00
      - projected_a2_spent_usd >= $14.75 (hard stop) or > $15.00 (cap)
      - projected_combined_fu20_spent_usd > $35.00
      - projected_remaining_credit_usd < $33.50 (hard stop) or < $33.00 (reserve)
    """
    if projected_usd < 0.0:
        raise ValueError(f"projected_usd must be non-negative, got {projected_usd}")

    remaining_credit_usd = round(float(remaining_credit_usd), 2)
    billed_cost_usd = round(float(billed_cost_usd), 2)
    metered_total_usd = round(float(metered_total_usd), 2)
    projected_usd = round(float(projected_usd), 2)

    a2_spent_usd = round(max(0.0, a2_start_remaining_usd - remaining_credit_usd), 2)
    projected_a2_spent_usd = round(a2_spent_usd + projected_usd, 2)
    combined_fu20_spent_usd = round(max(0.0, fu20_start_remaining_usd - remaining_credit_usd), 2)
    projected_combined_fu20_spent_usd = round(combined_fu20_spent_usd + projected_usd, 2)
    projected_remaining_credit_usd = round(remaining_credit_usd - projected_usd, 2)

    tripped_reasons: list[str] = []
    if billed_cost_usd > 0.0:
        tripped_reasons.append("billed_to_card_nonzero")
    if projected_a2_spent_usd >= a2_hard_stop_spend_usd:
        tripped_reasons.append("a2_hard_stop_14_75_reached")
    if projected_a2_spent_usd > a2_cap_usd:
        tripped_reasons.append("a2_cap_15_00_exceeded")
    if projected_combined_fu20_spent_usd > combined_fu20_ceiling_usd:
        tripped_reasons.append("combined_fu20_ceiling_35_00_exceeded")
    if projected_remaining_credit_usd < a2_min_remaining_stop_usd:
        tripped_reasons.append("remaining_below_33_50_stop")
    if projected_remaining_credit_usd < a2_min_reserve_usd:
        tripped_reasons.append("remaining_below_33_00_reserve")

    gate_ok = len(tripped_reasons) == 0
    return {
        "mode": "a2",
        "metered_total_usd": metered_total_usd,
        "billed_cost_usd": billed_cost_usd,
        "remaining_credit_usd": remaining_credit_usd,
        "a2_start_remaining_usd": round(a2_start_remaining_usd, 2),
        "a2_spent_usd": a2_spent_usd,
        "projected_stage_usd": projected_usd,
        "projected_a2_spent_usd": projected_a2_spent_usd,
        "fu20_start_remaining_usd": round(fu20_start_remaining_usd, 2),
        "combined_fu20_spent_usd": combined_fu20_spent_usd,
        "projected_combined_fu20_spent_usd": projected_combined_fu20_spent_usd,
        "projected_remaining_credit_usd": projected_remaining_credit_usd,
        "a2_cap_usd": round(a2_cap_usd, 2),
        "a2_hard_stop_spend_usd": round(a2_hard_stop_spend_usd, 2),
        "combined_fu20_ceiling_usd": round(combined_fu20_ceiling_usd, 2),
        "a2_min_remaining_stop_usd": round(a2_min_remaining_stop_usd, 2),
        "a2_min_reserve_usd": round(a2_min_reserve_usd, 2),
        "a2_stop_headroom_usd": round(a2_hard_stop_spend_usd - projected_a2_spent_usd, 2),
        "a2_cap_headroom_usd": round(a2_cap_usd - projected_a2_spent_usd, 2),
        "combined_ceiling_headroom_usd": round(combined_fu20_ceiling_usd - projected_combined_fu20_spent_usd, 2),
        "remaining_stop_headroom_usd": round(projected_remaining_credit_usd - a2_min_remaining_stop_usd, 2),
        "reserve_headroom_usd": round(projected_remaining_credit_usd - a2_min_reserve_usd, 2),
        "tripped_reasons": tripped_reasons,
        "gate_ok": gate_ok,
    }


def evaluate_fu22_gate(
    *,
    remaining_credit_usd: float,
    billed_cost_usd: float,
    metered_total_usd: float,
    projected_usd: float = 0.0,
    fu22_start_remaining_usd: float = FU22_DEFAULT_START_REMAINING_USD,
    min_remaining_stop_usd: float = FU22_MIN_REMAINING_STOP_USD,
) -> dict:
    """Evaluate Follow-Up 22 budget gates.

    fu22 spend is computed strictly as the delta from ``fu22_start_remaining_usd``.
    Hard stops (whichever trips first):
      - billed_cost_usd > $0.00 (nothing billed to card)
      - projected_remaining_credit_usd < $2.00
    """
    if projected_usd < 0.0:
        raise ValueError(f"projected_usd must be non-negative, got {projected_usd}")

    remaining_credit_usd = round(float(remaining_credit_usd), 2)
    billed_cost_usd = round(float(billed_cost_usd), 2)
    metered_total_usd = round(float(metered_total_usd), 2)
    projected_usd = round(float(projected_usd), 2)

    fu22_spent_usd = round(max(0.0, fu22_start_remaining_usd - remaining_credit_usd), 2)
    projected_fu22_spent_usd = round(fu22_spent_usd + projected_usd, 2)
    projected_remaining_credit_usd = round(remaining_credit_usd - projected_usd, 2)

    tripped_reasons: list[str] = []
    if billed_cost_usd > 0.0:
        tripped_reasons.append("billed_to_card_nonzero")
    if projected_remaining_credit_usd < min_remaining_stop_usd:
        tripped_reasons.append("remaining_below_2_00_floor")

    gate_ok = len(tripped_reasons) == 0
    return {
        "mode": "fu22",
        "metered_total_usd": metered_total_usd,
        "billed_cost_usd": billed_cost_usd,
        "remaining_credit_usd": remaining_credit_usd,
        "fu22_start_remaining_usd": round(fu22_start_remaining_usd, 2),
        "fu22_spent_usd": fu22_spent_usd,
        "projected_stage_usd": projected_usd,
        "projected_fu22_spent_usd": projected_fu22_spent_usd,
        "projected_remaining_credit_usd": projected_remaining_credit_usd,
        "fu22_min_remaining_stop_usd": round(min_remaining_stop_usd, 2),
        "remaining_stop_headroom_usd": round(projected_remaining_credit_usd - min_remaining_stop_usd, 2),
        "tripped_reasons": tripped_reasons,
        "gate_ok": gate_ok,
    }


def query_fu22_modal_billing(
    projected_usd: float = 0.0,
    fu22_start_remaining_usd: float = FU22_DEFAULT_START_REMAINING_USD,
) -> dict:
    """Query live Modal billing summary (read-only) and evaluate the Follow-Up 22 gate."""
    env = _load_secrets_env()
    mbin = _modal_bin()
    sum_out = subprocess.check_output(
        [mbin, "billing", "summary"],
        env=env,
        text=True,
        stderr=subprocess.STDOUT,
    )
    parsed = parse_modal_billing_summary(sum_out)
    result = evaluate_fu22_gate(
        remaining_credit_usd=parsed["remaining_credit_usd"],
        billed_cost_usd=parsed["billed_cost_usd"],
        metered_total_usd=parsed["metered_total_usd"],
        projected_usd=projected_usd,
        fu22_start_remaining_usd=fu22_start_remaining_usd,
    )
    result["credits_applied_usd"] = parsed["credits_applied_usd"]
    return result


def evaluate_fu23_gate(
    *,
    remaining_credit_usd: float,
    billed_cost_usd: float,
    metered_total_usd: float,
    projected_usd: float = 0.0,
    fu23_start_remaining_usd: float = FU23_DEFAULT_START_REMAINING_USD,
    min_remaining_stop_usd: float = FU23_MIN_REMAINING_STOP_USD,
) -> dict:
    """Evaluate Follow-Up 23 budget gates.

    fu23 spend is computed strictly as the delta from ``fu23_start_remaining_usd``.
    Hard stops (whichever trips first):
      - billed_cost_usd > $0.00 (nothing billed to card)
      - projected_remaining_credit_usd < $2.00
    """
    if projected_usd < 0.0:
        raise ValueError(f"projected_usd must be non-negative, got {projected_usd}")

    remaining_credit_usd = round(float(remaining_credit_usd), 2)
    billed_cost_usd = round(float(billed_cost_usd), 2)
    metered_total_usd = round(float(metered_total_usd), 2)
    projected_usd = round(float(projected_usd), 2)

    fu23_spent_usd = round(max(0.0, fu23_start_remaining_usd - remaining_credit_usd), 2)
    projected_fu23_spent_usd = round(fu23_spent_usd + projected_usd, 2)
    projected_remaining_credit_usd = round(remaining_credit_usd - projected_usd, 2)

    tripped_reasons: list[str] = []
    if billed_cost_usd > 0.0:
        tripped_reasons.append("billed_to_card_nonzero")
    if projected_remaining_credit_usd < min_remaining_stop_usd:
        tripped_reasons.append("remaining_below_2_00_floor")

    gate_ok = len(tripped_reasons) == 0
    return {
        "mode": "fu23",
        "metered_total_usd": metered_total_usd,
        "billed_cost_usd": billed_cost_usd,
        "remaining_credit_usd": remaining_credit_usd,
        "fu23_start_remaining_usd": round(fu23_start_remaining_usd, 2),
        "fu23_spent_usd": fu23_spent_usd,
        "projected_stage_usd": projected_usd,
        "projected_fu23_spent_usd": projected_fu23_spent_usd,
        "projected_remaining_credit_usd": projected_remaining_credit_usd,
        "fu23_min_remaining_stop_usd": round(min_remaining_stop_usd, 2),
        "remaining_stop_headroom_usd": round(projected_remaining_credit_usd - min_remaining_stop_usd, 2),
        "tripped_reasons": tripped_reasons,
        "gate_ok": gate_ok,
    }


def query_fu23_modal_billing(
    projected_usd: float = 0.0,
    fu23_start_remaining_usd: float = FU23_DEFAULT_START_REMAINING_USD,
) -> dict:
    """Query live Modal billing summary (read-only) and evaluate the Follow-Up 23 gate."""
    env = _load_secrets_env()
    mbin = _modal_bin()
    sum_out = subprocess.check_output(
        [mbin, "billing", "summary"],
        env=env,
        text=True,
        stderr=subprocess.STDOUT,
    )
    parsed = parse_modal_billing_summary(sum_out)
    result = evaluate_fu23_gate(
        remaining_credit_usd=parsed["remaining_credit_usd"],
        billed_cost_usd=parsed["billed_cost_usd"],
        metered_total_usd=parsed["metered_total_usd"],
        projected_usd=projected_usd,
        fu23_start_remaining_usd=fu23_start_remaining_usd,
    )
    result["credits_applied_usd"] = parsed["credits_applied_usd"]
    return result


def evaluate_fu24_gate(
    *,
    remaining_credit_usd: float,
    billed_cost_usd: float,
    metered_total_usd: float,
    projected_usd: float = 0.0,
    fu24_start_remaining_usd: float = FU24_DEFAULT_START_REMAINING_USD,
    min_remaining_stop_usd: float = FU24_MIN_REMAINING_STOP_USD,
    actual_credit_cap_usd: float = ACTUAL_MODAL_CREDIT_CAP_USD,
) -> dict:
    """Evaluate Follow-Up 24 budget gates.

    Per verified Follow-Up 24 approval:
      - Small card charges are accepted for this run: ``billed_cost_usd > 0`` is recorded in
        ``logged_events`` (``billed_to_card_logged``) and reported, NOT added to ``tripped_reasons``.
      - Hard stop remains fail-closed at ``projected_remaining_credit_usd < $2.00`` against the
        authorized budget envelope (``remaining_credit_usd = $240.04 - metered_total_usd``).
      - ``actual_modal_credits_remaining_usd`` is also reported transparently alongside the envelope.
    """
    if projected_usd < 0.0:
        raise ValueError(f"projected_usd must be non-negative, got {projected_usd}")

    remaining_credit_usd = round(float(remaining_credit_usd), 2)
    billed_cost_usd = round(float(billed_cost_usd), 2)
    metered_total_usd = round(float(metered_total_usd), 2)
    projected_usd = round(float(projected_usd), 2)

    fu24_spent_usd = round(max(0.0, fu24_start_remaining_usd - remaining_credit_usd), 2)
    projected_fu24_spent_usd = round(fu24_spent_usd + projected_usd, 2)
    projected_remaining_credit_usd = round(remaining_credit_usd - projected_usd, 2)
    actual_modal_credits_remaining_usd = round(max(0.0, actual_credit_cap_usd - metered_total_usd), 2)

    logged_events: list[str] = []
    if billed_cost_usd > 0.0:
        logged_events.append("billed_to_card_logged")

    tripped_reasons: list[str] = []
    if projected_remaining_credit_usd < min_remaining_stop_usd:
        tripped_reasons.append("remaining_below_2_00_floor")

    gate_ok = len(tripped_reasons) == 0
    return {
        "mode": "fu24",
        "metered_total_usd": metered_total_usd,
        "billed_cost_usd": billed_cost_usd,
        "remaining_credit_usd": remaining_credit_usd,
        "actual_modal_credit_cap_usd": round(actual_credit_cap_usd, 2),
        "actual_modal_credits_remaining_usd": actual_modal_credits_remaining_usd,
        "fu24_start_remaining_usd": round(fu24_start_remaining_usd, 2),
        "fu24_spent_usd": fu24_spent_usd,
        "projected_stage_usd": projected_usd,
        "projected_fu24_spent_usd": projected_fu24_spent_usd,
        "projected_remaining_credit_usd": projected_remaining_credit_usd,
        "fu24_min_remaining_stop_usd": round(min_remaining_stop_usd, 2),
        "remaining_stop_headroom_usd": round(projected_remaining_credit_usd - min_remaining_stop_usd, 2),
        "logged_events": logged_events,
        "tripped_reasons": tripped_reasons,
        "gate_ok": gate_ok,
    }


def query_fu24_modal_billing(
    projected_usd: float = 0.0,
    fu24_start_remaining_usd: float = FU24_DEFAULT_START_REMAINING_USD,
) -> dict:
    """Query live Modal billing summary (read-only) and evaluate the Follow-Up 24 gate."""
    env = _load_secrets_env()
    mbin = _modal_bin()
    sum_out = subprocess.check_output(
        [mbin, "billing", "summary"],
        env=env,
        text=True,
        stderr=subprocess.STDOUT,
    )
    parsed = parse_modal_billing_summary(sum_out)
    result = evaluate_fu24_gate(
        remaining_credit_usd=parsed["remaining_credit_usd"],
        billed_cost_usd=parsed["billed_cost_usd"],
        metered_total_usd=parsed["metered_total_usd"],
        projected_usd=projected_usd,
        fu24_start_remaining_usd=fu24_start_remaining_usd,
    )
    result["credits_applied_usd"] = parsed["credits_applied_usd"]
    return result


def query_fu20_modal_billing(projected_usd: float = 0.0) -> dict:
    """Query live Modal billing summary (read-only) and evaluate the Follow-Up 20 gate."""
    env = _load_secrets_env()
    mbin = _modal_bin()
    sum_out = subprocess.check_output(
        [mbin, "billing", "summary"],
        env=env,
        text=True,
        stderr=subprocess.STDOUT,
    )
    parsed = parse_modal_billing_summary(sum_out)
    result = evaluate_fu20_gate(
        remaining_credit_usd=parsed["remaining_credit_usd"],
        billed_cost_usd=parsed["billed_cost_usd"],
        metered_total_usd=parsed["metered_total_usd"],
        projected_usd=projected_usd,
    )
    result["credits_applied_usd"] = parsed["credits_applied_usd"]
    return result


def query_a2_modal_billing(
    projected_usd: float = 0.0,
    a2_start_remaining_usd: float = A2_DEFAULT_START_REMAINING_USD,
) -> dict:
    """Query live Modal billing summary (read-only) and evaluate the Plan A2 gate."""
    env = _load_secrets_env()
    mbin = _modal_bin()
    sum_out = subprocess.check_output(
        [mbin, "billing", "summary"],
        env=env,
        text=True,
        stderr=subprocess.STDOUT,
    )
    parsed = parse_modal_billing_summary(sum_out)
    result = evaluate_a2_gate(
        remaining_credit_usd=parsed["remaining_credit_usd"],
        billed_cost_usd=parsed["billed_cost_usd"],
        metered_total_usd=parsed["metered_total_usd"],
        projected_usd=projected_usd,
        a2_start_remaining_usd=a2_start_remaining_usd,
    )
    result["credits_applied_usd"] = parsed["credits_applied_usd"]
    return result


def format_spend_log_line(
    result: dict,
    stage: str,
    *,
    app_id: str | None = None,
    note: str | None = None,
    timestamp: str | None = None,
) -> str:
    """Format one timestamped audit line for fu20-modal-spend.log."""
    ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    parts = [f"[{ts}] STAGE={stage}"]
    if app_id:
        parts.append(f"app={app_id}")
    if result.get("mode") == "fu24":
        parts.extend(
            [
                f"metered_total=${result['metered_total_usd']:.2f}",
                f"billed=${result['billed_cost_usd']:.2f}",
                f"remaining=${result['remaining_credit_usd']:.2f}",
                f"actual_credits_remaining=${result['actual_modal_credits_remaining_usd']:.2f}",
                f"fu24_start_balance=${result['fu24_start_remaining_usd']:.2f}",
                f"fu24_spent=${result['fu24_spent_usd']:.2f}",
                f"projected_stage=${result['projected_stage_usd']:.2f}",
                f"projected_fu24_spent=${result['projected_fu24_spent_usd']:.2f}",
                f"projected_remaining=${result['projected_remaining_credit_usd']:.2f}",
                f"min_remaining_stop=${result['fu24_min_remaining_stop_usd']:.2f}",
                f"gate={'GO' if result['gate_ok'] else 'STOP'}",
            ]
        )
    elif result.get("mode") == "fu23":
        parts.extend(
            [
                f"metered_total=${result['metered_total_usd']:.2f}",
                f"billed=${result['billed_cost_usd']:.2f}",
                f"remaining=${result['remaining_credit_usd']:.2f}",
                f"fu23_start_balance=${result['fu23_start_remaining_usd']:.2f}",
                f"fu23_spent=${result['fu23_spent_usd']:.2f}",
                f"projected_stage=${result['projected_stage_usd']:.2f}",
                f"projected_fu23_spent=${result['projected_fu23_spent_usd']:.2f}",
                f"projected_remaining=${result['projected_remaining_credit_usd']:.2f}",
                f"min_remaining_stop=${result['fu23_min_remaining_stop_usd']:.2f}",
                f"gate={'GO' if result['gate_ok'] else 'STOP'}",
            ]
        )
    elif result.get("mode") == "fu22":
        parts.extend(
            [
                f"metered_total=${result['metered_total_usd']:.2f}",
                f"billed=${result['billed_cost_usd']:.2f}",
                f"remaining=${result['remaining_credit_usd']:.2f}",
                f"fu22_start_balance=${result['fu22_start_remaining_usd']:.2f}",
                f"fu22_spent=${result['fu22_spent_usd']:.2f}",
                f"projected_stage=${result['projected_stage_usd']:.2f}",
                f"projected_fu22_spent=${result['projected_fu22_spent_usd']:.2f}",
                f"projected_remaining=${result['projected_remaining_credit_usd']:.2f}",
                f"min_remaining_stop=${result['fu22_min_remaining_stop_usd']:.2f}",
                f"gate={'GO' if result['gate_ok'] else 'STOP'}",
            ]
        )
    elif result.get("mode") == "a2":
        parts.extend(
            [
                f"metered_total=${result['metered_total_usd']:.2f}",
                f"billed=${result['billed_cost_usd']:.2f}",
                f"remaining=${result['remaining_credit_usd']:.2f}",
                f"a2_start_balance=${result['a2_start_remaining_usd']:.2f}",
                f"a2_spent=${result['a2_spent_usd']:.2f}",
                f"projected_stage=${result['projected_stage_usd']:.2f}",
                f"projected_a2_spent=${result['projected_a2_spent_usd']:.2f}",
                f"combined_fu20_spent=${result['combined_fu20_spent_usd']:.2f}",
                f"projected_remaining=${result['projected_remaining_credit_usd']:.2f}",
                f"a2_cap=${result['a2_cap_usd']:.2f}",
                f"a2_stop=${result['a2_hard_stop_spend_usd']:.2f}",
                f"combined_ceiling=${result['combined_fu20_ceiling_usd']:.2f}",
                f"min_remaining_stop=${result['a2_min_remaining_stop_usd']:.2f}",
                f"reserve=${result['a2_min_reserve_usd']:.2f}",
                f"gate={'GO' if result['gate_ok'] else 'STOP'}",
            ]
        )
    else:
        parts.extend(
            [
                f"metered_total=${result['metered_total_usd']:.2f}",
                f"billed=${result['billed_cost_usd']:.2f}",
                f"remaining=${result['remaining_credit_usd']:.2f}",
                f"start_balance=${result['fu20_start_remaining_usd']:.2f}",
                f"fu20_spent=${result['fu20_spent_usd']:.2f}",
                f"projected_stage=${result['projected_stage_usd']:.2f}",
                f"projected_fu20_spent=${result['projected_fu20_spent_usd']:.2f}",
                f"projected_remaining=${result['projected_remaining_credit_usd']:.2f}",
                f"cap=${result['fu20_cap_usd']:.2f}",
                f"min_remaining=${result['fu20_min_remaining_usd']:.2f}",
                f"gate={'GO' if result['gate_ok'] else 'STOP'}",
            ]
        )
    if result.get("logged_events"):
        parts.append(f"events={','.join(result['logged_events'])}")
    if result["tripped_reasons"]:
        parts.append(f"reasons={','.join(result['tripped_reasons'])}")
    if note:
        parts.append(f"note={note}")
    return " | ".join(parts)


def append_spend_log(
    result: dict,
    stage: str,
    *,
    log_path: Path = DEFAULT_LOG_PATH,
    app_id: str | None = None,
    note: str | None = None,
) -> str:
    """Append a formatted gate-check line to ``log_path`` and return the written line."""
    line = format_spend_log_line(result, stage, app_id=app_id, note=note)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    return line


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--mode",
        choices=("fu20", "a2", "fu22", "fu23", "fu24"),
        default="fu20",
        help="Budget gate mode: fu20, a2, fu22, fu23, or fu24 ($2.00 remaining floor; billed logged)",
    )
    ap.add_argument(
        "--a2-start-remaining",
        type=float,
        default=A2_DEFAULT_START_REMAINING_USD,
        help="Recorded live remaining credit at A2 baseline (USD)",
    )
    ap.add_argument(
        "--fu22-start-remaining",
        type=float,
        default=FU22_DEFAULT_START_REMAINING_USD,
        help="Recorded live remaining credit at fu22 baseline (USD)",
    )
    ap.add_argument(
        "--fu23-start-remaining",
        type=float,
        default=FU23_DEFAULT_START_REMAINING_USD,
        help="Recorded live remaining credit at fu23 baseline (USD)",
    )
    ap.add_argument(
        "--fu24-start-remaining",
        type=float,
        default=FU24_DEFAULT_START_REMAINING_USD,
        help="Recorded live remaining credit envelope at fu24 baseline (USD)",
    )
    ap.add_argument("--stage", default="fu20_check", help="Stage label recorded in the spend log")
    ap.add_argument(
        "--projected-usd",
        type=float,
        default=0.0,
        help="Projected worst-case cost for the next stage in USD",
    )
    ap.add_argument("--app-id", default=None, help="Optional Modal app ID to record in the log")
    ap.add_argument("--note", default=None, help="Optional note to append to the log entry")
    ap.add_argument(
        "--log-path",
        type=Path,
        default=DEFAULT_LOG_PATH,
        help="Path to the Follow-Up 20 Modal spend log",
    )
    ap.add_argument("--no-log", action="store_true", help="Skip appending to the spend log")
    ap.add_argument("--enforce", action="store_true", help="Exit with status 2 if the gate trips")
    args = ap.parse_args(argv)

    if args.mode == "fu24":
        result = query_fu24_modal_billing(
            projected_usd=args.projected_usd,
            fu24_start_remaining_usd=args.fu24_start_remaining,
        )
    elif args.mode == "fu23":
        result = query_fu23_modal_billing(
            projected_usd=args.projected_usd,
            fu23_start_remaining_usd=args.fu23_start_remaining,
        )
    elif args.mode == "fu22":
        result = query_fu22_modal_billing(
            projected_usd=args.projected_usd,
            fu22_start_remaining_usd=args.fu22_start_remaining,
        )
    elif args.mode == "a2":
        result = query_a2_modal_billing(
            projected_usd=args.projected_usd,
            a2_start_remaining_usd=args.a2_start_remaining,
        )
    else:
        result = query_fu20_modal_billing(projected_usd=args.projected_usd)
    if not args.no_log:
        append_spend_log(
            result,
            stage=args.stage,
            log_path=args.log_path,
            app_id=args.app_id,
            note=args.note,
        )
    print(json.dumps(result, indent=2))
    if args.enforce and not result["gate_ok"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
