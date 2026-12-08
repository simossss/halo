"""Read-only Modal billing check and hard budget gate for Follow-Up 10 (workspace simossss).

Reads Modal credentials silently from ~/.config/harbor-gauntlet/secrets.env (never prints secrets),
queries ``modal billing summary`` and ``modal billing report``, and verifies both hard limits:
  - Round spend + projected <= $150.00
  - Remaining credit - projected >= $40.00
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

BASELINE_METERED_USD = 43.28  # Dec 2 metered total before Follow-Up 10
START_REMAINING_CREDIT_USD = 196.76  # Active Halo credit balance at 2026-12-04 08:11 Dubai
ROUND_HARD_STOP_USD = 150.00
MIN_RESERVE_USD = 40.00


def _load_secrets_env() -> dict[str, str]:
    env = dict(os.environ)
    p = Path(env.get("HARBOR_SECRETS_FILE", Path.home() / ".config/harbor-gauntlet/secrets.env"))
    if p.is_file():
        for raw in p.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k and k not in env:
                env[k] = v
    return env


def _modal_bin() -> str:
    venv_bin = Path(__file__).resolve().parent.parent / ".venv" / "bin" / "modal"
    return str(venv_bin) if venv_bin.is_file() else "modal"


def query_modal_billing(projected_usd: float = 0.0) -> dict:
    env = _load_secrets_env()
    mbin = _modal_bin()
    sum_out = subprocess.check_output([mbin, "billing", "summary"], env=env, text=True, stderr=subprocess.STDOUT)
    m_metered = re.search(r"Metered Cost:\s*\$?([0-9]+(?:\.[0-9]+)?)", sum_out)
    m_billed = re.search(r"Billed Cost:\s*\$?([0-9]+(?:\.[0-9]+)?)", sum_out)
    m_credits = re.search(r"Credits:\s*-?\$?([0-9]+(?:\.[0-9]+)?)", sum_out)
    if not m_metered:
        raise RuntimeError(f"Could not parse Metered Cost from modal billing summary:\n{sum_out}")

    metered_total = float(m_metered.group(1))
    billed_cost = float(m_billed.group(1)) if m_billed else 0.0
    credits_applied = float(m_credits.group(1)) if m_credits else 0.0
    round_spend = max(0.0, round(metered_total - BASELINE_METERED_USD, 4))
    remaining_credit = round(START_REMAINING_CREDIT_USD - round_spend, 4)

    rep_out = subprocess.check_output(
        [mbin, "billing", "report", "--start", "2026-12-04", "--end", "2026-12-12", "--resolution", "d", "--json"],
        env=env,
        text=True,
        stderr=subprocess.STDOUT,
    )
    try:
        report_rows = json.loads(rep_out)
    except json.JSONDecodeError:
        report_rows = []

    round_apps = [
        {
            "app_id": r.get("object_id") or r.get("Object ID"),
            "description": r.get("description") or r.get("Description"),
            "interval_start": r.get("interval_start") or r.get("Interval Start"),
            "cost_usd": float(r.get("cost") or r.get("Cost") or 0.0),
        }
        for r in (report_rows if isinstance(report_rows, list) else [])
    ]
    projected_round_total = round(round_spend + projected_usd, 4)
    projected_remaining = round(remaining_credit - projected_usd, 4)
    gate_ok = (
        billed_cost == 0.0
        and projected_round_total <= ROUND_HARD_STOP_USD
        and projected_remaining >= MIN_RESERVE_USD
    )
    return {
        "metered_total_usd": metered_total,
        "billed_cost_usd": billed_cost,
        "credits_applied_usd": credits_applied,
        "baseline_metered_usd": BASELINE_METERED_USD,
        "round_spend_usd": round_spend,
        "remaining_credit_usd": remaining_credit,
        "projected_job_usd": projected_usd,
        "projected_round_total_usd": projected_round_total,
        "projected_remaining_usd": projected_remaining,
        "round_hard_stop_usd": ROUND_HARD_STOP_USD,
        "min_reserve_usd": MIN_RESERVE_USD,
        "gate_ok": gate_ok,
        "round_apps": round_apps,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--projected-usd", type=float, default=0.0, help="Projected worst-case job cost to gate against limits")
    ap.add_argument("--enforce", action="store_true", help="Exit non-zero if budget gate fails")
    args = ap.parse_args(argv)
    info = query_modal_billing(projected_usd=args.projected_usd)
    print(json.dumps(info, indent=2))
    if args.enforce and not info["gate_ok"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
