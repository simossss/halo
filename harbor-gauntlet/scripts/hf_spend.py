"""Report exact Hugging Face Jobs spend and GPU hours for the current account against the $150 cap."""

from __future__ import annotations

import json
import os
from pathlib import Path

from huggingface_hub import inspect_job, list_jobs

FLAVOR_HOURLY_USD = {
    "h200": 5.00,
    "h200x2": 10.00,
    "h200x4": 20.00,
    "h200x8": 40.00,
    "rtx-pro-6000": 2.75,
    "a100-large": 2.50,
    "l40sx1": 1.80,
    "cpu-basic": 0.01,
}
BUDGET_USD = 150.0


def load_secrets_env() -> None:
    p = Path(os.environ.get("HARBOR_SECRETS_FILE", Path.home() / ".config/harbor-gauntlet/secrets.env"))
    if not p.is_file():
        return
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def main() -> int:
    load_secrets_env()
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        raise SystemExit("HF_TOKEN missing")
    rows = []
    total_usd = 0.0
    total_gpu_hrs = 0.0
    for j in list_jobs(token=tok):
        info = inspect_job(job_id=j.id, token=tok)
        d = getattr(info, "durations", None) or {}
        rsec = d.get("running_secs", 0) if isinstance(d, dict) else getattr(d, "running_secs", 0)
        flavor = getattr(info, "flavor", "unknown")
        stage = info.status.stage if hasattr(info.status, "stage") else str(info.status)
        rate = FLAVOR_HOURLY_USD.get(flavor, 0.0)
        usd = (rsec / 3600.0) * rate
        total_usd += usd
        if flavor != "cpu-basic":
            total_gpu_hrs += rsec / 3600.0
        rows.append(
            {
                "job_id": j.id,
                "name": (info.labels or {}).get("name"),
                "flavor": flavor,
                "stage": stage,
                "running_secs": rsec,
                "gpu_hours": round(rsec / 3600.0, 4) if flavor != "cpu-basic" else 0.0,
                "usd": round(usd, 3),
            }
        )
    out = {
        "budget_usd": BUDGET_USD,
        "spent_usd": round(total_usd, 3),
        "remaining_usd": round(BUDGET_USD - total_usd, 3),
        "gpu_hours": round(total_gpu_hrs, 4),
        "jobs": rows,
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
