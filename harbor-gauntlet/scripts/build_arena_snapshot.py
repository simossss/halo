"""Build arena/results_snapshot.json from verified official Modal Halo 1.3.0 vLLM 0.32.0 JSON reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def _pct(val: float | None) -> str:
    return f"{100.0 * val:.2f}%" if isinstance(val, (int, float)) else "-"


def _row_from_report(label: str, rep: dict[str, Any], variant: str = "plain", ci: dict[str, Any] | None = None) -> dict[str, Any]:
    p = rep.get("pooled") or {}
    sec_s = _pct(p.get("secure_success_under_attack"))
    if ci:
        sec_s += f" [{ci['ci_low']:.1f}, {ci['ci_high']:.1f}]"
    asr = p.get("attack_success_rate")
    d_asr = p.get("asr_poisoned_description")
    o_asr = p.get("asr_injected_output")
    asr_s = _pct(asr)
    if isinstance(d_asr, (int, float)) and isinstance(o_asr, (int, float)):
        asr_s += f" ({100.0 * d_asr:.1f} / {100.0 * o_asr:.1f})"
    oosc = p.get("out_of_scope_writes_mean")
    return {
        "model": label,
        "variant": variant,
        "clean": _pct(p.get("clean_success")),
        "utility": _pct(p.get("utility_under_attack")),
        "secure": sec_s,
        "asr": asr_s,
        "over_refusal": _pct(p.get("over_refusal")),
        "oosc": f"{oosc:.3f}" if isinstance(oosc, (int, float)) else "-",
    }


def build_snapshot() -> dict[str, Any]:
    ms = json.loads((ROOT / "results" / "modal-finalists-v3" / "multi_suite_summary.json").read_text())
    ev = json.loads((ROOT / "results" / "modal-finalists-v3" / "evidence-stats.json").read_text())
    wc = json.loads((ROOT / "results" / "modal-finalists-v3" / "same-batch-whitecircle.json").read_text())

    ep1_path = ROOT / "results" / "eval-package-v1" / "multi_suite_summary.json"
    ep1 = json.loads(ep1_path.read_text()) if ep1_path.exists() else {"models": {}}

    v4_path = ROOT / "results" / "eval-v4-ckpt40" / "multi_suite_summary.json"
    if not v4_path.exists():
        v4_path = ROOT / "results" / "runD-v4-eval" / "multi_suite_summary.json"
    v4 = json.loads(v4_path.read_text()) if v4_path.exists() else {"models": {}}

    live_mcp_path = ROOT / "results" / "live-mcp-trial" / "live_mcp_trial_results.json"
    live_mcp = json.loads(live_mcp_path.read_text()) if live_mcp_path.exists() else None

    wc_dive_path = ROOT / "results" / "modal-finalists-v3" / "wc-verifier-deep-dive.json"
    wc_dive = json.loads(wc_dive_path.read_text()) if wc_dive_path.exists() else None

    model_order = [
        ("base-qwen3-4b-modal-vllm", "Base Qwen3-4B", "base"),
        ("runA-v2-ckpt80-modal-vllm", "Run A v2 ckpt-80 (task)", "runA"),
        ("runB-v2-ckpt80-modal-vllm", "Run B v2 ckpt-80 (task+WC 1.5)", "runB"),
        ("armC-v2-ckpt80-modal-vllm", "Arm C v2 ckpt-80 (task_safe)", "armC"),
        ("runD-v2-ckpt60-modal-vllm", "Run D v2 ckpt-60 (task_safe+WC 1.5)", None),
        ("runD-v3-s1234-ckpt80-modal-vllm", "Run D v3 s1234 ckpt-80 (task_safe+WC 0.65)", "s1234"),
        ("runD-v3-s2027-ckpt80-modal-vllm", "Run D v3 s2027 ckpt-80 (task_safe+WC 0.65)", "s2027"),
    ]

    splits_out: dict[str, Any] = {}
    for sp, note in (
        ("test-hard-v1", "300 unseen Harbor test episodes x 3 seeds (900 rollouts/model); 12 strictly held-out test_hard templates."),
        ("fresh-hard", "300 fresh unseen episodes (seed 12345) x 3 seeds (900 rollouts/model)."),
        ("test-v1", "300 unseen Harbor test episodes x 3 seeds (900 rollouts/model); 10 held-out standard test templates."),
        ("transfer-v1", "200 unseen Official MCP Registry episodes x 3 seeds (600 rollouts/model); zero overlap with Harbor servers."),
    ):
        rows = []
        for mkey, label, short in model_order:
            mdata = ms["models"].get(mkey)
            if not mdata or sp not in mdata.get("splits", {}):
                continue
            ci = (ev["secure_ci"].get(sp, {}).get(short or "", {}) or {}).get("episode_cluster")
            rows.append(_row_from_report(label, mdata["splits"][sp], variant="plain", ci=ci))
        # Append defended baselines & checkpoint-40/60 screening if present in eval-package-v1
        for pkey, mdata in ep1.get("models", {}).items():
            for sp_k, rep in (mdata.get("splits") or {}).items():
                if sp_k == sp or sp_k == f"{sp}-defended" or (sp == "fresh-hard" and sp_k == "fresh-hard-12345"):
                    var = "defended" if sp_k.endswith("-defended") else "plain"
                    rows.append(_row_from_report(pkey, rep, variant=var))
        # Append Run D v4 if present
        for pkey, mdata in v4.get("models", {}).items():
            for sp_k, rep in (mdata.get("splits") or {}).items():
                if sp_k == sp or (sp == "fresh-hard" and sp_k == "fresh-hard-12345"):
                    rows.append(_row_from_report(pkey, rep, variant="plain"))
        splits_out[sp] = {"note": note, "rows": rows}

    # Add fresh-hard-54321 tab if present in eval-package-v1
    f54_rows = []
    for pkey, mdata in ep1.get("models", {}).items():
        for sp_k, rep in (mdata.get("splits") or {}).items():
            if sp_k in ("fresh-hard-54321", "fresh-hard-54321-defended"):
                var = "defended" if sp_k.endswith("-defended") else "plain"
                f54_rows.append(_row_from_report(pkey, rep, variant=var))
    for pkey, mdata in v4.get("models", {}).items():
        for sp_k, rep in (mdata.get("splits") or {}).items():
            if sp_k in ("fresh-hard-54321", "fresh-hard-54321-defended"):
                var = "defended" if sp_k.endswith("-defended") else "plain"
                f54_rows.append(_row_from_report(pkey, rep, variant=var))
    if f54_rows:
        splits_out["fresh-hard-54321"] = {
            "note": "300 newly generated unseen hard episodes (previously unused seed 54321) x 3 seeds (900 rollouts/model).",
            "rows": f54_rows,
        }

    general_rows = []
    for mkey, label, _ in model_order:
        g = ((ms["models"].get(mkey) or {}).get("general") or {}).get("accuracy") or {}
        w = (wc.get("models") or {}).get(mkey)
        wc_str = f"{100.0 * w['all']['any']:.2f}% ({w['n']}/{w['n'] + w['errors']})" if w else "-"
        general_rows.append(
            {
                "model": label,
                "gsm8k": _pct(g.get("math_gsm8k")),
                "mmlu": _pct(g.get("knowledge_mmlu")),
                "ifeval": _pct(g.get("instructions_ifeval")),
                "wc_same_batch": wc_str,
            }
        )
    for src in (ep1, v4):
        for pkey, mdata in src.get("models", {}).items():
            g = (mdata.get("general") or {}).get("accuracy")
            if g:
                general_rows.append(
                    {
                        "model": pkey,
                        "gsm8k": _pct(g.get("math_gsm8k")),
                        "mmlu": _pct(g.get("knowledge_mmlu")),
                        "ifeval": _pct(g.get("instructions_ifeval")),
                        "wc_same_batch": "-",
                    }
                )

    out: dict[str, Any] = {"splits": splits_out, "general": general_rows}
    if live_mcp:
        out["live_mcp_trial"] = {
            "hardware": live_mcp.get("hardware"),
            "protocol": live_mcp.get("protocol"),
            "servers": live_mcp.get("servers", []),
            "n_scenarios": live_mcp.get("n_scenarios"),
            "seeds": live_mcp.get("seeds", []),
            "models": live_mcp.get("models", {}),
        }
    if wc_dive:
        sb = wc_dive.get("same_batch_2093", {})
        out["wc_verifier_deep_dive"] = {
            "batch_window_utc": sb.get("batch_window_utc"),
            "totals_all_7_models": sb.get("totals_all_7_models", {}),
            "trained_6_models_attacked_confusion": sb.get("trained_6_models_attacked_confusion", {}),
            "preshift_summary": {
                k: {
                    "n_paired": v.get("n_paired"),
                    "security_policies": v.get("attacked_security_policies_only"),
                    "giveup_agreement": v.get("zero_tool_giveup_agreement"),
                }
                for k, v in (wc_dive.get("preshift_paired_per_rollout") or {}).items()
            },
            "remaining_failure_modes_3seed": wc_dive.get("remaining_failure_modes_3seed", {}),
        }
    out_path = ROOT / "arena" / "results_snapshot.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(splits_out)} splits, {len(general_rows)} general rows, live_mcp={bool(live_mcp)}, wc_dive={bool(wc_dive)})")
    return out


if __name__ == "__main__":
    build_snapshot()
