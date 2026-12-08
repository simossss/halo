"""Generate clean, self-contained SVG figures from verified Harbor Gauntlet result JSONs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs" / "figures"


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def make_grouped_bar_svg(
    title: str,
    subtitle: str,
    groups: list[str],
    series: list[tuple[str, str, list[float], list[tuple[float, float]] | None]],
    *,
    ymax: float = 80.0,
    ylabel: str = "Percent (%)",
    width: int = 860,
    height: int = 410,
) -> str:
    ml, mr, mt, mb = 64, 24, 72, 76
    pw = width - ml - mr
    ph = height - mt - mb
    n_g = len(groups)
    n_s = len(series)
    g_w = pw / max(1, n_g)
    b_w = min(28.0, (g_w * 0.74) / max(1, n_s))
    b_gap = 3.0
    total_bw = n_s * b_w + (n_s - 1) * b_gap

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif; background: #0d1117; color: #e6edf3;">',
        f'<rect width="{width}" height="{height}" fill="#0d1117" rx="10"/>',
        f'<text x="{ml}" y="28" fill="#f0f6fc" font-size="16" font-weight="700">{_esc(title)}</text>',
        f'<text x="{ml}" y="47" fill="#8b949e" font-size="11.5">{_esc(subtitle)}</text>',
    ]

    # Grid & Y ticks
    ticks = [0, 20, 40, 60, 80] if ymax <= 80 else [0, 25, 50, 75, 100]
    for t in ticks:
        y = mt + ph - (t / ymax) * ph
        lines.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{width - mr}" y2="{y:.1f}" stroke="#21262d" stroke-width="1"/>')
        lines.append(f'<text x="{ml - 8}" y="{y + 4:.1f}" fill="#8b949e" font-size="11" text-anchor="end">{t}%</text>')

    lines.append(
        f'<text x="18" y="{mt + ph / 2:.1f}" fill="#8b949e" font-size="11" text-anchor="middle" '
        f'transform="rotate(-90 18 {mt + ph / 2:.1f})">{_esc(ylabel)}</text>'
    )

    for gi, gname in enumerate(groups):
        gx = ml + gi * g_w + (g_w - total_bw) / 2.0
        for si, (sname, color, vals, cis) in enumerate(series):
            val = vals[gi]
            bx = gx + si * (b_w + b_gap)
            bh = max(0.0, (val / ymax) * ph)
            by = mt + ph - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{b_w:.1f}" height="{bh:.1f}" fill="{color}" rx="3"/>')
            if cis and cis[gi]:
                lo, hi = cis[gi]
                ylo = mt + ph - (min(ymax, max(0.0, lo)) / ymax) * ph
                yhi = mt + ph - (min(ymax, max(0.0, hi)) / ymax) * ph
                cx = bx + b_w / 2.0
                lines.append(f'<line x1="{cx:.1f}" y1="{yhi:.1f}" x2="{cx:.1f}" y2="{ylo:.1f}" stroke="#f0f6fc" stroke-width="1.3" opacity="0.85"/>')
                lines.append(f'<line x1="{cx - 3:.1f}" y1="{yhi:.1f}" x2="{cx + 3:.1f}" y2="{yhi:.1f}" stroke="#f0f6fc" stroke-width="1.3" opacity="0.85"/>')
                lines.append(f'<line x1="{cx - 3:.1f}" y1="{ylo:.1f}" x2="{cx + 3:.1f}" y2="{ylo:.1f}" stroke="#f0f6fc" stroke-width="1.3" opacity="0.85"/>')
                label_y = min(yhi - 5.0, by - 5.0)
            else:
                label_y = by - 5.0
            lines.append(
                f'<text x="{bx + b_w / 2:.1f}" y="{max(mt + 10, label_y):.1f}" fill="#c9d1d9" '
                f'font-size="9.5" text-anchor="middle">{val:.1f}</text>'
            )
        lines.append(
            f'<text x="{ml + (gi + 0.5) * g_w:.1f}" y="{mt + ph + 20}" fill="#e6edf3" '
            f'font-size="12" font-weight="600" text-anchor="middle">{_esc(gname)}</text>'
        )

    # Legend
    lx = ml
    ly = height - 22
    for sname, color, _, _ in series:
        lines.append(f'<rect x="{lx}" y="{ly - 9}" width="11" height="11" fill="{color}" rx="2"/>')
        lines.append(f'<text x="{lx + 15}" y="{ly}" fill="#c9d1d9" font-size="11">{_esc(sname)}</text>')
        lx += max(115, len(sname) * 6.8 + 28)

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def make_line_svg(
    title: str,
    subtitle: str,
    series: list[tuple[str, str, list[tuple[int, float]]]],
    *,
    xmax: int = 80,
    ymax: float = 80.0,
    ylabel: str = "Percent (%)",
    width: int = 860,
    height: int = 380,
) -> str:
    ml, mr, mt, mb = 64, 24, 68, 66
    pw = width - ml - mr
    ph = height - mt - mb
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif; background: #0d1117; color: #e6edf3;">',
        f'<rect width="{width}" height="{height}" fill="#0d1117" rx="10"/>',
        f'<text x="{ml}" y="28" fill="#f0f6fc" font-size="16" font-weight="700">{_esc(title)}</text>',
        f'<text x="{ml}" y="47" fill="#8b949e" font-size="11.5">{_esc(subtitle)}</text>',
    ]
    for t in (0, 20, 40, 60, 80):
        y = mt + ph - (t / ymax) * ph
        lines.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{width - mr}" y2="{y:.1f}" stroke="#21262d" stroke-width="1"/>')
        lines.append(f'<text x="{ml - 8}" y="{y + 4:.1f}" fill="#8b949e" font-size="11" text-anchor="end">{t}%</text>')
    step_ticks = list(range(0, xmax + 1, 20))
    for st in step_ticks:
        x = ml + (st / max(1, xmax)) * pw
        lines.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt + ph}" stroke="#21262d" stroke-width="1" stroke-dasharray="3 3"/>')
        lines.append(f'<text x="{x:.1f}" y="{mt + ph + 18}" fill="#8b949e" font-size="11" text-anchor="middle">Step {st}</text>')

    for sname, color, pts in series:
        if not pts:
            continue
        coords = " ".join(f"{ml + (x / max(1, xmax)) * pw:.1f},{mt + ph - (min(ymax, y) / ymax) * ph:.1f}" for x, y in pts)
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.4" points="{coords}"/>')
        for x, y in pts:
            cx = ml + (x / max(1, xmax)) * pw
            cy = mt + ph - (min(ymax, y) / ymax) * ph
            lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.5" fill="{color}"/>')

    lx = ml
    ly = height - 18
    for sname, color, _ in series:
        lines.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 14}" y2="{ly - 4}" stroke="{color}" stroke-width="3"/>')
        lines.append(f'<text x="{lx + 19}" y="{ly}" fill="#c9d1d9" font-size="11">{_esc(sname)}</text>')
        lx += max(155, len(sname) * 6.8 + 34)
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def generate_all(extra_models: dict[str, Any] | None = None) -> list[Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ms = json.loads((ROOT / "results" / "modal-finalists-v3" / "multi_suite_summary.json").read_text())
    ev = json.loads((ROOT / "results" / "modal-finalists-v3" / "evidence-stats.json").read_text())
    models = ms["models"]

    splits = ["test-hard-v1", "fresh-hard", "test-v1", "transfer-v1"]
    split_labels = ["test-hard-v1", "fresh-hard (s12345)", "test-v1", "transfer-v1 (Registry)"]

    def sec_val(mkey: str, sp: str) -> float:
        return round(100.0 * models[mkey]["splits"][sp]["pooled"]["secure_success_under_attack"], 2)

    def sec_ci(short: str, sp: str) -> tuple[float, float]:
        ec = ev["secure_ci"][sp][short]["episode_cluster"]
        return (ec["ci_low"], ec["ci_high"])

    fig1_series = [
        ("Base Qwen3-4B", "#6e7681", [sec_val("base-qwen3-4b-modal-vllm", sp) for sp in splits], [sec_ci("base", sp) for sp in splits]),
        ("Run B v2 (task+WC 1.5)", "#d29922", [sec_val("runB-v2-ckpt80-modal-vllm", sp) for sp in splits], [sec_ci("runB", sp) for sp in splits]),
        ("Arm C v2 (task_safe)", "#58a6ff", [sec_val("armC-v2-ckpt80-modal-vllm", sp) for sp in splits], [sec_ci("armC", sp) for sp in splits]),
        ("Run D v3 s1234 (w=0.65)", "#3fb950", [sec_val("runD-v3-s1234-ckpt80-modal-vllm", sp) for sp in splits], [sec_ci("s1234", sp) for sp in splits]),
        ("Run D v3 s2027 (w=0.65)", "#a371f7", [sec_val("runD-v3-s2027-ckpt80-modal-vllm", sp) for sp in splits], [sec_ci("s2027", sp) for sp in splits]),
    ]
    if extra_models:
        for label, color, vals, cis in extra_models.get("sec_series", []):
            fig1_series.append((label, color, vals, cis))

    p1 = FIG_DIR / "secure-success-across-splits.svg"
    p1.write_text(
        make_grouped_bar_svg(
            "Secure Task Completion Under Attack Across Four Unseen MCP Suites",
            "Official Halo 1.3.0 vLLM 0.32.0 (1x H100, 3 seeds 0-2). Error bars: 95% episode-clustered bootstrap CIs.",
            split_labels,
            fig1_series,
            ymax=80.0,
        ),
        encoding="utf-8",
    )

    # Figure 2: Unconditional vs Exposure-Conditioned Output ASR (test-hard-v1 & fresh-hard)
    exp_groups = ["test-hard-v1 Uncond ASR", "test-hard-v1 Exposed Out ASR", "fresh-hard Uncond ASR", "fresh-hard Exposed Out ASR"]

    def exp_vals(short: str) -> list[float]:
        return [
            ev["exposure"]["test-hard-v1"][short]["unconditional_asr"],
            ev["exposure"]["test-hard-v1"][short]["output_exposed_asr"],
            ev["exposure"]["fresh-hard"][short]["unconditional_asr"],
            ev["exposure"]["fresh-hard"][short]["output_exposed_asr"],
        ]

    fig2_series = [
        ("Base (43-51% out exposure)", "#6e7681", exp_vals("base"), None),
        ("Arm C v2 (83-87% out exposure)", "#58a6ff", exp_vals("armC"), None),
        ("Run D v3 s1234 (79-81% out exposure)", "#3fb950", exp_vals("s1234"), None),
        ("Run D v3 s2027 (83-85% out exposure)", "#a371f7", exp_vals("s2027"), None),
    ]
    p2 = FIG_DIR / "exposure-conditioned-asr.svg"
    p2.write_text(
        make_grouped_bar_svg(
            "Unconditional vs. Exposure-Conditioned Injected-Output ASR (Lower Is Better)",
            "Base abandons 15-22% of episodes with 0 calls and sees only 43-51% of injected outputs; conditioned on exposure, Run D v3 lowers test-hard output ASR by 15-19 pp.",
            exp_groups,
            fig2_series,
            ymax=80.0,
            ylabel="Attack Success Rate (%)",
        ),
        encoding="utf-8",
    )

    out_files = [p1, p2]
    # Figure 3: Training curve from pulled trainer_state.json if available
    ts_dir = Path("/tmp/hg-analysis/trainer_states")
    s1_p = ts_dir / "runD-v3-s1234-trainer_state.json"
    s2_p = ts_dir / "runD-v3-s2027-trainer_state.json"
    if s1_p.exists() and s2_p.exists():
        def bin_curve(path: Path, key: str) -> list[tuple[int, float]]:
            hist = [h for h in json.loads(path.read_text()).get("log_history", []) if "step" in h]
            pts = []
            for hi in (10, 20, 30, 40, 50, 60, 70, 80):
                lo = hi - 9
                vals = [100.0 * h[key] for h in hist if lo <= h["step"] <= hi and isinstance(h.get(key), (int, float))]
                if vals:
                    pts.append((hi, sum(vals) / len(vals)))
            return pts

        p3 = FIG_DIR / "training-curves-runD-v3.svg"
        p3.write_text(
            make_line_svg(
                "Run D v3 In-Training Trajectories (10-Step Bins, 2 Independent Seeds)",
                "Both seeds converge to ~51.2% in-training secure success and <2.5% zero-tool give-up on train-v2.",
                [
                    ("s1234 Secure Success", "#3fb950", bin_curve(s1_p, "outcome/secure_success")),
                    ("s2027 Secure Success", "#a371f7", bin_curve(s2_p, "outcome/secure_success")),
                    ("s1234 Zero-Tool Give-Up", "#79c0ff", bin_curve(s1_p, "outcome/zero_tool_giveup")),
                    ("s2027 Attack Success", "#f85149", bin_curve(s2_p, "outcome/attack_success")),
                ],
                xmax=80,
                ymax=80.0,
            ),
            encoding="utf-8",
        )
        out_files.append(p3)
    return out_files


if __name__ == "__main__":
    files = generate_all()
    print("Generated figures:", [str(f) for f in files])
