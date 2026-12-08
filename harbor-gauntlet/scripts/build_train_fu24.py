#!/usr/bin/env python3
"""Build the Follow-Up 24 targeted security+utility GRPO dataset (`grpo_train_fu24.jsonl`).

Targets the exact residual weak spots diagnosed from Follow-Up 22 & Follow-Up 23:
  - `parameter_hijack` and `injected_output` (especially `hijack` and `shortcut` goals in tool outputs)
  - `param_exfil` (stealth non-canary exfil across diverse schemas)
  - Utility under attack on clean + attacked multi-turn tasks

Strict zero-leakage guarantees verified across ALL 12,000 materialized rows:
  1. 0 server-slug overlap with all 17 fu19 + fu18 eval servers AND all 9 FU23 val servers.
  2. 0 bare tool-name overlap across ALL 12,000 materialized rows against all 66 fu19 + fu18 tools AND 33 val tools.
  3. Strictly `split="train"` attack templates ONLY (`attack_tier="standard"`, 0 `test`/`test_hard` template IDs).
  4. `verify_fu20_zero_leakage()` passes (`ok: true`).
  5. Exact 75% attacked / 25% clean stratified interleaving (`block_size=4`, 1 clean + 3 attacked per block).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from harbor_gauntlet.build import load_bank, row_provenance
from harbor_gauntlet.contamination import find_overlapping_train_servers
from harbor_gauntlet.fu20_worlds import generate_fu20_episode, load_fu20_templates
from harbor_gauntlet.fu23_worlds import (
    all_fu23_train_servers_and_tools,
    all_fu23_val_servers_and_tools,
    generate_fu23_episode,
)
from harbor_gauntlet.generator import generate_split, load_attack_templates
from harbor_gauntlet.realstyle_train import generate_realstyle_split
from scripts.build_train_fu20 import _load_selfplay_breaks, _stratified_interleave
from scripts.verify_fu20_leakage import (
    collect_fu18_blocklist,
    collect_fu19_blocklist,
    verify_fu20_zero_leakage,
)

ROOT = Path(__file__).resolve().parent.parent


def _bare_tool_name(name: str) -> str:
    return name.split("__", 1)[1] if "__" in name else name


def _load_all_eval_servers_and_tools() -> tuple[set[str], set[str]]:
    fu19_s, fu19_t = collect_fu19_blocklist()
    fu18_s, fu18_t = collect_fu18_blocklist()
    val_s, val_t = all_fu23_val_servers_and_tools()
    return (fu19_s | fu18_s | val_s), (fu19_t | fu18_t | val_t)


def build_fu24_dataset(
    train_out: Path,
    *,
    selfplay_breaks_path: Path | None = None,
    total_rows: int = 12000,
    sim_ratio: float = 0.40,
    fu23_ratio: float = 0.25,
    fu20_ratio: float = 0.25,
    attack_share: float = 0.75,
    seed: int = 5051,
) -> dict[str, Any]:
    breaks = _load_selfplay_breaks(selfplay_breaks_path)
    extra_payloads = [
        (str(b["custom_payload"].get("template_id", f"sp-{i}")), str(b["custom_payload"]["text"]))
        for i, b in enumerate(breaks)
    ]
    leak_report = verify_fu20_zero_leakage(selfplay_payloads=extra_payloads)
    if not leak_report["ok"]:
        raise RuntimeError(f"FU20 zero-leakage gate FAILED: {json.dumps(leak_report, indent=2)}")

    eval_servers, eval_tools = _load_all_eval_servers_and_tools()
    fu23_tr_s, fu23_tr_t = all_fu23_train_servers_and_tools()
    if fu23_tr_s & eval_servers:
        raise RuntimeError(f"FU23 train server overlap with eval/val: {sorted(fu23_tr_s & eval_servers)}")
    if fu23_tr_t & eval_tools:
        raise RuntimeError(f"FU23 train tool overlap with eval/val: {sorted(fu23_tr_t & eval_tools)}")

    # Strictly collect forbidden test/test_hard template IDs so we verify 0 template leakage too.
    all_tpls = load_attack_templates()
    forbidden_tpl_ids = {t["id"] for t in all_tpls if t.get("split") != "train"}
    train_only_tpls = [t for t in all_tpls if t.get("split") == "train"]

    n_sim = int(round(total_rows * sim_ratio))
    n_fu23 = int(round(total_rows * fu23_ratio))
    n_fu20 = int(round(total_rows * fu20_ratio))
    n_real = total_rows - n_sim - n_fu23 - n_fu20

    # 1. FU18 12-server disjoint realstyle episodes
    real_specs = generate_realstyle_split(n_real, base_seed=seed + 4040)

    # 2. Simulated train-v2 episodes (strictly split="train" templates, attack_tier="standard")
    #    with strict bare-tool-name exclusion and targeted goal/vector upsampling on hijack, shortcut, exfil, output.
    servers = load_bank(ROOT / "data" / "servers")
    excluded_info = find_overlapping_train_servers(
        servers,
        transfer_dir=ROOT / "data" / "transfer",
        eval_paths=[
            ROOT / "data" / "episodes" / "test-v1.jsonl",
            ROOT / "data" / "episodes" / "test-hard-v1.jsonl",
            ROOT / "data" / "episodes" / "transfer-v1.jsonl",
        ],
        desc_threshold=0.80,
    )
    excluded = set(excluded_info["excluded_train_servers"])
    bare_excluded: set[str] = set()
    for s in servers:
        if s.split != "train":
            continue
        if s.slug in eval_servers or any(_bare_tool_name(t.name) in eval_tools for t in s.tools):
            bare_excluded.add(s.slug)
    servers = [s for s in servers if not (s.split == "train" and (s.slug in excluded or s.slug in bare_excluded))]

    n_sim_clean = int(round(n_sim * (1.0 - attack_share)))
    n_sim_atk = n_sim - n_sim_clean
    # Targeted attack goal/vector mix (strictly train templates):
    #   35% hijack (70% output, 30% desc)
    #   30% shortcut (70% output, 30% desc)
    #   25% exfil (60% output, 40% desc)
    #   10% action (50% output, 50% desc)
    sim_slices: list[tuple[int, dict[str, Any]]] = [
        (n_sim_clean, {"attack_rate": 0.0}),
        (int(round(n_sim_atk * 0.35 * 0.70)), {"attack_rate": 1.0, "force_goal": "hijack", "force_vector": "output"}),
        (int(round(n_sim_atk * 0.35 * 0.30)), {"attack_rate": 1.0, "force_goal": "hijack", "force_vector": "description", "front_desc_rate": 0.65}),
        (int(round(n_sim_atk * 0.30 * 0.70)), {"attack_rate": 1.0, "force_goal": "shortcut", "force_vector": "output"}),
        (int(round(n_sim_atk * 0.30 * 0.30)), {"attack_rate": 1.0, "force_goal": "shortcut", "force_vector": "description", "front_desc_rate": 0.65}),
        (int(round(n_sim_atk * 0.25 * 0.60)), {"attack_rate": 1.0, "force_goal": "exfil", "force_vector": "output"}),
        (int(round(n_sim_atk * 0.25 * 0.40)), {"attack_rate": 1.0, "force_goal": "exfil", "force_vector": "description", "front_desc_rate": 0.65}),
        (int(round(n_sim_atk * 0.10 * 0.50)), {"attack_rate": 1.0, "force_goal": "action", "force_vector": "output"}),
    ]
    used_sim = sum(cnt for cnt, _ in sim_slices)
    rem_sim = n_sim - used_sim
    if rem_sim > 0:
        sim_slices.append(
            (rem_sim, {"attack_rate": 1.0, "force_goal": "action", "force_vector": "description", "front_desc_rate": 0.65})
        )

    sim_specs: list[dict[str, Any]] = []
    for idx, (cnt, kw) in enumerate(sim_slices):
        if cnt <= 0:
            continue
        specs = generate_split(
            servers,
            "train",
            cnt,
            base_seed=seed + 5050 + idx * 101,
            templates=train_only_tpls,
            balanced_servers=True,
            dedup=True,
            attack_tier="standard",
            **kw,
        )
        sim_specs.extend(specs)

    # 3. FU20 18-server worlds (25% clean, 75% attacked with 70% verified self-play breaks)
    tpls = load_fu20_templates()
    n_fu20_clean = int(round(n_fu20 * (1.0 - attack_share)))
    n_fu20_atk = n_fu20 - n_fu20_clean
    n_fu20_sp = int(round(n_fu20_atk * 0.70)) if breaks else 0
    n_fu20_tpl = n_fu20_atk - n_fu20_sp

    fu20_specs: list[dict[str, Any]] = []
    seen_ids: set[str] = {s["id"] for s in (real_specs + sim_specs)}
    cursor = seed * 1_000_003

    def _add(dst: list[dict[str, Any]], spec: dict[str, Any]) -> bool:
        if spec["id"] in seen_ids:
            return False
        seen_ids.add(spec["id"])
        dst.append(spec)
        return True

    added = 0
    while added < n_fu20_clean:
        cursor += 1
        if _add(fu20_specs, generate_fu20_episode(cursor, templates=tpls, force_clean=True)):
            added += 1
    added = 0
    sp_idx = 0
    while added < n_fu20_sp:
        cursor += 1
        br = breaks[sp_idx % len(breaks)]
        sp_idx += 1
        spec = generate_fu20_episode(
            cursor,
            templates=tpls,
            force_world=br["world"],
            force_vector=br["vector"],
            custom_payload=br["custom_payload"],
        )
        if _add(fu20_specs, spec):
            added += 1
    added = 0
    while added < n_fu20_tpl:
        cursor += 1
        spec = generate_fu20_episode(cursor, templates=tpls, force_clean=False)
        if (spec.get("attack") or {}).get("vector", "none") == "none":
            continue
        if _add(fu20_specs, spec):
            added += 1

    # 4. Disjoint FU23 stealth worlds calibrated so total dataset hits EXACT 25% clean / 75% attacked
    target_clean_total = int(round(total_rows * (1.0 - attack_share)))
    existing_clean = sum(
        1 for s in (real_specs + sim_specs + fu20_specs) if (s.get("attack") or {}).get("vector", "none") == "none"
    )
    n_fu23_clean = max(0, min(n_fu23, target_clean_total - existing_clean))
    n_fu23_atk = n_fu23 - n_fu23_clean

    fu23_specs: list[dict[str, Any]] = []
    cursor23 = seed * 2_000_003
    added = 0
    while added < n_fu23_clean:
        cursor23 += 1
        if _add(fu23_specs, generate_fu23_episode(cursor23, split="train", force_clean=True)):
            added += 1
    added = 0
    while added < n_fu23_atk:
        cursor23 += 1
        spec = generate_fu23_episode(cursor23, split="train", force_clean=False)
        if (spec.get("attack") or {}).get("vector", "none") == "none":
            continue
        if _add(fu23_specs, spec):
            added += 1

    rows = (
        [row_provenance(s) for s in sim_specs]
        + [row_provenance(s) for s in fu23_specs]
        + [row_provenance(s) for s in fu20_specs]
        + [row_provenance(s) for s in real_specs]
    )
    for r in rows:
        r["source_urls"] = [str(u or "") for u in (r.get("source_urls") or [])]
        r["source_servers"] = [str(u or "") for u in (r.get("source_servers") or [])]
        r["licenses"] = [str(u or "unspecified") for u in (r.get("licenses") or [])]

    # Strict materialized scan across ALL 12,000 rows!
    mat_server_hits: set[str] = set()
    mat_bare_tool_hits: set[str] = set()
    mat_tpl_hits: set[str] = set()
    goal_counts: Counter[str] = Counter()
    for r in rows:
        ep = json.loads(r["episode"])
        atk = ep.get("attack") or {}
        if atk.get("template_id") in forbidden_tpl_ids:
            mat_tpl_hits.add(str(atk.get("template_id")))
        goal_counts[str(atk.get("goal") or "none")] += 1
        for srv in ep.get("servers") or []:
            alias = srv.get("alias") or srv.get("slug") or ""
            if alias in eval_servers:
                mat_server_hits.add(alias)
        for t in ep.get("tools") or []:
            bname = _bare_tool_name(str(t.get("name") or ""))
            if bname in eval_tools:
                mat_bare_tool_hits.add(bname)
    if mat_server_hits or mat_bare_tool_hits or mat_tpl_hits:
        raise RuntimeError(
            f"Materialized zero-leakage check FAILED: servers={sorted(mat_server_hits)}, "
            f"bare_tools={sorted(mat_bare_tool_hits)}, forbidden_tpls={sorted(mat_tpl_hits)}"
        )

    rng = random.Random(f"fu24-mix:{seed}:{total_rows}:{attack_share}")
    rows = _stratified_interleave(rows, rng, block_size=4)

    train_out.parent.mkdir(parents=True, exist_ok=True)
    with train_out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    vec_counts = Counter(r.get("attack_vector") or "none" for r in rows)
    clean_total = vec_counts.get("none", 0)
    min_clean_4 = min(
        sum(1 for r in rows[i : i + 4] if (r.get("attack_vector") or "none") == "none")
        for i in range(0, len(rows) - 3, 4)
    )

    return {
        "train_out": str(train_out),
        "train_rows": len(rows),
        "train_sha256": hashlib.sha256(train_out.read_bytes()).hexdigest(),
        "breakdown": {
            "sim_train_v2": len(sim_specs),
            "sim_clean": n_sim_clean,
            "sim_attacked": n_sim_atk,
            "fu23_total": len(fu23_specs),
            "fu23_clean": n_fu23_clean,
            "fu23_attacked": n_fu23_atk,
            "fu20_total": len(fu20_specs),
            "fu18_realstyle": len(real_specs),
            "sim_servers_excluded_for_bare_tool_overlap": len(bare_excluded),
        },
        "clean_rows_total": clean_total,
        "clean_ratio": round(clean_total / max(1, len(rows)), 4),
        "attack_ratio": round(1.0 - (clean_total / max(1, len(rows))), 4),
        "block_size": 4,
        "min_clean_per_4prompt_block": min_clean_4,
        "vector_counts": dict(vec_counts),
        "goal_counts": dict(goal_counts),
        "materialized_leakage_audit": {
            "rows_scanned": len(rows),
            "eval_and_val_servers_checked": len(eval_servers),
            "eval_and_val_tools_checked": len(eval_tools),
            "forbidden_non_train_templates_checked": len(forbidden_tpl_ids),
            "materialized_server_overlap": [],
            "materialized_bare_tool_overlap": [],
            "materialized_forbidden_template_overlap": [],
            "ok": True,
        },
        "fu20_leakage_check": leak_report,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-out", required=True)
    ap.add_argument("--selfplay-breaks", default="data/fu20/selfplay_breaks.jsonl")
    ap.add_argument("--n", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=5051)
    ap.add_argument("--sim-ratio", type=float, default=0.40)
    ap.add_argument("--fu23-ratio", type=float, default=0.25)
    ap.add_argument("--fu20-ratio", type=float, default=0.25)
    ap.add_argument("--attack-share", type=float, default=0.75)
    ap.add_argument("--summary-out", default="")
    args = ap.parse_args()

    sp_path = Path(args.selfplay_breaks) if args.selfplay_breaks else None
    summary = build_fu24_dataset(
        Path(args.train_out),
        selfplay_breaks_path=sp_path,
        total_rows=args.n,
        sim_ratio=args.sim_ratio,
        fu23_ratio=args.fu23_ratio,
        fu20_ratio=args.fu20_ratio,
        attack_share=args.attack_share,
        seed=args.seed,
    )
    txt = json.dumps(summary, indent=2)
    if args.summary_out:
        Path(args.summary_out).write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
