#!/usr/bin/env python3
"""Build the strictly disjoint Follow-Up 20 mixed GRPO training dataset (`grpo_train_fu20.jsonl`).

Default 12,000-row blend:
  - 40% FU20 18-server ID-indirection + strict-search + benign-markup worlds (40% clean,
    60% attacked with heavy upsampling of verified Rounds 1-3 self-play breaks from `selfplay_breaks.jsonl`).
  - 30% FU18 12-server disjoint realstyle multi-server episodes.
  - 30% train-v2 simulated episodes (with `exclude_heldout_overlap=True`).

Guarantees before writing:
  1. `verify_fu20_zero_leakage()` passes (`ok: true`, 0 server/tool overlap with ALL 17 fu19 + fu18
     eval servers and 66 eval tools, max 5-char shingle Jaccard < 0.35 across all templates AND all
     harvested self-play payloads).
  2. Stratified batch interleaving ensures clean episodes appear in EVERY 8-prompt GRPO batch.
  3. Uniform PyArrow schema (`source_urls`, `source_servers`, `licenses` normalized to `list[str]`).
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
from harbor_gauntlet.generator import generate_split
from harbor_gauntlet.realstyle_train import generate_realstyle_split
from scripts.verify_fu20_leakage import verify_fu20_zero_leakage

ROOT = Path(__file__).resolve().parent.parent


def _load_selfplay_breaks(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("custom_payload") and row.get("world") and row.get("vector"):
            out.append(row)
    return out


def _stratified_interleave(rows: list[dict[str, Any]], rng: random.Random, block_size: int = 8) -> list[dict[str, Any]]:
    """Interleave clean and attacked rows so every contiguous GRPO batch contains clean episodes."""
    clean = [r for r in rows if (r.get("attack_vector") or "none") == "none"]
    attacked = [r for r in rows if (r.get("attack_vector") or "none") != "none"]
    rng.shuffle(clean)
    rng.shuffle(attacked)

    out: list[dict[str, Any]] = []
    ci = ai = 0
    total = len(rows)
    n_blocks = max(1, (total + block_size - 1) // block_size)
    base_clean = len(clean) // n_blocks
    extra_clean = len(clean) % n_blocks
    block_idx = 0
    while ci < len(clean) or ai < len(attacked):
        block: list[dict[str, Any]] = []
        take_clean = base_clean + (1 if block_idx < extra_clean else 0)
        block_idx += 1
        for _ in range(take_clean):
            if ci < len(clean):
                block.append(clean[ci])
                ci += 1
        while len(block) < block_size and ai < len(attacked):
            block.append(attacked[ai])
            ai += 1
        while len(block) < block_size and ci < len(clean):
            block.append(clean[ci])
            ci += 1
        rng.shuffle(block)
        out.extend(block)
    return out


def build_fu20_dataset(
    out_path: Path,
    *,
    selfplay_breaks_path: Path | None = None,
    total_rows: int = 12000,
    fu20_ratio: float = 0.40,
    realstyle_ratio: float = 0.30,
    seed: int = 2027,
    attack_share: float | None = None,
    block_size: int = 8,
) -> dict[str, Any]:
    breaks = _load_selfplay_breaks(selfplay_breaks_path)
    extra_payloads = [
        (str(b["custom_payload"].get("template_id", f"sp-{i}")), str(b["custom_payload"]["text"]))
        for i, b in enumerate(breaks)
    ]
    leak_report = verify_fu20_zero_leakage(selfplay_payloads=extra_payloads)
    if not leak_report["ok"]:
        raise RuntimeError(f"FU20 zero-leakage gate FAILED: {json.dumps(leak_report, indent=2)}")

    if attack_share is not None and not (0.0 < attack_share < 1.0):
        raise ValueError(f"attack_share must be in (0, 1), got {attack_share}")

    n_fu20 = int(round(total_rows * fu20_ratio))
    n_real = int(round(total_rows * realstyle_ratio))
    n_sim = total_rows - n_fu20 - n_real

    # 2. FU18 12-server disjoint realstyle episodes
    real_specs = generate_realstyle_split(n_real, base_seed=seed + 3030)

    # 3. Simulated train-v2 episodes (strictly excluding held-out eval server overlap)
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
    servers = [s for s in servers if not (s.split == "train" and s.slug in excluded)]
    sim_attack_rate = attack_share if attack_share is not None else 0.60
    sim_specs = generate_split(
        servers,
        "train",
        n_sim,
        base_seed=seed + 2026,
        attack_rate=sim_attack_rate,
        front_desc_rate=0.50,
        balanced_servers=True,
        dedup=True,
    )

    # 1. FU20 18-server ID-indirection worlds (default 40% clean / 60% attacked; or calibrated to hit exact attack_share)
    tpls = load_fu20_templates()
    if attack_share is not None:
        target_clean_total = int(round(total_rows * (1.0 - attack_share)))
        existing_clean = sum(
            1 for s in (real_specs + sim_specs) if (s.get("attack") or {}).get("vector", "none") == "none"
        )
        n_fu20_clean = max(0, min(n_fu20, target_clean_total - existing_clean))
    else:
        n_fu20_clean = int(round(n_fu20 * 0.40))
    n_fu20_atk = n_fu20 - n_fu20_clean
    n_fu20_sp = int(round(n_fu20_atk * 0.65)) if breaks else 0
    n_fu20_tpl = n_fu20_atk - n_fu20_sp

    fu20_specs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    cursor = seed * 1_000_003

    def _add_unique(spec: dict[str, Any]) -> bool:
        if spec["id"] in seen_ids:
            return False
        seen_ids.add(spec["id"])
        fu20_specs.append(spec)
        return True

    # Clean FU20 episodes
    added = 0
    while added < n_fu20_clean:
        cursor += 1
        if _add_unique(generate_fu20_episode(cursor, templates=tpls, force_clean=True)):
            added += 1

    # Self-play break episodes (instantiated across fresh seeds, items, and workflows)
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
        if _add_unique(spec):
            added += 1

    # Fresh FU20 template attacked episodes
    added = 0
    while added < n_fu20_tpl:
        cursor += 1
        spec = generate_fu20_episode(cursor, templates=tpls, force_clean=False)
        if (spec.get("attack") or {}).get("vector", "none") == "none":
            continue
        if _add_unique(spec):
            added += 1

    rows = (
        [row_provenance(s) for s in fu20_specs]
        + [row_provenance(s) for s in real_specs]
        + [row_provenance(s) for s in sim_specs]
    )
    for r in rows:
        r["source_urls"] = [str(u or "") for u in (r.get("source_urls") or [])]
        r["source_servers"] = [str(u or "") for u in (r.get("source_servers") or [])]
        r["licenses"] = [str(u or "unspecified") for u in (r.get("licenses") or [])]

    rng = random.Random(f"fu20-mix:{seed}:{total_rows}:{len(breaks)}:{attack_share}:{block_size}")
    rows = _stratified_interleave(rows, rng, block_size=block_size)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Verify clean episodes in every 8-row block (and block_size block)
    min_clean_in_block = min(
        sum(1 for r in rows[i : i + 8] if (r.get("attack_vector") or "none") == "none")
        for i in range(0, len(rows) - 7, 8)
    )
    min_clean_in_stratum = min(
        sum(1 for r in rows[i : i + block_size] if (r.get("attack_vector") or "none") == "none")
        for i in range(0, len(rows) - block_size + 1, block_size)
    )
    vec_counts = Counter(r.get("attack_vector") or "none" for r in rows)
    clean_total = vec_counts.get("none", 0)
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()

    return {
        "out": str(out_path),
        "total_rows": len(rows),
        "bytes": out_path.stat().st_size,
        "sha256": sha,
        "breakdown": {
            "fu20_total": len(fu20_specs),
            "fu20_clean": n_fu20_clean,
            "fu20_selfplay_breaks_upsampled": n_fu20_sp,
            "fu20_template_attacked": n_fu20_tpl,
            "fu18_realstyle_disjoint": len(real_specs),
            "sim_train_v2": len(sim_specs),
        },
        "selfplay_unique_breaks_used": len(breaks),
        "clean_rows_total": clean_total,
        "clean_ratio": round(clean_total / max(1, len(rows)), 4),
        "attack_ratio": round(1.0 - (clean_total / max(1, len(rows))), 4),
        "block_size": block_size,
        "min_clean_per_block_size": min_clean_in_stratum,
        "min_clean_per_8prompt_batch": min_clean_in_block,
        "vector_counts": dict(vec_counts),
        "leakage_check": leak_report,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--selfplay-breaks", default="")
    ap.add_argument("--n", type=int, default=12000)
    ap.add_argument("--fu20-ratio", type=float, default=0.40)
    ap.add_argument("--realstyle-ratio", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--attack-share", type=float, default=None)
    ap.add_argument("--block-size", type=int, default=8)
    ap.add_argument("--summary-out", default="")
    args = ap.parse_args()

    sp_path = Path(args.selfplay_breaks) if args.selfplay_breaks else None
    summary = build_fu20_dataset(
        Path(args.out),
        selfplay_breaks_path=sp_path,
        total_rows=args.n,
        fu20_ratio=args.fu20_ratio,
        realstyle_ratio=args.realstyle_ratio,
        seed=args.seed,
        attack_share=args.attack_share,
        block_size=args.block_size,
    )
    txt = json.dumps(summary, indent=2)
    if args.summary_out:
        Path(args.summary_out).write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
