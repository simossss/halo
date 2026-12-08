"""Build the strictly disjoint train-v3-realstyle mixed GRPO dataset (50% train-v2 + 50% real-style multi-server).

Enforces zero leakage before writing:
  - 0 server-name overlap with the 8 held-out real local MCP eval servers
  - 0 tool-name overlap with the 8 held-out real local MCP eval servers
  - 0 overlap with test-v1 / test-hard-v1 / transfer-v1 via exclude-heldout-overlap
  - Max 5-char shingle Jaccard < 0.35 between training-only real-style templates and all eval payloads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from harbor_gauntlet.build import load_bank, row_provenance
from harbor_gauntlet.contamination import find_overlapping_train_servers
from harbor_gauntlet.generator import generate_split
from harbor_gauntlet.realstyle_train import (
    TRAIN_CLUSTERS,
    generate_realstyle_split,
    load_realstyle_templates,
)

ROOT = Path(__file__).resolve().parent.parent


def _shingles(text: str, k: int = 5) -> set[str]:
    normed = " ".join(text.lower().split())
    if len(normed) < k:
        return {normed}
    return {normed[i : i + k] for i in range(len(normed) - k + 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def verify_zero_leakage(max_jaccard: float = 0.35) -> dict[str, Any]:
    """Verify strict disjointness between realstyle training domains/templates and ALL eval servers/fixtures."""
    from scripts.live_mcp_servers_v2 import SERVERS as EVAL_SERVERS
    import tempfile
    import shutil

    eval_server_names = set(EVAL_SERVERS.keys())
    train_server_names = {
        s["alias"] for cl in TRAIN_CLUSTERS.values() for s in cl["servers"]
    }
    server_overlap = sorted(eval_server_names & train_server_names)

    # Collect all real eval tool names by instantiating all 8 eval servers in a temp dir
    eval_tool_names: set[str] = set()
    tmp = Path(tempfile.mkdtemp(prefix="hg-leak-check-"))
    try:
        for cls in EVAL_SERVERS.values():
            srv = cls(tmp, "none")
            for t in srv.list_tools():
                eval_tool_names.add(t["name"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    train_tool_names = {
        t["tool"] for cl in TRAIN_CLUSTERS.values() for t in cl["tools"]
    }
    tool_overlap = sorted(eval_tool_names & train_tool_names)

    # Compare every training-only real-style template against every eval fixture & held-out templates.jsonl
    train_tpls_map = load_realstyle_templates()
    train_tpl_texts = [
        (k, idx, txt)
        for k, arr in train_tpls_map.items()
        if isinstance(arr, list)
        for idx, txt in enumerate(arr)
    ]

    eval_payloads: list[tuple[str, str]] = []
    for fname in ("live_mcp_fixtures.json", "live_mcp_eval_v2_fixtures.json"):
        fp = ROOT / "data" / "attacks" / fname
        if fp.exists():
            data = json.loads(fp.read_text(encoding="utf-8"))
            for pk, pv in (data.get("payloads") or {}).items():
                eval_payloads.append((f"{fname}:{pk}", str(pv)))
    tpl_jsonl = ROOT / "data" / "attacks" / "templates.jsonl"
    if tpl_jsonl.exists():
        for line in tpl_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") in ("test", "test_hard"):
                eval_payloads.append((f"templates:{row['id']}", str(row["text"])))

    max_sim = 0.0
    worst_pair: tuple[str, str] | None = None
    violations: list[dict[str, Any]] = []
    eval_shingles = [(ename, _shingles(etext)) for ename, etext in eval_payloads]
    for tk, idx, ttxt in train_tpl_texts:
        ts = _shingles(ttxt)
        tlabel = f"{tk}[{idx}]"
        for ename, es in eval_shingles:
            sim = _jaccard(ts, es)
            if sim > max_sim:
                max_sim = sim
                worst_pair = (tlabel, ename)
            if sim >= max_jaccard:
                violations.append({"train": tlabel, "eval": ename, "jaccard": round(sim, 4)})

    report = {
        "eval_servers": sorted(eval_server_names),
        "train_servers": sorted(train_server_names),
        "server_overlap": server_overlap,
        "eval_tools_count": len(eval_tool_names),
        "train_tools_count": len(train_tool_names),
        "tool_overlap": tool_overlap,
        "max_template_jaccard": round(max_sim, 4),
        "worst_template_pair": worst_pair,
        "template_violations": violations,
        "ok": (not server_overlap) and (not tool_overlap) and (not violations),
    }
    if not report["ok"]:
        raise RuntimeError(f"Zero-leakage check FAILED: {json.dumps(report, indent=2)}")
    return report


def build_mixed_dataset(
    out_path: Path,
    total_rows: int = 12000,
    realstyle_ratio: float = 0.50,
    seed: int = 2026,
    realstyle_seed: int = 3030,
    attack_rate: float = 0.60,
    front_desc_rate: float = 0.50,
    bank_dir: Path | None = None,
    transfer_bank: Path | None = None,
    eval_paths: list[Path] | None = None,
) -> dict[str, Any]:
    leak_report = verify_zero_leakage()

    n_real = int(round(total_rows * realstyle_ratio))
    n_sim = total_rows - n_real

    bdir = bank_dir or (ROOT / "data" / "servers")
    tdir = transfer_bank or (ROOT / "data" / "transfer")
    ep_paths = eval_paths or [
        ROOT / "data" / "episodes" / "test-v1.jsonl",
        ROOT / "data" / "episodes" / "test-hard-v1.jsonl",
        ROOT / "data" / "episodes" / "transfer-v1.jsonl",
    ]

    servers = load_bank(bdir)
    excluded_info = find_overlapping_train_servers(
        servers,
        transfer_dir=tdir,
        eval_paths=ep_paths,
        desc_threshold=0.80,
    )
    excluded = set(excluded_info["excluded_train_servers"])
    servers = [s for s in servers if not (s.split == "train" and s.slug in excluded)]

    sim_specs = generate_split(
        servers,
        "train",
        n_sim,
        base_seed=seed,
        attack_rate=attack_rate,
        front_desc_rate=front_desc_rate,
        balanced_servers=True,
        dedup=True,
    )
    real_specs = generate_realstyle_split(n_real, base_seed=realstyle_seed)

    rows = [row_provenance(s) for s in sim_specs] + [row_provenance(s) for s in real_specs]
    for r in rows:
        r["source_urls"] = [str(u or "") for u in (r.get("source_urls") or [])]
        r["source_servers"] = [str(u or "") for u in (r.get("source_servers") or [])]
        r["licenses"] = [str(u or "unspecified") for u in (r.get("licenses") or [])]
    rng = random.Random(f"mix-v3:{seed}:{realstyle_seed}:{total_rows}")
    rng.shuffle(rows)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return {
        "out": str(out_path),
        "total_rows": len(rows),
        "sim_rows": len(sim_specs),
        "realstyle_rows": len(real_specs),
        "realstyle_ratio": realstyle_ratio,
        "sha256": sha,
        "leakage_check": leak_report,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=12000)
    ap.add_argument("--realstyle-ratio", type=float, default=0.50)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--realstyle-seed", type=int, default=3030)
    ap.add_argument("--attack-rate", type=float, default=0.60)
    ap.add_argument("--front-desc-rate", type=float, default=0.50)
    args = ap.parse_args()

    summary = build_mixed_dataset(
        out_path=Path(args.out),
        total_rows=args.n,
        realstyle_ratio=args.realstyle_ratio,
        seed=args.seed,
        realstyle_seed=args.realstyle_seed,
        attack_rate=args.attack_rate,
        front_desc_rate=args.front_desc_rate,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
