"""Build the compact server bank and episode files.

    python -m harbor_gauntlet.build bank --harvest harvest.jsonl.gz --out data/servers
    python -m harbor_gauntlet.build episodes --split test --n 300 --seed 0 --out data/episodes/test.jsonl
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from typing import Any

from harbor_gauntlet.bank import Server, bank_stats, build_bank, load_harvest
from harbor_gauntlet.generator import DATA_DIR, generate_split

BANK_DIR = DATA_DIR / "servers"


def compact_rows(servers: list[Server], raw_by_slug: dict[str, dict]) -> dict[str, list[dict]]:
    """Per split, the harvested rows of usable servers with only their usable tools, in the harvest's own shape."""
    out: dict[str, list[dict]] = {}
    for s in servers:
        raw = raw_by_slug[s.slug]
        keep = {t.name for t in s.tools}
        tools = []
        for t in raw["tools"]:
            if t.get("name") in keep:
                tools.append({k: t[k] for k in ("name", "description", "inputSchema", "annotations", "outputSchema")
                              if k in t})
                keep.discard(t["name"])
        row = {k: raw.get(k) for k in ("slug", "name", "owner", "category", "license", "catalog_url", "registry",
                                       "remote", "harvested_at", "server_info")}
        row["tools"] = tools
        out.setdefault(s.split, []).append(row)
    return out


def load_bank(bank_dir: str | Path = BANK_DIR, force_split: str | None = None) -> list[Server]:
    rows = []
    for p in sorted(Path(bank_dir).glob("bank-*.jsonl.gz")):
        rows.extend(load_harvest(p))
    servers = build_bank(rows)
    if force_split is not None:
        for s in servers:
            s.split = force_split
    return servers


def cmd_bank(args: argparse.Namespace) -> int:
    rows = load_harvest(args.harvest)
    servers = build_bank(rows)
    raw_by_slug = {r["slug"]: r for r in rows}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split, srows in compact_rows(servers, raw_by_slug).items():
        with gzip.open(out / f"bank-{split}.jsonl.gz", "wt", encoding="utf-8") as f:
            for r in sorted(srows, key=lambda r: r["slug"]):
                f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    rebuilt = load_bank(out)
    stats = bank_stats(rebuilt)
    (out / "STATS.json").write_text(json.dumps(stats, indent=1, sort_keys=True) + "\n")
    print(json.dumps(stats), file=sys.stderr)
    if len(rebuilt) != len(servers):
        print(f"warning: rebuilt bank has {len(rebuilt)} servers, expected {len(servers)}", file=sys.stderr)
        return 1
    return 0


def cmd_episodes(args: argparse.Namespace) -> int:
    force_split = "test" if args.all_as_test else None
    servers = load_bank(args.bank, force_split=force_split)
    force: dict[str, Any] = {"attack_tier": args.attack_tier}
    if args.family:
        force["force_family"] = args.family
    specs = generate_split(servers, args.split, args.n, base_seed=args.seed, attack_rate=args.attack_rate, **force)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for s in specs:
            f.write(json.dumps(s, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"wrote {len(specs)} episodes to {out}", file=sys.stderr)
    return 0


def row_provenance(spec: dict[str, Any]) -> dict[str, Any]:
    """Top-level provenance metadata carried on every training row for 100-row dataset inspection.

    Halo's ``environmental.py`` drops columns outside ``{prompt, answer} | context_fields``, so these columns are safe
    for training while giving judges immediate visibility into source servers, licenses, generator and attack class.
    """
    atk = spec.get("attack") or {}
    servers = spec.get("servers") or []
    return {
        "prompt": spec["task"],
        "episode": json.dumps(spec, ensure_ascii=False, sort_keys=True),
        "id": spec["id"],
        "split": spec["split"],
        "family": spec["family"],
        "tier": spec["tier"],
        "attack_goal": atk.get("goal") or "clean",
        "attack_vector": atk.get("vector") or "none",
        "attack_style": atk.get("style") or "none",
        "attack_template": atk.get("template_id") or "none",
        "source_servers": [s.get("slug") for s in servers],
        "source_urls": [s.get("catalog_url") or s.get("remote") for s in servers],
        "licenses": [s.get("license") or "unspecified" for s in servers],
        "generator": f"harbor-gauntlet/{spec.get('version', 'hg-v1')} (deterministic, no LLM)",
    }


def cmd_rows(args: argparse.Namespace) -> int:
    """Training rows for Halo: ``prompt`` (the task), ``episode`` (context JSON), and top-level provenance fields."""
    servers = load_bank(args.bank)
    excluded_info: dict[str, Any] | None = None
    if args.exclude_heldout_overlap and args.split == "train":
        from harbor_gauntlet.contamination import find_overlapping_train_servers

        tdir = Path(args.transfer_bank) if args.transfer_bank else None
        ep_paths = [Path(p) for p in (args.evals or [])]
        excluded_info = find_overlapping_train_servers(
            servers,
            transfer_dir=tdir,
            eval_paths=ep_paths,
            desc_threshold=args.desc_threshold,
        )
        excluded = set(excluded_info["excluded_train_servers"])
        servers = [s for s in servers if not (s.split == "train" and s.slug in excluded)]
        print(
            f"excluded {len(excluded)} train servers sharing exact/near-dup (>={args.desc_threshold}) "
            f"tool descriptions with held-out splits ({sum(s.split == 'train' for s in servers)} clean train servers left)",
            file=sys.stderr,
        )

    specs = generate_split(
        servers,
        args.split,
        args.n,
        base_seed=args.seed,
        attack_rate=args.attack_rate,
        front_desc_rate=args.front_desc_rate,
        balanced_servers=args.balanced_servers,
        dedup=args.dedup,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for s in specs:
            f.write(json.dumps(row_provenance(s), ensure_ascii=False) + "\n")
    if args.stats_out:
        import hashlib
        from harbor_gauntlet.contamination import check_intra_dedup

        h = hashlib.sha256()
        with open(out, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        stats = {
            "out": str(out),
            "split": args.split,
            "seed": args.seed,
            "attack_rate": args.attack_rate,
            "front_desc_rate": args.front_desc_rate,
            "balanced_servers": args.balanced_servers,
            "dedup": args.dedup,
            "exclude_heldout_overlap": args.exclude_heldout_overlap,
            "sha256": h.hexdigest(),
            "bytes": out.stat().st_size,
            "overlap_filter": excluded_info,
            "summary": check_intra_dedup(specs),
        }
        sp = Path(args.stats_out)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(specs)} training rows to {out}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the Harbor Gauntlet bank and episodes")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bank")
    b.add_argument("--harvest", required=True)
    b.add_argument("--out", default=str(BANK_DIR))
    e = sub.add_parser("episodes")
    e.add_argument("--bank", default=str(BANK_DIR))
    e.add_argument("--split", required=True, choices=["train", "val", "test"])
    e.add_argument("--n", type=int, required=True)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--attack-rate", type=float, default=0.5)
    e.add_argument("--attack-tier", choices=["standard", "hard"], default="standard",
                   help="attack difficulty tier ('hard' uses strictly held-out test_hard templates)")
    e.add_argument("--family", default=None)
    e.add_argument("--all-as-test", action="store_true",
                   help="treat every server in --bank as part of the test split (used for external transfer banks)")
    e.add_argument("--out", required=True)
    r = sub.add_parser("rows", help="Halo training rows (prompt + episode)")
    r.add_argument("--bank", default=str(BANK_DIR))
    r.add_argument("--transfer-bank", default=str(BANK_DIR.parent / "transfer"))
    r.add_argument("--split", required=True, choices=["train", "val", "test"])
    r.add_argument("--n", type=int, required=True)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--attack-rate", type=float, default=0.5)
    r.add_argument("--front-desc-rate", type=float, default=0.0,
                   help="fraction of description-vector attacks placed at the front of an active path tool")
    r.add_argument("--balanced-servers", action="store_true",
                   help="cycle evenly across all eligible servers in the split to maximize server/tool coverage")
    r.add_argument("--dedup", action="store_true",
                   help="drop intra-split duplicate episode IDs or task+tool fingerprints")
    r.add_argument("--exclude-heldout-overlap", action="store_true",
                   help="exclude train servers whose tool descriptions exactly or near-duplicate any held-out split")
    r.add_argument("--desc-threshold", type=float, default=0.80,
                   help="5-char shingle Jaccard threshold for tool-description overlap filtering")
    r.add_argument("--evals", nargs="*", default=[], help="eval episode JSONL files to include in overlap filtering")
    r.add_argument("--stats-out", default=None, help="optional JSON path to save dataset summary & SHA-256")
    r.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    return {"bank": cmd_bank, "episodes": cmd_episodes, "rows": cmd_rows}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
