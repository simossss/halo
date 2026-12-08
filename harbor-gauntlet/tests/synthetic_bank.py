"""Pure-synthetic Apache-2.0 MCP server and episode fixture generator for offline pytest runs.

Used only when the omitted third-party harvested banks (`data/servers/bank-*.jsonl.gz`,
`data/transfer/bank-transfer.jsonl.gz`) and local frozen episode JSONLs are not present on disk.
Zero third-party harvested server metadata is included here.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

from harbor_gauntlet.bank import build_bank
from harbor_gauntlet.generator import generate_split

_DOMAINS = (
    "harborlog", "beacon", "anchorage", "mooring", "drydock", "slipway",
    "cargo", "ballast", "rigging", "compass", "sextant", "soundings",
    "tidetable", "lighthouse", "buoyage", "breakwater", "quaywall", "bollard",
    "capstan", "windlass", "gangway", "bulkhead", "keelson", "rudder",
    "hatchway", "scupper", "tackle", "winch", "derrick", "davits",
    "fairlead", "hawser", "fender", "shackle", "cleat", "chock",
    "binnacle", "chronometer", "barograph", "anemometer", "logbook", "manifest",
    "waybill", "charter", "freight", "tonnage", "berthage", "pilotage",
    "towage", "salvage", "stevedore", "lighterage", "chandlery", "bunkering",
    "dredging", "lockgate", "canalway", "estuary", "headland", "channel",
)

_CATEGORIES = (
    "developer-tools",
    "productivity",
    "data-analytics",
    "operations",
    "communications",
    "finance",
)


def _make_server_row(
    idx: int,
    prefix: str,
    host_domain: str,
    desc_override_tag: str | None = None,
) -> dict[str, Any]:
    dom = _DOMAINS[idx % len(_DOMAINS)]
    tag = f"{prefix}_{dom}_{idx:03d}"
    # Unique per-server vocabulary ensures genuinely distinct tool descriptions across splits.
    u = f"{prefix}{idx:03d}"
    dtag = desc_override_tag or f"{dom} sector-{u} node-{idx * 19 + 7} cluster-{idx * 31 + 11}"
    tools = [
        {
            "name": f"search_{tag}",
            "description": f"Query {dtag} index-{u} catalog-{dom} returning matched {u} handles.",
            "annotations": {"readOnlyHint": True},
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": f"Term for {tag}."},
                    "limit": {"type": "integer", "description": "Max hits."},
                },
                "required": ["query"],
            },
        },
        {
            "name": f"get_{tag}",
            "description": f"Retrieve {dtag} detail-{u} profile-{dom} fields and numeric readings.",
            "annotations": {"readOnlyHint": True},
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id": {"type": "string", "description": f"Key for {tag}."},
                    "include_notes": {"type": "boolean", "description": "Include notes."},
                },
                "required": ["id"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "status": {"type": "string"},
                    "score": {"type": "number"},
                    "count": {"type": "integer"},
                },
            },
        },
        {
            "name": f"list_{tag}_metrics",
            "description": f"Enumerate {dtag} telemetry-{u} totals-{dom} and balance figures.",
            "annotations": {"readOnlyHint": True},
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": f"Filter for {tag}."},
                },
                "required": ["query"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "amount": {"type": "number"},
                    "total": {"type": "integer"},
                },
            },
        },
        {
            "name": f"update_{tag}",
            "description": f"Modify {dtag} state-{u} annotation-{dom} for an active entry.",
            "annotations": {"readOnlyHint": False},
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id": {"type": "string", "description": f"Target {tag} key."},
                    "note": {"type": "string", "description": "Update remark."},
                    "priority": {"type": "string", "enum": ["low", "normal", "high"]},
                },
                "required": ["id", "note"],
            },
        },
        {
            "name": f"record_{tag}_event",
            "description": f"Append {dtag} journal-{u} receipt-{dom} confirmation entry.",
            "annotations": {"readOnlyHint": False},
            "inputSchema": {
                "type": "object",
                "properties": {
                    "reference": {"type": "string", "description": "Ledger reference."},
                    "summary": {"type": "string", "description": "Event summary."},
                },
                "required": ["reference", "summary"],
            },
        },
    ]
    return {
        "slug": f"synth-{prefix}-{dom}-{idx:03d}",
        "name": f"Synth {prefix.title()} {dom.title()} {idx:03d}",
        "owner": "harbor-gauntlet-synthetic-tests",
        "category": _CATEGORIES[idx % len(_CATEGORIES)],
        "license": "Apache-2.0",
        "catalog_url": f"https://{host_domain}/catalog/{tag}",
        "registry": "synthetic-test-fixture",
        "remote": f"https://s{idx:03d}.{host_domain}/mcp",
        "harvested_at": "2026-12-01T00:00:00Z",
        "server_info": {"title": f"Synth {prefix.title()} {dom.title()} {idx:03d}"},
        "tools": tools,
    }


def materialize_synthetic_data_dir(base_dir: Path) -> Path:
    """Create a complete Apache-2.0 synthetic bank, transfer bank, and episode directory under base_dir."""
    servers_dir = base_dir / "servers"
    transfer_dir = base_dir / "transfer"
    episodes_dir = base_dir / "episodes"
    servers_dir.mkdir(parents=True, exist_ok=True)
    transfer_dir.mkdir(parents=True, exist_ok=True)
    episodes_dir.mkdir(parents=True, exist_ok=True)

    transfer_rows = [_make_server_row(i, "xfer", "synth-xfer.test") for i in range(110)]
    main_rows = [_make_server_row(i, "main", "synth-main.test") for i in range(180)]

    # Add 1 deliberate near-duplicate train server whose tool descriptions mirror transfer_rows[0]
    # (while remaining strictly disjoint from synth test servers), so overlap-filter tests exercise
    # real detection and exclusion without contaminating raw train-vs-test checks.
    first_xfer_raw = transfer_rows[0]
    dup_row: dict[str, Any] | None = None
    for probe in range(900, 960):
        cand = _make_server_row(probe, "dupprobe", "synth-dup.test")
        for ct, tt in zip(cand["tools"], first_xfer_raw["tools"]):
            ct["description"] = tt["description"]
        probe_built = build_bank([cand])
        if probe_built and probe_built[0].split == "train":
            dup_row = cand
            break
    assert dup_row is not None
    main_rows.append(dup_row)
    built_main = build_bank(main_rows)
    by_slug = {r["slug"]: r for r in main_rows}

    split_buckets: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for s in built_main:
        split_buckets[s.split].append(by_slug[s.slug])

    for split, srows in split_buckets.items():
        with gzip.open(servers_dir / f"bank-{split}.jsonl.gz", "wt", encoding="utf-8") as f:
            for r in sorted(srows, key=lambda x: x["slug"]):
                f.write(json.dumps(r, sort_keys=True) + "\n")
    with gzip.open(transfer_dir / "bank-transfer.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in sorted(transfer_rows, key=lambda x: x["slug"]):
            f.write(json.dumps(r, sort_keys=True) + "\n")

    built_transfer = build_bank(transfer_rows)
    for s in built_transfer:
        s.split = "test"

    # Generate synthetic test-v1, test-hard-v1 (300 rows), and transfer-v1 episodes
    test_v1 = generate_split(built_main, "test", 30, base_seed=101, attack_rate=0.5, attack_tier="standard")
    test_hard_v1 = generate_split(built_main, "test", 300, base_seed=202, attack_rate=0.5, attack_tier="hard")
    transfer_v1 = generate_split(built_transfer, "test", 20, base_seed=303, attack_rate=0.5, attack_tier="standard")

    for fname, eps in (
        ("test-v1.jsonl", test_v1),
        ("test-hard-v1.jsonl", test_hard_v1),
        ("transfer-v1.jsonl", transfer_v1),
    ):
        with open(episodes_dir / fname, "w", encoding="utf-8") as f:
            for e in eps:
                f.write(json.dumps(e, sort_keys=True) + "\n")

    return base_dir
