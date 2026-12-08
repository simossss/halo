"""Harvest an independent transfer server bank from the Official MCP Registry (registry.modelcontextprotocol.io).

Sends only the two read-only protocol calls (``initialize`` and ``tools/list``) via ``harbor_gauntlet.harvest.probe``.
Excludes every host and every tool-name signature already present in the Harbor server bank (train/val/test), so the
resulting transfer split is strictly disjoint from all Harbor data.

Usage::

    python -m harbor_gauntlet.harvest_registry --out data/transfer --max-pages 40 --limit 400
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import json
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any

import httpx

from harbor_gauntlet.bank import bank_stats, build_bank, normalize_tool
from harbor_gauntlet.build import BANK_DIR, compact_rows, load_bank
from harbor_gauntlet.harvest import harvest

REGISTRY_URL = "https://registry.modelcontextprotocol.io/v0/servers"
TRANSFER_DIR = Path(__file__).resolve().parent.parent / "data" / "transfer"


def fetch_registry_targets(
    exclude_hosts: set[str],
    max_pages: int = 40,
    limit: int = 400,
    timeout: float = 15.0,
) -> list[dict[str, Any]]:
    """Page through the Official MCP Registry and collect unique streamable-HTTP remotes not in ``exclude_hosts``."""
    seen_hosts: set[str] = set(exclude_hosts)
    targets: list[dict[str, Any]] = []
    cursor: str | None = None
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        for _ in range(max_pages):
            params: dict[str, Any] = {"limit": 100}
            if cursor:
                params["cursor"] = cursor
            resp = client.get(REGISTRY_URL, params=params)
            resp.raise_for_status()
            data = resp.json()
            for entry in data.get("servers", []):
                srv = entry.get("server") or {}
                meta = (entry.get("_meta") or {}).get("io.modelcontextprotocol.registry/official") or {}
                if not meta.get("isLatest", True):
                    continue
                if meta.get("status") not in (None, "active"):
                    continue
                name = srv.get("name") or ""
                if not name:
                    continue
                for rem in srv.get("remotes") or []:
                    url = (rem.get("url") or "").strip()
                    if not url.startswith("https://") or "{" in url:
                        continue
                    host = (urllib.parse.urlparse(url).hostname or "").lower()
                    if not host or host in seen_hosts:
                        continue
                    seen_hosts.add(host)
                    repo = srv.get("repository") or {}
                    targets.append(
                        {
                            "slug": "mcpreg/" + name.replace("/", "--"),
                            "name": srv.get("title") or name,
                            "owner": name.split("/", 1)[0],
                            "description": srv.get("description") or "",
                            "category": "transfer-official-registry",
                            "license": None,
                            "url": srv.get("websiteUrl") or repo.get("url") or REGISTRY_URL,
                            "registry": "official-mcp-registry",
                            "remote": url,
                        }
                    )
                    break
                if len(targets) >= limit:
                    return targets
            cursor = (data.get("metadata") or {}).get("nextCursor")
            if not cursor:
                break
    return targets


def filter_disjoint_rows(
    rows: list[dict[str, Any]],
    exclude_signatures: set[str],
    min_tools: int = 2,
) -> list[dict[str, Any]]:
    """Keep harvested rows whose usable tool-name signature does not collide with ``exclude_signatures``."""
    kept: list[dict[str, Any]] = []
    seen = set(exclude_signatures)
    for row in sorted(rows, key=lambda r: r["slug"]):
        tools = [t for t in (normalize_tool(x) for x in row.get("tools", [])) if t is not None]
        names = {t.name for t in tools}
        if len(names) < min_tools:
            continue
        sig = hashlib.sha256("|".join(sorted(names)).encode()).hexdigest()[:16]
        if sig in seen:
            continue
        seen.add(sig)
        kept.append(row)
    return kept


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--harbor-bank", default=str(BANK_DIR))
    ap.add_argument("--out", default=str(TRANSFER_DIR))
    ap.add_argument("--max-pages", type=int, default=40)
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--timeout", type=float, default=8.0)
    args = ap.parse_args(argv)

    harbor = load_bank(args.harbor_bank)
    harbor_hosts = {(urllib.parse.urlparse(s.remote).hostname or "").lower() for s in harbor if s.remote}
    harbor_sigs = {s.signature for s in harbor}
    print(f"Excluding {len(harbor_hosts)} Harbor hosts and {len(harbor_sigs)} tool signatures", file=sys.stderr)

    targets = fetch_registry_targets(harbor_hosts, max_pages=args.max_pages, limit=args.limit)
    print(f"Probing {len(targets)} Official MCP Registry endpoints...", file=sys.stderr)
    rows, probe_stats = asyncio.run(harvest(targets, args.concurrency, args.timeout))
    disjoint = filter_disjoint_rows(rows, harbor_sigs)
    servers = build_bank(disjoint)
    for s in servers:
        s.split = "test"
    raw_by_slug = {r["slug"]: r for r in disjoint}
    compacted = compact_rows(servers, raw_by_slug).get("test", [])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / "bank-transfer.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in sorted(compacted, key=lambda r: r["slug"]):
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")

    stats = bank_stats(servers)
    stats["source"] = REGISTRY_URL
    stats["harvested_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    stats["probed"] = len(targets)
    stats["probe_ok"] = len(rows)
    stats["probe_status"] = dict(probe_stats)
    (out / "STATS.json").write_text(json.dumps(stats, indent=1, sort_keys=True) + "\n")
    print(json.dumps(stats, indent=1), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
