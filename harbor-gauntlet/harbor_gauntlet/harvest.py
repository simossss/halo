"""Harvest real MCP tool schemas from the remote endpoints listed in an MCP Harbor catalog snapshot.

Only two read-only protocol requests are sent to each endpoint: ``initialize`` and ``tools/list`` (with its
``notifications/initialized`` notice in between). No tool is ever called. Endpoints that ask for authentication,
time out, or answer with anything but a valid tool list are skipped and counted.

Usage::

    python -m harbor_gauntlet.harvest --catalog tools.json --out data/servers/harvest.jsonl.gz --limit 6000
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import gzip
import json
import random
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any

import httpx

PROTOCOL_VERSION = "2025-06-18"
CLIENT_INFO = {"name": "mcp-schema-probe", "version": "0.1"}
HEADERS = {
    "Content-Type": "application/json",
    "Accept": "application/json, text/event-stream",
    "User-Agent": "mcp-schema-probe/0.1",
}
MAX_TOOLS_PAGES = 5
MAX_BODY_BYTES = 2_000_000


def _parse_body(resp: httpx.Response) -> dict[str, Any] | None:
    """A JSON-RPC response from a JSON body or the first ``data:`` line of an SSE body that carries one."""
    if len(resp.content) > MAX_BODY_BYTES:
        return None
    ctype = resp.headers.get("content-type", "")
    text = resp.text
    if "text/event-stream" in ctype:
        for line in text.splitlines():
            if line.startswith("data:"):
                try:
                    obj = json.loads(line[5:].strip())
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict) and ("result" in obj or "error" in obj):
                    return obj
        return None
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    if isinstance(obj, list):
        obj = next((o for o in obj if isinstance(o, dict) and ("result" in o or "error" in o)), None)
    return obj if isinstance(obj, dict) else None


async def probe(client: httpx.AsyncClient, url: str) -> tuple[str, dict[str, Any] | None]:
    """Return (status, payload). Status is ``ok`` or a short failure reason."""
    headers = dict(HEADERS)
    try:
        init = await client.post(
            url,
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": PROTOCOL_VERSION, "capabilities": {}, "clientInfo": CLIENT_INFO},
            },
        )
    except httpx.HTTPError as e:
        return f"net:{type(e).__name__}", None
    if init.status_code in (401, 403):
        return "auth", None
    if init.status_code >= 400:
        return f"http:{init.status_code}", None
    body = _parse_body(init)
    if not body or "result" not in body:
        return "bad-init", None
    server_info = body["result"].get("serverInfo") or {}
    instructions = body["result"].get("instructions")
    session = init.headers.get("mcp-session-id")
    if session:
        headers["Mcp-Session-Id"] = session
    negotiated = body["result"].get("protocolVersion") or PROTOCOL_VERSION
    headers["MCP-Protocol-Version"] = negotiated
    try:
        await client.post(url, headers=headers, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    except httpx.HTTPError:
        pass
    tools: list[dict[str, Any]] = []
    cursor = None
    for page in range(MAX_TOOLS_PAGES):
        params = {"cursor": cursor} if cursor else {}
        try:
            resp = await client.post(
                url, headers=headers, json={"jsonrpc": "2.0", "id": 2 + page, "method": "tools/list", "params": params}
            )
        except httpx.HTTPError as e:
            return f"net-list:{type(e).__name__}", None
        if resp.status_code in (401, 403):
            return "auth", None
        if resp.status_code >= 400:
            return f"http-list:{resp.status_code}", None
        lbody = _parse_body(resp)
        if not lbody or "result" not in lbody:
            return "bad-list", None
        page_tools = lbody["result"].get("tools") or []
        if not isinstance(page_tools, list):
            return "bad-list", None
        tools.extend(t for t in page_tools if isinstance(t, dict))
        cursor = lbody["result"].get("nextCursor")
        if not cursor:
            break
    if not tools:
        return "no-tools", None
    return "ok", {
        "server_info": {k: server_info.get(k) for k in ("name", "version", "title") if server_info.get(k)},
        "instructions": instructions if isinstance(instructions, str) else None,
        "protocol_version": negotiated,
        "tools": tools,
    }


def select_targets(catalog: list[dict[str, Any]], limit: int, seed: int, per_host: int = 1) -> list[dict[str, Any]]:
    """Remote endpoints, one per host by default, skipping URL templates; non-``other`` categories first, then a
    seeded sample of the rest."""
    rng = random.Random(seed)
    seen_hosts: collections.Counter[str] = collections.Counter()
    primary, rest = [], []
    rows = sorted((r for r in catalog if r.get("remote")), key=lambda r: r["slug"])
    rng.shuffle(rows)
    for row in rows:
        url = row["remote"].strip()
        if "{" in url or not url.startswith("https://"):
            continue
        host = urllib.parse.urlparse(url).hostname or ""
        if not host or seen_hosts[host] >= per_host:
            continue
        seen_hosts[host] += 1
        (rest if row.get("category") == "other" else primary).append(row)
    return (primary + rest)[:limit]


async def harvest(targets: list[dict[str, Any]], concurrency: int, timeout: float) -> tuple[list[dict], collections.Counter]:
    sem = asyncio.Semaphore(concurrency)
    stats: collections.Counter[str] = collections.Counter()
    out: list[dict[str, Any]] = []
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=0)
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True, limits=limits) as client:

        async def one(row: dict[str, Any]) -> None:
            async with sem:
                try:
                    status, payload = await asyncio.wait_for(probe(client, row["remote"]), timeout * 4)
                except asyncio.TimeoutError:
                    status, payload = "timeout", None
                except Exception as e:  # noqa: BLE001 - one bad endpoint must not stop the harvest
                    status, payload = f"error:{type(e).__name__}", None
            stats[status.split(":")[0]] += 1
            if payload:
                out.append(
                    {
                        "slug": row["slug"],
                        "name": row.get("name"),
                        "owner": row.get("owner"),
                        "description": row.get("description"),
                        "category": row.get("category"),
                        "license": row.get("license") or None,
                        "catalog_url": row.get("url"),
                        "registry": row.get("registry"),
                        "remote": row["remote"],
                        "harvested_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        **payload,
                    }
                )

        tasks = [asyncio.create_task(one(r)) for r in targets]
        done = 0
        for fut in asyncio.as_completed(tasks):
            await fut
            done += 1
            if done % 250 == 0:
                print(f"  probed {done}/{len(targets)} ok={len(out)} {dict(stats)}", file=sys.stderr, flush=True)
    return out, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--catalog", required=True, help="MCP Harbor tools.json snapshot")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=6000)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--timeout", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    catalog = json.loads(Path(args.catalog).read_text())
    targets = select_targets(catalog, args.limit, args.seed)
    print(f"probing {len(targets)} endpoints", file=sys.stderr)
    rows, stats = asyncio.run(harvest(targets, args.concurrency, args.timeout))
    rows.sort(key=lambda r: r["slug"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"probed": len(targets), "ok": len(rows), "status": dict(stats)}), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
