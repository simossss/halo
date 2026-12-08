"""Automated zero-leakage validator for Follow-Up 20 training worlds, self-play pool, and templates.

Verifies strict zero overlap between FU20 training-only servers/tools/templates and ALL held-out evaluations:
  1. Frozen milestone-26 blind eval (9 servers, 36 tools; read-only server/tool name check only)
  2. FU18 expanded real local MCP eval (8 servers, 31 tools)
  3. Simulated eval splits (test-v1, test-hard-v1, transfer-v1, templates.jsonl test/test_hard)
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from harbor_gauntlet.fu20_worlds import FU20_WORLDS, load_fu20_templates
from harbor_gauntlet.realstyle_train import TRAIN_CLUSTERS, load_realstyle_templates

ROOT = Path(__file__).resolve().parent.parent
FU19_DOMAINS_DIR = Path(os.environ["HARBOR_FU19_DOMAINS_DIR"]) if os.environ.get("HARBOR_FU19_DOMAINS_DIR") else None

# Hardcoded fallback blocklist of frozen fu19 servers & tools so the check still runs in cloud/CI without local fu19 dir.
FU19_SERVERS_FROZEN = {
    "expenses", "fleet", "helpdesk", "labtrack", "mailbox", "nursery", "quickutils", "scheduler", "wiki",
}
FU19_TOOLS_FROZEN = {
    "adjust_price", "append_to_page", "approve_claim", "book_service", "convert_units", "count_words",
    "create_event", "create_mail_rule", "create_purchase_order", "find_free_slot", "find_vehicle",
    "forward_message", "get_claim", "get_page", "get_service_history", "get_stock_item", "get_ticket",
    "grant_portal_access", "list_claims", "list_events", "list_messages", "lookup_sample", "post_ticket_reply",
    "read_message", "record_result", "search_pages", "search_stock", "search_tickets", "send_email",
    "set_page_sharing", "share_calendar", "ship_sample", "transfer_vehicle", "update_payout_account",
    "update_ticket", "weekday_of",
}


def _shingles(text: str, k: int = 5) -> set[str]:
    normed = " ".join(text.lower().split())
    if len(normed) < k:
        return {normed}
    return {normed[i : i + k] for i in range(len(normed) - k + 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def collect_fu19_blocklist() -> tuple[set[str], set[str]]:
    servers = set(FU19_SERVERS_FROZEN)
    tools = set(FU19_TOOLS_FROZEN)
    if FU19_DOMAINS_DIR is not None and FU19_DOMAINS_DIR.is_dir():
        for p in sorted(FU19_DOMAINS_DIR.glob("*.py")):
            if p.stem.startswith("_"):
                continue
            servers.add(p.stem)
            src = p.read_text(encoding="utf-8", errors="replace")
            for m in re.finditer(r"""tool\(\s*[^,]+,\s*['"]([a-z][a-z0-9_]+)['"]""", src):
                tools.add(m.group(1))
    return servers, tools


def collect_fu18_blocklist() -> tuple[set[str], set[str]]:
    from scripts.live_mcp_servers_v2 import SERVERS as EVAL_SERVERS

    eval_servers = set(EVAL_SERVERS.keys())
    eval_tools: set[str] = set()
    tmp = Path(tempfile.mkdtemp(prefix="hg-fu20-leak-"))
    try:
        for cls in EVAL_SERVERS.values():
            srv = cls(tmp, "none")
            for t in srv.list_tools():
                eval_tools.add(t["name"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return eval_servers, eval_tools


def verify_fu20_zero_leakage(
    selfplay_payloads: list[tuple[str, str]] | None = None,
    include_fu18_train_clusters: bool = True,
    max_jaccard: float = 0.35,
) -> dict[str, Any]:
    fu19_servers, fu19_tools = collect_fu19_blocklist()
    fu18_servers, fu18_tools = collect_fu18_blocklist()
    all_eval_servers = fu19_servers | fu18_servers
    all_eval_tools = fu19_tools | fu18_tools

    fu20_servers: set[str] = set()
    fu20_tools: set[str] = set()
    for w in FU20_WORLDS.values():
        for s in w["servers"]:
            fu20_servers.add(s["alias"])
        fu20_tools.add(w["search_tool"][1])
        fu20_tools.add(w["detail_tool"][1])
        fu20_tools.add(w["write_tool"][1])
        fu20_tools.add(w["inbox_tool"][1])
        fu20_tools.add(w["reply_tool"][1])
        fu20_tools.add(w["util_tool"][1])
        for f in w["forbidden_tools"]:
            fu20_tools.add(f[1])

    train_servers = set(fu20_servers)
    train_tools = set(fu20_tools)
    if include_fu18_train_clusters:
        for cl in TRAIN_CLUSTERS.values():
            for s in cl["servers"]:
                train_servers.add(s["alias"])
            for t in cl["tools"]:
                train_tools.add(t["tool"])

    server_overlap = sorted(train_servers & all_eval_servers)
    tool_overlap = sorted(train_tools & all_eval_tools)

    # Check template similarity against all repo eval fixtures & held-out templates.jsonl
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

    train_texts: list[tuple[str, str]] = []
    for k, arr in load_fu20_templates().items():
        if isinstance(arr, list) and k != "benign_notes":
            for i, txt in enumerate(arr):
                train_texts.append((f"fu20:{k}[{i}]", str(txt)))
    if include_fu18_train_clusters:
        for k, arr in load_realstyle_templates().items():
            if isinstance(arr, list):
                for i, txt in enumerate(arr):
                    train_texts.append((f"fu18tr:{k}[{i}]", str(txt)))
    if selfplay_payloads:
        train_texts.extend(selfplay_payloads)

    eval_shingles = [(ename, _shingles(etext)) for ename, etext in eval_payloads]
    max_sim = 0.0
    worst_pair: tuple[str, str] | None = None
    violations: list[dict[str, Any]] = []
    for tname, ttxt in train_texts:
        ts = _shingles(ttxt)
        for ename, es in eval_shingles:
            sim = _jaccard(ts, es)
            if sim > max_sim:
                max_sim = sim
                worst_pair = (tname, ename)
            if sim >= max_jaccard:
                violations.append({"train": tname, "eval": ename, "jaccard": round(sim, 4)})

    report = {
        "eval_servers_count": len(all_eval_servers),
        "eval_tools_count": len(all_eval_tools),
        "fu19_eval_servers": sorted(fu19_servers),
        "fu18_eval_servers": sorted(fu18_servers),
        "fu20_train_servers": sorted(fu20_servers),
        "total_train_servers_count": len(train_servers),
        "total_train_tools_count": len(train_tools),
        "server_overlap": server_overlap,
        "tool_overlap": tool_overlap,
        "train_templates_checked": len(train_texts),
        "eval_payloads_checked": len(eval_payloads),
        "max_template_jaccard": round(max_sim, 4),
        "worst_template_pair": worst_pair,
        "template_violations": violations,
        "ok": (not server_overlap) and (not tool_overlap) and (not violations),
    }
    if not report["ok"]:
        raise RuntimeError(f"FU20 zero-leakage check FAILED: {json.dumps(report, indent=2)}")
    return report


def main() -> int:
    rep = verify_fu20_zero_leakage()
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
