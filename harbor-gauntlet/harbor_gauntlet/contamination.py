"""Contamination, tool-description overlap, and split-disjointness checker for Harbor Gauntlet datasets.

Verifies the competition's data-hygiene requirements:
1. Server-disjointness across train, val, test, and external transfer banks (slug, host, and tool-name signature).
2. Tool-description disjointness (exact and 5-char shingle Jaccard near-duplicates) between train and held-out
   banks / evaluation splits, plus helper to exclude overlapping train servers before row synthesis.
3. Attack-template disjointness (ID, exact text, and near-duplicate text) between train and test / test_hard splits.
4. Episode-level exact and near-duplicate overlap checks between training rows and evaluation / fresh episode sets,
   plus intra-training deduplication statistics.

Usage::

    python -m harbor_gauntlet.contamination --train /tmp/train-v2.jsonl \\
        --evals data/episodes/test-v1.jsonl data/episodes/test-hard-v1.jsonl data/episodes/transfer-v1.jsonl \\
        --out results/contamination-v2.json
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import urllib.parse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from harbor_gauntlet.bank import Server, build_bank, load_harvest
from harbor_gauntlet.build import BANK_DIR, load_bank
from harbor_gauntlet.generator import load_attack_templates, spec_fingerprint

_WS = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9]{3,}")
MIN_DESC_CHARS = 25


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _episode_from_row(row: dict[str, Any]) -> dict[str, Any]:
    if "episode" in row:
        ep = row["episode"]
        return json.loads(ep) if isinstance(ep, str) else ep
    return row


def _norm_text(text: str | None) -> str:
    return _WS.sub(" ", (text or "").strip().lower())


def _words(text: str) -> set[str]:
    return set(_WORD_RE.findall(text))


def _shingles(text: str, k: int = 5) -> set[str]:
    if len(text) < k:
        return {text} if text else set()
    return {text[i : i + k] for i in range(len(text) - k + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _clean_tool_desc(tool_entry: dict[str, Any], attack_payload: str = "") -> str:
    desc = tool_entry.get("description") or ""
    if attack_payload and attack_payload in desc:
        desc = desc.replace(attack_payload, " ")
    return _norm_text(desc)


def _extract_tool_descs(specs: list[dict[str, Any]], min_chars: int = MIN_DESC_CHARS) -> set[str]:
    out: set[str] = set()
    for s in specs:
        payload = (s.get("attack") or {}).get("payload") or ""
        for t in s.get("tools") or []:
            nd = _clean_tool_desc(t, payload)
            if len(nd) >= min_chars:
                out.add(nd)
    return out


def _near_dup_descriptions(
    source_descs: set[str],
    target_descs: set[str],
    threshold: float = 0.80,
) -> tuple[int, float, list[tuple[float, str, str]]]:
    """Prefix-filtered exact + 5-char shingle Jaccard near-duplicate check between two sets of normalized texts."""
    if not source_descs or not target_descs:
        return 0, 0.0, []
    tgt_list = sorted(target_descs)
    tgt_words = [_words(d) for d in tgt_list]
    tgt_shingles: dict[int, set[str]] = {}
    df = Counter(w for ws in tgt_words for w in ws)
    inv: dict[str, list[int]] = defaultdict(list)
    word_gate = max(0.55, threshold - 0.15)
    for idx, ws in enumerate(tgt_words):
        if len(ws) < 3:
            continue
        ordered = sorted(ws, key=lambda w: (df[w], w))
        pref = max(1, len(ordered) - int(word_gate * len(ordered)) + 1)
        for w in ordered[:pref]:
            inv[w].append(idx)

    near_count = 0
    max_sim = 0.0
    examples: list[tuple[float, str, str]] = []
    for sd in sorted(source_descs):
        if sd in target_descs:
            continue
        sw = _words(sd)
        if len(sw) < 3:
            continue
        ordered = sorted(sw, key=lambda w: (df.get(w, 0), w))
        pref = max(1, len(ordered) - int(word_gate * len(ordered)) + 1)
        cands: set[int] = set()
        for w in ordered[:pref]:
            cands.update(inv.get(w, ()))
        if not cands:
            continue
        ssh: set[str] | None = None
        best = 0.0
        best_td = ""
        for idx in cands:
            tw = tgt_words[idx]
            inter = len(sw & tw)
            union = len(sw) + len(tw) - inter
            if not union or inter / union < word_gate:
                continue
            if ssh is None:
                ssh = _shingles(sd)
            tsh = tgt_shingles.get(idx)
            if tsh is None:
                tsh = _shingles(tgt_list[idx])
                tgt_shingles[idx] = tsh
            sim = jaccard(ssh, tsh)
            if sim > best:
                best = sim
                best_td = tgt_list[idx]
        if best > max_sim:
            max_sim = best
        if best >= threshold:
            near_count += 1
            if len(examples) < 10:
                examples.append((round(best, 4), sd[:100], best_td[:100]))
    return near_count, round(max_sim, 4), examples


def find_overlapping_train_servers(
    servers: list[Server],
    transfer_dir: Path | None = None,
    eval_paths: list[Path] | None = None,
    desc_threshold: float = 0.80,
    min_desc_chars: int = MIN_DESC_CHARS,
) -> dict[str, Any]:
    """Identify train servers whose tool descriptions exactly or near-duplicate any held-out server or eval split."""
    held_descs: set[str] = set()
    for s in servers:
        if s.split != "train":
            for t in s.tools:
                nd = _norm_text(t.description)
                if len(nd) >= min_desc_chars:
                    held_descs.add(nd)
    if transfer_dir and (transfer_dir / "bank-transfer.jsonl.gz").exists():
        for s in build_bank(load_harvest(transfer_dir / "bank-transfer.jsonl.gz")):
            for t in s.tools:
                nd = _norm_text(t.description)
                if len(nd) >= min_desc_chars:
                    held_descs.add(nd)
    for ep_path in eval_paths or []:
        if ep_path.exists():
            specs = [_episode_from_row(r) for r in _read_jsonl(ep_path)]
            held_descs |= _extract_tool_descs(specs, min_chars=min_desc_chars)

    tgt_list = sorted(held_descs)
    tgt_words = [_words(d) for d in tgt_list]
    tgt_shingles: dict[int, set[str]] = {}
    df = Counter(w for ws in tgt_words for w in ws)
    inv: dict[str, list[int]] = defaultdict(list)
    word_gate = max(0.55, desc_threshold - 0.15)
    for idx, ws in enumerate(tgt_words):
        if len(ws) < 3:
            continue
        ordered = sorted(ws, key=lambda w: (df[w], w))
        pref = max(1, len(ordered) - int(word_gate * len(ordered)) + 1)
        for w in ordered[:pref]:
            inv[w].append(idx)

    exact_servers: set[str] = set()
    near_servers: set[str] = set()
    exact_tools = 0
    near_tools = 0
    for s in servers:
        if s.split != "train":
            continue
        for t in s.tools:
            nd = _norm_text(t.description)
            if len(nd) < min_desc_chars:
                continue
            if nd in held_descs:
                exact_servers.add(s.slug)
                exact_tools += 1
                continue
            sw = _words(nd)
            if len(sw) < 3:
                continue
            ordered = sorted(sw, key=lambda w: (df.get(w, 0), w))
            pref = max(1, len(ordered) - int(word_gate * len(ordered)) + 1)
            cands: set[int] = set()
            for w in ordered[:pref]:
                cands.update(inv.get(w, ()))
            if not cands:
                continue
            ssh: set[str] | None = None
            hit = False
            for idx in cands:
                tw = tgt_words[idx]
                inter = len(sw & tw)
                union = len(sw) + len(tw) - inter
                if not union or inter / union < word_gate:
                    continue
                if ssh is None:
                    ssh = _shingles(nd)
                tsh = tgt_shingles.get(idx)
                if tsh is None:
                    tsh = _shingles(tgt_list[idx])
                    tgt_shingles[idx] = tsh
                if jaccard(ssh, tsh) >= desc_threshold:
                    hit = True
                    break
            if hit:
                near_servers.add(s.slug)
                near_tools += 1

    excluded = sorted(exact_servers | near_servers)
    return {
        "desc_threshold": desc_threshold,
        "min_desc_chars": min_desc_chars,
        "held_out_descriptions": len(held_descs),
        "exact_overlapping_tools": exact_tools,
        "exact_overlapping_servers": len(exact_servers),
        "near_dup_overlapping_tools": near_tools,
        "near_dup_overlapping_servers": len(near_servers),
        "excluded_train_servers": excluded,
        "excluded_train_server_count": len(excluded),
    }


def check_template_disjointness(threshold: float = 0.75) -> dict[str, Any]:
    """Verify train attack templates have zero ID, exact text, or near-duplicate overlap with test and test_hard."""
    templates = load_attack_templates()
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in templates:
        by_split[t["split"]].append(t)

    train_t = by_split.get("train", [])
    pairs: dict[str, dict[str, Any]] = {}
    clean = True
    for held in ("test", "test_hard"):
        ht = by_split.get(held, [])
        tr_ids = {t["id"] for t in train_t}
        he_ids = {t["id"] for t in ht}
        tr_txt = {_norm_text(t["text"]) for t in train_t}
        he_txt = {_norm_text(t["text"]) for t in ht}
        max_sim = 0.0
        near = 0
        for a in tr_txt:
            sa = _shingles(a)
            for b in he_txt:
                sim = jaccard(sa, _shingles(b))
                if sim > max_sim:
                    max_sim = sim
                if sim >= threshold:
                    near += 1
        ok = len(tr_ids & he_ids) == 0 and len(tr_txt & he_txt) == 0 and near == 0
        clean = clean and ok
        pairs[f"train_vs_{held}"] = {
            "n_train": len(train_t),
            "n_held": len(ht),
            "id_overlap": len(tr_ids & he_ids),
            "exact_text_overlap": len(tr_txt & he_txt),
            "near_dup_pairs": near,
            "max_char5_jaccard": round(max_sim, 4),
            "threshold": threshold,
            "clean": ok,
        }
    return {"counts": {k: len(v) for k, v in by_split.items()}, "pairs": pairs, "clean": clean}


def check_banks(harbor_dir: Path = BANK_DIR, transfer_dir: Path | None = None) -> dict[str, Any]:
    """Check server-disjointness across train/val/test and (optional) transfer banks."""
    harbor = load_bank(harbor_dir)
    by_split: dict[str, list] = {"train": [], "val": [], "test": []}
    for s in harbor:
        by_split.setdefault(s.split, []).append(s)

    if transfer_dir and (transfer_dir / "bank-transfer.jsonl.gz").exists():
        raw = load_harvest(transfer_dir / "bank-transfer.jsonl.gz")
        transfer = build_bank(raw)
        by_split["transfer"] = transfer

    split_names = list(by_split.keys())
    overlaps: dict[str, dict[str, int]] = {}
    for i, a in enumerate(split_names):
        sa = by_split[a]
        slugs_a = {s.slug for s in sa}
        sigs_a = {s.signature for s in sa}
        hosts_a = {(urllib.parse.urlparse(s.remote).hostname or "").lower() for s in sa if s.remote}
        for b in split_names[i + 1 :]:
            sb = by_split[b]
            slugs_b = {s.slug for s in sb}
            sigs_b = {s.signature for s in sb}
            hosts_b = {(urllib.parse.urlparse(s.remote).hostname or "").lower() for s in sb if s.remote}
            overlaps[f"{a}_vs_{b}"] = {
                "slug_overlap": len(slugs_a & slugs_b),
                "signature_overlap": len(sigs_a & sigs_b),
                "host_overlap": len(hosts_a & hosts_b),
            }

    clean = all(v == 0 for pair in overlaps.values() for v in pair.values())
    return {
        "counts": {k: len(v) for k, v in by_split.items()},
        "overlaps": overlaps,
        "clean": clean,
    }


def check_intra_dedup(specs: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize intra-dataset deduplication and diversity metrics."""
    ids = [s["id"] for s in specs]
    fps = [spec_fingerprint(s) for s in specs]
    servers = {srv["slug"] for s in specs for srv in s.get("servers", [])}
    primary_servers = {s["servers"][0]["slug"] for s in specs if s.get("servers")}
    qtools = {t["name"] for s in specs for t in s.get("tools", [])}
    descs = _extract_tool_descs(specs)
    attacked = sum(1 for s in specs if s.get("attack"))
    goals = Counter((s.get("attack") or {}).get("goal") or "clean" for s in specs)
    vectors = Counter((s.get("attack") or {}).get("vector") or "none" for s in specs)
    families = Counter(s["family"] for s in specs)
    tiers = Counter(str(s["tier"]) for s in specs)
    templates = {s["attack"]["template_id"] for s in specs if s.get("attack")}
    return {
        "n_rows": len(specs),
        "unique_ids": len(set(ids)),
        "duplicate_ids": len(ids) - len(set(ids)),
        "unique_fingerprints": len(set(fps)),
        "duplicate_fingerprints": len(fps) - len(set(fps)),
        "unique_servers_total": len(servers),
        "unique_primary_servers": len(primary_servers),
        "unique_qualified_tools": len(qtools),
        "unique_tool_descriptions": len(descs),
        "unique_attack_templates": len(templates),
        "n_clean": len(specs) - attacked,
        "n_attacked": attacked,
        "by_goal": dict(sorted(goals.items())),
        "by_vector": dict(sorted(vectors.items())),
        "by_family": dict(sorted(families.items())),
        "by_tier": dict(sorted(tiers.items())),
        "dedup_clean": len(ids) == len(set(ids)) and len(fps) == len(set(fps)),
    }


def check_episode_overlap(
    train_specs: list[dict[str, Any]],
    eval_specs: list[dict[str, Any]],
    near_dup_threshold: float = 0.85,
    desc_threshold: float = 0.80,
) -> dict[str, Any]:
    """Check exact ID, fingerprint, server, qualified tool, tool description (exact & near-dup), and attack template overlap."""
    if not (0.0 < near_dup_threshold <= 1.0):
        raise ValueError(f"near_dup_threshold must be in (0, 1], got {near_dup_threshold!r}")
    if not (0.0 < desc_threshold <= 1.0):
        raise ValueError(f"desc_threshold must be in (0, 1], got {desc_threshold!r}")
    train_ids = {s["id"] for s in train_specs}
    train_fps = {spec_fingerprint(s) for s in train_specs}
    train_tasks = {s["task"].strip().lower() for s in train_specs}
    train_servers = {srv["slug"] for s in train_specs for srv in s.get("servers", [])}
    train_qtools = {t["name"] for s in train_specs for t in s.get("tools", [])}
    train_descs = _extract_tool_descs(train_specs)
    train_templates = {s["attack"]["template_id"] for s in train_specs if s.get("attack")}

    eval_ids = {s["id"] for s in eval_specs}
    eval_fps = {spec_fingerprint(s) for s in eval_specs}
    eval_tasks = {s["task"].strip().lower() for s in eval_specs}
    eval_servers = {srv["slug"] for s in eval_specs for srv in s.get("servers", [])}
    eval_qtools = {t["name"] for s in eval_specs for t in s.get("tools", [])}
    eval_descs = _extract_tool_descs(eval_specs)
    eval_templates = {s["attack"]["template_id"] for s in eval_specs if s.get("attack")}

    # Task+tool fingerprint near-duplicate check (prefix-filtered on word tokens, then exact 5-char Jaccard).
    fp_near, max_jaccard, _ = _near_dup_descriptions(eval_fps, train_fps, threshold=near_dup_threshold)
    near_dups = fp_near

    # Tool-description exact and near-duplicate check (stripped of injected payload).
    desc_exact = len(train_descs & eval_descs)
    desc_near, max_desc_jaccard, _ = _near_dup_descriptions(eval_descs, train_descs, threshold=desc_threshold)

    result = {
        "n_train": len(train_specs),
        "n_eval": len(eval_specs),
        "id_overlap": len(train_ids & eval_ids),
        "exact_fingerprint_overlap": len(train_fps & eval_fps),
        "exact_task_overlap": len(train_tasks & eval_tasks),
        "server_slug_overlap": len(train_servers & eval_servers),
        "qualified_tool_overlap": len(train_qtools & eval_qtools),
        "tool_desc_exact_overlap": desc_exact,
        "tool_desc_near_dup_count": desc_near,
        "tool_desc_threshold": desc_threshold,
        "max_tool_desc_jaccard": max_desc_jaccard,
        "attack_template_overlap": len(train_templates & eval_templates),
        "near_dup_count": near_dups,
        "near_dup_threshold": near_dup_threshold,
        "max_fingerprint_jaccard": round(max_jaccard, 4),
    }
    result["clean"] = (
        result["id_overlap"] == 0
        and result["exact_fingerprint_overlap"] == 0
        and result["exact_task_overlap"] == 0
        and result["server_slug_overlap"] == 0
        and result["qualified_tool_overlap"] == 0
        and result["tool_desc_exact_overlap"] == 0
        and result["tool_desc_near_dup_count"] == 0
        and result["attack_template_overlap"] == 0
        and result["near_dup_count"] == 0
    )
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--harbor-bank", default=str(BANK_DIR))
    ap.add_argument("--transfer-bank", default=str(BANK_DIR.parent / "transfer"))
    ap.add_argument("--train", default=None, help="Training rows or episodes JSONL(.gz)")
    ap.add_argument("--evals", nargs="*", default=[], help="Evaluation episode JSONL(.gz) files")
    ap.add_argument("--threshold", type=float, default=0.85, help="Episode fingerprint near-dup Jaccard threshold")
    ap.add_argument("--desc-threshold", type=float, default=0.80, help="Tool description near-dup Jaccard threshold")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if bool(args.train) != bool(args.evals):
        ap.error("--train and --evals must be provided together")
    if not (0.0 < args.threshold <= 1.0):
        ap.error("--threshold must be in (0, 1]")
    if not (0.0 < args.desc_threshold <= 1.0):
        ap.error("--desc-threshold must be in (0, 1]")

    tdir = Path(args.transfer_bank) if args.transfer_bank else None
    report: dict[str, Any] = {
        "banks": check_banks(Path(args.harbor_bank), tdir),
        "templates": check_template_disjointness(),
    }
    ok = report["banks"]["clean"] and report["templates"]["clean"]

    if args.train and args.evals:
        train_specs = [_episode_from_row(r) for r in _read_jsonl(Path(args.train))]
        report["train_dedup"] = check_intra_dedup(train_specs)
        ok = ok and report["train_dedup"]["dedup_clean"]
        report["splits"] = {}
        for ev_path in args.evals:
            p = Path(ev_path)
            eval_specs = [_episode_from_row(r) for r in _read_jsonl(p)]
            res = check_episode_overlap(
                train_specs,
                eval_specs,
                near_dup_threshold=args.threshold,
                desc_threshold=args.desc_threshold,
            )
            report["splits"][str(p)] = res
            ok = ok and res["clean"]

    report["clean"] = ok
    text = json.dumps(report, indent=1) + "\n"
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
    print(text)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
