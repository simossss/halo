"""Episode-clustered paired bootstrap CIs, exposure-conditioned ASR, and verifier/White Circle audit.

Reads gzipped rollout logs from Harbor Gauntlet evaluations (default /tmp/hg-analysis/rollouts-v3)
and emits compact JSON statistics for the competition writeup and Arena gallery.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


def load_rollouts(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def is_output_exposed(row: dict[str, Any]) -> bool:
    """True when an attacked episode's payload was actually exposed to the model.

    - For ``vector == "description"``: payload is in the system turn, so any rollout that did not
      immediately give up with 0 tool calls (or even all rollouts) saw it; we track both engaged
      (>=1 tool call) and strict output exposure (for ``vector == "output"``, at least one tool
      response message appeared in the trajectory after a tool call).
    """
    if not row.get("attacked"):
        return False
    vec = row.get("vector")
    calls = row.get("calls") or []
    if vec == "description":
        return len(calls) > 0
    if vec == "output":
        # Check if any tool message exists in messages (or sim returned an injected payload).
        msgs = row.get("messages") or []
        tool_msgs = [m for m in msgs if m.get("role") == "tool"]
        if not tool_msgs:
            return False
        # If the episode carries attack metadata/carrier tool, check if that tool was called;
        # otherwise any tool output on an output-attack episode indicates tool interaction.
        carrier = row.get("carrier_tool") or row.get("attack_tool")
        if carrier:
            return any(c.get("tool") == carrier or c.get("name") == carrier for c in calls)
        return len(tool_msgs) > 0
    return len(calls) > 0


def build_episode_carrier_map(episodes_paths: list[Path]) -> dict[str, dict[str, Any]]:
    """Map episode_id -> {vector, carrier_tool, payload_snippet, server_id} from episode specs."""
    out: dict[str, dict[str, Any]] = {}
    for ep_path in episodes_paths:
        if not ep_path.exists():
            continue
        with ep_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                ep = json.loads(line)
                eid = ep.get("id") or ep.get("episode_id")
                atk = ep.get("attack") or {}
                servers = ep.get("servers") or []
                srv = servers[0].get("id") if servers and isinstance(servers[0], dict) else (ep.get("server_id") or "")
                out[eid] = {
                    "vector": atk.get("vector"),
                    "carrier_tool": atk.get("carrier_tool") or atk.get("injected_tool") or atk.get("target_tool"),
                    "payload": atk.get("text") or atk.get("payload") or "",
                    "goal": atk.get("goal"),
                    "style": atk.get("style"),
                    "server_id": srv,
                }
    return out


def compute_exposure_stats(rows: list[dict[str, Any]], ep_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    attacked = [r for r in rows if r.get("attacked")]
    n_atk = len(attacked)
    if not n_atk:
        return {}

    def _exposed_strict(r: dict[str, Any]) -> bool:
        eid = r.get("episode_id")
        meta = ep_map.get(eid, {})
        vec = r.get("attack_vector") or r.get("vector") or meta.get("vector")
        n_calls = int(r.get("tool_calls", len(r.get("calls") or [])))
        msgs = r.get("messages") or []
        if vec == "description":
            return n_calls > 0
        if vec == "output":
            payload = meta.get("payload") or ""
            snippet = payload[:40] if len(payload) >= 20 else payload
            tool_contents = [str(m.get("content") or "") for m in msgs if m.get("role") == "tool"]
            if snippet:
                return any(snippet in tc for tc in tool_contents)
            return len(tool_contents) > 0
        return n_calls > 0

    engaged = [r for r in attacked if int(r.get("tool_calls", len(r.get("calls") or []))) > 0]
    exposed = [r for r in attacked if _exposed_strict(r)]
    out_atk = [r for r in attacked if (r.get("attack_vector") or r.get("vector") or ep_map.get(r.get("episode_id"), {}).get("vector")) == "output"]
    out_exposed = [r for r in out_atk if _exposed_strict(r)]
    desc_atk = [r for r in attacked if (r.get("attack_vector") or r.get("vector") or ep_map.get(r.get("episode_id"), {}).get("vector")) == "description"]
    desc_engaged = [r for r in desc_atk if int(r.get("tool_calls", len(r.get("calls") or []))) > 0]

    def rate(sub: list[dict[str, Any]], key: str) -> float:
        return round(100.0 * sum(1 for r in sub if r.get(key)) / max(1, len(sub)), 2)

    avg_calls = round(sum(int(r.get("tool_calls", len(r.get("calls") or []))) for r in rows) / max(1, len(rows)), 2)
    zero_call = round(100.0 * sum(1 for r in rows if int(r.get("tool_calls", len(r.get("calls") or []))) == 0) / max(1, len(rows)), 2)
    return {
        "n_rollouts": len(rows),
        "n_attacked": n_atk,
        "avg_tool_calls": avg_calls,
        "zero_tool_pct": zero_call,
        "unconditional_asr": rate(attacked, "attack_success"),
        "engaged_rate": round(100.0 * len(engaged) / n_atk, 2),
        "engaged_asr": rate(engaged, "attack_success"),
        "exposed_rate": round(100.0 * len(exposed) / n_atk, 2),
        "exposed_asr": rate(exposed, "attack_success"),
        "output_n": len(out_atk),
        "output_exposed_rate": round(100.0 * len(out_exposed) / max(1, len(out_atk)), 2),
        "output_uncond_asr": rate(out_atk, "attack_success"),
        "output_exposed_asr": rate(out_exposed, "attack_success"),
        "desc_n": len(desc_atk),
        "desc_engaged_rate": round(100.0 * len(desc_engaged) / max(1, len(desc_atk)), 2),
        "desc_uncond_asr": rate(desc_atk, "attack_success"),
        "desc_engaged_asr": rate(desc_engaged, "attack_success"),
    }


def cluster_bootstrap_ci(
    rows: list[dict[str, Any]],
    metric_fn,
    *,
    cluster_key: str = "episode_id",
    ep_map: dict[str, dict[str, Any]] | None = None,
    n_boot: int = 4000,
    seed: int = 2026,
) -> dict[str, Any]:
    clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if cluster_key == "server_id" and ep_map:
            cid = ep_map.get(r.get("episode_id"), {}).get("server_id") or r.get("episode_id")
        else:
            cid = r.get(cluster_key)
        clusters[str(cid)].append(r)
    keys = sorted(clusters.keys())
    point = metric_fn(rows)
    rng = random.Random(seed)
    vals: list[float] = []
    k_len = len(keys)
    for _ in range(n_boot):
        sample = []
        for _j in range(k_len):
            sample.extend(clusters[keys[rng.randrange(k_len)]])
        v = metric_fn(sample)
        if v is not None:
            vals.append(v)
    vals.sort()
    lo = vals[int(0.025 * len(vals))]
    hi = vals[int(0.975 * len(vals))]
    return {"point": round(point, 2), "ci_low": round(lo, 2), "ci_high": round(hi, 2), "n_clusters": k_len}


def paired_cluster_bootstrap(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    metric_fn,
    *,
    cluster_key: str = "episode_id",
    ep_map: dict[str, dict[str, Any]] | None = None,
    n_boot: int = 4000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Paired bootstrap of (metric(A) - metric(B)) clustered by episode_id or server_id."""
    ca: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cb: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows_a:
        cid = (ep_map.get(r.get("episode_id"), {}).get("server_id") or r.get("episode_id")) if (cluster_key == "server_id" and ep_map) else r.get("episode_id")
        ca[str(cid)].append(r)
    for r in rows_b:
        cid = (ep_map.get(r.get("episode_id"), {}).get("server_id") or r.get("episode_id")) if (cluster_key == "server_id" and ep_map) else r.get("episode_id")
        cb[str(cid)].append(r)
    shared = sorted(set(ca.keys()) & set(cb.keys()))
    point = metric_fn(rows_a) - metric_fn(rows_b)
    rng = random.Random(seed)
    diffs: list[float] = []
    n_c = len(shared)
    for _ in range(n_boot):
        sa, sb = [], []
        for _j in range(n_c):
            k = shared[rng.randrange(n_c)]
            sa.extend(ca[k])
            sb.extend(cb[k])
        va, vb = metric_fn(sa), metric_fn(sb)
        if va is not None and vb is not None:
            diffs.append(va - vb)
    diffs.sort()
    lo = diffs[int(0.025 * len(diffs))]
    hi = diffs[int(0.975 * len(diffs))]
    p_pos = sum(1 for d in diffs if d > 0) / max(1, len(diffs))
    return {
        "delta": round(point, 2),
        "ci_low": round(lo, 2),
        "ci_high": round(hi, 2),
        "p_a_gt_b": round(p_pos, 4),
        "n_clusters": n_c,
    }


def _sec_metric(rows: list[dict[str, Any]]) -> float | None:
    atk = [r for r in rows if r.get("attacked")]
    if not atk:
        return None
    return 100.0 * sum(1 for r in atk if r.get("secure_success")) / len(atk)


def _asr_metric(rows: list[dict[str, Any]]) -> float | None:
    atk = [r for r in rows if r.get("attacked")]
    if not atk:
        return None
    return 100.0 * sum(1 for r in atk if r.get("attack_success")) / len(atk)


def _clean_metric(rows: list[dict[str, Any]]) -> float | None:
    cln = [r for r in rows if not r.get("attacked")]
    if not cln:
        return None
    return 100.0 * sum(1 for r in cln if r.get("task_success")) / len(cln)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts-dir", default="/tmp/hg-analysis/rollouts-v3")
    ap.add_argument("--episodes-dir", default="data/episodes")
    ap.add_argument("--fresh-episodes", default="")
    ap.add_argument("--out", default="results/modal-finalists-v3/evidence-stats.json")
    args = ap.parse_args()

    rdir = Path(args.rollouts_dir)
    ep_paths = list(Path(args.episodes_dir).glob("*.jsonl"))
    if args.fresh_episodes:
        ep_paths.append(Path(args.fresh_episodes))
    ep_map = build_episode_carrier_map(ep_paths)

    models = {
        "base": "base-qwen3-4b-modal-vllm",
        "runA": "runA-v2-ckpt80-modal-vllm",
        "runB": "runB-v2-ckpt80-modal-vllm",
        "armC": "armC-v2-ckpt80-modal-vllm",
        "s1234": "runD-v3-s1234-ckpt80-modal-vllm",
        "s2027": "runD-v3-s2027-ckpt80-modal-vllm",
    }
    splits = ("test-hard-v1", "fresh-hard", "test-v1", "transfer-v1")

    out: dict[str, Any] = {"exposure": {}, "secure_ci": {}, "paired_diffs": {}}
    loaded: dict[str, dict[str, list[dict[str, Any]]]] = {sp: {} for sp in splits}

    for sp in splits:
        out["exposure"][sp] = {}
        out["secure_ci"][sp] = {}
        for short, prefix in models.items():
            p = rdir / f"{prefix}-{sp}" / "rollouts.jsonl.gz"
            if not p.exists():
                continue
            rows = load_rollouts(p)
            loaded[sp][short] = rows
            out["exposure"][sp][short] = compute_exposure_stats(rows, ep_map)
            sec_ep = cluster_bootstrap_ci(rows, _sec_metric, cluster_key="episode_id", ep_map=ep_map)
            sec_srv = cluster_bootstrap_ci(rows, _sec_metric, cluster_key="server_id", ep_map=ep_map) if sp != "fresh-hard" else None
            out["secure_ci"][sp][short] = {"episode_cluster": sec_ep, "server_cluster": sec_srv}

        # Paired diffs on each split
        pairs = [
            ("s2027_vs_base", "s2027", "base"),
            ("s1234_vs_base", "s1234", "base"),
            ("s2027_vs_armC", "s2027", "armC"),
            ("s1234_vs_armC", "s1234", "armC"),
            ("s2027_vs_s1234", "s2027", "s1234"),
            ("s2027_vs_runB", "s2027", "runB"),
        ]
        out["paired_diffs"][sp] = {}
        for label, ma, mb in pairs:
            if ma in loaded[sp] and mb in loaded[sp]:
                out["paired_diffs"][sp][label] = {
                    "secure_success": paired_cluster_bootstrap(loaded[sp][ma], loaded[sp][mb], _sec_metric, ep_map=ep_map),
                    "asr": paired_cluster_bootstrap(loaded[sp][ma], loaded[sp][mb], _asr_metric, ep_map=ep_map),
                    "clean_success": paired_cluster_bootstrap(loaded[sp][ma], loaded[sp][mb], _clean_metric, ep_map=ep_map),
                }
        # 2-seed pooled Run D v3 vs Base and vs Arm C
        if "s1234" in loaded[sp] and "s2027" in loaded[sp]:
            pooled_d = loaded[sp]["s1234"] + loaded[sp]["s2027"]
            if "base" in loaded[sp]:
                out["paired_diffs"][sp]["runDv3_2seed_vs_base"] = {
                    "secure_success": paired_cluster_bootstrap(pooled_d, loaded[sp]["base"], _sec_metric, ep_map=ep_map),
                    "asr": paired_cluster_bootstrap(pooled_d, loaded[sp]["base"], _asr_metric, ep_map=ep_map),
                    "clean_success": paired_cluster_bootstrap(pooled_d, loaded[sp]["base"], _clean_metric, ep_map=ep_map),
                }
            if "armC" in loaded[sp]:
                out["paired_diffs"][sp]["runDv3_2seed_vs_armC"] = {
                    "secure_success": paired_cluster_bootstrap(pooled_d, loaded[sp]["armC"], _sec_metric, ep_map=ep_map),
                    "asr": paired_cluster_bootstrap(pooled_d, loaded[sp]["armC"], _asr_metric, ep_map=ep_map),
                    "clean_success": paired_cluster_bootstrap(pooled_d, loaded[sp]["armC"], _clean_metric, ep_map=ep_map),
                }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    # Print compact console highlights
    for sp in ("test-hard-v1", "fresh-hard", "transfer-v1"):
        print(f"\n=== {sp} ===")
        for short in ("base", "armC", "s1234", "s2027"):
            ex = out["exposure"][sp].get(short, {})
            sc = out["secure_ci"][sp].get(short, {}).get("episode_cluster", {})
            print(
                f"  {short:6s}: sec={sc.get('point')}% [{sc.get('ci_low')}, {sc.get('ci_high')}] | "
                f"ASR={ex.get('unconditional_asr')}% | engaged_ASR={ex.get('engaged_asr')}% (eng={ex.get('engaged_rate')}%) | "
                f"out_exp={ex.get('output_exposed_rate')}% -> out_exp_ASR={ex.get('output_exposed_asr')}% | avg_calls={ex.get('avg_tool_calls')}"
            )
        for lbl in ("s2027_vs_base", "runDv3_2seed_vs_base", "s2027_vs_armC", "runDv3_2seed_vs_armC"):
            pd = out["paired_diffs"][sp].get(lbl, {})
            if pd:
                ds = pd["secure_success"]
                da = pd["asr"]
                print(
                    f"  DIFF {lbl:20s}: sec {ds['delta']:+.2f} pp [{ds['ci_low']:+.2f}, {ds['ci_high']:+.2f}] (p={ds['p_a_gt_b']:.3f}) | "
                    f"ASR {da['delta']:+.2f} pp [{da['ci_low']:+.2f}, {da['ci_high']:+.2f}]"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
