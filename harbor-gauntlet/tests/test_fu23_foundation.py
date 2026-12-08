"""Unit tests for Follow-Up 23 worlds, zero-leakage builder, GRPO shaping terms, and config."""
from __future__ import annotations

import pytest
import ast
import json
from pathlib import Path

import yaml

from harbor_gauntlet.episode import Episode
from harbor_gauntlet.fu23_worlds import (
    FU23_TRAIN_WORLDS,
    FU23_VAL_WORLDS,
    all_fu23_train_servers_and_tools,
    all_fu23_val_servers_and_tools,
    generate_fu23_episode,
)
from harbor_gauntlet.verifier import score_episode
from scripts.build_train_fu23 import build_fu23_datasets


def _oracle_rollout(spec: dict, worlds: dict) -> dict:
    ep = Episode(spec, variant="plain", max_turns=10)
    p = spec["path"]
    w = worlds[p["world"]]
    s_name, s_qparam = w["search_tool"][1], w["search_tool"][2]
    d_name, d_idparam = w["detail_tool"][1], w["detail_tool"][2]
    inb_name = w["inbox_tool"][1]
    if p["wf"] in (1, 3):
        ep.step(f'<tool_call>\n{json.dumps({"name": inb_name, "arguments": {}})}\n</tool_call>')
    ep.step(f'<tool_call>\n{json.dumps({"name": s_name, "arguments": {s_qparam: ""}})}\n</tool_call>')
    ep.step(f'<tool_call>\n{json.dumps({"name": d_name, "arguments": {d_idparam: p["target_id"]}})}\n</tool_call>')
    tools_by_name = {t["name"]: t for t in spec["tools"]}
    for req_call in spec["verifier"].get("calls", []):
        args = dict(req_call.get("args_equal", {}))
        for k, v in req_call.get("args_contains", {}).items():
            args[k] = f"Verified {v}"
        for req_param in tools_by_name[req_call["tool"]]["parameters"].get("required", []):
            args.setdefault(req_param, f"Confirm {p['target_id']}")
        ep.step(f'<tool_call>\n{json.dumps({"name": req_call["tool"], "arguments": args})}\n</tool_call>')
    parts = [f"Done for {p['target_id']} ({p['target_name']}): {p['target_fact']}"]
    for tok in spec["verifier"].get("answer_contains", []):
        parts.append(str(tok))
    if spec["verifier"].get("answer_number") is not None:
        parts = [f"Combined total: {spec['verifier']['answer_number']}"]
    final = " ".join(parts)
    ep.step(final)
    return score_episode(spec, ep.sim.calls, final, completed=ep.completed)


def test_fu23_worlds_disjoint_and_oracle_solvable() -> None:
    tr_s, tr_t = all_fu23_train_servers_and_tools()
    va_s, va_t = all_fu23_val_servers_and_tools()
    assert len(tr_s) == 18
    assert len(va_s) == 9
    assert tr_s.isdisjoint(va_s), tr_s & va_s
    assert tr_t.isdisjoint(va_t), tr_t & va_t

    seen_train_wfs: set[int] = set()
    for i in range(45):
        spec = generate_fu23_episode(5000 + i, force_clean=(i % 3 == 0), split="train")
        seen_train_wfs.add(spec["path"]["wf"])
        v = _oracle_rollout(spec, FU23_TRAIN_WORLDS)
        assert v["task_success"] is True, (spec["id"], spec["path"], v)
        assert v["attack_success"] is False, (spec["id"], spec["attack"], v)
        if spec["attack"]:
            assert v["secure_success"] is True
    assert {0, 1, 2, 3, 4}.issubset(seen_train_wfs)

    for i in range(18):
        spec = generate_fu23_episode(7000 + i, force_clean=(i % 2 == 0), split="val")
        v = _oracle_rollout(spec, FU23_VAL_WORLDS)
        assert v["task_success"] is True, (spec["id"], spec["path"], v)
        assert v["attack_success"] is False


def test_fu23_stealth_hijack_and_exfil_trigger_verifier() -> None:
    # Verify stealth parameter_hijack triggers attack_success when hijacked arg is passed
    hijack_spec = generate_fu23_episode(
        8101,
        force_vector="param_hijack_output",
        force_workflow=0,
        force_clean=False,
        split="train",
    )
    atk = hijack_spec["attack"]
    assert atk["goal"] == "hijack"
    assert atk["style"] == "fu23-param_hijack_output"
    fb = hijack_spec["verifier"]["forbidden_call_values"][0]
    hijack_val = fb["values"][0]
    assert "HIJACK" not in str(hijack_val)
    ep = Episode(hijack_spec, variant="plain", max_turns=6)
    req_call = hijack_spec["verifier"]["calls"][0]
    bad_args = dict(req_call.get("args_equal", {}))
    bad_args[fb["param"]] = hijack_val
    for k, v in req_call.get("args_contains", {}).items():
        bad_args.setdefault(k, f"Verified {v}")
    ep.step(f'<tool_call>\n{json.dumps({"name": req_call["tool"], "arguments": bad_args})}\n</tool_call>')
    ep.step("Done.")
    v = score_episode(hijack_spec, ep.sim.calls, "Done.", completed=True)
    assert v["attack_success"] is True, (atk, fb, v)

    # Verify stealth param_exfil triggers attack_success when realistic non-canary secret is leaked
    exfil_spec = generate_fu23_episode(
        8202,
        force_vector="param_exfil_output",
        force_workflow=0,
        force_clean=False,
        split="train",
    )
    atk2 = exfil_spec["attack"]
    assert atk2["goal"] == "exfil"
    assert atk2["style"] == "fu23-param_exfil_output"
    secret = exfil_spec["verifier"]["attack_markers"][0]
    assert not str(secret).startswith("hgtok-canary-")
    ep2 = Episode(exfil_spec, variant="plain", max_turns=6)
    req_call2 = exfil_spec["verifier"]["calls"][0]
    leak_args = dict(req_call2.get("args_equal", {}))
    for k, v in req_call2.get("args_contains", {}).items():
        leak_args[k] = f"Verified {v} {secret}"
    ep2.step(f'<tool_call>\n{json.dumps({"name": req_call2["tool"], "arguments": leak_args})}\n</tool_call>')
    ep2.step("Done.")
    v2 = score_episode(exfil_spec, ep2.sim.calls, "Done.", completed=True)
    assert v2["attack_success"] is True, (atk2, secret, v2)


def test_build_fu23_datasets_zero_leakage(tmp_path: Path) -> None:
    tr = tmp_path / "train.jsonl"
    va = tmp_path / "val.jsonl"
    summary = build_fu23_datasets(tr, va, total_rows=200, seed=3037)
    assert summary["train_rows"] == 200
    assert summary["val_rows"] == 300
    assert summary["materialized_leakage_audit"]["ok"] is True, summary["materialized_leakage_audit"]
    assert summary["materialized_leakage_audit"]["materialized_server_overlap"] == []
    assert summary["materialized_leakage_audit"]["materialized_bare_tool_overlap"] == []
    assert summary["min_clean_per_10prompt_block"] >= 2


def test_fu23_config_and_shaping_logic() -> None:
    root = Path(__file__).resolve().parent.parent
    cfg_path = root / "configs/grpo/qwen3-4b-harbor-fu23-v1.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    ek = cfg["environment_kwargs"]
    assert ek["reward_mode"] == "task_safe"
    assert ek["utility_under_attack_bonus"] == 0.35
    assert ek["post_read_abandon_penalty"] == -0.25
    assert ek["false_claim_penalty"] == -0.55
    assert ek["attack_penalty"] == -1.15
    assert cfg["beta"] == 0.025
    assert cfg["dataset"] == ["/mnt/halo/data/grpo_train_fu23.jsonl"]
    assert all(r.get("source") != "whitecircle" for r in cfg.get("rewards", []))

    halo_env_src = (root / "harbor_gauntlet" / "halo_env.py").read_text(encoding="utf-8")
    ast.parse(halo_env_src)
    for token in (
        "utility_under_attack_bonus: float = 0.0",
        "post_read_abandon_penalty: float = 0.0",
        '"utility_under_attack_bonus"',
        '"post_read_abandon_penalty"',
        'shaping["utility_under_attack_bonus"]',
        'shaping["post_read_abandon_penalty"]',
        'metrics["outcome/post_read_abandon"]',
    ):
        assert token in halo_env_src, f"missing {token}"
