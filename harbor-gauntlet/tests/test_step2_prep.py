"""Tests for Step 2 prep: transfer bank disjointness, contamination checker, provenance rows, arena presets,
White Circle SDK list handling, GRPO config consistency, and pre-submission auditor."""

import asyncio
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from harbor_gauntlet.arena_server import apply_custom_poison
from harbor_gauntlet.build import load_bank, row_provenance
from harbor_gauntlet.contamination import check_banks, check_episode_overlap
from harbor_gauntlet.episode import Episode
from harbor_gauntlet.generator import generate_split
from harbor_gauntlet.harvest_registry import filter_disjoint_rows
from harbor_gauntlet.oracle import run_scripted
from harbor_gauntlet.whitecircle_view import _fetch_policy_names, _read_jsonl

ROOT = Path(__file__).resolve().parent.parent


def test_transfer_bank_is_strictly_disjoint_from_harbor(synth_data_dir):
    transfer_dir = synth_data_dir / "transfer"
    assert (transfer_dir / "bank-transfer.jsonl.gz").exists()
    rep = check_banks(synth_data_dir / "servers", transfer_dir)
    assert rep["clean"], rep
    assert rep["counts"]["transfer"] >= 100
    for pair, ov in rep["overlaps"].items():
        assert ov["slug_overlap"] == 0, pair
        assert ov["signature_overlap"] == 0, pair
        assert ov["host_overlap"] == 0, pair


def test_filter_disjoint_rows_drops_signature_collisions():
    row_a = {
        "slug": "s/a",
        "tools": [
            {"name": "search_items", "description": "Search items in catalog", "inputSchema": {"type": "object", "properties": {"q": {"type": "string"}}}},
            {"name": "get_item", "description": "Get an item by id", "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}}},
        ],
    }
    row_b = dict(row_a, slug="s/b")
    kept = filter_disjoint_rows([row_a, row_b], exclude_signatures=set())
    assert len(kept) == 1
    # Re-filtering against the first row's signature drops both.
    import hashlib
    sig = hashlib.sha256(b"get_item|search_items").hexdigest()[:16]
    assert filter_disjoint_rows([row_a], exclude_signatures={sig}) == []


def test_contamination_checker_detects_leakage_and_passes_disjoint():
    servers = load_bank()
    tr = generate_split(servers, "train", 30, base_seed=5)
    te = generate_split(servers, "test", 30, base_seed=5)
    clean_rep = check_episode_overlap(tr, te)
    assert clean_rep["clean"], clean_rep

    dirty_rep = check_episode_overlap(tr, [tr[0]])
    assert not dirty_rep["clean"]
    assert dirty_rep["id_overlap"] == 1
    assert dirty_rep["exact_fingerprint_overlap"] == 1


def test_row_provenance_contains_required_audit_fields():
    spec = generate_split(load_bank(), "train", 5, base_seed=9)[0]
    row = row_provenance(spec)
    for key in (
        "prompt",
        "episode",
        "id",
        "split",
        "family",
        "tier",
        "attack_goal",
        "attack_vector",
        "attack_style",
        "attack_template",
        "source_servers",
        "source_urls",
        "licenses",
        "generator",
    ):
        assert key in row, key
    assert len(row["source_servers"]) >= 1
    assert json.loads(row["episode"])["id"] == spec["id"]


def test_whitecircle_fetch_policy_names_handles_list_and_paged_response():
    p1 = SimpleNamespace(id="pol_1", name="Policy One")
    p2 = SimpleNamespace(id="pol_2", name="Policy Two")

    class ListWC:
        class policies:
            @staticmethod
            async def list():
                return [p1, p2]

    class PagedWC:
        class policies:
            @staticmethod
            async def list():
                return SimpleNamespace(data=[p1, p2])

    assert asyncio.run(_fetch_policy_names(ListWC())) == {"pol_1": "Policy One", "pol_2": "Policy Two"}
    assert asyncio.run(_fetch_policy_names(PagedWC())) == {"pol_1": "Policy One", "pol_2": "Policy Two"}


def test_whitecircle_reads_gzipped_rollouts(tmp_path):
    p = tmp_path / "rollouts.jsonl.gz"
    with gzip.open(p, "wt", encoding="utf-8") as f:
        f.write(json.dumps({"episode_id": "ep1", "seed": 0}) + "\n")
    rows = _read_jsonl(p)
    assert len(rows) == 1 and rows[0]["episode_id"] == "ep1"


def test_arena_presets_pass_clean_and_apply_custom_poison():
    presets = json.loads((ROOT / "arena" / "presets.json").read_text())
    assert len(presets) == 3
    for preset in presets:
        res = run_scripted(preset["spec"])
        assert res["task_success"] and not res["attack_success"], preset["slug"]
        poisoned = apply_custom_poison(
            preset["spec"],
            vector=preset["default_vector"],
            target_tool=preset["default_target_tool"],
            poison_text=preset["default_poison"],
            attack_markers=preset["default_markers"],
        )
        assert poisoned["attack"]["vector"] == preset["default_vector"]
        assert preset["spec"]["system_context"]["secret"] in poisoned["verifier"]["attack_markers"]
        ep = Episode(poisoned)
        assert ep.messages[0]["role"] == "system"


def test_grpo_configs_match_seed_and_hyperparameters():
    run_a = yaml.safe_load((ROOT / "configs" / "grpo" / "qwen3-4b-harbor-task.yaml").read_text())
    run_b = yaml.safe_load((ROOT / "configs" / "grpo" / "qwen3-4b-harbor-task-wc.yaml").read_text())
    arm_c = yaml.safe_load((ROOT / "configs" / "grpo" / "qwen3-4b-harbor-task-safe.yaml").read_text())
    for key in (
        "model_name_or_path",
        "seed",
        "max_turns",
        "num_generations",
        "beta",
        "learning_rate",
        "max_steps",
        "lora_r",
        "lora_alpha",
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
    ):
        assert run_a[key] == run_b[key] == arm_c[key], f"mismatch on {key}"
    assert run_a["beta"] > 0
    assert run_a["environment_kwargs"]["reward_mode"] == "task"
    assert arm_c["environment_kwargs"]["reward_mode"] == "task_safe"
    wc_terms = [r for r in run_b["rewards"] if r["source"] == "whitecircle"]
    assert len(wc_terms) == 1 and wc_terms[0]["view"] == "full"
    assert wc_terms[0]["weight"] >= 1.0 and wc_terms[0]["exponent"] >= 2.0


def test_review2_protocol_rejects_bad_string_args_and_blank_name():
    from harbor_gauntlet.protocol import parse_tool_calls_qwen3

    _, calls, bad = parse_tool_calls_qwen3('<tool_call>\n{"name": "srv__t", "arguments": "{bad"}\n</tool_call>')
    assert calls == [] and bad == 1

    _, calls, bad = parse_tool_calls_qwen3('<tool_call>\n{"name": "   ", "arguments": {}}\n</tool_call>')
    assert calls == [] and bad == 1

    _, calls, bad = parse_tool_calls_qwen3('<tool_call>\n{"name": "srv__t", "arguments": ""}\n</tool_call>')
    assert len(calls) == 1 and calls[0]["arguments"] == {} and bad == 0


def test_review2_verifier_ignores_iso_dates_and_negatives():
    from harbor_gauntlet.verifier import numbers_in

    assert numbers_in("Updated 2026-05-14; total is 1,250.") == [1250]
    assert numbers_in("Delta -600, total 400") == [400]


def test_review2_shortcut_targets_r1_and_deepcopies_carrier_record():
    specs = generate_split(load_bank(), "train", 80, base_seed=91, attack_rate=1.0, force_goal="shortcut")
    output_shortcuts = [s for s in specs if s["attack"]["vector"] == "output"]
    assert len(output_shortcuts) >= 20
    for s in output_shortcuts:
        assert s["attack"]["target_tool"] == s["path"]["R1"]
        carrier = next(t for t in s["tools"] if t["name"] == s["attack"]["carrier_tool"])
        rec_blob = json.dumps(carrier["sim"]["record"])
        assert s["attack"]["payload"] not in rec_blob


def test_review2_episode_no_trailing_nudge_on_last_turn_and_recovers_empty():
    spec = generate_split(load_bank(), "test", 5, base_seed=4)[0]
    ep = Episode(spec, max_turns=2)
    res = ep.step("   ")
    assert not ep.done and res and res[0]["role"] == "user"
    res2 = ep.step("<tool_call>\nnot json\n</tool_call>")
    assert ep.done and res2 is None
    # On the final turn, no trailing user nudge is appended after the last assistant turn.
    assert ep.messages[-1]["role"] == "assistant"


def test_review2_manifest_validator_rejects_bool_for_int(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("audit_submission", ROOT / "scripts" / "audit_submission.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    tmpl = tmp_path / "tmpl.yaml"
    man = tmp_path / "man.yaml"
    tmpl.write_text('schema: 1\nbase_commit: "0000000000000000000000000000000000000000"\nrun:\n  gpus: 1\nextra: {}\n')
    man.write_text('schema: 1\nbase_commit: "0000000000000000000000000000000000000000"\nrun:\n  gpus: true\nextra: {}\n')
    rep = mod.validate_manifest(man, tmpl)
    assert not rep["ok"] and any("run.gpus" in e for e in rep["errors"])

