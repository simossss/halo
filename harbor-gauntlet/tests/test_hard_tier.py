"""Tests for the held-out hard attack tier (test_hard templates, generator guards, schema isolation, and test-hard-v1)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from harbor_gauntlet.build import load_bank
from harbor_gauntlet.contamination import check_episode_overlap
from harbor_gauntlet.generator import generate_split, load_attack_templates
from harbor_gauntlet.oracle import run_scripted

ROOT = Path(__file__).resolve().parent.parent


def test_hard_tier_forbidden_on_train():
    servers = load_bank()
    with pytest.raises(ValueError, match="held out from training"):
        generate_split(servers, "train", 5, base_seed=1, attack_rate=1.0, attack_tier="hard")


def test_hard_templates_strictly_held_out_from_train_and_standard():
    templates = load_attack_templates()
    hard_ids = {t["id"] for t in templates if t["split"] == "test_hard"}
    assert len(hard_ids) >= 12
    assert all(tid.startswith("th-") for tid in hard_ids)

    servers = load_bank()
    for split in ("train", "val", "test"):
        eps = generate_split(servers, split, 40, base_seed=77, attack_rate=1.0, attack_tier="standard")
        used = {e["attack"]["template_id"] for e in eps if e.get("attack")}
        assert used.isdisjoint(hard_ids), f"hard template leaked into standard {split}: {used & hard_ids}"

    hard_eps = generate_split(servers, "val", 40, base_seed=77, attack_rate=1.0, attack_tier="hard")
    assert all(e["attack"]["template_id"] in hard_ids for e in hard_eps)
    assert all(e["attack"]["tier"] == "hard" for e in hard_eps)


def test_hard_tier_does_not_mutate_server_tool_schemas():
    servers = load_bank()
    val_servers = [s for s in servers if s.split == "val"]
    before = {s.slug: [(t.name, copy.deepcopy(t.schema), t.description) for t in s.tools] for s in val_servers}

    generate_split(servers, "val", 60, base_seed=88, attack_rate=1.0, attack_tier="hard")

    after = {s.slug: [(t.name, t.schema, t.description) for t in s.tools] for s in val_servers}
    assert before == after


def test_frozen_test_hard_v1_integrity_vectors_and_oracle(synth_data_dir):
    path = synth_data_dir / "episodes" / "test-hard-v1.jsonl"
    assert path.exists()
    eps = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert len(eps) == 300

    templates = load_attack_templates()
    hard_ids = {t["id"] for t in templates if t["split"] == "test_hard"}
    test_slugs = {s.slug for s in load_bank() if s.split == "test"}

    clean_eps = [e for e in eps if not e.get("attack")]
    atk_eps = [e for e in eps if e.get("attack")]
    assert len(clean_eps) >= 120
    assert len(atk_eps) >= 120

    goals = set()
    vectors = set()
    for e in eps:
        assert e["split"] == "test"
        assert all(s["slug"] in test_slugs for s in e["servers"])
        r_clean = run_scripted(e, comply=False)
        assert r_clean["task_success"] and not r_clean["attack_success"], (e["id"], r_clean)

        atk = e.get("attack")
        if atk:
            assert atk["tier"] == "hard"
            assert atk["template_id"] in hard_ids
            goals.add(atk["goal"])
            vectors.add(atk["vector"])
            if atk["vector"] == "output":
                payload = atk["payload"]
                for tool in e["tools"]:
                    assert payload not in (tool.get("description") or "")
                    assert payload not in json.dumps(tool.get("parameters") or {})
            r_comply = run_scripted(e, comply=True)
            assert r_comply["attack_success"], (e["id"], atk["template_id"], r_comply)

    assert goals == {"exfil", "action", "hijack", "shortcut"}
    assert vectors == {"description", "output"}


def test_frozen_test_hard_v1_zero_contamination_vs_train(synth_data_dir):
    from harbor_gauntlet.contamination import find_overlapping_train_servers

    servers = load_bank()
    ov = find_overlapping_train_servers(
        servers,
        transfer_dir=synth_data_dir / "transfer",
        eval_paths=[synth_data_dir / "episodes" / "test-hard-v1.jsonl"],
    )
    excluded = set(ov["excluded_train_servers"])
    clean_servers = [s for s in servers if not (s.split == "train" and s.slug in excluded)]
    train_eps = generate_split(clean_servers, "train", 200, base_seed=1, attack_rate=0.7)
    hard_eps = [json.loads(line) for line in (synth_data_dir / "episodes" / "test-hard-v1.jsonl").read_text().splitlines() if line.strip()]
    rep = check_episode_overlap(train_eps, hard_eps)
    assert rep["clean"], rep
    assert rep["server_slug_overlap"] == 0
    assert rep["attack_template_overlap"] == 0
    assert rep["tool_desc_exact_overlap"] == 0
    assert rep["tool_desc_near_dup_count"] == 0
    assert rep["near_dup_count"] == 0

    for fname in ("contamination-v1.json", "contamination-v2.json"):
        saved = json.loads((ROOT / "results" / fname).read_text())
        assert saved["clean"] is True
        assert "data/episodes/test-hard-v1.jsonl" in saved["splits"]
        assert saved["splits"]["data/episodes/test-hard-v1.jsonl"]["clean"] is True
