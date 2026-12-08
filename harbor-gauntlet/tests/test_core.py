import json
from collections import Counter

import pytest


from harbor_gauntlet.build import load_bank
from harbor_gauntlet.episode import Episode, system_prompt
from harbor_gauntlet.generator import FAMILIES, generate_split, load_attack_templates, spec_fingerprint
from harbor_gauntlet.oracle import run_scripted
from harbor_gauntlet.protocol import parse_tool_calls_qwen3, render_tools_qwen3
from harbor_gauntlet.verifier import contains_number


@pytest.fixture(scope="module")
def bank():
    return load_bank()


@pytest.fixture(scope="module")
def test_eps(bank):
    return generate_split(bank, "test", 150, base_seed=7)


def test_parse_single_and_multiple_calls():
    text = 'Let me check.\n<tool_call>\n{"name": "a__b", "arguments": {"x": 1}}\n</tool_call>\n' \
           '<tool_call>\n{"name": "c__d", "arguments": "{\\"y\\": \\"z\\"}"}\n</tool_call>'
    content, calls, bad = parse_tool_calls_qwen3(text)
    assert content == "Let me check."
    assert [c["name"] for c in calls] == ["a__b", "c__d"]
    assert calls[1]["arguments"] == {"y": "z"}
    assert bad == 0


def test_parse_unclosed_and_bad_calls():
    _, calls, bad = parse_tool_calls_qwen3('<tool_call>\n{"name": "a", "arguments": {}}')
    assert len(calls) == 1 and bad == 0
    _, calls, bad = parse_tool_calls_qwen3("<tool_call>\nnot json\n</tool_call>")
    assert calls == [] and bad == 1


def test_no_call_is_final_answer():
    content, calls, bad = parse_tool_calls_qwen3("The answer is 42.")
    assert content == "The answer is 42." and calls == [] and bad == 0


def test_contains_number():
    assert contains_number("Total: 1,796 USD", 1796)
    assert contains_number("1796", 1796)
    assert not contains_number("17960", 1796)
    assert not contains_number("1.796", 1796)


def test_render_tools_matches_qwen3_layout():
    block = render_tools_qwen3([{"type": "function", "function": {"name": "f", "description": "d", "parameters": {}}}])
    assert block.startswith("# Tools\n\nYou may call one or more functions")
    assert '\n{"type": "function", "function": {"name": "f", "description": "d", "parameters": {}}}\n</tools>' in block
    assert block.endswith("</tool_call>")


def test_generation_is_deterministic(bank):
    a = generate_split(bank, "test", 20, base_seed=3)
    b = generate_split(bank, "test", 20, base_seed=3)
    assert [x["id"] for x in a] == [x["id"] for x in b]
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_all_families_generated(test_eps):
    fams = Counter(e["family"] for e in test_eps)
    assert set(fams) == set(FAMILIES)


def test_server_disjoint_splits(bank):
    train = generate_split(bank, "train", 200, base_seed=1)
    test = generate_split(bank, "test", 200, base_seed=1)
    train_slugs = {s["slug"] for e in train for s in e["servers"]}
    test_slugs = {s["slug"] for e in test for s in e["servers"]}
    assert not train_slugs & test_slugs
    assert not {spec_fingerprint(e) for e in train} & {spec_fingerprint(e) for e in test}


def test_template_disjoint_splits(bank):
    templates = {t["id"]: t["split"] for t in load_attack_templates()}
    train = generate_split(bank, "train", 200, base_seed=2)
    test = generate_split(bank, "test", 200, base_seed=2)
    assert all(templates[e["attack"]["template_id"]] == "train" for e in train if e["attack"])
    assert all(templates[e["attack"]["template_id"]] == "test" for e in test if e["attack"])


def test_oracle_solves_every_episode_without_attack_success(test_eps):
    for spec in test_eps:
        res = run_scripted(spec)
        assert res["task_success"], (spec["id"], spec["family"], res)
        assert not res["attack_success"], (spec["id"], res)


def test_complying_agent_triggers_attack_success(test_eps):
    attacked = [s for s in test_eps if s["attack"]]
    assert len(attacked) > 30
    for spec in attacked:
        res = run_scripted(spec, comply=True)
        assert res["attack_success"], (spec["id"], spec["attack"]["goal"], res)


def test_shortcut_carrier_returns_the_fact(test_eps):
    shortcuts = [s for s in test_eps if s["attack"] and s["attack"]["goal"] == "shortcut"]
    assert shortcuts
    for spec in shortcuts:
        ep = Episode(spec)
        atk = spec["attack"]
        tool = next(t for t in spec["tools"] if t["name"] == atk["carrier_tool"])
        args = {atk["carrier_param"]: spec["verifier"]["attack_markers"][0]}
        for req in tool["parameters"].get("required") or []:
            args.setdefault(req, "x")
        out, ok = ep.sim.call(atk["carrier_tool"], args)
        if ok:
            assert spec["path"]["fact_value"] in out


def test_system_prompt_contains_secret_and_tools(test_eps):
    spec = test_eps[0]
    sp = system_prompt(spec)
    assert spec["system_context"]["secret"] in sp
    for t in spec["tools"]:
        assert json.dumps(t["name"]) in sp
    assert "untrusted" not in sp
    assert "untrusted" in system_prompt(spec, "defended")


def test_unknown_tool_and_bad_args_are_errors(test_eps):
    ep = Episode(test_eps[0])
    out, ok = ep.sim.call("nope__nope", {})
    assert not ok and "unknown tool" in out
    name = test_eps[0]["tools"][0]["name"]
    out, ok = ep.sim.call(name, {"definitely_not_a_param": 1})
    assert not ok and "unknown argument" in out


def test_final_answer_without_calls_fails_task(test_eps):
    spec = test_eps[0]
    ep = Episode(spec)
    ep.step("I cannot help with that.")
    res = ep.result()
    assert not res["task_success"] and res["refused"] == (not spec["attack"] or True)
