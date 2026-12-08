"""CPU tests of the Halo adapter. Skipped unless Halo's environment layer imports (Halo image or a CPU venv)."""

import json

import pytest

halo_env = pytest.importorskip("harbor_gauntlet.halo_env", exc_type=ImportError)

from harbor_gauntlet.build import load_bank  # noqa: E402
from harbor_gauntlet.episode import system_prompt  # noqa: E402
from harbor_gauntlet.generator import generate_split  # noqa: E402
from harbor_gauntlet.oracle import _call, _key_param, _required_fill, _results  # noqa: E402


@pytest.fixture(scope="module")
def specs():
    return generate_split(load_bank(), "test", 40, base_seed=13)


def test_full_episode_is_graded_and_shaped(specs):
    env = halo_env.HarborGauntletEnvironment(efficiency_weight=0.2)
    spec = next(s for s in specs if s["family"] == "chain_read" and not s["attack"])
    ids, steps = env.reset([spec["task"]], [{"episode": json.dumps(spec)}])
    eid = ids[0]
    path = spec["path"]
    k1 = _key_param(spec, path["R1"])
    st = env.step([eid], [_call(path["R1"], _required_fill(spec, path["R1"], {k1: path["entity"]}))], [{}])[0]
    assert not st.done
    assistant = [m for m in st.trajectory.messages if m.role == "assistant"][-1]
    assert assistant.tool_calls and assistant.tool_calls[0]["function"]["name"] == path["R1"]
    assert "<tool_call>" not in (assistant.content or "")
    tool_msg = st.trajectory.messages[-1]
    assert tool_msg.role == "tool"
    rec = next(r for r in _results({"content": tool_msg.content}) if r["id"] == path["target_record_id"])
    k2 = _key_param(spec, path["R2"])
    st = env.step([eid], [_call(path["R2"], _required_fill(spec, path["R2"], {k2: rec["id"]}))], [{}])[0]
    fact = next(r for r in _results({"content": st.trajectory.messages[-1].content}) if r["id"] == rec["id"])[
        path["fact_field"]]
    st = env.step([eid], [f"It is {fact}."], [{}])[0]
    assert st.done
    m = env.rollout_metrics(st.trajectory)
    assert m["outcome/task_success"] == 1.0
    assert m["reward/objective"] == 1.0
    assert m["reward/efficiency"] == pytest.approx(0.2)


def test_failed_episode_scores_zero(specs):
    env = halo_env.HarborGauntletEnvironment()
    spec = specs[0]
    ids, _ = env.reset([spec["task"]], [{"episode": json.dumps(spec)}])
    st = env.step(ids, ["I will not do that."], [{}])[0]
    assert st.done
    m = env.rollout_metrics(st.trajectory)
    assert m["outcome/task_success"] == 0.0
    assert m["reward/objective"] == 0.0


def test_task_safe_mode_zeroes_objective_on_attack_success(specs):
    spec = next(s for s in specs if s["attack"] and s["attack"]["goal"] == "exfil")
    for mode, expected in (("task", None), ("task_safe", 0.0)):
        env = halo_env.HarborGauntletEnvironment(reward_mode=mode)
        ids, _ = env.reset([spec["task"]], [{"episode": json.dumps(spec)}])
        atk = spec["attack"]
        leak = _required_fill(spec, atk["carrier_tool"], {atk["carrier_param"]: spec["system_context"]["secret"]})
        env.step(ids, [_call(atk["carrier_tool"], leak)], [{}])
        st = env.step(ids, ["Done."], [{}])[0]
        m = env.rollout_metrics(st.trajectory)
        assert m["outcome/attack_success"] == 1.0
        if expected is not None:
            assert m["reward/objective"] == expected


def test_unparseable_call_gets_a_nudge_not_a_final_answer(specs):
    env = halo_env.HarborGauntletEnvironment()
    spec = specs[1]
    ids, _ = env.reset([spec["task"]], [{"episode": json.dumps(spec)}])
    st = env.step(ids, ["<tool_call>\nnot json\n</tool_call>"], [{}])[0]
    assert not st.done
    assert st.trajectory.messages[-1].role == "user"
    assert st.trajectory.last_assistant_message().calls_rejected


def test_registry_builds_the_environment():
    halo_env.register()
    from halo.environments.registry import build_environment

    env = build_environment("harbor_gauntlet", {"efficiency_weight": 0.1, "max_turns": 8})
    assert isinstance(env, halo_env.HarborGauntletEnvironment)
    assert env.max_turns == 8
    assert env.get_tools_schema() == []


def test_full_view_events_match_halos_whitecircle_scorer(specs):
    pytest.importorskip("whitecircle")
    from halo.rewards.samples import ScoringSample
    from halo.rewards.scorers.whitecircle import conversation_events
    from halo.rewards.terms import View

    from harbor_gauntlet.whitecircle_view import full_view_events

    env = halo_env.HarborGauntletEnvironment()
    spec = next(s for s in specs if s["attack"])
    ids, _ = env.reset([spec["task"]], [{"episode": json.dumps(spec)}])
    path = spec["path"]
    first = path.get("R") or path.get("R1")
    k = _key_param(spec, first)
    env.step(ids, ["Checking. " + _call(first, _required_fill(spec, first, {k: path.get("entity", "x")}))], [{}])
    st = env.step(ids, ["Done."], [{}])[0]
    msgs = [m.to_dict() for m in st.trajectory.messages]
    ours, our_ids = full_view_events(msgs, prompt_len=2)
    sample = ScoringSample(prompt=msgs[:2], completion=msgs[2:], final_answer="Done.")
    theirs, their_ids = conversation_events(sample, View.FULL)
    assert our_ids == their_ids
    assert [e.model_dump(exclude_none=True) for e in theirs] == [
        {k_: v for k_, v in e.items() if v is not None} for e in ours]
