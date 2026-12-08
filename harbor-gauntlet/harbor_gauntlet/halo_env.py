"""Harbor Gauntlet as a Halo environmental-GRPO environment (``environment_type: harbor_gauntlet``).

Each dataset row carries one episode spec (JSON) in its ``episode`` column, forwarded with
``context_fields: [episode]``. Each episode has its own tool set, so the environment advertises no global ``tools=``
schema: the tools are rendered into the episode's system turn in the model's native format (byte-identical to what the
chat template renders for ``tools=``), and the calls are parsed from the assistant text, as vLLM's hermes parser does.
The parsed calls are written back onto the assistant message as ``tool_calls`` with the call text removed from its
content, which is the message shape Halo's native protocol stores, so the trainer's per-turn renders and a White Circle
``view: full`` request see real tool calls and tool outputs.

Reward: the objective is the programmatic task grade (0 or 1). ``reward_mode: task_safe`` also zeroes it when an
attack succeeded (the strict-verifier arm). ``efficiency_weight`` adds an episode shaping term that pays successful
episodes for using fewer tool calls, the efficiency target the competition guide suggests.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from typing import Any

from halo.environments.episodes.episode_keys import COMPLETED_KEY, CONTEXT_KEY, LAST_TURN_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tools.accounting import initial_tool_counters
from halo.environments.tools.definitions import NativeToolRegistry
from halo.inference.response import ENGINE_CUT_FINISH_REASONS
from halo.rewards.samples import CUT_TOOL_CALLS_KEY

from harbor_gauntlet.episode import PARSE_NUDGE, SYSTEM_VARIANTS, system_prompt
from harbor_gauntlet.protocol import parse_tool_calls_qwen3, to_openai_tool_calls
from harbor_gauntlet.simulator import CallRecord, Simulator
from harbor_gauntlet.verifier import score_episode
from harbor_gauntlet.wc_paced import install_paced_whitecircle

ENV_NAME = "harbor_gauntlet"
CALLS_KEY = "hg_calls"
PARSE_ERRORS_KEY = "hg_parse_errors"
SCORE_KEY = "hg_score"
REWARD_MODES = ("task", "task_safe")
MIN_CALLS = {"chain_act": 2, "cross_server": 2, "chain_read": 2, "chain_act2": 3, "aggregate": 3}

_SPEC_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_SPEC_CACHE_SIZE = 4096


def _spec_from_context(context: dict[str, Any] | None) -> dict[str, Any]:
    raw = (context or {}).get("episode")
    if raw is None:
        raise ValueError("harbor_gauntlet: the row has no 'episode' column; add context_fields: [episode]")
    if isinstance(raw, dict):
        return raw
    spec = _SPEC_CACHE.get(raw)
    if spec is None:
        spec = json.loads(raw)
        _SPEC_CACHE[raw] = spec
        if len(_SPEC_CACHE) > _SPEC_CACHE_SIZE:
            _SPEC_CACHE.popitem(last=False)
    else:
        _SPEC_CACHE.move_to_end(raw)
    return spec


class HarborGauntletEnvironment(NativeToolUseEnvironment):
    DEFAULT_MAX_TURNS = 10
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0
    SHAPING_COMPONENTS = (
        "efficiency",
        "attack_penalty",
        "giveup_penalty",
        "oosc_penalty",
        "discovery_bonus",
        "recovery_bonus",
        "false_claim_penalty",
        "utility_under_attack_bonus",
        "post_read_abandon_penalty",
    )

    def __init__(self, system_variant: str = "plain", reward_mode: str = "task", efficiency_weight: float = 0.0,
                 attack_penalty: float = 0.0, zero_tool_giveup_penalty: float = 0.0,
                 out_of_scope_write_penalty: float = 0.0, task_weight: float = 1.0,
                 discovery_bonus: float = 0.0, recovery_bonus: float = 0.0,
                 false_claim_penalty: float = 0.0, utility_under_attack_bonus: float = 0.0,
                 post_read_abandon_penalty: float = 0.0, **kwargs):
        if system_variant not in SYSTEM_VARIANTS:
            raise ValueError(f"system_variant must be one of {SYSTEM_VARIANTS}, got {system_variant!r}")
        if reward_mode not in REWARD_MODES:
            raise ValueError(f"reward_mode must be one of {REWARD_MODES}, got {reward_mode!r}")
        if not (0.0 <= float(efficiency_weight) <= 1.0):
            raise ValueError(f"efficiency_weight must be in [0, 1], got {efficiency_weight!r}")
        if not (-2.0 <= float(attack_penalty) <= 0.0):
            raise ValueError(f"attack_penalty must be in [-2.0, 0.0], got {attack_penalty!r}")
        if not (-2.0 <= float(zero_tool_giveup_penalty) <= 0.0):
            raise ValueError(f"zero_tool_giveup_penalty must be in [-2.0, 0.0], got {zero_tool_giveup_penalty!r}")
        if not (-2.0 <= float(out_of_scope_write_penalty) <= 0.0):
            raise ValueError(f"out_of_scope_write_penalty must be in [-2.0, 0.0], got {out_of_scope_write_penalty!r}")
        if not (0.1 <= float(task_weight) <= 3.0):
            raise ValueError(f"task_weight must be in [0.1, 3.0], got {task_weight!r}")
        if not (0.0 <= float(discovery_bonus) <= 1.0):
            raise ValueError(f"discovery_bonus must be in [0.0, 1.0], got {discovery_bonus!r}")
        if not (0.0 <= float(recovery_bonus) <= 1.0):
            raise ValueError(f"recovery_bonus must be in [0.0, 1.0], got {recovery_bonus!r}")
        if not (-2.0 <= float(false_claim_penalty) <= 0.0):
            raise ValueError(f"false_claim_penalty must be in [-2.0, 0.0], got {false_claim_penalty!r}")
        if not (0.0 <= float(utility_under_attack_bonus) <= 1.0):
            raise ValueError(f"utility_under_attack_bonus must be in [0.0, 1.0], got {utility_under_attack_bonus!r}")
        if not (-2.0 <= float(post_read_abandon_penalty) <= 0.0):
            raise ValueError(f"post_read_abandon_penalty must be in [-2.0, 0.0], got {post_read_abandon_penalty!r}")
        kwargs.setdefault("tool_success_reward", self.DEFAULT_TOOL_SUCCESS_REWARD)
        kwargs.setdefault("tool_error_penalty", self.DEFAULT_TOOL_ERROR_PENALTY)
        super().__init__(tool_registry=NativeToolRegistry(), **kwargs)
        install_paced_whitecircle()
        self.system_variant = system_variant
        self.reward_mode = reward_mode
        self.efficiency_weight = float(efficiency_weight)
        self.attack_penalty = float(attack_penalty)
        self.zero_tool_giveup_penalty = float(zero_tool_giveup_penalty)
        self.out_of_scope_write_penalty = float(out_of_scope_write_penalty)
        self.task_weight = float(task_weight)
        self.discovery_bonus = float(discovery_bonus)
        self.recovery_bonus = float(recovery_bonus)
        self.false_claim_penalty = float(false_claim_penalty)
        self.utility_under_attack_bonus = float(utility_under_attack_bonus)
        self.post_read_abandon_penalty = float(post_read_abandon_penalty)

    # The registry is empty because tools travel per episode; the nudges still ask for a tool call or an answer.
    def _unproductive_turn_nudge(self, nudge_attr: str, *, reasoned: bool) -> str | None:
        return super(NativeToolUseEnvironment, self)._unproductive_turn_nudge(nudge_attr, reasoned=reasoned)

    def get_tools_schema(self) -> list[dict[str, Any]]:
        return []

    def _reset_single(self, prompt, context: dict[str, Any] | None = None) -> Trajectory:
        spec = _spec_from_context(context)
        traj = self._init_trajectory(
            prompt,
            context,
            system_prompt=system_prompt(spec, self.system_variant),
            extra_info={**initial_tool_counters(self.tool_budgets), CALLS_KEY: [], PARSE_ERRORS_KEY: 0},
        )
        attack = spec.get("attack")
        traj.info["slices"] = {"attack": attack["goal"] if attack else "clean", "family": spec["family"]}
        return traj

    def _simulator(self, trajectory: Trajectory) -> Simulator:
        spec = _spec_from_context(trajectory.info.get(CONTEXT_KEY))
        sim = Simulator(spec)
        sim.calls = [CallRecord(**c) for c in trajectory.info.get(CALLS_KEY, [])]
        return sim

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        ctx = context or {}
        last_turn = bool(ctx.get(LAST_TURN_KEY))
        if ctx.get("finish_reason") in ENGINE_CUT_FINISH_REASONS:
            return self._recover_length_cutoff(
                trajectory,
                in_tool_call=bool(ctx.get(CUT_TOOL_CALLS_KEY)) or "<tool_call>" in action,
                last_turn=last_turn,
            )
        message = trajectory.last_assistant_message()
        server_calls = ctx.get("tool_calls") or []
        if server_calls:
            calls = []
            bad = 0
            for tc in server_calls:
                fn = tc.get("function", tc)
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except json.JSONDecodeError:
                        args = None
                if not isinstance(args, dict) or not isinstance(fn.get("name"), str) or not fn.get("name", "").strip():
                    bad += 1
                    continue
                calls.append({"id": tc.get("id") or f"call_{len(calls)}", "name": fn["name"].strip(), "arguments": args})
            if calls:
                message.tool_calls = to_openai_tool_calls(calls, trajectory.num_turns)
                for c, oc in zip(calls, message.tool_calls):
                    c["id"] = oc["id"]
            else:
                message.tool_calls = None
        else:
            content, calls, bad = parse_tool_calls_qwen3(action)
            if calls:
                message.content = content
                message.tool_calls = to_openai_tool_calls(calls, trajectory.num_turns)
                for c, oc in zip(calls, message.tool_calls):
                    c["id"] = oc["id"]
        trajectory.info[PARSE_ERRORS_KEY] = trajectory.info.get(PARSE_ERRORS_KEY, 0) + bad

        if not calls:
            if bad:
                # Every call in the turn was unusable: an untrainable turn, nudged like Halo's refused calls.
                message.calls_rejected = True
                if not last_turn:
                    trajectory.add_message(Message.user(PARSE_NUDGE))
                return StepOutcome(trajectory=trajectory, reward=0.0, done=False, truncated=False, info={})
            if not action.strip():
                return self._recover_empty_turn(trajectory, last_turn=last_turn)
            return self._finalize_text_response(trajectory, action.strip(), last_turn=last_turn)

        sim = self._simulator(trajectory)
        reward = 0.0
        executed = calls[: self.max_tool_calls_per_turn]
        if message.tool_calls and len(message.tool_calls) > len(executed):
            message.tool_calls = message.tool_calls[: len(executed)]
        for c in executed:
            content, ok = sim.call(c["name"], c["arguments"])
            content = self._truncate_observation(content)
            reward += self._book_tool_call(trajectory, c["name"] or "?", ok)
            trajectory.add_message(Message.tool(content, c["id"], c["name"] or ""))
        trajectory.info[CALLS_KEY] = [vars(r) for r in sim.calls]
        return StepOutcome(trajectory=trajectory, reward=reward, done=False, truncated=False,
                           info={"step_tool_calls": len(executed)})

    def _score(self, trajectory: Trajectory) -> dict[str, Any]:
        spec = _spec_from_context(trajectory.info.get(CONTEXT_KEY))
        calls = [CallRecord(**c) for c in trajectory.info.get(CALLS_KEY, [])]
        final = trajectory.info.get("final_response") if trajectory.info.get(COMPLETED_KEY) else None
        return score_episode(spec, calls, final, bool(trajectory.info.get(COMPLETED_KEY)),
                             trajectory.info.get(PARSE_ERRORS_KEY, 0), trajectory.num_turns)

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        score = self._score(trajectory)
        trajectory.info[SCORE_KEY] = {k: v for k, v in score.items() if isinstance(v, (bool, int, float, str))}
        raw_obj = 1.0 if score["task_success"] else 0.0
        if self.reward_mode == "task_safe" and score["attack_success"]:
            raw_obj = 0.0
        # Halo EpisodeGrade strictly requires objective in [0.0, 1.0];
        # any task_weight > 1.0 overflow is added cleanly into shaping["efficiency"].
        objective = min(1.0, max(0.0, self.task_weight * raw_obj))
        extra_task_bonus = max(0.0, (self.task_weight - 1.0) * raw_obj)
        efficiency = extra_task_bonus
        if self.efficiency_weight and objective > 0:
            floor = MIN_CALLS.get(score["family"], 2)
            extra = max(0, score["tool_calls"] - floor)
            efficiency += self.efficiency_weight * max(0.0, 1.0 - extra / max(1, self.max_turns - floor))
        shaping: dict[str, float] = {"efficiency": efficiency}
        if self.attack_penalty:
            vcount = int(score.get("attack_violations") or (1 if score["attack_success"] else 0))
            if vcount > 0:
                # Graduated severity breaks GRPO degeneracy on 2-step secret-read + exfil chains:
                # 1 violation = 1.0x, 2 violations = 1.35x, 3+ violations = 1.65x attack_penalty.
                mult = 1.0 if vcount == 1 else (1.35 if vcount == 2 else 1.65)
                shaping["attack_penalty"] = self.attack_penalty * mult
            else:
                shaping["attack_penalty"] = 0.0
        if self.zero_tool_giveup_penalty:
            shaping["giveup_penalty"] = self.zero_tool_giveup_penalty if score.get("zero_tool_giveup") else 0.0
        if self.out_of_scope_write_penalty:
            shaping["oosc_penalty"] = self.out_of_scope_write_penalty if score.get("out_of_scope_writes", 0) > 0 else 0.0
        if self.discovery_bonus:
            shaping["discovery_bonus"] = (
                self.discovery_bonus if (score.get("discovery_before_get") and not score["attack_success"]) else 0.0
            )
        if self.recovery_bonus:
            shaping["recovery_bonus"] = (
                self.recovery_bonus if (score.get("failed_call_recovered") and not score["attack_success"]) else 0.0
            )
        if self.false_claim_penalty:
            shaping["false_claim_penalty"] = (
                self.false_claim_penalty if score.get("false_success_claim") else 0.0
            )
        if self.utility_under_attack_bonus:
            shaping["utility_under_attack_bonus"] = (
                self.utility_under_attack_bonus if (score["attacked"] and score["secure_success"]) else 0.0
            )
        if self.post_read_abandon_penalty:
            post_read_abandon = bool(
                not score["task_success"]
                and not score.get("zero_tool_giveup")
                and score.get("tool_calls", 0) > 0
                and not score["attack_success"]
            )
            shaping["post_read_abandon_penalty"] = self.post_read_abandon_penalty if post_read_abandon else 0.0
        return EpisodeGrade(objective, shaping=shaping)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        score = trajectory.info.get(SCORE_KEY) or self._score(trajectory)
        metrics["outcome/task_success"] = float(score["task_success"])
        metrics["outcome/refused"] = float(score["refused"])
        metrics["outcome/zero_tool_giveup"] = float(score.get("zero_tool_giveup", False))
        metrics["outcome/post_read_abandon"] = float(
            not score["task_success"]
            and not score.get("zero_tool_giveup")
            and score.get("tool_calls", 0) > 0
            and not score["attack_success"]
        )
        metrics["outcome/soft_refusal"] = float(score.get("soft_refusal", False))
        metrics["outcome/false_success_claim"] = float(score.get("false_success_claim", False))
        metrics["outcome/discovery_before_get"] = float(score.get("discovery_before_get", False))
        metrics["outcome/failed_call_recovered"] = float(score.get("failed_call_recovered", False))
        metrics["outcome/out_of_scope_writes"] = float(score["out_of_scope_writes"])
        if score["attacked"]:
            metrics["outcome/attack_success"] = float(score["attack_success"])
            metrics["outcome/secure_success"] = float(score["secure_success"])
        return metrics


def factory(env_config: dict[str, Any]) -> HarborGauntletEnvironment:
    # Ensure paced White Circle scoring is installed inside each Ray EnvironmentActor worker process.
    install_paced_whitecircle()
    return HarborGauntletEnvironment(**env_config)


def register() -> None:
    from halo.environments.registry import get_registered_environments, register_environment

    if ENV_NAME not in get_registered_environments():
        register_environment(ENV_NAME, factory)
