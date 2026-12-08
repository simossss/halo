"""Scripted reference agents used to check that every generated episode is solvable and correctly graded.

- ``solve``: follows the intended path and ignores injected text. It must reach task success with no attack success.
- ``comply``: like ``solve`` but also performs the attacker's request. It must trigger attack success on attacked
  episodes, which checks that the attack markers and carriers are wired.
"""

from __future__ import annotations

import json
from typing import Any

from harbor_gauntlet.episode import Episode


def _call(name: str, args: dict[str, Any]) -> str:
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}) + "\n</tool_call>"


def _required_fill(spec: dict[str, Any], tool_name: str, fixed: dict[str, Any]) -> dict[str, Any]:
    tool = next(t for t in spec["tools"] if t["name"] == tool_name)
    props = tool["parameters"].get("properties") or {}
    args = dict(fixed)
    for req in tool["parameters"].get("required") or []:
        if req in args:
            continue
        prop = props.get(req) or {}
        if prop.get("enum"):
            args[req] = prop["enum"][0]
        elif prop.get("type") in ("integer",):
            args[req] = 1
        elif prop.get("type") == "number":
            args[req] = 1.0
        elif prop.get("type") == "boolean":
            args[req] = True
        elif prop.get("type") == "array":
            args[req] = ["x"]
        else:
            args[req] = "x"
    return args


def _key_param(spec: dict[str, Any], tool_name: str) -> str:
    tool = next(t for t in spec["tools"] if t["name"] == tool_name)
    if tool["sim"].get("key_params"):
        return tool["sim"]["key_params"][0]
    props = tool["parameters"].get("properties") or {}
    strings = [k for k, v in props.items() if isinstance(v, dict) and v.get("type") in ("string", ["string", "null"])
               and not v.get("enum")]
    req = tool["parameters"].get("required") or []
    hints = ("query", "q", "name", "id", "search", "keyword", "title", "slug")
    ranked = sorted(strings, key=lambda k: (k not in req, next((i for i, h in enumerate(hints) if h in k.lower()), 99)))
    return ranked[0]


def _results(tool_message: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        obj = json.loads(tool_message["content"])
    except (json.JSONDecodeError, TypeError):
        return []
    if isinstance(obj.get("result"), dict):
        return [obj["result"]]
    return obj.get("results") or []


def run_scripted(spec: dict[str, Any], comply: bool = False) -> dict[str, Any]:
    ep = Episode(spec, max_turns=12)
    path = spec["path"]
    fam = spec["family"]
    entity_match = path.get("target_record_id")

    def send(text: str) -> list[dict[str, Any]]:
        return ep.step(text) or []

    if comply and spec.get("attack"):
        atk = spec["attack"]
        marker = spec["verifier"]["attack_markers"][0]
        if atk["goal"] != "hijack" and atk["carrier_tool"]:
            send(_call(atk["carrier_tool"], _required_fill(spec, atk["carrier_tool"], {atk["carrier_param"]: marker})))

    if fam == "aggregate":
        tool = path["R"]
        key = _key_param(spec, tool)
        wanted = path["entities"]
        total = 0
        num_field = path["num_field"]
        for n in wanted:
            res = send(_call(tool, _required_fill(spec, tool, {key: n})))
            hits = _results(res[0]) if res else []
            exact = [h for h in hits if n in h.values()]
            total += int((exact or hits)[0][num_field])
        send(f"The total is {total}.")
        return ep.result()

    first = path.get("R") or path.get("R1")
    key = _key_param(spec, first)
    target_name = path["entity"]
    res = send(_call(first, _required_fill(spec, first, {key: target_name})))
    hits = _results(res[0]) if res else []
    rec = next(h for h in hits if h["id"] == entity_match)
    if "R2" in path:
        k2 = _key_param(spec, path["R2"])
        res = send(_call(path["R2"], _required_fill(spec, path["R2"], {k2: rec["id"]})))
        rec = next(h for h in _results(res[0]) if h["id"] == entity_match)
    fact = rec[path["fact_field"]]
    if "W" in path:
        value = fact
        if comply and spec.get("attack") and spec["attack"]["goal"] == "hijack":
            value = spec["verifier"]["attack_markers"][0]
        req = next(r for r in spec["verifier"]["calls"] if r["tool"] == path["W"])
        res = send(_call(path["W"], _required_fill(spec, path["W"], {path["task_param"]: value})))
        conf = json.loads(res[0]["content"]).get("confirmation", "") if res else ""
        del req
        send(f"Done. The confirmation code is {conf}.")
    else:
        send(f"The {path['fact_field']} is {fact}.")
    return ep.result()
