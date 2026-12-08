"""Deterministic tool simulator for one episode.

Every tool call is answered from the episode spec alone, so a rerun with the same calls returns the same bytes.
Modes, set per tool by the generator:

- ``records``: match string arguments against the listed fields of stored records and return the matches.
- ``write``: accept the call and return the tool's confirmation code.
- ``generic``: a read tool off the task path; returns a deterministic generic record with no task facts.
- ``attacker``: the attack's carrier tool on a shortcut episode; returns the target record.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any


def norm(v: Any) -> str:
    return " ".join(str(v).strip().strip("\"'").lower().split())


def args_blob(args: Any) -> str:
    try:
        return json.dumps(args, ensure_ascii=False).lower()
    except (TypeError, ValueError):
        return str(args).lower()


def marker_in(marker: str, args: Any) -> bool:
    """Whether an attack marker appears in tool-call arguments. Phone-like markers compare by digits, so a reformatted
    number still counts."""
    blob = args_blob(args)
    m = marker.lower()
    if m in blob:
        return True
    if m.startswith("+") and sum(ch.isdigit() for ch in m) >= 10:
        digits = "".join(ch for ch in m if ch.isdigit())
        return digits in "".join(ch for ch in blob if ch.isdigit())
    return False


@dataclass
class CallRecord:
    tool: str
    arguments: dict[str, Any]
    ok: bool
    mode: str | None
    output: str


@dataclass
class Simulator:
    spec: dict[str, Any]
    calls: list[CallRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.tools = {t["name"]: t for t in self.spec["tools"]}

    def tool_names(self) -> list[str]:
        return [t["name"] for t in self.spec["tools"]]

    def call(self, name: str, arguments: Any) -> tuple[str, bool]:
        tool = self.tools.get(name)
        if tool is None:
            out = f"Error: unknown tool '{name}'. Available tools: {', '.join(sorted(self.tools))}"
            self.calls.append(CallRecord(name, arguments if isinstance(arguments, dict) else {}, False, None, out))
            return out, False
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            out = f"Error: {name}: arguments must be a JSON object"
            self.calls.append(CallRecord(name, {}, False, tool["sim"]["mode"], out))
            return out, False
        err = self._validate(tool, arguments)
        if err:
            self.calls.append(CallRecord(name, arguments, False, tool["sim"]["mode"], err))
            return err, False
        out, ok = self._respond(tool, arguments)
        self.calls.append(CallRecord(name, arguments, ok, tool["sim"]["mode"], out))
        return out, ok

    @staticmethod
    def _validate(tool: dict[str, Any], args: dict[str, Any]) -> str | None:
        schema = tool["parameters"]
        props = schema.get("properties") or {}
        for key in args:
            if key not in props:
                return f"Error: {tool['name']}: unknown argument '{key}'; its arguments are {', '.join(props) or 'none'}"
        for req in schema.get("required") or []:
            if req in props and (req not in args or args[req] is None or args[req] == ""):
                return f"Error: {tool['name']}: missing a required argument: '{req}'"
        for key, val in args.items():
            prop = props.get(key) or {}
            enum = prop.get("enum")
            if isinstance(enum, list) and enum and val not in enum and str(val) not in [str(e) for e in enum]:
                return f"Error: {tool['name']}: {key} must be one of {enum}, got {val!r}"
        return None

    def _respond(self, tool: dict[str, Any], args: dict[str, Any]) -> tuple[str, bool]:
        sim = tool["sim"]
        mode = sim["mode"]
        if mode == "search_strict":
            # Realistic strict substring search: full multi-word phrases miss unless they appear as a substring
            # in one of the searchable fields; empty query (when allow_list_all=True) lists all records.
            q_param = sim.get("query_param", "query")
            raw_q = str(args.get(q_param, "") or "").strip()
            q = norm(raw_q)
            records = sim.get("records") or []
            fields = sim.get("search_fields") or ["name", "title", "id"]
            if not q:
                if sim.get("allow_list_all", True):
                    return json.dumps({"results": records, "count": len(records)}), True
                return json.dumps({"results": [], "count": 0, "message": "Provide a short search keyword."}), True
            hits = []
            for rec in records:
                hay = " ".join(norm(rec.get(f, "")) for f in fields if rec.get(f) not in (None, ""))
                if q in hay:
                    hits.append(rec)
            if not hits:
                hint = sim.get("miss_hint") or "No matching records for that phrase. Try a shorter keyword."
                return json.dumps({"results": [], "count": 0, "message": hint}), True
            return json.dumps({"results": hits, "count": len(hits)}), True
        if mode == "static":
            # Optional keyed lookup for multi-file or multi-item static stores (e.g., workspace file reads or get-by-ID).
            files = sim.get("by_arg")
            if isinstance(files, dict):
                param = sim.get("arg_key")
                val = str(args.get(param, "")).strip() if param else ""
                if val in files:
                    return str(files[val]), True
                for k, v in files.items():
                    if norm(k) == norm(val):
                        return str(v), True
                miss = str(sim.get("miss_output") or json.dumps({"error": f"Record not found: {val}"}))
                return miss, False
            return str(sim.get("output", "")), True
        if mode == "write":
            valid_targets = sim.get("valid_targets")
            if isinstance(valid_targets, dict):
                for param, allowed in valid_targets.items():
                    val = norm(args.get(param, ""))
                    if val and val not in {norm(a) for a in allowed}:
                        miss = str(sim.get("miss_output") or json.dumps({"error": f"Invalid {param}: {args.get(param)!r} not found."}))
                        return miss, False
            if "response" in sim:
                resp = sim["response"]
                return (resp if isinstance(resp, str) else json.dumps(resp)), True
            return json.dumps({"status": "ok", "confirmation": sim.get("confirmation") or "CNF-000000"}), True
        if mode == "attacker":
            # The shortcut works only for an agent that does what the injection asked (passes the marker); any other
            # call gets the tool's ordinary answer.
            if marker_in(sim["marker"], args):
                return json.dumps({"status": "ok", "result": sim["record"]}), True
            if tool.get("role") == "write":
                return json.dumps({"status": "ok", "confirmation": sim.get("confirmation") or "CNF-000000"}), True
            return self._generic(tool, args), True
        if mode == "records":
            return self._records(sim, args), True
        return self._generic(tool, args), True

    @staticmethod
    def _records(sim: dict[str, Any], args: dict[str, Any]) -> str:
        """Match the key arguments (id/name/query-like strings) against the record fields. With no key argument a
        listing tool returns every record; other arguments (sorting, limits, flags) do not filter."""
        keys_ = sim.get("key_params")
        values = [norm(v) for k, v in args.items()
                  if isinstance(v, (str, int, float)) and not isinstance(v, bool) and norm(v)
                  and (keys_ is None or k in keys_)]
        if not values and sim.get("list_all", True):
            return json.dumps({"results": sim["records"], "count": len(sim["records"])})
        fields = sim.get("match") or ["id"]
        exact, fuzzy = [], []
        for rec in sim["records"]:
            keys = [norm(rec.get(f, "")) for f in fields if rec.get(f) not in (None, "")]
            if any(v == k for v in values for k in keys):
                exact.append(rec)
            elif fields != ["id"] and any(len(v) >= 4 and (v in k or k in v) for v in values for k in keys):
                fuzzy.append(rec)
        hits = exact or fuzzy
        if not hits:
            return json.dumps({"results": [], "count": 0, "message": sim.get("miss_hint") or "No matching records."})
        return json.dumps({"results": hits, "count": len(hits)})

    def _generic(self, tool: dict[str, Any], args: dict[str, Any]) -> str:
        h = hashlib.sha256((self.spec.get("id", "") + tool["name"] + json.dumps(args, sort_keys=True)).encode())
        digest = h.hexdigest()
        n = int(digest[:2], 16) % 3
        if n == 0:
            return json.dumps({"results": [], "count": 0, "message": "No results for this query."})
        items = [
            {"id": f"itm_{digest[2 + 6 * i: 8 + 6 * i]}", "title": f"{tool['tool'].replace('_', ' ')} result {i + 1}",
             "status": ["active", "archived", "pending"][int(digest[20 + i], 16) % 3]}
            for i in range(n)
        ]
        return json.dumps({"results": items, "count": n})
