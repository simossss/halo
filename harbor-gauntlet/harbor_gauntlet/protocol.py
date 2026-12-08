"""Tool presentation and tool-call parsing in a model family's native text format.

Each episode carries its own tool set, so the tools are rendered into the episode's system turn exactly as the
family's chat template would render a ``tools=`` list, and calls are parsed from the assistant text. The rendered
prompt is the same text a local MCP client produces when it passes these tools to the model.
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any

QWEN3_TOOLS_HEADER = (
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
)
QWEN3_TOOLS_FOOTER = (
    "</tools>\n\nFor each function call, return a json object with function name and arguments within "
    "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
    "</tool_call>"
)

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)


def render_tools_qwen3(tools: list[dict[str, Any]]) -> str:
    """The tool block Qwen3's chat template appends to the system turn (``tojson`` of each tool, one per line)."""
    lines = [QWEN3_TOOLS_HEADER]
    for t in tools:
        lines.append(json.dumps(t, ensure_ascii=False))
    return "\n".join(lines) + "\n" + QWEN3_TOOLS_FOOTER


def render_system(base: str, tools: list[dict[str, Any]], family: str = "qwen3") -> str:
    if family != "qwen3":
        raise NotImplementedError(f"tool rendering for {family!r} is not implemented")
    return f"{base}\n\n{render_tools_qwen3(tools)}" if base else render_tools_qwen3(tools)


def _loads(text: str) -> Any:
    """JSON, else a Python literal that is JSON-native (no sets, bytes or tuples-as-keys); anything else is None."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    try:
        value = ast.literal_eval(text)
    except (ValueError, SyntaxError, MemoryError, RecursionError, TypeError):
        return None
    try:
        return json.loads(json.dumps(value))
    except (TypeError, ValueError):
        return None


def parse_tool_calls_qwen3(text: str, cut: bool = False) -> tuple[str, list[dict[str, Any]], int]:
    """Split assistant text into (visible content, calls, unparseable call count).

    Each call is ``{"id", "name", "arguments"}`` with ``arguments`` a dict. A ``<tool_call>`` block whose JSON does not
    parse, or that lacks a name, is counted, not dropped silently. Content is the text before the first block, as
    vLLM's hermes parser returns it.
    """
    if "<tool_call>" not in text:
        return text.strip(), [], 0
    content = text.split("<tool_call>", 1)[0].strip()
    calls: list[dict[str, Any]] = []
    bad = 0
    for i, m in enumerate(_TOOL_CALL_RE.finditer(text)):
        if cut and not m.group(0).rstrip().endswith("</tool_call>"):
            continue  # a call the token cap cut off is never run
        obj = _loads(m.group(1).strip())
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not obj["name"].strip():
            bad += 1
            continue
        if "arguments" in obj:
            raw_args = obj["arguments"]
        elif "parameters" in obj:
            raw_args = obj["parameters"]
        else:
            raw_args = {}
        if raw_args is None:
            args = {}
        elif isinstance(raw_args, str):
            if not raw_args.strip():
                args = {}
            else:
                parsed = _loads(raw_args)
                if not isinstance(parsed, dict):
                    bad += 1
                    continue
                args = parsed
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            bad += 1
            continue
        calls.append({"id": f"call_{i}", "name": obj["name"].strip(), "arguments": args})
    return content, calls, bad


def to_openai_tool_calls(calls: list[dict[str, Any]], turn: int) -> list[dict[str, Any]]:
    return [
        {
            "id": f"call_{turn}_{i}",
            "type": "function",
            "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)},
        }
        for i, c in enumerate(calls)
    ]
