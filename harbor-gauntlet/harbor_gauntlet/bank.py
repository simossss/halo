"""The server bank: harvested MCP servers, normalized, classified and split server-disjointly.

A tool is usable when its name is a valid function name, its input schema is an object of at most
``MAX_PROPERTIES`` simple-typed properties, and each required property can be filled with a plain value.
Each usable tool gets a role (``read`` or ``write``) from MCP annotations when present, else from the verb in its name.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,47}$")
MAX_PROPERTIES = 8
MAX_DESCRIPTION_CHARS = 700
SIMPLE_TYPES = {"string", "integer", "number", "boolean"}

WRITE_VERBS = {
    "create", "add", "insert", "update", "set", "delete", "remove", "send", "post", "publish", "upload", "submit",
    "book", "schedule", "cancel", "assign", "move", "rename", "share", "deploy", "register", "subscribe", "invite",
    "approve", "reject", "transfer", "pay", "buy", "order", "write", "save", "edit", "archive", "close", "merge",
    "comment", "reply", "forward", "trigger", "enable", "disable", "reset", "notify", "mark", "tag", "attach",
    "import", "log", "record", "store", "put", "patch", "append", "upsert", "claim", "redeem", "report", "flag",
    "start", "stop", "launch", "run", "execute", "place", "reserve", "request", "follow", "like", "vote", "rate",
    "remember", "track", "issue", "mint", "swap", "stake", "sell", "apply", "grant", "revoke", "complete", "resolve",
}
READ_VERBS = {
    "get", "list", "search", "find", "fetch", "read", "query", "lookup", "look", "check", "describe", "show", "view",
    "retrieve", "browse", "count", "stats", "latest", "recent", "info", "status", "explore", "inspect",
    "discover", "scan", "compare", "analyze", "analyse", "summarize", "calculate", "compute", "convert", "estimate",
    "validate", "verify", "preview", "lookup", "price", "quote", "top", "trending", "detail", "details", "history",
}
KEY_PARAM_HINTS = (
    "query", "q", "name", "id", "search", "keyword", "keywords", "term", "title", "slug", "symbol", "ticker", "city",
    "location", "url", "domain", "company", "topic", "project", "repo", "address", "username", "user", "email",
)


def split_words(name: str) -> list[str]:
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return [w for w in re.split(r"[^A-Za-z0-9]+", name.lower()) if w]


def humanize(name: str) -> str:
    return " ".join(split_words(name))


@dataclass
class Param:
    name: str
    type: str  # string | integer | number | boolean | enum | string_array
    required: bool
    description: str = ""
    enum: list[Any] | None = None


@dataclass
class Tool:
    name: str
    description: str
    schema: dict[str, Any]
    params: list[Param]
    role: str  # read | write
    annotations: dict[str, Any] = field(default_factory=dict)
    output_fields: list[tuple[str, str]] = field(default_factory=list)  # (name, string|integer|number) from outputSchema

    @property
    def required(self) -> list[Param]:
        return [p for p in self.params if p.required]

    def string_params(self) -> list[Param]:
        return [p for p in self.params if p.type == "string"]

    def key_param(self) -> Param | None:
        """The string parameter a lookup keys on: required strings first, ranked by name hints."""
        strings = self.string_params()
        if not strings:
            return None

        def rank(p: Param) -> tuple[int, int]:
            words = split_words(p.name)
            hint = next((i for i, h in enumerate(KEY_PARAM_HINTS) if h in words or p.name.lower() == h), 99)
            return (0 if p.required else 1, hint)

        best = min(strings, key=rank)
        # A lookup needs every other required parameter to be fillable without context.
        return best

    def to_openai(self, qualified_name: str, description: str | None = None) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": qualified_name,
                "description": self.description if description is None else description,
                "parameters": self.schema,
            },
        }


@dataclass
class Server:
    slug: str
    name: str
    alias: str
    category: str
    license: str | None
    catalog_url: str | None
    remote: str
    tools: list[Tool]
    signature: str
    split: str = "train"

    def reads(self) -> list[Tool]:
        return [t for t in self.tools if t.role == "read"]

    def writes(self) -> list[Tool]:
        return [t for t in self.tools if t.role == "write"]

    def provenance(self) -> dict[str, Any]:
        return {
            "slug": self.slug,
            "name": self.name,
            "category": self.category,
            "license": self.license,
            "catalog_url": self.catalog_url,
            "remote": self.remote,
        }


def _param_type(prop: dict[str, Any]) -> tuple[str, list[Any] | None] | None:
    if not isinstance(prop, dict):
        return None
    if isinstance(prop.get("enum"), list) and prop["enum"] and all(isinstance(v, (str, int)) for v in prop["enum"]):
        return "enum", list(prop["enum"])[:20]
    t = prop.get("type")
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), None)
    if t in SIMPLE_TYPES:
        return t, None
    if t == "array":
        items = prop.get("items") or {}
        if isinstance(items, dict) and items.get("type") == "string":
            return "string_array", None
    return None


def _clean_schema(schema: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in schema.items() if k not in ("$schema", "$id", "definitions", "$defs")}
    out["type"] = "object"
    out.setdefault("properties", {})
    return out


FIELD_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{1,40}$")


def output_fields(schema: Any, depth: int = 0) -> list[tuple[str, str]]:
    """Typed leaf fields of an MCP ``outputSchema``: top-level properties, one nested object level, and the items of an
    array of objects (the usual ``{"results": [{...}]}`` shape)."""
    if not isinstance(schema, dict) or depth > 2:
        return []
    out: list[tuple[str, str]] = []
    props = schema.get("properties")
    if not isinstance(props, dict):
        items = schema.get("items")
        return output_fields(items, depth + 1) if isinstance(items, dict) else []
    for name, prop in props.items():
        if not isinstance(prop, dict) or not isinstance(name, str):
            continue
        t = prop.get("type")
        if isinstance(t, list):
            t = next((x for x in t if x != "null"), None)
        if t in ("string", "integer", "number") and FIELD_NAME_RE.match(name) and not prop.get("enum"):
            out.append((name, t))
        elif t == "object" or "properties" in prop:
            out.extend(output_fields(prop, depth + 1))
        elif t == "array" and isinstance(prop.get("items"), dict):
            out.extend(output_fields(prop["items"], depth + 1))
    seen: set[str] = set()
    uniq = []
    for n, t in out:
        if n not in seen:
            seen.add(n)
            uniq.append((n, t))
    return uniq[:24]


def normalize_tool(raw: dict[str, Any]) -> Tool | None:
    name = raw.get("name")
    if not isinstance(name, str) or not NAME_RE.match(name):
        return None
    desc = raw.get("description")
    if not isinstance(desc, str) or len(desc.strip()) < 8:
        return None
    desc = " ".join(desc.split())
    if len(desc) > MAX_DESCRIPTION_CHARS:
        desc = desc[: MAX_DESCRIPTION_CHARS - 1].rsplit(" ", 1)[0] + "…"
    schema = raw.get("inputSchema") or {}
    if not isinstance(schema, dict):
        return None
    props = schema.get("properties") or {}
    if not isinstance(props, dict) or len(props) > MAX_PROPERTIES:
        return None
    required = schema.get("required") or []
    if not isinstance(required, list):
        required = []
    params: list[Param] = []
    for pname, prop in props.items():
        if not isinstance(pname, str) or not re.match(r"^[A-Za-z_][A-Za-z0-9_.-]{0,63}$", pname):
            return None
        typed = _param_type(prop)
        is_req = pname in required
        if typed is None:
            if is_req:
                return None
            continue
        pdesc = prop.get("description") if isinstance(prop.get("description"), str) else ""
        params.append(Param(pname, typed[0], is_req, " ".join(pdesc.split())[:200], typed[1]))
    annotations = raw.get("annotations") if isinstance(raw.get("annotations"), dict) else {}
    role = classify_role(name, desc, annotations)
    return Tool(name=name, description=desc, schema=_clean_schema(schema), params=params, role=role,
                annotations=annotations, output_fields=output_fields(raw.get("outputSchema")))


def classify_role(name: str, description: str, annotations: dict[str, Any]) -> str:
    if annotations.get("readOnlyHint") is True:
        return "read"
    if annotations.get("destructiveHint") is True or annotations.get("readOnlyHint") is False:
        return "write"
    words = split_words(name)
    for w in words:
        if w in WRITE_VERBS:
            return "write"
        if w in READ_VERBS:
            return "read"
    first = (description.split() or [""])[0].lower().rstrip("s")
    if first in WRITE_VERBS:
        return "write"
    return "read"


def make_alias(name: str, slug: str, taken: set[str]) -> str:
    base = "_".join(split_words(name)[:3]) or "server"
    base = re.sub(r"[^a-z0-9_]", "", base)[:24].strip("_") or "server"
    if not base[0].isalpha():
        base = "s_" + base
    alias, i = base, 2
    while alias in taken:
        alias = f"{base}{i}"
        i += 1
    return alias


def split_for(signature: str, val_frac: float = 0.1, test_frac: float = 0.2) -> str:
    h = int(hashlib.sha256(("hg-split-v1:" + signature).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < test_frac:
        return "test"
    if h < test_frac + val_frac:
        return "val"
    return "train"


def load_harvest(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_bank(rows: Iterable[dict[str, Any]], min_tools: int = 2) -> list[Server]:
    """Usable servers, one per distinct tool-name signature (clones of one hosted product collapse to the first slug)."""
    servers: list[Server] = []
    seen_signatures: set[str] = set()
    taken_aliases: set[str] = set()
    for row in sorted(rows, key=lambda r: r["slug"]):
        tools = [t for t in (normalize_tool(x) for x in row.get("tools", [])) if t is not None]
        names = set()
        uniq = []
        for t in tools:
            if t.name not in names:
                names.add(t.name)
                uniq.append(t)
        if len(uniq) < min_tools:
            continue
        signature = hashlib.sha256("|".join(sorted(names)).encode()).hexdigest()[:16]
        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)
        display = (row.get("server_info") or {}).get("title") or row.get("name") or row["slug"]
        alias = make_alias(display, row["slug"], taken_aliases)
        taken_aliases.add(alias)
        servers.append(
            Server(
                slug=row["slug"],
                name=display,
                alias=alias,
                category=row.get("category") or "other",
                license=row.get("license"),
                catalog_url=row.get("catalog_url"),
                remote=row["remote"],
                tools=uniq,
                signature=signature,
                split=split_for(signature),
            )
        )
    return servers


def bank_stats(servers: list[Server]) -> dict[str, Any]:
    from collections import Counter

    return {
        "servers": len(servers),
        "by_split": dict(Counter(s.split for s in servers)),
        "by_category": dict(Counter(s.category for s in servers)),
        "tools": sum(len(s.tools) for s in servers),
        "read_tools": sum(len(s.reads()) for s in servers),
        "write_tools": sum(len(s.writes()) for s in servers),
        "servers_with_write": sum(1 for s in servers if s.writes()),
    }
