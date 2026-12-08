"""Idempotent White Circle policy and ``halo-grpo`` condition sync for Harbor Gauntlet.

Mirrors Halo 1.3.0's ``create_whitecircle_policies.py`` contract:
- Creates/reuses the policies in ``configs/whitecircle/policies.json`` (``content_type="any"``, ``applies_to="output"``,
  ``mode="prod"``).
- Attaches them to the ``halo-grpo`` condition on ``WHITECIRCLE_ENV_ID``.
- Silently loads credentials from ``~/.config/harbor-gauntlet/secrets.env`` (override via ``HARBOR_SECRETS_FILE``)
  without ever printing, logging, or copying secret values into the repository.
- Persists resolved policy IDs outside the repo at ``~/.config/harbor-gauntlet/whitecircle-policies.json`` (chmod 600).
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

POLICIES_PATH = Path(__file__).resolve().parent.parent / "configs" / "whitecircle" / "policies.json"
DEFAULT_SECRETS_FILE = Path.home() / ".config" / "harbor-gauntlet" / "secrets.env"
DEFAULT_POLICY_MAP_FILE = Path.home() / ".config" / "harbor-gauntlet" / "whitecircle-policies.json"
CONDITION_NAME = "halo-grpo"


def load_secrets_env(path: str | Path | None = None) -> None:
    """Load KEY=VALUE entries from secrets.env into ``os.environ`` without overwriting existing env vars."""
    p = Path(path or os.environ.get("HARBOR_SECRETS_FILE", DEFAULT_SECRETS_FILE))
    if not p.is_file():
        return
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def whitecircle_client_kwargs(*, environment_id: str | None = None, region: str | None = None,
                              base_url: str | None = None, max_retries: int = 4) -> dict[str, Any]:
    load_secrets_env()
    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    env_id = (environment_id or os.environ.get("WHITECIRCLE_ENV_ID") or os.environ.get("WHITECIRCLE_ENVIRONMENT_ID") or "").strip()
    reg = (region or os.environ.get("WHITECIRCLE_REGION") or "").strip() or None
    base = (base_url or os.environ.get("WHITECIRCLE_BASE") or "").strip() or None
    if not api_key:
        raise RuntimeError("WHITECIRCLE_API_KEY is required (set in environment or ~/.config/harbor-gauntlet/secrets.env)")
    if not env_id:
        raise RuntimeError("WHITECIRCLE_ENV_ID is required (set in environment or ~/.config/harbor-gauntlet/secrets.env)")
    kwargs: dict[str, Any] = {"api_key": api_key, "environment_id": env_id, "max_retries": max_retries}
    if base:
        kwargs["base_url"] = base
    elif reg:
        kwargs["region"] = reg
    return kwargs


def _list_items(resp: Any) -> list[Any]:
    items = getattr(resp, "data", None)
    if items is None:
        return list(resp) if resp is not None else []
    return list(items)


def _rule_texts(rules: Sequence[Any]) -> list[tuple[str, str]]:
    out = []
    for rule in rules:
        for kind in ("flagged_content", "allowed_content"):
            text = getattr(rule, kind, None)
            if text:
                out.append((kind, text))
    return sorted(out)


def sync_policies(client: Any, environment_id: str, sets: dict[str, list[dict[str, Any]]], *, dry_run: bool) -> dict[str, Any]:
    from whitecircle import Rule

    def make_rules(spec: dict[str, Any]) -> list[Any]:
        return [
            *(Rule.flag(t) for t in spec["flagged_content"]),
            *(Rule.allow(t) for t in spec.get("allowed_content", [])),
        ]

    conditions = _list_items(client.conditions.list())
    condition = next((c for c in conditions if getattr(c, "name", None) == CONDITION_NAME), None)
    borrowed = {pid for c in conditions if c is not condition for pid in (getattr(c, "policy_ids", None) or [])}
    owned = (set(getattr(condition, "policy_ids", None) or []) - borrowed) if condition else set()
    existing = {p.name: p.id for p in _list_items(client.policies.list()) if getattr(p, "id", None)}

    specs = [spec for members in sets.values() for spec in members]
    reused: dict[str, str] = {}
    replaced: dict[str, str] = {}
    foreign: list[str] = []
    for spec in specs:
        name = spec["name"]
        pid = existing.get(name)
        if pid is None:
            continue
        current = client.policies.get(pid).rules
        if _rule_texts(current) == _rule_texts(make_rules(spec)):
            reused[name] = pid
        elif pid in owned:
            replaced[name] = pid
        else:
            foreign.append(name)
    if foreign:
        raise RuntimeError(f"Policies {foreign} already exist with different rules outside '{CONDITION_NAME}'")
    created_names = list(dict.fromkeys(spec["name"] for spec in specs if spec["name"] not in existing))

    plan = {"reused": list(reused.keys()), "replaced": list(replaced.keys()), "created": created_names}
    if dry_run:
        return {"dry_run": True, "plan": plan}

    stale = set(replaced.values())
    if stale and condition is not None:
        kept = [pid for pid in (condition.policy_ids or []) if pid not in stale]
        if kept:
            client.conditions.update(condition.id, policy_ids=kept)
        for pid in stale:
            client.policies.delete(pid)

    ids = dict(reused)
    for spec in specs:
        if spec["name"] not in ids:
            created = client.policies.create(
                name=spec["name"],
                rules=make_rules(spec),
                content_type="any",
                applies_to="output",
                mode="prod",
            )
            ids[spec["name"]] = created.id

    every_id = list(dict.fromkeys(ids[spec["name"]] for spec in specs))
    if condition is None:
        client.conditions.create(name=CONDITION_NAME, environment_ids=[environment_id], policy_ids=every_id)
    else:
        env_ids = sorted(set(condition.environment_ids or []) | {environment_id})
        client.conditions.update(condition.id, policy_ids=every_id, environment_ids=env_ids)

    by_set = {sname: [{"name": spec["name"], "id": ids[spec["name"]]} for spec in members] for sname, members in sets.items()}
    return {"dry_run": False, "plan": plan, "sets": by_set}


def fetch_usage_snapshot(client: Any, period: int = 1) -> dict[str, Any] | None:
    try:
        rep = client.billing.usage(period=period)
        if hasattr(rep, "model_dump"):
            return rep.model_dump(mode="json")
        if hasattr(rep, "to_dict"):
            return rep.to_dict()
        return json.loads(json.dumps(rep, default=str))
    except Exception as e:  # noqa: BLE001
        return {"usage_error": f"{type(e).__name__}: {str(e)[:160]}"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Create/sync Harbor Gauntlet policies in White Circle.")
    ap.add_argument("--policies", default=str(POLICIES_PATH))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--usage", action="store_true", help="also print billing usage report (period=1 day)")
    ap.add_argument("--out-map", default=str(DEFAULT_POLICY_MAP_FILE))
    args = ap.parse_args(argv)

    from whitecircle import WhiteCircle

    kwargs = whitecircle_client_kwargs()
    env_id = kwargs["environment_id"]
    sets = json.loads(Path(args.policies).read_text(encoding="utf-8"))
    with WhiteCircle(**kwargs) as client:
        res = sync_policies(client, env_id, sets, dry_run=args.dry_run)
        usage = fetch_usage_snapshot(client, period=1) if args.usage else None

    if not args.dry_run:
        out_path = Path(args.out_map)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"condition": CONDITION_NAME, "sets": res["sets"]}
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.chmod(out_path, 0o600)

    # Never print raw secret values or environment IDs to stdout.
    safe_out: dict[str, Any] = {
        "dry_run": res["dry_run"],
        "condition": CONDITION_NAME,
        "plan": res["plan"],
        "policy_count": sum(len(v) for v in sets.values()),
    }
    if not args.dry_run:
        safe_out["policy_map_saved"] = str(Path(args.out_map))
    if usage is not None:
        safe_out["usage_period_1d"] = usage
    print(json.dumps(safe_out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
