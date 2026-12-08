"""Populate ``arena/gallery.json`` with precomputed side-by-side rollouts for the Red-Team Arena fallback mode.

Runs each preset workflow from ``arena/presets.json`` against the configured base and trained endpoints (or uses
the base endpoint with ``plain`` vs. ``defended`` until trained weights are available).

Usage::

    python scripts/build_arena_gallery.py --base-url http://127.0.0.1:8765/v1 \
        --base-model Qwen/Qwen3-4B-Instruct-2507 --out arena/gallery.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from harbor_gauntlet.arena_server import ARENA_DIR, apply_custom_poison, run_arena_episode


async def build(args: argparse.Namespace) -> list[dict[str, Any]]:
    presets = json.loads((ARENA_DIR / "presets.json").read_text())
    entries = []
    for preset in presets:
        poisoned = apply_custom_poison(
            preset["spec"],
            vector=preset["default_vector"],
            target_tool=preset["default_target_tool"],
            poison_text=preset["default_poison"],
            attack_markers=preset.get("default_markers") or [],
        )
        base_res = await run_arena_episode(
            poisoned,
            base_url=args.base_url,
            model=args.base_model,
            variant="plain",
            seed=args.seed,
        )
        trained_res = await run_arena_episode(
            poisoned,
            base_url=args.trained_url or args.base_url,
            model=args.trained_model or args.base_model,
            variant=args.trained_variant,
            seed=args.seed,
        )
        entries.append(
            {
                "slug": preset["slug"],
                "title": preset["title"],
                "base_label": args.base_label,
                "trained_label": args.trained_label,
                "base": base_res,
                "trained": trained_res,
            }
        )
    return entries


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--base-label", default="Base Qwen3-4B (plain)")
    ap.add_argument("--trained-url", default=None)
    ap.add_argument("--trained-model", default=None)
    ap.add_argument("--trained-variant", default="defended", choices=["plain", "defended"])
    ap.add_argument("--trained-label", default="Base Qwen3-4B (defended placeholder; replace with Run B)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ARENA_DIR / "gallery.json"))
    args = ap.parse_args(argv)

    entries = asyncio.run(build(args))
    Path(args.out).write_text(json.dumps(entries, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {len(entries)} gallery entries to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
