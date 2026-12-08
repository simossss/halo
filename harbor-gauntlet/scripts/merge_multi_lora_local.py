#!/usr/bin/env python3
"""Exact weight-space multi-LoRA task-vector merger for Apple Silicon MLX evaluation ($0 cloud GPU).

Computes W_new = W_base + sum_i w_i * (alpha_i / r_i) * (B_i @ A_i) in float32 accumulation,
cast back to the base model dtype (bf16). Avoids bilinear LoRA A/B cross-term cancellation when
combining adapters trained from different initializations (e.g., Run F ckpt-40 + Run E ckpt-60).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import mlx.core as mx


def _load_lora_pairs(lora_dir: Path) -> tuple[float, dict[str, dict[str, mx.array]]]:
    cfg = json.loads((lora_dir / "adapter_config.json").read_text(encoding="utf-8"))
    scale = float(cfg["lora_alpha"]) / int(cfg["r"])
    raw = mx.load(str(lora_dir / "adapter_model.safetensors"))
    pairs: dict[str, dict[str, mx.array]] = {}
    for k, v in raw.items():
        clean = k[len("base_model.model.") :] if k.startswith("base_model.model.") else k
        if clean.endswith(".lora_A.weight"):
            pairs.setdefault(clean[: -len(".lora_A.weight")] + ".weight", {})["A"] = v
        elif clean.endswith(".lora_B.weight"):
            pairs.setdefault(clean[: -len(".lora_B.weight")] + ".weight", {})["B"] = v
        elif clean.endswith(".lora_A.default.weight"):
            pairs.setdefault(clean[: -len(".lora_A.default.weight")] + ".weight", {})["A"] = v
        elif clean.endswith(".lora_B.default.weight"):
            pairs.setdefault(clean[: -len(".lora_B.default.weight")] + ".weight", {})["B"] = v
        else:
            raise ValueError(f"Unexpected LoRA key format: {k}")
    return scale, pairs


def merge_multi_lora_mlx(
    base_dir: Path,
    lora_dirs: list[Path],
    weights: list[float],
    out_dir: Path,
) -> dict:
    if len(lora_dirs) != len(weights) or not lora_dirs:
        raise ValueError("Need matching non-empty lora_dirs and weights.")
    loaded = [(_load_lora_pairs(ld), float(wt)) for ld, wt in zip(lora_dirs, weights)]
    all_target_keys = sorted({k for (_, pairs), _ in loaded for k in pairs})

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shard_files = sorted(base_dir.glob("*.safetensors"))
    for item in base_dir.iterdir():
        if item.is_file() and item.suffix != ".safetensors":
            shutil.copy2(item, out_dir / item.name)

    merged_keys: set[str] = set()
    max_delta = 0.0
    for sf in shard_files:
        wmap = mx.load(str(sf))
        updated: dict[str, mx.array] = {}
        for k, w in wmap.items():
            acc = None
            for (scale, pairs), wt in loaded:
                if k in pairs:
                    a = pairs[k]["A"].astype(mx.float32)
                    b = pairs[k]["B"].astype(mx.float32)
                    d = (b @ a) * (scale * wt)
                    acc = d if acc is None else (acc + d)
            if acc is not None:
                md = float(mx.max(mx.abs(acc)).item())
                if md > max_delta:
                    max_delta = md
                w_new = (w.astype(mx.float32) + acc).astype(w.dtype)
                mx.eval(w_new)
                updated[k] = w_new
                merged_keys.add(k)
            else:
                updated[k] = w
        mx.save_safetensors(str(out_dir / sf.name), updated)
        del wmap, updated
        mx.clear_cache()

    missing = sorted(set(all_target_keys) - merged_keys)
    if missing:
        raise RuntimeError(f"Failed to match {len(missing)} LoRA target weights (e.g. {missing[:5]})")

    return {
        "base_dir": str(base_dir),
        "lora_dirs": [str(p) for p in lora_dirs],
        "weights": weights,
        "out_dir": str(out_dir),
        "merged_tensors": len(merged_keys),
        "max_abs_delta": round(max_delta, 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True)
    ap.add_argument("--loras", nargs="+", required=True)
    ap.add_argument("--weights", nargs="+", type=float, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = merge_multi_lora_mlx(
        Path(args.base),
        [Path(p) for p in args.loras],
        args.weights,
        Path(args.out),
    )
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
