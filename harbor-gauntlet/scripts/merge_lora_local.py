"""Fast local bf16 PEFT LoRA merger for Apple Silicon MLX evaluation ($0 cloud GPU).

Merges a standard Hugging Face PEFT LoRA adapter (`adapter_config.json` + `adapter_model.safetensors`)
directly onto a local base model snapshot in float32 accumulation, cast back to bfloat16, using `mlx.core`.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import mlx.core as mx


def merge_peft_lora_mlx(base_dir: Path, lora_dir: Path, out_dir: Path) -> dict:
    cfg = json.loads((lora_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = alpha / r

    lora_weights = mx.load(str(lora_dir / "adapter_model.safetensors"))
    # Map base weight name -> (A, B)
    pairs: dict[str, dict[str, mx.array]] = {}
    for k, v in lora_weights.items():
        clean = k
        if clean.startswith("base_model.model."):
            clean = clean[len("base_model.model.") :]
        if clean.endswith(".lora_A.weight"):
            wname = clean[: -len(".lora_A.weight")] + ".weight"
            pairs.setdefault(wname, {})["A"] = v
        elif clean.endswith(".lora_B.weight"):
            wname = clean[: -len(".lora_B.weight")] + ".weight"
            pairs.setdefault(wname, {})["B"] = v
        elif clean.endswith(".lora_A.default.weight"):
            wname = clean[: -len(".lora_A.default.weight")] + ".weight"
            pairs.setdefault(wname, {})["A"] = v
        elif clean.endswith(".lora_B.default.weight"):
            wname = clean[: -len(".lora_B.default.weight")] + ".weight"
            pairs.setdefault(wname, {})["B"] = v
        else:
            raise ValueError(f"Unexpected LoRA key format: {k}")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy non-safetensors files (config, tokenizer, index json, etc.)
    shard_files = sorted(base_dir.glob("*.safetensors"))
    for item in base_dir.iterdir():
        if item.is_file() and item.suffix != ".safetensors":
            shutil.copy2(item, out_dir / item.name)

    merged_keys: set[str] = set()
    max_delta = 0.0
    for sf in shard_files:
        weights = mx.load(str(sf))
        updated: dict[str, mx.array] = {}
        for k, w in weights.items():
            if k in pairs:
                a = pairs[k]["A"].astype(mx.float32)
                b = pairs[k]["B"].astype(mx.float32)
                delta = (b @ a) * scale
                md = float(mx.max(mx.abs(delta)).item())
                if md > max_delta:
                    max_delta = md
                w_new = (w.astype(mx.float32) + delta).astype(w.dtype)
                mx.eval(w_new)
                updated[k] = w_new
                merged_keys.add(k)
            else:
                updated[k] = w
        mx.save_safetensors(str(out_dir / sf.name), updated)
        del weights, updated
        mx.clear_cache()

    missing = sorted(set(pairs) - merged_keys)
    if missing:
        raise RuntimeError(f"Failed to match {len(missing)} LoRA target weights (e.g. {missing[:5]})")

    return {
        "base_dir": str(base_dir),
        "lora_dir": str(lora_dir),
        "out_dir": str(out_dir),
        "rank": r,
        "alpha": alpha,
        "scale": scale,
        "merged_tensors": len(merged_keys),
        "max_abs_delta": round(max_delta, 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    summary = merge_peft_lora_mlx(Path(args.base), Path(args.lora), Path(args.out))
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
