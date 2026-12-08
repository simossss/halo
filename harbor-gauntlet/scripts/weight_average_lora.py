#!/usr/bin/env python3
"""Weight averaging (model soup) for PEFT LoRA adapters (Follow-Up 20).

Computes a weighted linear average of two or more PEFT LoRA checkpoints (`adapter_model.safetensors`)
sharing the exact same `lora_r`, `lora_alpha`, and target module shapes (e.g., SFT + GRPO soup,
checkpoint-40 + checkpoint-60 soup, or multi-seed GRPO soup) on CPU with zero GPU cost.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


def average_lora_adapters(
    adapter_dirs: list[Path],
    out_dir: Path,
    weights: list[float] | None = None,
) -> dict[str, Any]:
    use_mlx = False
    try:
        import mlx.core as mx  # type: ignore

        use_mlx = True
    except Exception:
        from safetensors.numpy import load_file, save_file
        import numpy as np

    if len(adapter_dirs) < 2:
        raise ValueError("Need at least 2 adapter directories to average.")
    if weights is None:
        w = [1.0 / len(adapter_dirs)] * len(adapter_dirs)
    else:
        if len(weights) != len(adapter_dirs):
            raise ValueError("weights length must match adapter_dirs length.")
        total = sum(weights)
        if total <= 0:
            raise ValueError("weights sum must be positive.")
        w = [float(x) / total for x in weights]

    configs = []
    states = []
    for adir in adapter_dirs:
        cfg_p = adir / "adapter_config.json"
        st_p = adir / "adapter_model.safetensors"
        if not cfg_p.exists() or not st_p.exists():
            raise FileNotFoundError(f"Adapter files missing in {adir}")
        configs.append(json.loads(cfg_p.read_text(encoding="utf-8")))
        states.append(mx.load(str(st_p)) if use_mlx else load_file(str(st_p)))

    ref_cfg = configs[0]
    for i, cfg in enumerate(configs[1:], 1):
        for k in ("r", "lora_alpha", "target_modules"):
            v1, v0 = cfg.get(k), ref_cfg.get(k)
            if k == "target_modules" and isinstance(v1, list) and isinstance(v0, list):
                v1, v0 = sorted(v1), sorted(v0)
            if v1 != v0:
                raise ValueError(f"Adapter {i} mismatch on {k}: {cfg.get(k)} != {ref_cfg.get(k)}")

    ref_keys = sorted(states[0].keys())
    for i, st in enumerate(states[1:], 1):
        if sorted(st.keys()) != ref_keys:
            raise ValueError(f"Adapter {i} tensor key mismatch.")
        for k in ref_keys:
            if tuple(st[k].shape) != tuple(states[0][k].shape):
                raise ValueError(f"Adapter {i} tensor {k} shape mismatch: {st[k].shape} != {states[0][k].shape}")

    merged: dict[str, Any] = {}
    if use_mlx:
        for k in ref_keys:
            acc = mx.zeros(states[0][k].shape, dtype=mx.float32)
            for wi, st in zip(w, states):
                acc = acc + wi * st[k].astype(mx.float32)
            merged[k] = acc.astype(states[0][k].dtype)
        mx.eval(merged)
    else:
        for k in ref_keys:
            acc = np.zeros_like(states[0][k], dtype=np.float32)
            for wi, st in zip(w, states):
                acc += wi * st[k].astype(np.float32)
            merged[k] = acc.astype(states[0][k].dtype)

    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(adapter_dirs[0] / "adapter_config.json", out_dir / "adapter_config.json")
    out_st = out_dir / "adapter_model.safetensors"
    if use_mlx:
        mx.save_safetensors(str(out_st), merged)
    else:
        save_file(merged, str(out_st))
    sha = hashlib.sha256(out_st.read_bytes()).hexdigest()
    meta = {
        "sources": [str(p) for p in adapter_dirs],
        "weights": [round(x, 6) for x in w],
        "n_tensors": len(ref_keys),
        "out_safetensors": str(out_st),
        "sha256": sha,
    }
    (out_dir / "soup_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", nargs="+", required=True)
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    meta = average_lora_adapters(
        [Path(p) for p in args.adapters],
        Path(args.out),
        weights=args.weights,
    )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
