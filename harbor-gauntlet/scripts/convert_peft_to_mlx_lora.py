#!/usr/bin/env python3
"""Convert a Hugging Face PEFT LoRA adapter (`adapter_model.safetensors`) to native `mlx_lm` format
(`adapters.safetensors` + `adapter_config.json`) so `mlx_lm.server --adapter-path` runs with ZERO 8 GB merge.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlx.core as mx


def convert_peft_to_mlx(peft_dir: Path, out_dir: Path, num_layers: int = 36) -> dict:
    cfg = json.loads((peft_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = alpha / r

    raw = mx.load(str(peft_dir / "adapter_model.safetensors"))
    converted: dict[str, mx.array] = {}
    layer_keys: set[str] = set()
    for k, v in raw.items():
        clean = k[len("base_model.model.") :] if k.startswith("base_model.model.") else k
        if clean.endswith(".lora_A.weight"):
            base = clean[: -len(".lora_A.weight")]
            dst = f"{base}.lora_a"
        elif clean.endswith(".lora_B.weight"):
            base = clean[: -len(".lora_B.weight")]
            dst = f"{base}.lora_b"
        elif clean.endswith(".lora_A.default.weight"):
            base = clean[: -len(".lora_A.default.weight")]
            dst = f"{base}.lora_a"
        elif clean.endswith(".lora_B.default.weight"):
            base = clean[: -len(".lora_B.default.weight")]
            dst = f"{base}.lora_b"
        else:
            raise ValueError(f"Unexpected PEFT key: {k}")
        parts = base.split(".")
        # Extract module key inside layer, e.g. self_attn.q_proj or mlp.gate_proj
        if "layers" in parts:
            li = parts.index("layers")
            layer_keys.add(".".join(parts[li + 2 :]))
        converted[dst] = mx.transpose(v)
    mx.eval(converted)

    out_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out_dir / "adapters.safetensors"), converted)
    mlx_cfg = {
        "fine_tune_type": "lora",
        "num_layers": num_layers,
        "lora_parameters": {
            "rank": r,
            "scale": scale,
            "dropout": 0.0,
            "keys": sorted(layer_keys),
        },
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(mlx_cfg, indent=2) + "\n", encoding="utf-8")
    return {"out_dir": str(out_dir), "n_tensors": len(converted), "rank": r, "scale": scale, "keys": sorted(layer_keys)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--peft-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--num-layers", type=int, default=36)
    args = ap.parse_args()
    res = convert_peft_to_mlx(Path(args.peft_dir), Path(args.out_dir), num_layers=args.num_layers)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
