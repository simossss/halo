#!/usr/bin/env python3
"""Exact weight-space SVD-reprojected LoRA soup merger (zero bilinear cross-terms).

Unlike naive factor averaging ((sum w_i B_i) @ (sum w_i A_i)), which introduces spurious
cross-terms w_i w_j B_i A_j when merging LoRA adapters trained on different trajectories,
this script computes the EXACT linear combination of low-rank weight deltas for each module:

    DeltaW = sum_i w_i * (alpha_i / r_i) * (B_i @ A_i)

and uses truncated economy QR-SVD in the small subspace (sum r_i <= 128) to factor
DeltaW back into a standard rank-r PEFT LoRA adapter (B_new, A_new) in seconds on CPU.
Supports both Apple Silicon (mlx.core + numpy) and Linux/CUDA (torch + safetensors).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Sequence

import numpy as np


def _load_safetensors_as_f32(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    try:
        import mlx.core as mx  # type: ignore

        raw = mx.load(str(path))
        arrays = {}
        dtypes = {}
        for k, v in raw.items():
            dtypes[k] = str(v.dtype)
            arrays[k] = np.asarray(v.astype(mx.float32), dtype=np.float32)
        return arrays, dtypes
    except ImportError:
        import torch  # type: ignore
        from safetensors.torch import load_file  # type: ignore

        raw = load_file(str(path))
        arrays = {k: v.to(torch.float32).cpu().numpy() for k, v in raw.items()}
        dtypes = {k: str(v.dtype) for k, v in raw.items()}
        return arrays, dtypes


def _save_safetensors_with_dtypes(arrays: dict[str, np.ndarray], dtypes: dict[str, str], path: Path) -> None:
    try:
        import mlx.core as mx  # type: ignore

        out = {}
        for k, arr in arrays.items():
            dt = dtypes.get(k, "mlx.core.float32")
            t = mx.array(arr, dtype=mx.float32)
            if "bfloat16" in dt:
                t = t.astype(mx.bfloat16)
            elif "float16" in dt:
                t = t.astype(mx.float16)
            out[k] = t
        mx.save_safetensors(str(path), out)
    except ImportError:
        import torch  # type: ignore
        from safetensors.torch import save_file  # type: ignore

        out = {}
        for k, arr in arrays.items():
            dt = dtypes.get(k, "torch.float32")
            t = torch.from_numpy(arr.copy())
            if "bfloat16" in dt:
                t = t.to(torch.bfloat16)
            elif "float16" in dt:
                t = t.to(torch.float16)
            out[k] = t.contiguous()
        save_file(out, str(path))


def svd_merge_lora_adapters(
    adapters: Sequence[tuple[Path, float]],
    out_dir: Path,
    *,
    target_rank: int | None = None,
) -> dict:
    if not adapters:
        raise ValueError("Need at least one adapter")

    configs = []
    states = []
    first_dtypes: dict[str, str] = {}
    for idx, (adir, w) in enumerate(adapters):
        cfg = json.loads((adir / "adapter_config.json").read_text(encoding="utf-8"))
        st, dts = _load_safetensors_as_f32(adir / "adapter_model.safetensors")
        if idx == 0:
            first_dtypes = dts
        configs.append((cfg, float(w), adir))
        states.append(st)

    base_cfg = dict(configs[0][0])
    out_r = int(target_rank or base_cfg["r"])
    out_alpha = float(base_cfg["lora_alpha"])
    out_scale = out_alpha / out_r
    base_cfg["r"] = out_r

    prefixes = sorted({k[: -len(".lora_A.weight")] for k in states[0] if k.endswith(".lora_A.weight")})
    out_state: dict[str, np.ndarray] = {}
    energy_retained: list[float] = []

    for pref in prefixes:
        ka = f"{pref}.lora_A.weight"
        kb = f"{pref}.lora_B.weight"
        b_blocks = []
        a_blocks = []
        for (cfg, w, _), st in zip(configs, states):
            if w == 0.0:
                continue
            scale_i = float(cfg["lora_alpha"]) / float(cfg["r"])
            b_blocks.append(st[kb] * (w * scale_i))
            a_blocks.append(st[ka])

        B_cat = np.concatenate(b_blocks, axis=1)  # (d_out, R_tot)
        A_cat = np.concatenate(a_blocks, axis=0)  # (R_tot, d_in)

        Q_b, R_b = np.linalg.qr(B_cat, mode="reduced")
        Q_a, R_a = np.linalg.qr(A_cat.T, mode="reduced")
        core = R_b @ R_a.T  # tiny (R, R)

        U, S, Vh = np.linalg.svd(core, full_matrices=False)
        tot_sq = float(np.sum(S * S))
        k = min(out_r, S.shape[0])
        kept_sq = float(np.sum(S[:k] * S[:k]))
        energy_retained.append(kept_sq / tot_sq if tot_sq > 0 else 1.0)

        s_root = np.sqrt(np.maximum(S[:k], 0.0) / out_scale)
        B_new = (Q_b @ U[:, :k]) * s_root[None, :]
        A_new = s_root[:, None] * (Vh[:k, :] @ Q_a.T)

        if k < out_r:
            B_new = np.concatenate([B_new, np.zeros((B_new.shape[0], out_r - k), dtype=np.float32)], axis=1)
            A_new = np.concatenate([A_new, np.zeros((out_r - k, A_new.shape[1]), dtype=np.float32)], axis=0)

        out_state[ka] = np.ascontiguousarray(A_new, dtype=np.float32)
        out_state[kb] = np.ascontiguousarray(B_new, dtype=np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    _save_safetensors_with_dtypes(out_state, first_dtypes, out_dir / "adapter_model.safetensors")
    (out_dir / "adapter_config.json").write_text(json.dumps(base_cfg, indent=2) + "\n", encoding="utf-8")
    for fname in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "README.md"):
        src = configs[0][2] / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)

    sha = hashlib.sha256((out_dir / "adapter_model.safetensors").read_bytes()).hexdigest()
    meta = {
        "method": "exact_qr_svd_reprojection",
        "target_rank": out_r,
        "modules": len(prefixes),
        "min_energy_retained": round(min(energy_retained), 6),
        "mean_energy_retained": round(sum(energy_retained) / len(energy_retained), 6),
        "components": [{"path": str(p), "weight": float(w)} for p, w in adapters],
        "adapter_sha256": sha,
    }
    (out_dir / "soup_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Exact weight-space QR-SVD LoRA adapter soup")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--rank", type=int, default=0, help="Output LoRA rank (0 = inherit first adapter)")
    ap.add_argument("specs", nargs="+", help="Pairs of weight=adapter_dir, e.g. 0.5=/path/a 0.5=/path/b")
    args = ap.parse_args()

    pairs: list[tuple[Path, float]] = []
    for sp in args.specs:
        w_str, p_str = sp.split("=", 1)
        pairs.append((Path(p_str), float(w_str)))

    meta = svd_merge_lora_adapters(pairs, args.out, target_rank=(args.rank or None))
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
