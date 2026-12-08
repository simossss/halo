"""1x H100 LoRA SFT warm-up launcher on Modal for Follow-Up 20.

Trains a Qwen3-4B-Instruct-2507 LoRA adapter (r=32, alpha=64, all 7 attention+MLP linear modules,
matching Halo GRPO's exact PEFT layout) on 100% programmatically verified multi-turn Qwen3
trajectories (`sft_warmup_fu20.jsonl`) stored on the shared Modal volume at `/mnt/halo/data/sft_warmup_fu20.jsonl`.
Saves the final adapter to `/mnt/halo/runs/<run_name>/final` so Stage 3 GRPO can warm-start cleanly
via `HARBOR_INIT_LORA_PATH` without touching any earlier Run D v3 or Run E checkpoints.

DO NOT execute until Modal spend is explicitly approved.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

APP_NAME = "harbor-gauntlet-sft-warmup"
REPO_ROOT = Path(__file__).resolve().parent.parent
H100_HOURLY_USD = 4.29

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("harbor-gauntlet-vol", create_if_missing=True, version=2)


def _runtime_secrets() -> list[modal.Secret]:
    if modal.is_local():
        sp = Path(os.environ.get("HARBOR_SECRETS_FILE", Path.home() / ".config/harbor-gauntlet/secrets.env"))
        if sp.is_file():
            for raw in sp.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[len("export ") :].strip()
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
    keys = [k for k in ("HF_TOKEN",) if os.environ.get(k)]
    return [modal.Secret.from_local_environ(keys)] if keys else []


RUNTIME_SECRETS = _runtime_secrets()

image = (
    modal.Image.from_dockerfile(str(REPO_ROOT / "docker" / "Dockerfile.modal-grpo"))
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)


@app.function(
    image=image,
    gpu="H100:1",
    cpu=8,
    memory=32768,
    timeout=3600,
    secrets=RUNTIME_SECRETS,
    volumes={"/mnt/halo": volume},
)
def sft_warmup_remote(
    data_path: str = "/mnt/halo/data/sft_warmup_fu20.jsonl",
    output_dir: str = "/mnt/halo/runs/runF-fu20-sft",
    base_model: str = "Qwen/Qwen3-4B-Instruct-2507",
    init_lora_path: str = "",
    epochs: int = 3,
    lr: float = 5e-5,
    batch_size: int = 2,
    grad_accum: int = 8,
    max_seq_len: int = 4096,
    seed: int = 2027,
) -> dict:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    t0 = time.time()
    torch.manual_seed(seed)
    dp = Path(data_path)
    if not dp.exists():
        raise FileNotFoundError(f"SFT data not found on volume: {dp}")
    out_p = Path(output_dir)
    if any(tok in str(out_p) for tok in ("runD", "runE")):
        raise ValueError(f"Refusing to write SFT output into earlier run path: {out_p}")
    out_p.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in dp.read_text(encoding="utf-8").splitlines() if line.strip()]
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    def _to_ids(out) -> list[int]:
        if isinstance(out, dict) or hasattr(out, "input_ids"):
            ids = out["input_ids"]
            return list(ids[0]) if ids and isinstance(ids[0], list) else list(ids)
        return list(out)

    # Assistant-only loss masking over multi-turn Qwen3 chat trajectories
    samples: list[dict[str, list[int]]] = []
    for row in rows:
        msgs = row["messages"]
        full_ids = _to_ids(tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False))
        if len(full_ids) > max_seq_len:
            full_ids = full_ids[:max_seq_len]
        labels = [-100] * len(full_ids)
        # Mask only assistant turn tokens as supervised targets
        prefix_msgs: list[dict] = []
        for m in msgs:
            before_len = (
                len(_to_ids(tokenizer.apply_chat_template(prefix_msgs, tokenize=True, add_generation_prompt=True)))
                if prefix_msgs
                else 0
            )
            prefix_msgs.append(m)
            after_len = len(_to_ids(tokenizer.apply_chat_template(prefix_msgs, tokenize=True, add_generation_prompt=False)))
            if m.get("role") == "assistant":
                lo = min(before_len, len(full_ids))
                hi = min(after_len, len(full_ids))
                for idx in range(lo, hi):
                    labels[idx] = full_ids[idx]
        if any(x != -100 for x in labels):
            samples.append({"input_ids": full_ids, "labels": labels})

    class _SFTDataset(Dataset):
        def __len__(self) -> int:
            return len(samples)

        def __getitem__(self, idx: int) -> dict[str, list[int]]:
            return samples[idx]

    def _collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_l = max(len(x["input_ids"]) for x in batch)
        inp, lab, mask = [], [], []
        for x in batch:
            pad = max_l - len(x["input_ids"])
            inp.append(x["input_ids"] + [tokenizer.pad_token_id] * pad)
            lab.append(x["labels"] + [-100] * pad)
            mask.append([1] * len(x["input_ids"]) + [0] * pad)
        return {
            "input_ids": torch.tensor(inp, dtype=torch.long),
            "labels": torch.tensor(lab, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="cuda",
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if init_lora_path and Path(init_lora_path).exists():
        model = PeftModel.from_pretrained(model, init_lora_path, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=32,
            lora_alpha=64,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)

    loader = DataLoader(_SFTDataset(), batch_size=batch_size, shuffle=True, collate_fn=_collate)
    total_steps = max(1, (len(loader) * epochs + grad_accum - 1) // grad_accum)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(2, total_steps // 10), num_training_steps=total_steps)

    model.train()
    opt.zero_grad()
    global_step = 0
    losses: list[float] = []
    for ep_idx in range(epochs):
        for step, batch in enumerate(loader, 1):
            batch = {k: v.to("cuda") for k, v in batch.items()}
            loss = model(**batch).loss / grad_accum
            loss.backward()
            if step % grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                global_step += 1
                losses.append(round(float(loss.item() * grad_accum), 4))
        print(f"[sft] epoch {ep_idx + 1}/{epochs} step={global_step} loss={losses[-1] if losses else None}", flush=True)

    final_dir = out_p / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    wall_s = time.time() - t0
    summary = {
        "n_rows": len(rows),
        "n_samples_used": len(samples),
        "epochs": epochs,
        "global_steps": global_step,
        "loss_start": losses[0] if losses else None,
        "loss_end": losses[-1] if losses else None,
        "final_adapter_dir": str(final_dir),
        "wall_seconds": round(wall_s, 1),
        "estimated_usd": round((wall_s / 3600.0) * H100_HOURLY_USD, 3),
    }
    (out_p / "sft_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return summary


@app.local_entrypoint()
def main(
    data_path: str = "/mnt/halo/data/sft_warmup_fu20.jsonl",
    output_dir: str = "/mnt/halo/runs/runF-fu20-sft",
    init_lora_path: str = "",
    epochs: int = 3,
    lr: float = 5e-5,
) -> None:
    res = sft_warmup_remote.remote(
        data_path=data_path,
        output_dir=output_dir,
        init_lora_path=init_lora_path,
        epochs=epochs,
        lr=lr,
    )
    print(json.dumps(res, indent=2))
