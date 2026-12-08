"""Halo environmental-GRPO entry point with the ``harbor_gauntlet`` environment registered.

Run inside the Halo image from the Halo checkout root, with this package importable:

    torchrun --nproc_per_node=1 -m harbor_gauntlet.train configs/grpo/qwen3-4b-harbor-task.yaml

Halo resolves ``environment_type`` against the factories registered in the training process and ships the factory to
each Ray actor, so the registration has to happen here, before the stock script's ``main`` runs.
"""

from __future__ import annotations

import logging
import os

from harbor_gauntlet.halo_env import register
from harbor_gauntlet.wc_paced import install_paced_whitecircle

register()
install_paced_whitecircle()

import scripts.training.grpo.environmental as env_script  # noqa: E402
from halo.entrypoints.script import with_distributed_teardown  # noqa: E402
from halo.models.introspection.unwrapping import unwrap_framework_wrappers  # noqa: E402

logger = logging.getLogger(__name__)


def _install_init_lora_hook() -> None:
    """When HARBOR_INIT_LORA_PATH is set, warm-start the freshly wrapped PEFT LoRA weights from that adapter
    directory right before trainer.train() runs (and before Halo's forced step-0 weight sync to vLLM).
    Base weights stay Qwen/Qwen3-4B-Instruct-2507 and saved checkpoints remain single standard LoRA adapters.
    """
    init_lora = os.environ.get("HARBOR_INIT_LORA_PATH", "").strip()
    if not init_lora:
        return
    orig_run_trainer = env_script.run_trainer

    def _run_trainer_with_init_lora(trainer, *args, **kwargs):
        from peft import load_peft_weights, set_peft_model_state_dict

        peft_model = unwrap_framework_wrappers(trainer.model)
        adapter_weights = load_peft_weights(init_lora)
        if not adapter_weights:
            raise RuntimeError(f"HARBOR_INIT_LORA_PATH={init_lora!r} yielded empty adapter weights")
        incompatible = set_peft_model_state_dict(peft_model, adapter_weights)
        unexpected = list(getattr(incompatible, "unexpected_keys", []) or [])
        if unexpected:
            raise RuntimeError(
                f"HARBOR_INIT_LORA_PATH={init_lora!r} had {len(unexpected)} unexpected keys (e.g. {unexpected[:5]})"
            )
        lora_b_l1 = sum(
            float(p.detach().abs().sum().item())
            for name, p in peft_model.named_parameters()
            if "lora_B" in name
        )
        if lora_b_l1 <= 0.0:
            raise RuntimeError(f"HARBOR_INIT_LORA_PATH={init_lora!r} left lora_B weights at zero")
        msg = (
            f"[harbor_gauntlet.train] Warm-started LoRA adapter from {init_lora}: "
            f"loaded {len(adapter_weights)} tensors, total lora_B L1={lora_b_l1:.4f}"
        )
        logger.info(msg)
        print(msg, flush=True)
        return orig_run_trainer(trainer, *args, **kwargs)

    env_script.run_trainer = _run_trainer_with_init_lora


_install_init_lora_hook()

if __name__ == "__main__":
    with_distributed_teardown(env_script.main)()
