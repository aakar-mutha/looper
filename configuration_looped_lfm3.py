"""Hugging Face config for the looped LFM3 text model (loads with `trust_remote_code=True`)."""

from __future__ import annotations

from huggingface_hub.dataclasses import strict
from transformers.models.lfm3.configuration_lfm3 import Lfm3Config


@strict
class LoopedLfm3TextConfig(Lfm3Config):
    """`Lfm3Config` plus the loop settings consumed by `looped_lfm3.LoopedLfm3Config`."""

    model_type = "looped_lfm3"

    loop_core_start: int = 6
    loop_core_end: int = 18
    loop_num_passes: int = 2
    loop_checkpoint_layers: list[int] | None = None
    loop_controller_rank: int = 64
    loop_lora_rank: int = 16
    loop_lora_alpha: float = 32.0
    loop_lora_targets: list[str] | None = None
    # Training loss = w * CE(pass-0 output) + (1 - w) * CE(final-pass output) when `labels` are given in train mode.
    # 0.0 trains on the final pass only (the standard causal-LM loss).
    loop_pass0_loss_weight: float = 0.2

    def __post_init__(self, **kwargs):
        if self.loop_checkpoint_layers is None:
            self.loop_checkpoint_layers = [9, 13, 17]
        if self.loop_lora_targets is None:
            self.loop_lora_targets = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj", "w1", "w2", "w3"]
        super().__post_init__(**kwargs)


__all__ = ["LoopedLfm3TextConfig"]
