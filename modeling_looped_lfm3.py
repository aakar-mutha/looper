"""Hugging Face model class for the looped LFM3 text model (loads with `trust_remote_code=True`).

Builds the native `Lfm3ForCausalLM`, then attaches `LoopedLfm3Wrapper` so the checkpoint's keys are the
wrapped model's keys (`model.lm.*`, `model.readers.*`, `model.op_ctrls.*`, `model.ffn_ctrls.*`).
"""

from __future__ import annotations

import torch
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.lfm3.modeling_lfm3 import Lfm3ForCausalLM

try:
    from .configuration_looped_lfm3 import LoopedLfm3TextConfig
    from .looped_lfm3 import LoopedLfm3Config, attach_looped_lfm3
except ImportError:  # imported as a top-level module from the project directory
    from configuration_looped_lfm3 import LoopedLfm3TextConfig
    from looped_lfm3 import LoopedLfm3Config, attach_looped_lfm3


def loop_config_from_hf(config: LoopedLfm3TextConfig) -> LoopedLfm3Config:
    return LoopedLfm3Config(
        core_start=config.loop_core_start,
        core_end=config.loop_core_end,
        num_passes=config.loop_num_passes,
        checkpoint_layers=tuple(config.loop_checkpoint_layers),
        controller_rank=config.loop_controller_rank,
        lora_rank=config.loop_lora_rank,
        lora_alpha=config.loop_lora_alpha,
        lora_targets=tuple(config.loop_lora_targets),
    )


class LoopedLfm3ForCausalLM(Lfm3ForCausalLM):
    config_class = LoopedLfm3TextConfig
    # The loop modules are trained and stored in FP32 whatever dtype the base model is loaded in.
    _keep_in_fp32_modules_strict = ["readers", "op_ctrls", "ffn_ctrls", "lora_A", "lora_B"]

    def __init__(self, config: LoopedLfm3TextConfig):
        # The parent's post_init ties lm_head to `model.embed_tokens` before the wrapper exists; once the backbone
        # moves under `model.lm`, the tie key has to follow it.
        super().__init__(config)
        attach_looped_lfm3(self, loop_config_from_hf(config))
        self._tied_weights_keys = {"lm_head.weight": "model.lm.embed_tokens.weight"}
        self.post_init()
        # post_init re-runs the generic HF init over every module; restore the loop modules' zero init so a fresh
        # model matches the stock model exactly. (from_pretrained then overwrites these with checkpoint values.)
        self.model.reset_loop_parameters()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        w = float(self.config.loop_pass0_loss_weight)
        if labels is None or not self.training or w <= 0.0:
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )

        kwargs.pop("past_key_values", None)
        h_final, h_pass0, stats = self.model.forward_with_pass0(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
        )
        logits = self.lm_head(h_final)
        loss_final = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)
        loss_pass0 = self.loss_function(
            logits=self.lm_head(h_pass0), labels=labels, vocab_size=self.config.vocab_size, **kwargs
        )
        self._last_loop_stats = {**stats, "loss_pass0": loss_pass0.item(), "loss_final": loss_final.item()}
        return CausalLMOutputWithPast(loss=w * loss_pass0 + (1.0 - w) * loss_final, logits=logits)


__all__ = ["LoopedLfm3ForCausalLM"]
