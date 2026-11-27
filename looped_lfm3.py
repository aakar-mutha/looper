"""Inkling-style looped transformer wrapper for LiquidAI/LFM3-VL-2B (and Lfm3ForCausalLM).

Splits the 24-layer LFM3 language backbone along its exact [F, C, S, C] x 3 periodic boundary:
  - Prelude: layers 0..5 (run once)
  - Core:    layers 6..17 (run `num_passes` times with shared base weights)
  - Coda:    layers 18..23 (run once)

On passes p >= 1, each core layer:
  1. Reads a synthesized cross-pass message from pass p-1's checkpoints (layers 9, 13, 17) via
     a learned FP32 query (`CrossPassReader`).
  2. Mixes that message into its operator and FFN norm inputs via zero-initialized rank-64
     forget/gain controllers (`CrossPassController`).
  3. Applies pass-specific rank-16 LoRA deltas (`PassAwareLoRALinear`) on core linear projections.

At step 0, forget_weight = gain_weight = lora_B = 0 guarantees bit-exact equivalence with the
pretrained stock model on both forward passes and greedy generation.
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors, save_file as save_safetensors
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast


DEFAULT_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj",
    "out_proj",
    "w1",
    "w2",
    "w3",
)


@dataclass
class LoopedLfm3Config:
    """Configuration for wrapping an LFM3 language backbone as a looped transformer."""

    core_start: int = 6
    core_end: int = 18
    num_passes: int = 2
    checkpoint_layers: tuple[int, ...] = (9, 13, 17)
    controller_rank: int = 64
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_targets: tuple[str, ...] = DEFAULT_LORA_TARGETS

    def validate(self, num_hidden_layers: int) -> None:
        if not (0 <= self.core_start < self.core_end <= num_hidden_layers):
            raise ValueError(
                f"Invalid core slice [{self.core_start}, {self.core_end}) for {num_hidden_layers} layers"
            )
        if self.num_passes < 1:
            raise ValueError(f"num_passes must be >= 1, got {self.num_passes}")
        for idx in self.checkpoint_layers:
            if not (self.core_start <= idx < self.core_end):
                raise ValueError(
                    f"checkpoint_layer {idx} outside core [{self.core_start}, {self.core_end})"
                )


class RMSNormFP32(nn.Module):
    """FP32 RMSNorm for numerically stable cross-pass reading and gating."""

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * (x_f * inv_rms)


class PassAwareLoRALinear(nn.Module):
    """Linear wrapper with zero-initialized per-pass LoRA adapters for passes p >= 1."""

    def __init__(
        self,
        base: nn.Linear,
        num_extra_passes: int,
        rank: int,
        alpha: float,
    ) -> None:
        super().__init__()
        self.base = base
        self.rank = rank
        self.scaling = float(alpha) / float(rank)
        self.active_pass = 0

        device = base.weight.device
        self.lora_A = nn.ParameterList()
        self.lora_B = nn.ParameterList()
        for _ in range(num_extra_passes):
            a = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32, device=device))
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            b = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32, device=device))
            self.lora_A.append(a)
            self.lora_B.append(b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.active_pass == 0 or not self.lora_A:
            return out
        idx = self.active_pass - 1
        delta = F.linear(F.linear(x.float(), self.lora_A[idx]), self.lora_B[idx]) * self.scaling
        return out + delta.to(out.dtype)


class CrossPassReader(nn.Module):
    """Reads a learned weighted summary over pass (p-1) checkpoint hidden states [B, T, K, D]."""

    def __init__(self, hidden_size: int, eps: float = 1e-5, device: torch.device | None = None) -> None:
        super().__init__()
        self.norm = RMSNormFP32(hidden_size, eps=eps).to(device=device)
        self.query = nn.Parameter(torch.empty(hidden_size, dtype=torch.float32, device=device))
        nn.init.normal_(self.query, mean=0.0, std=0.02)
        self.scale = hidden_size**-0.5

    def forward(self, checkpoints: torch.Tensor) -> torch.Tensor:
        # checkpoints: [B, T, K, D]
        normed = self.norm(checkpoints)
        scores = torch.einsum("btkd,d->btk", normed, self.query) * self.scale
        weights = F.softmax(scores, dim=-1)
        return torch.einsum("btk,btkd->btd", weights, normed)


class CrossPassController(nn.Module):
    """Inkling-style low-rank forget/gain controller mixing current hidden state with cross-pass msg."""

    def __init__(
        self,
        hidden_size: int,
        rank: int = 64,
        eps: float = 1e-5,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.x_norm = RMSNormFP32(hidden_size, eps=eps).to(device=device)
        self.m_norm = RMSNormFP32(hidden_size, eps=eps).to(device=device)
        self.down_x = nn.Linear(hidden_size, rank, bias=False, dtype=torch.float32, device=device)
        self.down_m = nn.Linear(hidden_size, rank, bias=False, dtype=torch.float32, device=device)
        self.forget_weight = nn.Linear(rank, hidden_size, bias=False, dtype=torch.float32, device=device)
        self.gain_weight = nn.Linear(rank, hidden_size, bias=False, dtype=torch.float32, device=device)

        nn.init.normal_(self.down_x.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.down_m.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.forget_weight.weight)
        nn.init.zeros_(self.gain_weight.weight)

    def forward(self, x: torch.Tensor, msg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_f = x.float()
        m_f = msg.float()
        z = F.silu(self.down_x(self.x_norm(x_f)) + self.down_m(self.m_norm(m_f)))
        forget = 0.5 * torch.tanh(self.forget_weight(z))
        gain = torch.tanh(self.gain_weight(z))
        out = x_f * (1.0 - forget) + m_f * gain
        return out.to(x.dtype), forget.detach().abs().mean(), gain.detach().abs().mean()


def _install_pass_aware_loras(
    decoder_layer: nn.Module,
    num_extra_passes: int,
    rank: int,
    alpha: float,
    targets: tuple[str, ...],
) -> None:
    """Replaces targeted `nn.Linear` submodules inside a core decoder layer with `PassAwareLoRALinear`."""
    if num_extra_passes <= 0:
        return
    for parent in decoder_layer.modules():
        for name, child in list(parent.named_children()):
            if name in targets and type(child) is nn.Linear:
                setattr(parent, name, PassAwareLoRALinear(child, num_extra_passes, rank, alpha))


def _set_layer_pass_and_slot(decoder_layer: nn.Module, pass_idx: int, cache_slot_idx: int) -> int:
    """Sets active LoRA pass and cache `layer_idx` on `decoder_layer`, returning the original `layer_idx`."""
    for mod in decoder_layer.modules():
        if isinstance(mod, PassAwareLoRALinear):
            mod.active_pass = pass_idx
    if getattr(decoder_layer, "is_attention_layer", False):
        orig_idx = decoder_layer.self_attn.layer_idx
        decoder_layer.self_attn.layer_idx = cache_slot_idx
    else:
        orig_idx = decoder_layer.conv.layer_idx
        decoder_layer.conv.layer_idx = cache_slot_idx
    return orig_idx


def _restore_layer_pass_and_slot(decoder_layer: nn.Module, orig_idx: int) -> None:
    _set_layer_pass_and_slot(decoder_layer, pass_idx=0, cache_slot_idx=orig_idx)


def _build_extra_cache_config(text_config: Any, loop_config: LoopedLfm3Config) -> Any:
    """Builds a valid config describing the extra cache slots appended for passes p >= 1."""
    extra_layer_types = list(text_config.layer_types[loop_config.core_start : loop_config.core_end]) * (
        loop_config.num_passes - 1
    )
    extra_cfg = copy.deepcopy(text_config)
    extra_cfg.layer_types = extra_layer_types
    extra_cfg.num_hidden_layers = len(extra_layer_types)
    if hasattr(extra_cfg, "validate_architecture"):
        extra_cfg.validate_architecture()
    return extra_cfg


class LoopedLfm3Wrapper(nn.Module):
    """Drop-in replacement for `Lfm3Model` adding Inkling-style cross-pass looping."""

    supports_gradient_checkpointing = True

    def __init__(self, lm: nn.Module, loop_config: LoopedLfm3Config) -> None:
        super().__init__()
        self.lm = lm
        self.config = lm.config
        self.loop_config = loop_config
        loop_config.validate(self.config.num_hidden_layers)

        self.active_num_passes = loop_config.num_passes
        self.gradient_checkpointing = bool(getattr(lm, "gradient_checkpointing", False))
        self._lfm3_mod_name = lm.__class__.__module__
        self._no_split_modules = getattr(lm, "_no_split_modules", ["Lfm3DecoderLayer"])
        self._supports_attention_backend = getattr(lm, "_supports_attention_backend", True)

        core_len = loop_config.core_end - loop_config.core_start
        num_extra_passes = loop_config.num_passes - 1

        # Determine weight device/norm_eps from the existing LM layers
        sample_param = next(lm.parameters())
        device = sample_param.device
        eps = getattr(self.config, "norm_eps", 1e-5)
        hidden_size = self.config.hidden_size

        for layer_idx in range(loop_config.core_start, loop_config.core_end):
            _install_pass_aware_loras(
                lm.layers[layer_idx],
                num_extra_passes=num_extra_passes,
                rank=loop_config.lora_rank,
                alpha=loop_config.lora_alpha,
                targets=loop_config.lora_targets,
            )

        self.readers = nn.ModuleList(
            [CrossPassReader(hidden_size, eps=eps, device=device) for _ in range(core_len)]
        )
        self.op_ctrls = nn.ModuleList(
            [
                CrossPassController(hidden_size, rank=loop_config.controller_rank, eps=eps, device=device)
                for _ in range(core_len)
            ]
        )
        self.ffn_ctrls = nn.ModuleList(
            [
                CrossPassController(hidden_size, rank=loop_config.controller_rank, eps=eps, device=device)
                for _ in range(core_len)
            ]
        )

        self._extra_cache_config = _build_extra_cache_config(self.config, loop_config) if num_extra_passes > 0 else None

    # --- Delegation so Lfm3VlModel / Lfm3ForCausalLM / PreTrainedModel helpers keep working ---

    @property
    def _lfm3_mod(self) -> Any:
        return sys.modules[self._lfm3_mod_name]

    @property
    def embed_tokens(self) -> nn.Embedding:
        return self.lm.embed_tokens

    @embed_tokens.setter
    def embed_tokens(self, value: nn.Embedding) -> None:
        self.lm.embed_tokens = value

    @property
    def layers(self) -> nn.ModuleList:
        return self.lm.layers

    @property
    def rotary_emb(self) -> nn.Module:
        return self.lm.rotary_emb

    @property
    def embedding_norm(self) -> nn.Module:
        return self.lm.embedding_norm

    def get_input_embeddings(self) -> nn.Module:
        return self.lm.get_input_embeddings()

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.lm.set_input_embeddings(value)

    def _cache_slot_for(self, layer_idx: int, pass_idx: int) -> int:
        if pass_idx == 0:
            return layer_idx
        core_len = self.loop_config.core_end - self.loop_config.core_start
        return self.config.num_hidden_layers + (pass_idx - 1) * core_len + (layer_idx - self.loop_config.core_start)

    def _maybe_extend_cache(self, past_key_values: Cache | None) -> None:
        if (
            past_key_values is None
            or self.active_num_passes <= 1
            or self._extra_cache_config is None
            or getattr(past_key_values, "_looped_extended", False)
        ):
            return
        if len(past_key_values.layers) == 0:
            past_key_values.layers.extend(DynamicCache(config=self.config).layers)
        extra_cache = DynamicCache(config=self._extra_cache_config)
        past_key_values.layers.extend(extra_cache.layers)
        past_key_values._looped_extended = True

    def _exec_core_layer(
        self,
        decoder_layer: nn.Module,
        local_idx: int,
        pass_idx: int,
        cache_slot_idx: int,
        hidden_states: torch.Tensor,
        M_prev: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        position_ids: torch.LongTensor | None,
        past_key_values: Cache | None,
        seq_idx: torch.IntTensor | None,
        extra_kwargs: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_gc = getattr(decoder_layer, "gradient_checkpointing", False)
        orig_layer_idx = _set_layer_pass_and_slot(decoder_layer, pass_idx, cache_slot_idx)
        # Prevent double checkpointing when outer wrapper handles checkpointing
        decoder_layer.gradient_checkpointing = False
        try:
            if M_prev is None:
                out = decoder_layer(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    seq_idx=seq_idx,
                    **extra_kwargs,
                )
                zero = hidden_states.new_zeros((), dtype=torch.float32)
                return out, zero, zero

            msg = self.readers[local_idx](M_prev)
            residual = hidden_states
            op_in = decoder_layer.operator_norm(hidden_states)
            op_in, f_op, g_op = self.op_ctrls[local_idx](op_in, msg)

            if decoder_layer.is_attention_layer:
                hidden_states, _ = decoder_layer.self_attn(
                    hidden_states=op_in,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    **extra_kwargs,
                )
            else:
                hidden_states = decoder_layer.conv(
                    hidden_states=op_in,
                    past_key_values=past_key_values,
                    attention_mask=attention_mask,
                    seq_idx=seq_idx,
                )

            if decoder_layer.use_sandwich_norm:
                hidden_states = decoder_layer.post_operator_norm(hidden_states)
            hidden_states = hidden_states + residual

            ffn_in = decoder_layer.ffn_norm(hidden_states)
            ffn_in, f_ffn, g_ffn = self.ffn_ctrls[local_idx](ffn_in, msg)
            ffn_out = decoder_layer.feed_forward(ffn_in)
            if decoder_layer.use_sandwich_norm:
                ffn_out = decoder_layer.post_ffn_norm(ffn_out)
            hidden_states = hidden_states + ffn_out

            return hidden_states, 0.5 * (f_op + f_ffn), 0.5 * (g_op + g_ffn)
        finally:
            decoder_layer.gradient_checkpointing = orig_gc
            _restore_layer_pass_and_slot(decoder_layer, orig_layer_idx)

    def _run_core_layer(
        self,
        decoder_layer: nn.Module,
        local_idx: int,
        pass_idx: int,
        cache_slot_idx: int,
        hidden_states: torch.Tensor,
        M_prev: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        position_ids: torch.LongTensor | None,
        past_key_values: Cache | None,
        seq_idx: torch.IntTensor | None,
        extra_kwargs: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        use_ckpt = (
            self.training
            and torch.is_grad_enabled()
            and (self.gradient_checkpointing or getattr(decoder_layer, "gradient_checkpointing", False))
        )
        if not use_ckpt:
            return self._exec_core_layer(
                decoder_layer,
                local_idx,
                pass_idx,
                cache_slot_idx,
                hidden_states,
                M_prev,
                attention_mask,
                position_embeddings,
                position_ids,
                past_key_values,
                seq_idx,
                extra_kwargs,
            )

        def _ckpt_fn(_h: torch.Tensor, _m: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return self._exec_core_layer(
                decoder_layer,
                local_idx,
                pass_idx,
                cache_slot_idx,
                _h,
                _m,
                attention_mask,
                position_embeddings,
                position_ids,
                past_key_values,
                seq_idx,
                extra_kwargs,
            )

        return torch_checkpoint(_ckpt_fn, hidden_states, M_prev, use_reentrant=False)

    def _run_coda_and_norm(
        self,
        hidden_states: torch.Tensor,
        causal_mask_mapping: dict[str, Any],
        position_embeddings: dict[str, tuple[torch.Tensor, torch.Tensor]],
        position_ids: torch.LongTensor,
        past_key_values: Cache | None,
        seq_idx: torch.IntTensor | None,
        extra_kwargs: dict[str, Any],
    ) -> torch.Tensor:
        for i in range(self.loop_config.core_end, self.config.num_hidden_layers):
            layer_type = self.config.layer_types[i]
            hidden_states = self.lm.layers[i](
                hidden_states,
                attention_mask=causal_mask_mapping[layer_type],
                position_embeddings=position_embeddings.get(layer_type),
                position_ids=position_ids,
                past_key_values=past_key_values,
                seq_idx=seq_idx,
                **extra_kwargs,
            )
        return self.lm.embedding_norm(hidden_states)

    def _prepare_inputs_and_masks(
        self,
        input_ids: torch.LongTensor | None,
        attention_mask: torch.Tensor | None,
        position_ids: torch.LongTensor | None,
        past_key_values: Cache | None,
        inputs_embeds: torch.FloatTensor | None,
        use_cache: bool | None,
        kwargs: dict[str, Any],
    ) -> tuple[
        torch.FloatTensor,
        Cache | None,
        dict[str, Any],
        torch.LongTensor,
        dict[str, tuple[torch.Tensor, torch.Tensor]],
        torch.IntTensor | None,
    ]:
        lfm3_mod = self._lfm3_mod
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if kwargs.pop("seq_idx", None) is not None and position_ids is None:
            raise ValueError("Pass packed documents as `position_ids` restarting at 0; LFM3 does not read `seq_idx`")

        if inputs_embeds is None:
            inputs_embeds = self.lm.embed_tokens(input_ids)

        if use_cache is None:
            use_cache = bool(getattr(self.config, "use_cache", True))
        if self.training and (
            self.gradient_checkpointing or any(getattr(l, "gradient_checkpointing", False) for l in self.lm.layers)
        ):
            use_cache = False

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if past_key_values is not None:
            self._maybe_extend_cache(past_key_values)

        filled = past_key_values is not None and (
            past_key_values.get_seq_length() > 0
            if any(t != "conv" for t in self.config.layer_types)
            else past_key_values.has_previous_state()
        )
        packed_cache = getattr(past_key_values, "lfm3_packed", None)
        if isinstance(packed_cache, torch.Tensor) or packed_cache:
            packed_message = (
                "A cache filled by a packed-document forward cannot be continued: its attention spans the documents"
            )
            packed_cache = packed_cache & filled if isinstance(packed_cache, torch.Tensor) else filled
            if isinstance(packed_cache, torch.Tensor):
                lfm3_mod.torch_compilable_check(~packed_cache, packed_message)
                if not lfm3_mod.is_tracing(packed_cache):
                    past_key_values.lfm3_packed = bool(packed_cache)
            elif packed_cache:
                raise ValueError(packed_message)
            else:
                past_key_values.lfm3_packed = False

        explicit_positions = position_ids is not None and inputs_embeds.shape[1] > 1
        if (
            explicit_positions
            and isinstance(attention_mask, torch.Tensor)
            and attention_mask.ndim == 2
            and not lfm3_mod.is_tracing(position_ids)
            and bool(attention_mask.all())
        ):
            attention_mask = None

        seq_idx = None
        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)
        elif explicit_positions and not isinstance(attention_mask, dict):
            if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2:
                if not lfm3_mod.is_tracing(position_ids):
                    lfm3_mod.torch_compilable_check(
                        ~lfm3_mod.packed_under_padding(position_ids, attention_mask, filled),
                        "Packed documents (`position_ids` restarting) cannot be combined with an attention mask.",
                    )
            else:
                restarts = torch.diff(position_ids, prepend=position_ids[:, :1] - 1, dim=-1) != 1
                document_ids = restarts.cumsum(-1)
                if lfm3_mod.is_tracing(position_ids) or bool((document_ids[..., -1] > 0).any()):
                    seq_idx = document_ids.to(torch.int32)
                if filled:
                    lfm3_mod.torch_compilable_check(
                        (~restarts[:, 1:]).all() & (position_ids[:, 0] != 0).all(),
                        "Packed documents must be prefilled in one forward; the cache already holds tokens",
                    )
                    seq_idx = None
                if attention_mask is None:
                    packed = (document_ids[..., -1] > 0).any()
                else:
                    steps = torch.diff(position_ids, dim=-1)
                    packed = ((steps != 1) & ~((steps == 0) & (position_ids[:, :-1] == 0))).any()
                if past_key_values is not None:
                    past_key_values.lfm3_packed = packed if lfm3_mod.is_tracing(position_ids) else bool(packed)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "past_key_values": past_key_values,
                "position_ids": position_ids,
            }
            layer_types = self.config.layer_types
            if seq_idx is not None and past_key_values is not None:
                attention_layer = next((i for i, t in enumerate(layer_types) if t != "conv"), None)
                if attention_layer is not None and past_key_values.get_seq_length(attention_layer) == 0:
                    if past_key_values.is_compileable:
                        lfm3_mod.torch_compilable_check(
                            ~packed,
                            "Packed documents cannot be prefilled into a static cache.",
                        )
                    else:
                        mask_kwargs["past_key_values"] = None
            causal_mask_mapping = lfm3_mod.create_masks_by_layer_type(**mask_kwargs)

        position_embeddings = {
            layer_type: self.lm.rotary_emb(inputs_embeds, position_ids=position_ids, layer_type=layer_type)
            for layer_type in self.lm.rotary_emb.layer_types
        }
        return inputs_embeds, past_key_values, causal_mask_mapping, position_ids, position_embeddings, seq_idx

    def _forward_impl(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        return_pass0: bool = False,
        **kwargs: Any,
    ) -> tuple[BaseModelOutputWithPast, torch.Tensor | None, dict[str, float]]:
        # Strip non-layer kwargs such as output_attentions/output_hidden_states safely if unused
        extra_kwargs = dict(kwargs)
        inputs_embeds, past_key_values, causal_mask_mapping, position_ids, position_embeddings, seq_idx = (
            self._prepare_inputs_and_masks(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                kwargs=extra_kwargs,
            )
        )

        # 1. Prelude (layers 0 .. core_start - 1)
        hidden_states = inputs_embeds
        for i in range(0, self.loop_config.core_start):
            layer_type = self.config.layer_types[i]
            hidden_states = self.lm.layers[i](
                hidden_states,
                attention_mask=causal_mask_mapping[layer_type],
                position_embeddings=position_embeddings.get(layer_type),
                position_ids=position_ids,
                past_key_values=past_key_values,
                seq_idx=seq_idx,
                **extra_kwargs,
            )
        h_prelude = hidden_states

        # 2. Looped Core (layers core_start .. core_end - 1)
        ckpt_set = set(self.loop_config.checkpoint_layers)
        M_prev: torch.Tensor | None = None
        h_core_pass0: torch.Tensor | None = None
        f_vals: list[torch.Tensor] = []
        g_vals: list[torch.Tensor] = []

        for pass_idx in range(self.active_num_passes):
            h = h_prelude
            checkpoints: list[torch.Tensor] = []
            for i in range(self.loop_config.core_start, self.loop_config.core_end):
                local_idx = i - self.loop_config.core_start
                layer_type = self.config.layer_types[i]
                slot_idx = self._cache_slot_for(i, pass_idx)
                h, f_mean, g_mean = self._run_core_layer(
                    decoder_layer=self.lm.layers[i],
                    local_idx=local_idx,
                    pass_idx=pass_idx,
                    cache_slot_idx=slot_idx,
                    hidden_states=h,
                    M_prev=M_prev,
                    attention_mask=causal_mask_mapping[layer_type],
                    position_embeddings=position_embeddings.get(layer_type),
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    seq_idx=seq_idx,
                    extra_kwargs=extra_kwargs,
                )
                if pass_idx > 0:
                    f_vals.append(f_mean)
                    g_vals.append(g_mean)
                if i in ckpt_set:
                    checkpoints.append(h)

            if pass_idx == 0:
                h_core_pass0 = h
            M_prev = torch.stack(checkpoints, dim=2) if checkpoints else None

        # 3. Coda + Final Norm
        final_hidden = self._run_coda_and_norm(
            h,
            causal_mask_mapping=causal_mask_mapping,
            position_embeddings=position_embeddings,
            position_ids=position_ids,
            past_key_values=past_key_values,
            seq_idx=seq_idx,
            extra_kwargs=extra_kwargs,
        )

        pass0_final: torch.Tensor | None = None
        if return_pass0 and h_core_pass0 is not None:
            if self.active_num_passes == 1:
                pass0_final = final_hidden
            else:
                pass0_final = self._run_coda_and_norm(
                    h_core_pass0,
                    causal_mask_mapping=causal_mask_mapping,
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    past_key_values=None,
                    seq_idx=seq_idx,
                    extra_kwargs=extra_kwargs,
                )

        with torch.no_grad():
            if h_core_pass0 is not None and self.active_num_passes > 1:
                rel_shift = (
                    (h.detach().float() - h_core_pass0.detach().float()).norm()
                    / (h_core_pass0.detach().float().norm() + 1e-6)
                ).item()
            else:
                rel_shift = 0.0
            stats = {
                "mean_abs_forget": (torch.stack(f_vals).mean().item() if f_vals else 0.0),
                "mean_abs_gain": (torch.stack(g_vals).mean().item() if g_vals else 0.0),
                "rel_h_shift": rel_shift,
            }

        out = BaseModelOutputWithPast(
            last_hidden_state=final_hidden,
            past_key_values=past_key_values,
        )
        return out, pass0_final, stats

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Any,
    ) -> BaseModelOutputWithPast:
        out, _, _ = self._forward_impl(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            return_pass0=False,
            **kwargs,
        )
        return out

    def forward_with_pass0(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """Runs a training forward (use_cache=False), returning (final_hidden, pass0_final_hidden, stats)."""
        out, pass0_final, stats = self._forward_impl(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=inputs_embeds,
            use_cache=False,
            return_pass0=True,
            **kwargs,
        )
        assert pass0_final is not None
        return out.last_hidden_state, pass0_final, stats


def get_lm_and_head(model: nn.Module) -> tuple[nn.Module, nn.Linear]:
    """Extracts `(language_model_container_owner, language_model, lm_head)` consistently for VLM or CausalLM."""
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model, model.lm_head
    if hasattr(model, "model") and hasattr(model, "lm_head"):
        return model.model, model.lm_head
    raise ValueError(f"Unsupported model structure for LoopedLfm3: {type(model).__name__}")


def get_looped_wrapper(model: nn.Module) -> LoopedLfm3Wrapper:
    lm, _ = get_lm_and_head(model)
    if not isinstance(lm, LoopedLfm3Wrapper):
        raise TypeError(f"Expected LoopedLfm3Wrapper, got {type(lm).__name__}")
    return lm


def attach_looped_lfm3(model: nn.Module, loop_config: LoopedLfm3Config | None = None) -> LoopedLfm3Wrapper:
    """Wraps the LFM3 language backbone inside `Lfm3VlForConditionalGeneration` or `Lfm3ForCausalLM`."""
    if loop_config is None:
        loop_config = LoopedLfm3Config()

    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        lm = model.model.language_model
        if isinstance(lm, LoopedLfm3Wrapper):
            return lm
        wrapper = LoopedLfm3Wrapper(lm, loop_config)
        model.model.language_model = wrapper
        return wrapper

    if hasattr(model, "model") and hasattr(model, "lm_head"):
        lm = model.model
        if isinstance(lm, LoopedLfm3Wrapper):
            return lm
        wrapper = LoopedLfm3Wrapper(lm, loop_config)
        model.model = wrapper
        return wrapper

    raise ValueError(f"Unsupported model type for attach_looped_lfm3: {type(model).__name__}")


def chunked_lm_loss(
    hidden_states: torch.Tensor,
    lm_head: nn.Linear,
    labels: torch.LongTensor,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Computes exact shifted next-token cross-entropy without materializing full [B, T, V] logits."""
    shift_hidden = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
    shift_labels = labels[:, 1:].reshape(-1)
    valid_mask = shift_labels != -100
    valid_count = valid_mask.sum()
    if valid_count.item() == 0:
        return hidden_states.sum() * 0.0

    # Filter down to valid positions before chunked projection so masked prompt tokens cost zero matmul FLOPs
    valid_hidden = shift_hidden[valid_mask]
    valid_labels = shift_labels[valid_mask]
    total_loss = hidden_states.new_zeros((), dtype=torch.float32)

    for start in range(0, valid_labels.shape[0], chunk_size):
        end = min(start + chunk_size, valid_labels.shape[0])
        logits = lm_head(valid_hidden[start:end]).float()
        total_loss = total_loss + F.cross_entropy(logits, valid_labels[start:end], reduction="sum")

    return total_loss / valid_count.float()


def freeze_for_looped_training(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Freezes vision/projector/embeddings/lm_head and returns `(base_params, loop_params)`."""
    for p in model.parameters():
        p.requires_grad_(False)

    wrapper = get_looped_wrapper(model)

    # Unfreeze LM decoder layers and final embedding_norm (keep embed_tokens & tied lm_head frozen)
    for layer in wrapper.layers:
        for p in layer.parameters():
            p.requires_grad_(True)
    for p in wrapper.embedding_norm.parameters():
        p.requires_grad_(True)

    for p in wrapper.readers.parameters():
        p.requires_grad_(True)
    for p in wrapper.op_ctrls.parameters():
        p.requires_grad_(True)
    for p in wrapper.ffn_ctrls.parameters():
        p.requires_grad_(True)

    loop_param_ids: set[int] = set()
    loop_params: list[nn.Parameter] = []

    for mod in (wrapper.readers, wrapper.op_ctrls, wrapper.ffn_ctrls):
        for p in mod.parameters():
            if p.requires_grad and id(p) not in loop_param_ids:
                loop_param_ids.add(id(p))
                loop_params.append(p)

    for mod in wrapper.layers.modules():
        if isinstance(mod, PassAwareLoRALinear):
            for p in (*mod.lora_A, *mod.lora_B):
                if p.requires_grad and id(p) not in loop_param_ids:
                    loop_param_ids.add(id(p))
                    loop_params.append(p)

    base_params: list[nn.Parameter] = []
    seen_base_ids: set[int] = set()
    for p in wrapper.parameters():
        pid = id(p)
        if p.requires_grad and pid not in loop_param_ids and pid not in seen_base_ids:
            seen_base_ids.add(pid)
            base_params.append(p)

    return base_params, loop_params


def freeze_for_dense_training(model: nn.Module) -> list[nn.Parameter]:
    """Freezes vision/projector/embeddings/lm_head for unlooped dense LM control training."""
    for p in model.parameters():
        p.requires_grad_(False)
    lm, _ = get_lm_and_head(model)
    trainable: list[nn.Parameter] = []
    for mod in (lm.layers, lm.embedding_norm):
        for p in mod.parameters():
            p.requires_grad_(True)
            trainable.append(p)
    return trainable


def save_looped_checkpoint(model: nn.Module, save_dir: str | os.PathLike[str], extra_meta: dict[str, Any] | None = None) -> Path:
    """Saves LM decoder + loop parameters and metadata to `save_dir`."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wrapper = get_looped_wrapper(model)

    tensors: dict[str, torch.Tensor] = {}
    for name, p in wrapper.named_parameters():
        if name.startswith("lm.embed_tokens"):
            continue
        tensors[name] = p.detach().contiguous().cpu()

    save_safetensors(tensors, str(out_dir / "looped_lm_weights.safetensors"))
    meta = {
        "loop_config": asdict(wrapper.loop_config),
        "active_num_passes": wrapper.active_num_passes,
        "extra": extra_meta or {},
    }
    (out_dir / "loop_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir


def load_looped_checkpoint(model: nn.Module, load_dir: str | os.PathLike[str]) -> LoopedLfm3Wrapper:
    """Loads `save_looped_checkpoint` weights onto a stock model (attaching wrapper if needed)."""
    src_dir = Path(load_dir)
    meta = json.loads((src_dir / "loop_meta.json").read_text(encoding="utf-8"))
    cfg_dict = dict(meta["loop_config"])
    cfg_dict["checkpoint_layers"] = tuple(cfg_dict["checkpoint_layers"])
    cfg_dict["lora_targets"] = tuple(cfg_dict["lora_targets"])
    loop_cfg = LoopedLfm3Config(**cfg_dict)

    try:
        wrapper = get_looped_wrapper(model)
    except TypeError:
        wrapper = attach_looped_lfm3(model, loop_cfg)

    weights = load_safetensors(str(src_dir / "looped_lm_weights.safetensors"))
    missing, unexpected = wrapper.load_state_dict(weights, strict=False)
    allowed_missing = {n for n, _ in wrapper.named_parameters() if n.startswith("lm.embed_tokens")}
    bad_missing = [k for k in missing if k not in allowed_missing]
    if bad_missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={bad_missing}, unexpected={unexpected}")
    wrapper.active_num_passes = int(meta.get("active_num_passes", loop_cfg.num_passes))
    return wrapper
