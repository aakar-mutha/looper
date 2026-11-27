"""Local two-tier verification suite for Looped LFM3-VL-2B.

All tiers use the native `transformers` LFM3 implementation. The checkpoint's `trust_remote_code` files have no
attention output gate and silently drop the checkpoint's `self_attn.gate_proj` weights, which makes the stock model
generate degenerate text.

Tier 1 (--tier tiny):
  Instantiates a tiny 24-layer tri-hybrid LFM3 model in FP32 and verifies all 5 invariants:
    1. Step-0 exact forward equivalence
    2. Step-0 greedy `generate(use_cache=True)` equivalence (batch=1 & left-padded batch=2)
    3. Perturbed-weight cache consistency, left-padding consistency, and pass=1 vs pass=2 divergence
    4. Gradient flow + gradient-checkpointing exactness (checkpointer vs uncheckpointed)
    5. 20-step local AdamW overfit + save/reload equivalence

Tier 2 (--tier real):
  Loads the actual 1.92B `LiquidAI/LFM3-VL-2B` checkpoint in BF16 (CPU or GPU) and verifies:
    0. The stock model generates non-degenerate text (guards against a broken baseline)
    1. Parameter counts and memory footprint
    2. Step-0 forward equivalence on a real chat-templated math prompt
    3. Greedy `generate(use_cache=True)` exact token match + local CPU prefill/decode tok/s
    4. Perturbed-weight 4-token cached decode vs full uncached forward consistency
    5. 1-step gradient-checkpointed backward + `loop_params` AdamW update using `chunked_lm_loss`
       (FP32 on CPU, where BF16 backward is software-emulated; BF16 on GPU)

Tier 3 (--tier hf):
  Exports the looped text model with `export_hf.py`, reloads it via `AutoModelForCausalLM` with
  `trust_remote_code=True`, and checks exact logits vs. the stock model, FP32 loop params, and a train-mode
  `labels` loss (pass-0 + final-pass mix) that backpropagates.
"""

from __future__ import annotations

import argparse
import copy
import gc
import os
import tempfile
import time
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
from transformers.models.lfm3.configuration_lfm3 import Lfm3Config
from transformers.models.lfm3.modeling_lfm3 import Lfm3ForCausalLM

from looped_lfm3 import (
    LoopedLfm3Config,
    PassAwareLoRALinear,
    attach_looped_lfm3,
    chunked_lm_loss,
    freeze_for_looped_training,
    load_looped_checkpoint,
    save_looped_checkpoint,
)


MODEL_ID = "LiquidAI/LFM3-VL-2B"
DEVICE = torch.device("cpu")


def T(x: torch.Tensor) -> torch.Tensor:
    return x.to(DEVICE)


def get_rss_gb() -> float:
    """Reads current process RSS in GB on Windows or Linux without requiring psutil."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return pmc.WorkingSetSize / (1024**3)
        return 0.0
    with open("/proc/self/statm", encoding="utf-8") as f:
        pages = int(f.read().split()[1])
    return pages * os.sysconf("SC_PAGE_SIZE") / (1024**3)


def measure_cache_diff(model: nn.Module, seq_ids: torch.LongTensor, decode_steps: int = 4) -> tuple[float, float]:
    """Compares full uncached forward logits against prefill + step-by-step cached decode logits."""
    with torch.no_grad():
        full_logits = model(input_ids=seq_ids, use_cache=False).logits.float()
        out = model(input_ids=seq_ids[:, :-decode_steps], use_cache=True)
        cache = out.cache
        parts = [out.logits]
        for pos in range(seq_ids.shape[1] - decode_steps, seq_ids.shape[1]):
            step = model(input_ids=seq_ids[:, pos : pos + 1], cache=cache, use_cache=True)
            cache = step.cache
            parts.append(step.logits)
        cached_logits = torch.cat(parts, dim=1).float()
        diff = (full_logits - cached_logits).abs()
        return diff.max().item(), diff.mean().item()


def make_left_padded_position_ids(attention_mask: torch.Tensor) -> torch.LongTensor:
    pos = attention_mask.long().cumsum(-1) - 1
    return pos.masked_fill(attention_mask == 0, 0)


def perturb_loop_params(wrapper, std: float = 0.05, seed: int = 123) -> None:
    """Perturbs zero-initialized gate/LoRA parameters so pass 2 diverges from pass 1."""
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def fill(p: torch.Tensor) -> None:
        p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * std)

    with torch.no_grad():
        for ctrl_list in (wrapper.op_ctrls, wrapper.ffn_ctrls):
            for ctrl in ctrl_list:
                fill(ctrl.forget_weight.weight)
                fill(ctrl.gain_weight.weight)
        for mod in wrapper.layers.modules():
            if isinstance(mod, PassAwareLoRALinear):
                for b in mod.lora_B:
                    fill(b)


def collect_named_grads(params_with_names: list[tuple[str, nn.Parameter]]) -> dict[str, torch.Tensor]:
    return {name: p.grad.detach().clone() for name, p in params_with_names if p.grad is not None}


def enable_grad_checkpointing(model: nn.Module) -> None:
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable()
    else:
        model.gradient_checkpointing_enable()


def run_tiny_tier() -> None:
    print("\n================ TIER 1: Tiny 24-Layer Tri-Hybrid LFM3 (FP32) ================")
    torch.manual_seed(42)

    real_tcfg = AutoConfig.from_pretrained(MODEL_ID).get_text_config()

    tiny_cfg = Lfm3Config(
        vocab_size=512,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=24,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=512,
        layer_types=list(real_tcfg.layer_types),
        sliding_window=16,
        conv_L_cache=7,
        conv_bias=False,
        norm_eps=1e-5,
        use_sandwich_norm=True,
        rope_parameters=copy.deepcopy(real_tcfg.rope_parameters),
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        tie_word_embeddings=True,
        dtype="float32",
    )

    stock = Lfm3ForCausalLM(tiny_cfg).to(DEVICE).eval()
    loop_model = copy.deepcopy(stock).eval()
    loop_cfg = LoopedLfm3Config(controller_rank=16, lora_rank=4, lora_alpha=8.0)
    wrapper = attach_looped_lfm3(loop_model, loop_cfg)

    # --- Assertion 1: Step-0 Forward Equivalence ---
    input_ids = T(torch.randint(3, 500, (2, 18)))
    with torch.no_grad():
        logits_stock = stock(input_ids=input_ids, use_cache=False).logits
        logits_looped = loop_model(input_ids=input_ids, use_cache=False).logits
    fwd_diff = (logits_looped - logits_stock).abs().max().item()
    print(f"[Tiny-1] Step-0 forward max_abs_diff = {fwd_diff:.3e}")
    assert fwd_diff < 1e-6, f"Step-0 forward diff too high: {fwd_diff}"

    # --- Assertion 2: Step-0 Greedy generate() Equivalence (batch=1 & left-padded batch=2) ---
    prompt_1 = T(torch.randint(3, 500, (1, 10)))
    prompt_2 = T(torch.tensor(
        [
            [0, 0, 0, 11, 22, 33, 44, 55, 66, 77],
            [15, 25, 35, 45, 55, 65, 75, 85, 95, 105],
        ],
        dtype=torch.long,
    ))
    mask_2 = (prompt_2 != 0).long()

    with torch.no_grad():
        gen_stock_1 = stock.generate(prompt_1, max_new_tokens=16, do_sample=False, use_cache=True)
        gen_loop_1 = loop_model.generate(prompt_1, max_new_tokens=16, do_sample=False, use_cache=True)
        assert torch.equal(gen_stock_1, gen_loop_1), "Batch=1 greedy generate mismatch at step 0"

        gen_stock_2 = stock.generate(
            prompt_2, attention_mask=mask_2, max_new_tokens=16, do_sample=False, use_cache=True, pad_token_id=0
        )
        gen_loop_2 = loop_model.generate(
            prompt_2, attention_mask=mask_2, max_new_tokens=16, do_sample=False, use_cache=True, pad_token_id=0
        )
        assert torch.equal(gen_stock_2, gen_loop_2), "Left-padded batch=2 greedy generate mismatch at step 0"
    print("[Tiny-2] Step-0 greedy generate(use_cache=True) matched token-for-token (batch=1 and left-pad batch=2).")

    # --- Assertion 3: Perturbed-Weight Cache & Left-Pad Consistency ---
    perturb_loop_params(wrapper, std=0.08, seed=7)
    seq = T(torch.randint(3, 500, (1, 22)))
    with torch.no_grad():
        wrapper.active_num_passes = 1
        logits_p1 = loop_model(seq, use_cache=False).logits
        wrapper.active_num_passes = 2
        logits_p2_full = loop_model(seq, use_cache=False).logits
        p1_vs_p2 = (logits_p2_full - logits_p1).abs().max().item()
        assert p1_vs_p2 > 1e-2, f"Expected pass 2 to differ meaningfully from pass 1, got {p1_vs_p2}"

        # Prefill 16 tokens, then decode 6 tokens one by one with cache
        out = loop_model(seq[:, :16], use_cache=True)
        cache = out.cache
        cached_logits = [out.logits]
        for t in range(16, 22):
            step_out = loop_model(seq[:, t : t + 1], cache=cache, use_cache=True)
            cache = step_out.cache
            cached_logits.append(step_out.logits)
        logits_p2_cached = torch.cat(cached_logits, dim=1)
        cache_diff = (logits_p2_full - logits_p2_cached).abs().max().item()
        assert cache_diff < 1e-4, f"Perturbed cache vs full forward mismatch: {cache_diff}"

        # Left-padded batch=2 vs unpadded batch=1 during perturbed generate/decode
        pad_seq = torch.cat([T(torch.zeros((1, 4), dtype=torch.long)), seq], dim=1)
        pad_seq_2 = torch.cat([pad_seq, T(torch.randint(3, 500, (1, pad_seq.shape[1])))], dim=0)
        pad_mask_2 = T(torch.cat(
            [
                torch.cat([torch.zeros((1, 4), dtype=torch.long), torch.ones((1, seq.shape[1]), dtype=torch.long)], dim=1),
                torch.ones((1, pad_seq.shape[1]), dtype=torch.long),
            ],
            dim=0,
        ))
        pos_ids_2 = make_left_padded_position_ids(pad_mask_2)
        prefill_b2 = loop_model(
            pad_seq_2[:, :-2], attention_mask=pad_mask_2[:, :-2], position_ids=pos_ids_2[:, :-2], use_cache=True
        )
        c2 = prefill_b2.cache
        s1 = loop_model(
            pad_seq_2[:, -2:-1], attention_mask=pad_mask_2[:, :-1], position_ids=pos_ids_2[:, -2:-1], cache=c2, use_cache=True
        )
        s2 = loop_model(
            pad_seq_2[:, -1:], attention_mask=pad_mask_2, position_ids=pos_ids_2[:, -1:], cache=s1.cache, use_cache=True
        )
        # Compare row 0's last two decode steps with single-row unpadded logits_p2_full[:, -2:]
        leftpad_diff = (s1.logits[0:1, -1:] - logits_p2_full[:, -2:-1]).abs().max().item()
        leftpad_diff2 = (s2.logits[0:1, -1:] - logits_p2_full[:, -1:]).abs().max().item()
        leftpad_max = max(leftpad_diff, leftpad_diff2)
        assert leftpad_max < 1e-4, f"Left-padded batch=2 perturbed decode mismatch: {leftpad_max}"

    print(
        f"[Tiny-3] Perturbed cache max_diff={cache_diff:.3e}, left-pad decode max_diff={leftpad_max:.3e}, "
        f"pass1 vs pass2 diff={p1_vs_p2:.3e}"
    )

    # --- Assertion 4: Gradient Flow & Gradient-Checkpointing Exactness ---
    grad_model = copy.deepcopy(stock)
    grad_wrapper = attach_looped_lfm3(grad_model, loop_cfg)
    base_params, loop_params = freeze_for_looped_training(grad_model)
    assert len(set(map(id, base_params)) & set(map(id, loop_params))) == 0
    assert not grad_model.lm_head.weight.requires_grad
    assert not grad_wrapper.embed_tokens.weight.requires_grad

    train_ids = T(torch.randint(3, 500, (2, 24)))
    labels = train_ids.clone()
    labels[:, :6] = -100

    # Step 1 (at exact zero init): forget_weight, gain_weight, lora_B must get non-zero grads
    grad_model.train()
    grad_model.zero_grad(set_to_none=True)
    h1, h0, _ = grad_wrapper.forward_with_pass0(train_ids)
    loss = 0.2 * chunked_lm_loss(h0, grad_model.lm_head, labels, chunk_size=8) + 0.8 * chunked_lm_loss(
        h1, grad_model.lm_head, labels, chunk_size=8
    )
    loss.backward()

    assert grad_wrapper.op_ctrls[0].forget_weight.weight.grad.abs().max().item() > 0.0
    assert grad_wrapper.op_ctrls[0].gain_weight.weight.grad.abs().max().item() > 0.0
    assert grad_wrapper.ffn_ctrls[0].gain_weight.weight.grad.abs().max().item() > 0.0
    sample_lora = next(m for m in grad_wrapper.layers[6].modules() if isinstance(m, PassAwareLoRALinear))
    assert sample_lora.lora_B[0].grad.abs().max().item() > 0.0

    # Take 1 AdamW step -> down_x, down_m, reader.query, lora_A must wake up on Step 2
    opt = torch.optim.AdamW([{"params": base_params, "lr": 1e-3}, {"params": loop_params, "lr": 1e-2}])
    opt.step()
    opt.zero_grad(set_to_none=True)

    h1, h0, _ = grad_wrapper.forward_with_pass0(train_ids)
    loss2 = 0.2 * chunked_lm_loss(h0, grad_model.lm_head, labels) + 0.8 * chunked_lm_loss(
        h1, grad_model.lm_head, labels
    )
    loss2.backward()
    assert grad_wrapper.op_ctrls[0].down_x.weight.grad.abs().max().item() > 0.0
    assert grad_wrapper.op_ctrls[0].down_m.weight.grad.abs().max().item() > 0.0
    assert grad_wrapper.readers[0].query.grad.abs().max().item() > 0.0
    assert sample_lora.lora_A[0].grad.abs().max().item() > 0.0

    # Check gradient checkpointing exactness on a snapshot with perturbed weights
    ckpt_ref = copy.deepcopy(grad_model)
    ckpt_on = copy.deepcopy(grad_model)
    named_ref = [(n, p) for n, p in ckpt_ref.named_parameters() if p.requires_grad]
    named_on = [(n, p) for n, p in ckpt_on.named_parameters() if p.requires_grad]

    ckpt_ref.train()
    ckpt_ref.zero_grad(set_to_none=True)
    w_ref = ckpt_ref.model
    h1_r, h0_r, _ = w_ref.forward_with_pass0(train_ids)
    (0.2 * chunked_lm_loss(h0_r, ckpt_ref.lm_head, labels) + 0.8 * chunked_lm_loss(h1_r, ckpt_ref.lm_head, labels)).backward()
    grads_ref = collect_named_grads(named_ref)

    ckpt_on.train()
    enable_grad_checkpointing(ckpt_on)
    ckpt_on.zero_grad(set_to_none=True)
    w_on = ckpt_on.model
    h1_c, h0_c, _ = w_on.forward_with_pass0(train_ids)
    (0.2 * chunked_lm_loss(h0_c, ckpt_on.lm_head, labels) + 0.8 * chunked_lm_loss(h1_c, ckpt_on.lm_head, labels)).backward()
    grads_on = collect_named_grads(named_on)

    assert set(grads_ref.keys()) == set(grads_on.keys()), "Gradient key set mismatch with checkpointing"
    max_grad_diff = max((grads_ref[k] - grads_on[k]).abs().max().item() for k in grads_ref)
    assert max_grad_diff < 1e-4, f"Checkpointed vs non-checkpointed grad mismatch: {max_grad_diff}"
    print(f"[Tiny-4] Gradient flow & gradient-checkpointing exactness verified (max_grad_diff={max_grad_diff:.3e}).")

    # --- Assertion 5a: Loop-only specialization proof (base frozen, only loop_params train) ---
    loop_only_model = copy.deepcopy(stock)
    with torch.no_grad():
        loop_only_model.model.embed_tokens.weight.mul_(4.0)
    loop_only_wrapper = attach_looped_lfm3(loop_only_model, loop_cfg)
    lo_base, lo_params = freeze_for_looped_training(loop_only_model)
    for p in lo_base:
        p.requires_grad_(False)
    enable_grad_checkpointing(loop_only_model)
    loop_only_model.train()
    lo_opt = torch.optim.AdamW(lo_params, lr=1e-2)

    lo_l0, lo_l1 = [], []
    lo_stats = {}
    for _ in range(20):
        lo_opt.zero_grad(set_to_none=True)
        h1, h0, lo_stats = loop_only_wrapper.forward_with_pass0(train_ids)
        l0 = chunked_lm_loss(h0, loop_only_model.lm_head, labels, chunk_size=16)
        l1 = chunked_lm_loss(h1, loop_only_model.lm_head, labels, chunk_size=16)
        (0.2 * l0 + 0.8 * l1).backward()
        torch.nn.utils.clip_grad_norm_(lo_params, 1.0)
        lo_opt.step()
        lo_l0.append(l0.item())
        lo_l1.append(l1.item())

    with torch.no_grad():
        valid_mask = labels[:, 1:] != -100
        acc1_lo = (
            loop_only_model.lm_head(h1)[:, :-1].argmax(-1)[valid_mask] == labels[:, 1:][valid_mask]
        ).float().mean().item()

    assert all(torch.isfinite(torch.tensor(v)) for v in lo_l0 + lo_l1), "NaN/Inf in loop-only overfit"
    assert abs(lo_l0[-1] - lo_l0[0]) < 1e-5, f"Pass 0 changed when base frozen: {lo_l0[0]} -> {lo_l0[-1]}"
    assert lo_l1[-1] < lo_l1[0] * 0.5, f"Loop-only overfit did not halve L1: {lo_l1[0]:.3f} -> {lo_l1[-1]:.3f}"
    assert lo_l1[-1] < lo_l0[-1] - 1.0, f"Expected L1 < L0 - 1.0, got L0={lo_l0[-1]:.3f}, L1={lo_l1[-1]:.3f}"
    assert acc1_lo >= 0.90, f"Loop-only acc1 too low: {acc1_lo:.2f}"
    assert lo_stats["mean_abs_gain"] > 0.0 and lo_stats["mean_abs_forget"] > 0.0 and lo_stats["rel_h_shift"] > 0.0
    print(
        f"[Tiny-5a] Loop-only specialization passed: L0={lo_l0[0]:.3f}->{lo_l0[-1]:.3f}, "
        f"L1={lo_l1[0]:.3f}->{lo_l1[-1]:.3f}, acc1={acc1_lo:.2f}, "
        f"|gain|={lo_stats['mean_abs_gain']:.4f}, |forget|={lo_stats['mean_abs_forget']:.4f}, "
        f"rel_h_shift={lo_stats['rel_h_shift']:.4f}"
    )

    # --- Assertion 5b: Joint (base_params + loop_params) overfit + save/reload ---
    overfit_model = copy.deepcopy(stock)
    with torch.no_grad():
        overfit_model.model.embed_tokens.weight.mul_(4.0)
    overfit_wrapper = attach_looped_lfm3(overfit_model, loop_cfg)
    o_base, o_loop = freeze_for_looped_training(overfit_model)
    enable_grad_checkpointing(overfit_model)
    overfit_model.train()
    o_opt = torch.optim.AdamW([{"params": o_base, "lr": 1e-3}, {"params": o_loop, "lr": 5e-3}])

    l0_hist, l1_hist = [], []
    last_stats = {}
    for _ in range(15):
        o_opt.zero_grad(set_to_none=True)
        h1, h0, last_stats = overfit_wrapper.forward_with_pass0(train_ids)
        l0 = chunked_lm_loss(h0, overfit_model.lm_head, labels, chunk_size=16)
        l1 = chunked_lm_loss(h1, overfit_model.lm_head, labels, chunk_size=16)
        (0.2 * l0 + 0.8 * l1).backward()
        torch.nn.utils.clip_grad_norm_(o_base + o_loop, 1.0)
        o_opt.step()
        l0_hist.append(l0.item())
        l1_hist.append(l1.item())

    with torch.no_grad():
        valid_mask = labels[:, 1:] != -100
        acc1_joint = (
            overfit_model.lm_head(h1)[:, :-1].argmax(-1)[valid_mask] == labels[:, 1:][valid_mask]
        ).float().mean().item()

    assert all(torch.isfinite(torch.tensor(v)) for v in l0_hist + l1_hist), "NaN/Inf in joint overfit"
    assert l1_hist[-1] < l1_hist[0] * 0.5, f"Joint overfit did not halve L1: {l1_hist[0]:.3f} -> {l1_hist[-1]:.3f}"
    assert acc1_joint >= 0.95, f"Joint overfit acc1 too low: {acc1_joint:.2f}"
    assert last_stats["mean_abs_gain"] > 0.0 and last_stats["rel_h_shift"] > 0.0

    # Save & reload into a fresh stock copy (with the same 4.0-scaled frozen embeddings)
    overfit_model.eval()
    with torch.no_grad():
        logits_before_save = overfit_model(train_ids, use_cache=False).logits
    with tempfile.TemporaryDirectory() as tmpdir:
        save_looped_checkpoint(overfit_model, tmpdir)
        reloaded = copy.deepcopy(stock).eval()
        with torch.no_grad():
            reloaded.model.embed_tokens.weight.mul_(4.0)
        load_looped_checkpoint(reloaded, tmpdir)
        with torch.no_grad():
            logits_after_load = reloaded(train_ids, use_cache=False).logits
    reload_diff = (logits_before_save - logits_after_load).abs().max().item()
    assert reload_diff < 1e-6, f"Save/reload logit mismatch: {reload_diff}"

    print(
        f"[Tiny-5b] Joint 15-step overfit passed: L0={l0_hist[0]:.3f}->{l0_hist[-1]:.3f}, "
        f"L1={l1_hist[0]:.3f}->{l1_hist[-1]:.3f}, acc1={acc1_joint:.2f}, "
        f"|gain|={last_stats['mean_abs_gain']:.4f}, rel_h_shift={last_stats['rel_h_shift']:.4f}, "
        f"save/reload diff={reload_diff:.3e}"
    )
    print("TIER 1 ALL PASSED.\n")


def run_real_tier() -> None:
    print(f"\n================ TIER 2: Real LiquidAI/LFM3-VL-2B (BF16 on {DEVICE.type.upper()}) ================")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    stock = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.bfloat16, trust_remote_code=False)
    stock.to(DEVICE).eval()
    load_sec = time.perf_counter() - t0
    print(f"Loaded {MODEL_ID} in {load_sec:.1f}s (RSS={get_rss_gb():.2f} GB)")

    total_params = sum(p.numel() for p in stock.parameters())
    lm_params = sum(p.numel() for p in stock.model.language_model.parameters())
    vision_proj_params = sum(p.numel() for p in stock.model.vision_tower.parameters()) + sum(
        p.numel() for p in stock.model.multi_modal_projector.parameters()
    )

    # Create prompt BEFORE mutating stock in place
    messages = [
        {"role": "user", "content": "What is 17 * 24? Show your steps briefly and put the final answer in \\boxed{}."}
    ]
    prompt_inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    input_ids = T(prompt_inputs["input_ids"])
    attention_mask = T(prompt_inputs["attention_mask"])
    print(f"Prompt tokens: {input_ids.shape[1]}")

    # --- 1. Stock Baseline Forward + Generate + BF16 Cache Baseline ---
    with torch.no_grad():
        stock_logits = stock(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        t_gen_s = time.perf_counter()
        stock_gen = stock.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=24,
            do_sample=False,
            repetition_penalty=1.1,
            use_cache=True,
        )
        stock_gen_sec = time.perf_counter() - t_gen_s
    stock_new = stock_gen[0, input_ids.shape[1] :]
    stock_text = tokenizer.decode(stock_new, skip_special_tokens=False)
    print(f"[Real-0] Stock sample (24 tok): {stock_text!r}")
    assert len(set(stock_new.tolist())) >= 8, f"Stock model output looks degenerate (broken baseline?): {stock_text!r}"
    ext_ids = torch.cat([input_ids, stock_gen[:, input_ids.shape[1] : input_ids.shape[1] + 4]], dim=1)
    stock_cache_max, stock_cache_mean = measure_cache_diff(stock, ext_ids, decode_steps=4)
    print(f"[Real-1] Stock BF16 4-token cache noise baseline: max_abs={stock_cache_max:.3e}, mean_abs={stock_cache_mean:.3e}")

    # Wrap in-place to stay well within 32 GB RAM
    loop_cfg = LoopedLfm3Config()
    wrapper = attach_looped_lfm3(stock, loop_cfg)
    stock.eval()

    loop_total_params = sum(p.numel() for p in stock.parameters())
    added_params = loop_total_params - total_params
    print(
        f"Params: stock_total={total_params:,} (LM={lm_params:,}, Vision+Proj={vision_proj_params:,}), "
        f"added_loop={added_params:,} (+{100.0 * added_params / total_params:.2f}%), RSS={get_rss_gb():.2f} GB"
    )

    # --- 2. Real Step-0 Forward Equivalence ---
    with torch.no_grad():
        loop_logits = stock(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
    fwd_diff = (loop_logits.float() - stock_logits.float()).abs().max().item()
    print(f"[Real-2] Step-0 forward max_abs_diff = {fwd_diff:.3e}")
    assert fwd_diff < 1e-4, f"Real step-0 forward mismatch: {fwd_diff}"

    # --- 3. Real Greedy generate() Equivalence & CPU Speed (pass=2 vs pass=1) ---
    with torch.no_grad():
        t_p2 = time.perf_counter()
        loop_gen_p2 = stock.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=24,
            do_sample=False,
            repetition_penalty=1.1,
            use_cache=True,
        )
        p2_sec = time.perf_counter() - t_p2
        assert torch.equal(stock_gen, loop_gen_p2), "Real step-0 greedy generate mismatch (pass=2)!"

        wrapper.active_num_passes = 1
        t_p1 = time.perf_counter()
        loop_gen_p1 = stock.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=24,
            do_sample=False,
            repetition_penalty=1.1,
            use_cache=True,
        )
        p1_sec = time.perf_counter() - t_p1
        assert torch.equal(stock_gen, loop_gen_p1), "Real step-0 greedy generate mismatch (pass=1)!"
        wrapper.active_num_passes = 2

    gen_text = tokenizer.decode(loop_gen_p2[0, input_ids.shape[1] :], skip_special_tokens=False)
    print(
        f"[Real-3] Greedy generate(24 tok) exact match! "
        f"Stock={stock_gen_sec:.2f}s ({24 / stock_gen_sec:.2f} tok/s eq), "
        f"Looped-p1={p1_sec:.2f}s, Looped-p2={p2_sec:.2f}s"
    )
    print(f"         Sample generated text (24 tok): {gen_text!r}")

    # --- 4. Real Perturbed Cache Consistency (BF16) ---
    perturb_loop_params(wrapper, std=0.02, seed=99)
    with torch.no_grad():
        wrapper.active_num_passes = 1
        p1_logits = stock(input_ids=ext_ids, use_cache=False).logits.float()
        wrapper.active_num_passes = 2
        p2_logits = stock(input_ids=ext_ids, use_cache=False).logits.float()
        p1_vs_p2 = (p2_logits - p1_logits).abs().max().item()
    cache_max, cache_mean = measure_cache_diff(stock, ext_ids, decode_steps=4)
    print(
        f"[Real-4] Perturbed BF16 4-token cache: max_abs={cache_max:.3e}, mean_abs={cache_mean:.3e}, "
        f"pass1 vs pass2 diff={p1_vs_p2:.3e}"
    )
    assert p1_vs_p2 > 0.1, f"Perturbed pass 2 did not diverge from pass 1: {p1_vs_p2}"
    assert cache_mean < 0.15 and cache_max < 1.5, f"Real perturbed cache mismatch in BF16: max={cache_max}, mean={cache_mean}"

    del stock_logits, loop_logits, p1_logits, p2_logits
    gc.collect()

    # --- 5. Real 1-Step Gradient-Checkpointed Backward + Loop AdamW Step ---
    train_seq = ext_ids[:, :8]
    if train_seq.device.type == "cpu":
        # Avoid software-emulated BF16 backward on CPU; use native SIMD FP32 kernels.
        stock.float()
    base_params, train_loop_params = freeze_for_looped_training(stock)
    enable_grad_checkpointing(stock)
    stock.train()
    labels = train_seq.clone()
    labels[:, :4] = -100

    # Update loop_params with AdamW on CPU to keep optimizer state under ~0.6 GB,
    # while still verifying backprop flows through all unfrozen core + loop weights.
    opt_loop = torch.optim.AdamW(train_loop_params, lr=3e-4)
    t_bwd = time.perf_counter()
    opt_loop.zero_grad(set_to_none=True)
    h1, h0, stats = wrapper.forward_with_pass0(train_seq)
    l0 = chunked_lm_loss(h0, stock.lm_head, labels, chunk_size=16)
    l1 = chunked_lm_loss(h1, stock.lm_head, labels, chunk_size=16)
    loss = 0.2 * l0 + 0.8 * l1
    loss.backward()
    bwd_sec = time.perf_counter() - t_bwd

    non_zero_loop_grads = sum(1 for p in train_loop_params if p.grad is not None and p.grad.abs().max().item() > 0)
    non_zero_base_grads = sum(1 for p in base_params if p.grad is not None and p.grad.abs().max().item() > 0)
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    assert non_zero_loop_grads > 0 and non_zero_base_grads > 0
    opt_loop.step()

    print(
        f"[Real-5] 1-step gradient-checkpointed backward+AdamW(loop) passed in {bwd_sec:.2f}s! "
        f"L0={l0.item():.4f}, L1={l1.item():.4f}, |gain|={stats['mean_abs_gain']:.4f}, "
        f"rel_h_shift={stats['rel_h_shift']:.4f}, "
        f"nonzero grads: loop={non_zero_loop_grads}/{len(train_loop_params)}, "
        f"base={non_zero_base_grads}/{len(base_params)}, peak RSS={get_rss_gb():.2f} GB"
    )
    print("TIER 2 ALL PASSED.\n")
    del stock, wrapper, opt_loop
    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()


def run_hf_tier() -> None:
    print(f"\n================ TIER 3: Hugging Face export round trip ({DEVICE.type.upper()}) ================")
    from export_hf import REMOTE_CODE_FILES, build_looped_from_stock

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is 17 * 24? Answer briefly."}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    ids = T(prompt["input_ids"])

    stock = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.bfloat16, trust_remote_code=False)
    stock.to(DEVICE).eval()
    with torch.no_grad():
        stock_logits = stock(input_ids=ids, use_cache=False).logits.float()
        stock_gen = stock.generate(input_ids=ids, max_new_tokens=12, do_sample=False)
    del stock
    gc.collect()

    exported = build_looped_from_stock(MODEL_ID)
    with tempfile.TemporaryDirectory() as tmpdir:
        exported.save_pretrained(tmpdir)
        tokenizer.save_pretrained(tmpdir)
        here = Path(__file__).resolve().parent
        for name in REMOTE_CODE_FILES:
            (Path(tmpdir) / name).write_bytes((here / name).read_bytes())
        del exported
        gc.collect()

        model = AutoModelForCausalLM.from_pretrained(tmpdir, dtype=torch.bfloat16, trust_remote_code=True)
        model.to(DEVICE).eval()
    print(f"Reloaded {type(model).__name__} from {type(model).__module__}")

    loop_dtypes = {p.dtype for n, p in model.named_parameters() if any(t in n for t in ("readers", "ctrls", "lora_"))}
    assert loop_dtypes == {torch.float32}, f"Loop params not FP32 after reload: {loop_dtypes}"
    assert model.lm_head.weight.data_ptr() == model.model.lm.embed_tokens.weight.data_ptr(), "lm_head not tied"

    with torch.no_grad():
        logits = model(input_ids=ids, use_cache=False).logits.float()
        gen = model.generate(input_ids=ids, max_new_tokens=12, do_sample=False)
    diff = (logits - stock_logits).abs().max().item()
    print(f"[HF-1] Reloaded export vs stock: logits max_abs_diff={diff:.3e}, greedy match={torch.equal(gen, stock_gen)}")
    assert diff == 0.0, f"Exported model does not reproduce stock logits: {diff}"
    assert torch.equal(gen, stock_gen), "Exported model greedy generate differs from stock"

    if DEVICE.type == "cpu":
        model.float()  # BF16 backward is software-emulated on CPU
    model.train()
    labels = ids.clone()
    labels[:, : ids.shape[1] // 2] = -100
    out = model(input_ids=ids, labels=labels)
    out.loss.backward()
    stats = model._last_loop_stats
    gain_grad = model.model.op_ctrls[0].gain_weight.weight.grad
    assert torch.isfinite(out.loss) and gain_grad is not None and gain_grad.abs().max().item() > 0
    print(
        f"[HF-2] Train-mode labels loss={out.loss.item():.4f} "
        f"(pass0={stats['loss_pass0']:.4f}, final={stats['loss_final']:.4f}); loop grads flow."
    )
    print("TIER 3 ALL PASSED.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Local two-tier verification for Looped LFM3-VL-2B")
    parser.add_argument("--tier", choices=("tiny", "real", "hf", "all"), default="all")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    global DEVICE
    DEVICE = torch.device(args.device)

    if args.tier in ("tiny", "all"):
        run_tiny_tier()
    if args.tier in ("real", "all"):
        run_real_tier()
    if args.tier in ("hf", "all"):
        run_hf_tier()


if __name__ == "__main__":
    main()
