# looper

Inkling-2-Mini–style looped transformer retrofit for **`LiquidAI/LFM3-VL-2B`**.

> **Status: mechanics verified, benefit unproven.** The loop is wired correctly: it reproduces the stock model
> exactly at init, generation with the cache is consistent, gradients reach every loop parameter, and the Hugging
> Face export round-trips exactly. Nothing has been trained or evaluated yet, so there is no evidence that looping
> improves the model.

## Architecture

`LFM3-VL-2B` has a 24-layer tri-hybrid language backbone (`conv`, `full_attention`, `sliding_attention`).
Layers `6..17` are exactly `[F, C, S, C] x 3`. `looper` splits the backbone into:

- **Prelude:** layers `0..5` (run once)
- **Core:** layers `6..17` (run `num_passes = 2` times with shared base weights)
- **Coda:** layers `18..23` (run once)

Every pass starts from the prelude output. Pass 1 does not continue from pass 0's output; it sees pass 0 only
through the gated cross-pass message described below. The longest path is `6 + 12 + 12 + 6 = 36` layers (through
the message), and each generated token costs 36 layer applications instead of 24 (about 1.5x the compute, plus
12 extra cache slots).

### Added loop modules (`+20,791,296` params / `+1.08%` over `1,918,181,888` stock params)

- **`CrossPassReader` (FP32):** a learned query that attends, per token, over pass `p - 1` hidden states saved at
  core layers `(9, 13, 17)`.
- **`CrossPassController` (FP32, zero-init):** rank-64 forget/gain gates (`forget = 0.5 * tanh(...)`,
  `gain = tanh(...)`) mixing the cross-pass message into each core layer's operator and FFN inputs.
- **`PassAwareLoRALinear` (FP32, zero-init `lora_B`):** rank-16 LoRA adapters (`alpha = 32`) used only on pass 1,
  on the core projections `q_proj`, `k_proj`, `v_proj`, `o_proj`, `in_proj`, `out_proj`, `w1`, `w2`, `w3`.

Zero-initialization of `forget_weight`, `gain_weight` and `lora_B` makes the looped model bit-identical to the stock
model at step 0, for forward passes and greedy generation.

### Native `transformers` LFM3 code, not `trust_remote_code`

The wrapper targets the LFM3 implementation that ships with `transformers` (`transformers.models.lfm3`), pinned to
`transformers==5.24.1`. The checkpoint's own `trust_remote_code` files have no attention output gate and silently
drop the checkpoint's `self_attn.gate_proj` weights; loaded that way, the stock model generates `"We We We ..."`.
Tier 2 now asserts that the stock model's output is not degenerate.

## Files

- `looped_lfm3.py`: the looped wrapper (`LoopedLfm3Wrapper`), `CrossPassReader`, `CrossPassController`,
  `PassAwareLoRALinear`, `attach_looped_lfm3`, `chunked_lm_loss`, freeze helpers, safetensors checkpoint save/load.
- `configuration_looped_lfm3.py`, `modeling_looped_lfm3.py`: Hugging Face classes (`LoopedLfm3TextConfig`,
  `LoopedLfm3ForCausalLM`) for loading with `trust_remote_code=True`.
- `export_hf.py`: exports the step-0 looped text model (vision tower dropped) as a Hugging Face model folder.
- `test_local.py`: the verification suite (`--tier tiny | real | hf | all`, `--device cpu | cuda`).
- `modal_app.py`: runs the suite on a Modal L4 GPU.
- `requirements.txt`: Python dependencies.

## Hugging Face export

```bash
python export_hf.py --out hf_export/looped-lfm3-2b
```

```python
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("hf_export/looped-lfm3-2b", dtype="bfloat16", trust_remote_code=True)
```

The export is text-only (`Lfm3ForCausalLM` + loop modules) and ships the base model's LFM Open License v1.0. Loop
parameters stay FP32 when the base loads in BF16. In train mode with `labels`, the loss is
`w * CE(pass 0) + (1 - w) * CE(final pass)` with `w = loop_pass0_loss_weight` (default `0.2`; `0.0` gives the
standard final-pass loss), so trainers that use `outputs.loss` train the intended objective.

## Verification

```bash
pip install -r requirements.txt

python test_local.py --tier tiny   # tiny FP32 24-layer tri-hybrid: structure, cache, gradients, overfit
python test_local.py --tier real   # real LFM3-VL-2B in BF16
python test_local.py --tier hf     # export, reload with trust_remote_code, compare against stock
python test_local.py --tier all

modal run modal_app.py             # all tiers on a Modal L4
```

### Results (CPU and Modal L4, `transformers==5.24.1`)

- **Tier 1 (tiny, FP32):**
  - Step-0 forward diff `0.000e+00`; greedy `generate(use_cache=True)` exact match (batch 1 and left-padded batch 2)
  - Perturbed cache consistency max diff `1.520e-06`; left-padded decode max diff `1.460e-06`
  - Gradient-checkpointing exactness: max grad diff `0.000e+00`
  - Loop-only training (base frozen): pass-0 loss fixed at `6.502`, final-pass loss `6.502 -> 0.045`, acc `1.00`
  - Joint training: pass-0 and final-pass loss both `6.502 -> 0.035`; save/reload diff `0.000e+00`
- **Tier 2 (real `LFM3-VL-2B`, BF16):**
  - Stock greedy sample: `'We need to compute 17 * 24. Show steps briefly and put final answer in \\boxed{}. ...'`
  - Step-0 forward diff `0.000e+00`; greedy 24-token `generate` exact match (1 and 2 passes)
  - Perturbed cache: max diff `0.44` (CPU) / `0.65` (L4) vs. a stock BF16 baseline of `0.125`; this check only
    shows that the cache is not badly broken. Tier 1 is the precise cache test.
  - 1-step checkpointed backward + `AdamW(loop_params)`: `312/312` loop and `285/285` base parameters get nonzero
    gradients (FP32 on CPU, where BF16 backward is software-emulated; BF16 on GPU)
  - Generation speed, batch 1, 24 tokens: 2 passes take about 2.3x as long as 1 pass on the L4 (`2.53 s` vs
    `1.11 s`) and 1.7x on CPU. More than the 1.5x layer count, because small-batch decode on GPU is launch-bound.
- **Tier 3 (Hugging Face export, L4):** export reloaded with `AutoModelForCausalLM(..., trust_remote_code=True)`:
  logits max diff vs stock `0.000e+00`, greedy generate identical, loop params FP32 under BF16 load, `lm_head`
  tied, and the train-mode `labels` loss backpropagates into the loop parameters.

Tier 1 numbers above are from CPU; on the L4 the random draws differ, so the values shift slightly
(for example final-pass loss `6.780 -> 0.049`), and all checks pass.

### What the tests do not show

- **No quality evidence.** The training tests memorize two random 24-token sequences on a tiny model (with the
  embeddings scaled x4 to make that tractable). In joint training the second pass ends at the same loss as the
  first, so it added nothing; with the base frozen the loop modules memorize alone, which shows capacity, not better
  reasoning.

## Next steps

- Train on GPU (for example with [Halo](https://github.com/whitecircle/halo), which loads the export as a
  `trust_remote_code` causal LM) and A/B against an equal-data / equal-FLOPs unlooped dense control on GSM8K and
  MATH-500 (for example with lm-evaluation-harness).
