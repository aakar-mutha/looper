# looper

Inkling-2-Mini–style looped transformer retrofit for **`LiquidAI/LFM3-VL-2B`**.

## Architecture

`LFM3-VL-2B` has a 24-layer tri-hybrid language backbone whose middle layers form an exact 12-layer `[F, C, S, C] x 3` periodic block. `looper` splits the backbone into:

- **Prelude:** layers `0..5` (run once)
- **Core:** layers `6..17` (run `num_passes = 2` times with shared base weights, giving `6 + 12x2 + 6 = 36` effective LM layers)
- **Coda:** layers `18..23` (run once)

### Added Loop Modules (`+20,791,296` params / `+1.08%` over `1,918,181,888` stock params)

- **`CrossPassReader` (FP32):** Learned query reading pass `p - 1` hidden states saved at core checkpoint layers `(9, 13, 17)`.
- **`CrossPassController` (FP32, zero-init):** Rank-64 forget/gain gates (`forget = 0.5 * tanh(...)`, `gain = tanh(...)`) mixing the cross-pass message into each core layer's operator and FFN norm inputs.
- **`PassAwareLoRALinear` (FP32, zero-init `lora_B`):** Pass-1-only rank-16 LoRA adapters (`alpha = 32`) on core linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `in_proj`, `out_proj`, `w1`, `w2`, `w3`).

Zero-initialization of `forget_weight`, `gain_weight`, and `lora_B` guarantees bit-exact step-0 equivalence with the stock `LiquidAI/LFM3-VL-2B` model for both forward passes and greedy generation.

## Files

- `looped_lfm3.py` — Looped transformer wrapper (`LoopedLfm3Wrapper`), `CrossPassReader`, `CrossPassController`, `PassAwareLoRALinear`, `attach_looped_lfm3`, `chunked_lm_loss`, freeze helpers, and safetensors checkpoint save/load.
- `test_local.py` — Two-tier local verification suite (`--tier tiny`, `--tier real`, `--tier all`).
- `requirements.txt` — Python dependencies.

## Local Verification

```bash
pip install -r requirements.txt

# Tier 1: Fast FP32 24-layer tri-hybrid structural, cache, gradient & overfit tests
python test_local.py --tier tiny

# Tier 2: Full LiquidAI/LFM3-VL-2B BF16 verification on CPU
python test_local.py --tier real

# Run both tiers
python test_local.py --tier all
```

### Verified Local CPU Results

- **Tier 1 (`--tier tiny`, FP32 24-layer tri-hybrid):**
  - Step-0 forward diff: `0.000e+00`
  - Step-0 greedy `generate(use_cache=True)` exact match (`batch=1` and left-padded `batch=2`)
  - Perturbed cache consistency max diff: `1.848e-06`
  - Gradient-checkpointing exactness max grad diff: `0.000e+00`
  - Loop-only specialization (base frozen): `L0` fixed `6.502`, `L1` `6.502 -> 0.045`, `acc1 = 1.00`
  - Joint overfit + save/reload exactness: `diff = 0.000e+00`
- **Tier 2 (`--tier real`, `LiquidAI/LFM3-VL-2B` BF16 on CPU):**
  - Parameter count: `1,918,181,888` stock + `20,791,296` loop (`+1.08%`)
  - Step-0 forward diff: `0.000e+00`
  - Greedy 24-token `generate` exact match
  - Perturbed cache consistent with stock BF16 accumulation noise
  - 1-step checkpointed backward + `AdamW(loop_params)` clean (`312/312` loop and `285/285` base nonzero grads)

## Next Steps

- Modal H100 training and A/B evaluation against an equal-data / equal-FLOPs unlooped dense control on GSM8K and MATH-500.
