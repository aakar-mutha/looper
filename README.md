# looper

Inkling-2-Mini–style looped transformer retrofit for **`LiquidAI/LFM3-VL-2B`**.

> **Status: mechanics verified; no significant benefit from small-budget frozen-base SFT on this model.**
> The loop architecture is verified end-to-end (exact step-0 equivalence, cache consistency, gradient flow, HF export).
> Across two controlled SFT experiments against an equal-parameter 1-pass LoRA control (self-distillation and
> `OpenR1-Math-220k` + hard MATH), 2-pass looping did not reliably beat the stock `LFM3-VL-2B` model or the LoRA
> control while costing ~2× decode latency.

## Architecture

`LFM3-VL-2B` has a 24-layer tri-hybrid language backbone (`conv`, `full_attention`, `sliding_attention`).
Layers `6..17` are exactly `[F, C, S, C] x 3`. `looper` splits the backbone into:

- **Prelude:** layers `0..5` (run once)
- **Core:** layers `6..17` (run `num_passes = 2` times with shared base weights)
- **Coda:** layers `18..23` (run once)

Every pass starts from the prelude output. Pass 1 does not continue from pass 0's output; it sees pass 0 only
through the gated cross-pass message described below. The longest path is `6 + 12 + 12 + 6 = 36` layers (through
the message), and each generated token costs 36 layer applications instead of 24 (about 1.5× the FLOPs, plus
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
Tier 2 asserts that the stock model's output is not degenerate.

## Experimental Results

Both training experiments compare **2-pass frozen-base looping** (`20.8M` trainable params on core layers `6..17`)
against an **equal-data, equal-step, parameter-matched 1-pass LoRA control** (`21.1M` trainable params, rank-21
across all 24 layers), starting from the exported step-0 checkpoint `iamaakar/looper@0c7b774`.

### Experiment 1: Self-distillation (`selfgen-v1`)

Generated greedy 1-pass completions for all 14,971 GSM8K-train + MATH-train problems (`11,926` correct and
untruncated: GSM8K `88.8%`, MATH `73.8%` with `26.0%` truncated at 4,096 tokens and `52.9%` truncated on MATH L5).
Trained both arms for 1 epoch on the same seeded 4,988-example subset (`4.69M` tokens, 69 steps, `tokens_per_step=65,536`).
Training loss dropped from `0.207` to `0.126` (`loop-v1`) / `0.120` (`lora-v1`); controller `gain_w_absmean` reached `~0.002`.

Benchmarked on Modal A10G (`batch_size=32`, greedy, `max_new_tokens=4096`):

| Model | GSM8K (256) | MATH-500 (100) | Mean tokens (GSM8K / MATH) | Decode speed (GSM8K) |
|---|---:|---:|---:|---:|
| Stock baseline (1 pass) | 84.4% (6.3% trunc) | 77.0% (22% trunc) | 963 / 1,679 | 301 tok/s |
| `lora-v1` (control, 1 pass) | 84.4% (6.6% trunc) | 77.0% (22% trunc) | 998 / 1,710 | 313 tok/s |
| `loop-v1` (2 passes) | 86.7% (5.1% trunc) | 76.0% (22% trunc) | 996 / 1,733 | 144 tok/s |

- On GSM8K, `loop-v1` fixed 15 problems and broke 9 vs. stock (`p ≈ 0.3`, not statistically significant); 7 of the 15
  fixes were baseline truncations rather than math errors. On MATH-500 it was `-1` problem (`4` fixed, `5` broken).
- Training on the model's own greedy correct answers provided almost no new learning signal (`lora-v1` moved `+0.0%`
  on both benchmarks).

#### Failure analysis & data experiments

- **STaR rationalization (`star-smoke`, 64 failed problems):** showing the reference solution in the prompt caused
  `87.5%` of completions to explicitly mention the reference, leaving only 5/64 usable — rejected.
- **Budget forcing (`force-v1`):** cutting truncated `selfgen-v1` thinking at 1,024 / 2,048 tokens and forcing
  `</think>` rescued **585 / 2,213** truncated runs (`26%`, including `341` MATH L4–5). Most rescues succeeded at
  just 1,024 tokens, confirming that many stock failures are runaway circular reasoning rather than missing knowledge.
  We did not train on `force-v1` because hard mid-sentence cuts still place loss on circular prefixes.

### Experiment 2: External hard math CoT (`OpenR1-Math-220k` + native MATH L4–5)

To give both arms genuine learning signal at $0 generation cost, we trained on **4,123 hard examples** (`2,976`
decontaminated verified traces from `open-r1/OpenR1-Math-220k` + `1,147` native MATH L4–5 traces from `selfgen-v1`,
`8.11M` valid completion tokens, `302` optimizer steps, `tokens_per_step=24,576`, L40S with TF32). Held-out
validation loss was tracked on 198 unseen hard-math problems (`313,469` valid tokens):

| Model | Held-out val loss (step 0 → 302) | GSM8K (256) | MATH-500 (500) | Mean tokens (GSM8K / MATH) | Decode speed (GSM8K / MATH) |
|---|---:|---:|---:|---:|---:|
| Stock baseline (1 pass) | `0.3097` | **87.1%** (5.1% trunc) | **75.6%** (378/500, 25.0% trunc) | 880 / 1,854 | 1,848 / 2,304 tok/s |
| `lora-openr1-v1` (control, 1 pass) | `0.3097 →` **`0.2421`** (`-0.0677`) | 85.5% (5.9% trunc) | **75.6%** (378/500, 22.6% trunc) | 974 / 1,868 | 1,846 / 2,332 tok/s |
| `loop-openr1-v1` (2 passes) | `0.3097 → 0.2473` (`-0.0624` vs pass-0) | **87.1%** (4.7% trunc) | *stopped early* | 953 / — | 749 / — tok/s |

*(Experiment 2 benchmarks ran on Modal A100-40GB with `batch_size=256` and active-sequence pruning, which increased
benchmark throughput ~6.2× over static-batch `model.generate`. Full MATH-500 stock breakdown by level: L1 `95.3%`,
L2 `94.4%`, L3 `84.8%`, L4 `73.4%`, L5 `51.5%`.)*

### Conclusions

1. **No significant accuracy gain on `LFM3-VL-2B` under small-budget frozen-base SFT.** Stock `LFM3-VL-2B` is already
   strongly post-trained/RL-tuned for math (`87.1%` GSM8K, `75.6%` MATH-500). Neither 1-pass LoRA nor 2-pass looping
   beat it after ~8M tokens of SFT, while both lengthened GSM8K answers (+73–94 tokens) and 2-pass looping reduced
   decode throughput by ~2.5×.
2. **Equal-parameter 1-pass LoRA beat frozen-base looping on held-out loss (`0.2421` vs `0.2473`).** With base
   weights frozen, looping can only modify core layers `6..17` on pass 1 (and controller gates stayed small,
   `gain_w_absmean ≈ 0.0034`), whereas dense LoRA adapts all 24 layers including the coda next to `lm_head`.
3. **What would be required to properly test looping next:** either unfreezing the backbone on much larger training
   budgets (so shared core representations learn multi-pass refinement), or **verifier-based RL (GRPO)** that directly
   rewards pass-2 accuracy and conciseness rather than cross-entropy imitation.
4. **Harness note (`causal_conv1d` vs. batching):** [kernel_check_modal.py](kernel_check_modal.py) showed `transformers`
   LFM3 does not auto-load a Hub kernel via the `kernels` package (both images fell back to PyTorch), and full-batch
   decode was already ~1,150 tok/s at batch 32 on A10. The main evaluation bottleneck was static-batch padding behind
   4,096-token stragglers; active-sequence pruning in [mathgen.py](mathgen.py) (slicing both attention KV and hybrid
   conv states out of `DynamicCache`) plus `batch_size=256` lifted 1-pass MATH-500 throughput from `370` to `2,304` tok/s.

## Files

- `looped_lfm3.py`: looped wrapper (`LoopedLfm3Wrapper`), `CrossPassReader`, `CrossPassController`,
  `PassAwareLoRALinear`, `attach_looped_lfm3`, `chunked_lm_loss`, freeze helpers, safetensors checkpoint save/load.
- `configuration_looped_lfm3.py`, `modeling_looped_lfm3.py`: Hugging Face classes (`LoopedLfm3TextConfig`,
  `LoopedLfm3ForCausalLM`) for loading with `trust_remote_code=True`.
- `export_hf.py`: exports the step-0 looped text model (vision tower dropped) as a Hugging Face model folder.
- `test_local.py`: verification suite (`--tier tiny | real | hf | all`, `--device cpu | cuda`).
- `modal_app.py`: runs the verification suite on a Modal GPU.
- `mathgen.py`: problem loaders (GSM8K, MATH, MATH-500), `math-verify` grading, and batched decode with
  active-sequence cache pruning.
- `datagen_modal.py`, `datagen_local.py`: self-generation, STaR rationalization, and budget-forcing data pipelines.
- `train_modal.py`: Modal trainer for paired `loop` vs `lora` runs (`openr1` or `selfgen` data, held-out val loss).
- `bench_modal.py`: Modal GSM8K / MATH-500 benchmark runner.
- `kernel_check_modal.py`: checks Hub `causal_conv1d` kernel vs PyTorch fallback on Modal.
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
standard final-pass loss).

## Mechanics Verification

```bash
pip install -r requirements.txt

python test_local.py --tier tiny   # tiny FP32 24-layer tri-hybrid: structure, cache, gradients, overfit
python test_local.py --tier real   # real LFM3-VL-2B in BF16
python test_local.py --tier hf     # export, reload with trust_remote_code, compare against stock
python test_local.py --tier all

modal run modal_app.py             # all tiers on a Modal GPU
```

### Verification results (CPU and Modal L4, `transformers==5.24.1`)

- **Tier 1 (tiny, FP32):**
  - Step-0 forward diff `0.000e+00`; greedy `generate(use_cache=True)` exact match (batch 1 and left-padded batch 2)
  - Perturbed cache consistency max diff `1.520e-06`; left-padded decode max diff `1.460e-06`
  - Gradient-checkpointing exactness: max grad diff `0.000e+00`
  - Loop-only training (base frozen): pass-0 loss fixed at `6.502`, final-pass loss `6.502 -> 0.045`, acc `1.00`
  - Joint training: pass-0 and final-pass loss both `6.502 -> 0.035`; save/reload diff `0.000e+00`
- **Tier 2 (real `LFM3-VL-2B`, BF16):**
  - Stock greedy sample: `'We need to compute 17 * 24. Show steps briefly and put final answer in \\boxed{}. ...'`
  - Step-0 forward diff `0.000e+00`; greedy 24-token `generate` exact match (1 and 2 passes)
  - Perturbed cache: max diff `0.44` (CPU) / `0.65` (L4) vs. a stock BF16 baseline of `0.125`
  - 1-step checkpointed backward + `AdamW(loop_params)`: `312/312` loop and `285/285` base parameters get nonzero
    gradients
- **Tier 3 (Hugging Face export, L4):** export reloaded with `AutoModelForCausalLM(..., trust_remote_code=True)`:
  logits max diff vs stock `0.000e+00`, greedy generate identical, loop params FP32 under BF16 load, `lm_head`
  tied, and the train-mode `labels` loss backpropagates into the loop parameters.
