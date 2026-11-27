"""Exports the step-0 looped LFM3 text model as a Hugging Face model folder (remote code).

    python export_hf.py --out hf_export/looped-lfm3-2b
    # later: AutoModelForCausalLM.from_pretrained("hf_export/looped-lfm3-2b", trust_remote_code=True)

The language backbone is taken from `LiquidAI/LFM3-VL-2B`, loaded with the native `transformers` LFM3 code; the
vision tower and projector are dropped. Loop parameters start at their zero init, so the export reproduces the stock
model's text outputs exactly.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForImageTextToText, AutoTokenizer, GenerationConfig

from configuration_looped_lfm3 import LoopedLfm3TextConfig
from modeling_looped_lfm3 import LoopedLfm3ForCausalLM

MODEL_ID = "LiquidAI/LFM3-VL-2B"
REMOTE_CODE_FILES = ("configuration_looped_lfm3.py", "modeling_looped_lfm3.py", "looped_lfm3.py")

MODEL_CARD = """---
license: other
license_name: lfm1.0
license_link: LICENSE
base_model: {base}
library_name: transformers
pipeline_tag: text-generation
tags:
  - looped-transformer
  - lfm3
  - custom_code
---

# looper: looped LFM3-2B (step 0, untrained)

A looped-transformer retrofit of the text backbone of [`{base}`](https://huggingface.co/{base}).

**This checkpoint is untrained.** All loop parameters are at their zero init, so its outputs are bit-identical to
the stock model's text outputs. It is a starting point for training, not an improved model.

## Changes from the base model

- Text only: the vision tower and multimodal projector are removed.
- The 24-layer backbone is split into a prelude (layers 0-5, run once), a core (layers 6-17, run twice with shared
  weights) and a coda (layers 18-23, run once).
- Added (FP32, +20.8M params): a per-layer `CrossPassReader` over pass-0 states at layers 9/13/17, zero-init
  forget/gain `CrossPassController`s on each core layer's operator and FFN inputs, and zero-init rank-16 LoRA on
  the core projections for pass 1.
- Both passes start from the prelude output; pass 1 sees pass 0 only through the gated cross-pass message.

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("{repo}", dtype="bfloat16", trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained("{repo}")
```

Requires `transformers==5.24.1` (the code mirrors the native LFM3 implementation). Generation costs about 1.5x the
stock model per token (36 vs 24 layer applications).

Training: in train mode with `labels`, the loss is
`loop_pass0_loss_weight * CE(pass 0) + (1 - loop_pass0_loss_weight) * CE(final pass)` (default weight 0.2; set it
to 0.0 in `config.json` for the standard final-pass loss).

## License

Distributed under the LFM Open License v1.0 (see `LICENSE`), the license of the base model.
"""


def build_looped_from_stock(model_id: str = MODEL_ID, dtype: torch.dtype = torch.bfloat16) -> LoopedLfm3ForCausalLM:
    vl = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype, trust_remote_code=False)
    text_cfg = vl.config.get_text_config()
    cfg = LoopedLfm3TextConfig(**{k: v for k, v in text_cfg.to_dict().items() if k not in ("model_type", "architectures")})
    cfg.architectures = ["LoopedLfm3ForCausalLM"]
    cfg.auto_map = {
        "AutoConfig": "configuration_looped_lfm3.LoopedLfm3TextConfig",
        "AutoModelForCausalLM": "modeling_looped_lfm3.LoopedLfm3ForCausalLM",
    }

    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)  # base layers in `dtype`; loop modules create their own FP32 params
    try:
        model = LoopedLfm3ForCausalLM(cfg).eval()
    finally:
        torch.set_default_dtype(prev)

    src = vl.model.language_model.state_dict()
    dst = model.model.lm.state_dict()
    remapped = {}
    for key in dst:
        src_key = key.replace(".base.", ".")
        if ".lora_A." in key or ".lora_B." in key:
            continue
        remapped[key] = src[src_key]
    missing, unexpected = model.model.lm.load_state_dict(remapped, strict=False)
    bad = [k for k in missing if ".lora_A." not in k and ".lora_B." not in k]
    if bad or unexpected:
        raise RuntimeError(f"Backbone transfer mismatch: missing={bad}, unexpected={unexpected}")
    model.tie_weights()
    assert model.lm_head.weight.data_ptr() == model.model.lm.embed_tokens.weight.data_ptr(), "lm_head is not tied"
    del vl
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="hf_export/looped-lfm3-2b")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--repo-id", default="iamaakar/looper", help="Hub repo named in the model card")
    args = parser.parse_args()

    out = Path(args.out)
    model = build_looped_from_stock(args.model_id)
    model.save_pretrained(out)
    AutoTokenizer.from_pretrained(args.model_id).save_pretrained(out)
    try:
        GenerationConfig.from_pretrained(args.model_id).save_pretrained(out)
    except OSError:
        pass
    here = Path(__file__).resolve().parent
    for name in REMOTE_CODE_FILES:
        shutil.copy2(here / name, out / name)
    # LFM Open License v1.0 section 4: ship a copy of the license and state the changes (in the model card).
    shutil.copy2(hf_hub_download(args.model_id, "LICENSE"), out / "LICENSE")
    (out / "README.md").write_text(MODEL_CARD.format(base=args.model_id, repo=args.repo_id), encoding="utf-8")
    print(f"Exported looped model to {out.resolve()}")


if __name__ == "__main__":
    main()
