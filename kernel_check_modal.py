"""Checks the Hub `causal_conv1d` kernel (via the `kernels` package) against the PyTorch fallback.

    modal run kernel_check_modal.py

Runs the same model, prompt and greedy decode in two images (with and without `kernels`) and compares logits,
generated tokens and decode speed.
"""

from __future__ import annotations

from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
MODEL_ID = "iamaakar/looper"
MODEL_REVISION = "0c7b774cfec0c61c4433650c8b96978a7fe6698a"

base = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(HERE / "requirements.txt"))
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
)
with_kernels = base.pip_install("kernels", "hf_xet")
hf_cache = modal.Volume.from_name("looper-hf-cache", create_if_missing=True)
app = modal.App("looper-kernel-check")


def _run() -> dict:
    import time

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, trust_remote_code=True)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=torch.bfloat16, trust_remote_code=True
    ).to("cuda").eval()
    model.model.active_num_passes = 1
    conv_mod = type(model.model.lm.layers[0].conv).__module__
    import sys

    mod = sys.modules[conv_mod]
    impl = {n: f"{getattr(getattr(mod, n), '__module__', '?')}.{getattr(getattr(mod, n), '__name__', '?')}"
            for n in ("causal_conv1d_fn", "causal_conv1d_update")}
    conv0 = model.model.lm.layers[0].conv
    impl.update({f"layer0.{n}": repr(getattr(conv0, n, None))[:120] for n in ("causal_conv1d_fn", "causal_conv1d_update")})

    prompt = tok.apply_chat_template(
        [{"role": "user", "content": "What is 17 * 24? Answer briefly and put the final answer in \\boxed{}."}],
        add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
    )
    ids = prompt["input_ids"].cuda()
    with torch.no_grad():
        logits = model(input_ids=ids).logits.float()[0, -1].cpu()
        batch = ids.repeat(32, 1)
        model.generate(batch, max_new_tokens=8, do_sample=False)  # warmup (kernel download/compile)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model.generate(batch, max_new_tokens=256, min_new_tokens=256, do_sample=False)
        torch.cuda.synchronize()
        sec = time.perf_counter() - t0
    hf_cache.commit()
    return {
        "impl": impl,
        "gpu": torch.cuda.get_device_name(0),
        "last_logits": logits.tolist(),
        "tokens": out[0, ids.shape[1] :].tolist(),
        "decode_tok_per_s": 32 * 256 / sec,
    }


@app.function(image=base, gpu="A10G", timeout=1800, volumes={"/root/.cache/huggingface": hf_cache})
def run_fallback() -> dict:
    return _run()


@app.function(image=with_kernels, gpu="A10G", timeout=1800, volumes={"/root/.cache/huggingface": hf_cache})
def run_kernels() -> dict:
    return _run()


@app.local_entrypoint()
def main() -> None:
    import torch

    a, b = run_fallback.remote(), run_kernels.remote()
    la, lb = torch.tensor(a["last_logits"]), torch.tensor(b["last_logits"])
    same = sum(x == y for x, y in zip(a["tokens"], b["tokens"]))
    print("fallback impl:", a["impl"])
    print("kernels impl: ", b["impl"])
    print(f"gpu: {a['gpu']} / {b['gpu']}")
    print(f"last-token logits max|diff| = {(la - lb).abs().max().item():.4f}, argmax equal = {la.argmax() == lb.argmax()}")
    print(f"greedy tokens identical: {same}/{len(a['tokens'])}")
    print(f"decode tok/s (batch 32): fallback {a['decode_tok_per_s']:.0f}, kernels {b['decode_tok_per_s']:.0f} "
          f"({b['decode_tok_per_s'] / a['decode_tok_per_s']:.2f}x)")
