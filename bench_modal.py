"""GSM8K / MATH-500 benchmark of a looped LFM3 checkpoint on a Modal GPU.

    modal run bench_modal.py                                  # 256 GSM8K test + 100 MATH-500, L4
    modal run bench_modal.py --n-gsm8k 1319 --n-math 500      # full test sets
    modal run bench_modal.py --model-id <repo> --revision <sha>
    modal run bench_modal.py --model-id /data/ckpt/<name> --revision "" --passes 2   # trained checkpoint

Accuracy runs with the model's configured passes (`--passes`, default 2) and, for comparison, 1 pass. At step 0
(untrained loop parameters) both equal the stock model, so those numbers are the stock baseline.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
MODEL_ID = "iamaakar/looper"
MODEL_REVISION = "0c7b774cfec0c61c4433650c8b96978a7fe6698a"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(HERE / "requirements.txt"))
    .pip_install("datasets>=3.0.0", "math-verify[antlr4_13_2]==0.8.0")
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_python_source("mathgen")
)
hf_cache = modal.Volume.from_name("looper-hf-cache", create_if_missing=True)
data_vol = modal.Volume.from_name("looper-data", create_if_missing=True)
app = modal.App("looper-bench", image=image)


@app.function(gpu=["A100-40GB", "L40S", "A10G"], timeout=3 * 60 * 60,
              volumes={"/root/.cache/huggingface": hf_cache, "/data": data_vol})
def bench(
    model_id: str = MODEL_ID,
    revision: str | None = MODEL_REVISION,
    n_gsm8k: int = 256,
    n_math: int = 500,
    passes: tuple[int, ...] = (1, 2),
    max_new_tokens: int = 4096,
    batch_size: int = 256,
) -> dict:
    import torch

    import mathgen

    tok, model = mathgen.load_model(model_id, revision)
    hf_cache.commit()
    tasks = {}
    if n_gsm8k > 0:
        tasks["gsm8k"] = mathgen.load_problems("gsm8k", "test", n_gsm8k)
    if n_math > 0:
        tasks["math500"] = mathgen.load_problems("math500", "test", n_math)
    report: dict = {"model": model_id, "revision": revision, "max_new_tokens": max_new_tokens,
                    "batch_size": batch_size, "gpu": torch.cuda.get_device_name(0), "tasks": {}}
    samples: dict = {}
    for name, rows in tasks.items():
        prompts = [r["prompt"] for r in rows]
        per_pass: dict = {}
        outputs: dict = {}
        for p in passes:
            res = mathgen.generate(tok, model, prompts, passes=p, max_new_tokens=max_new_tokens, batch_size=batch_size)
            correct = [mathgen.is_correct(r["gold"], c) for r, c in zip(rows, res["completions"])]
            outputs[p] = (res, correct)
            per_pass[f"{p}_pass"] = {
                "accuracy": sum(correct) / len(rows),
                "truncated_frac": sum(res["truncated"]) / len(rows),
                "mean_new_tokens": sum(res["n_tokens"]) / len(rows),
                "tok_per_s": sum(res["n_tokens"]) / res["seconds"],
                "seconds": res["seconds"],
            }
        if len(passes) > 1:
            a, b = outputs[passes[0]][0]["completions"], outputs[passes[-1]][0]["completions"]
            per_pass["identical_outputs_frac"] = sum(x == y for x, y in zip(a, b)) / len(rows)
        report["tasks"][name] = {"n": len(rows), **per_pass}
        samples[name] = [
            {**r, **{f"output_{p}pass": outputs[p][0]["completions"][i] for p in passes},
             **{f"correct_{p}pass": outputs[p][1][i] for p in passes}}
            for i, r in enumerate(rows)
        ]
        print(json.dumps({name: report["tasks"][name]}, indent=2), flush=True)
    return {"report": report, "samples": samples}


@app.local_entrypoint()
def main(
    model_id: str = MODEL_ID,
    revision: str = MODEL_REVISION,
    n_gsm8k: int = 256,
    n_math: int = 500,
    passes: str = "1,2",
    max_new_tokens: int = 4096,
    batch_size: int = 256,
    out_name: str = "",
):
    pass_list = tuple(int(x) for x in passes.split(","))
    result = bench.remote(model_id, revision or None, n_gsm8k, n_math, pass_list, max_new_tokens, batch_size)
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    fname = f"{out_name}.json" if out_name else f"bench-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path = out_dir / fname
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["report"], indent=2))
    print(f"Saved per-sample outputs to {path}")
