"""Stage-1 training for Looped LFM3 vs equal-param unlooped LoRA control on Modal.

    # High-signal hard math (OpenR1-Math-220k + native MATH L4-5 anchor, $0 datagen):
    modal run train_modal.py --mode loop --data-source openr1 --name loop-openr1-v1
    modal run train_modal.py --mode lora --data-source openr1 --name lora-openr1-v1

    # Self-generated data (hard-only or full, with optional extra runs):
    modal run train_modal.py --mode loop --data-source selfgen --data-run selfgen-v1 --extra-runs force-v1 --hard-only

Both arms see the exact same train and held-out validation examples in the exact same order.
Checkpoints are saved to the `looper-data` volume as Hugging Face folders loadable by `bench_modal.py`.
"""

from __future__ import annotations

import json
import math
import random
import re
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
MODEL_ID = "iamaakar/looper"
MODEL_REVISION = "0c7b774cfec0c61c4433650c8b96978a7fe6698a"
REMOTE_CODE_FILES = ("configuration_looped_lfm3.py", "modeling_looped_lfm3.py", "looped_lfm3.py")
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj", "w1", "w2", "w3")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(HERE / "requirements.txt"))
    .pip_install("datasets>=3.0.0")
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_python_source("mathgen")
)
for _name in REMOTE_CODE_FILES:
    image = image.add_local_file(str(HERE / _name), f"/root/remote_code/{_name}")
hf_cache = modal.Volume.from_name("looper-hf-cache", create_if_missing=True)
data_vol = modal.Volume.from_name("looper-data", create_if_missing=True)
app = modal.App("looper-train", image=image)


def _norm_problem(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _strip_leading_think(text: str) -> str:
    """LFM3's chat template ends with `<think>`; strip any duplicate opening `<think>` from external CoT traces."""
    s = text.lstrip()
    if s.startswith("<think>\n"):
        return s[len("<think>\n") :]
    if s.startswith("<think>"):
        return s[len("<think>") :]
    return s


def _load_openr1_rows(max_chars: int = 16000) -> list[dict]:
    """Loads verified, complete, decontaminated OpenR1-Math-220k solutions, cached on `data_vol` for reuse."""
    cache_path = Path(f"/data/openr1-cache/default_clean_{max_chars}.jsonl")
    if cache_path.exists():
        return [json.loads(line) for line in cache_path.read_text(encoding="utf-8").split("\n") if line]

    from datasets import load_dataset

    import mathgen

    # Decontaminate against held-out test benchmarks (GSM8K-test and MATH-500).
    banned = {
        _norm_problem(r["problem"])
        for src in ("gsm8k", "math500")
        for r in mathgen.load_problems(src, "test")
    }
    ds = load_dataset("open-r1/OpenR1-Math-220k", "default", split="train")
    rows: list[dict] = []
    seen: set[str] = set()
    for i, r in enumerate(ds):
        prob = r.get("problem") or ""
        norm = _norm_problem(prob)
        if not norm or norm in banned or norm in seen:
            continue
        gens = r.get("generations") or []
        corr = r.get("correctness_math_verify") or []
        comp = r.get("is_reasoning_complete") or []
        valid = [
            g
            for g, c, m in zip(gens, corr, comp)
            if c and m and isinstance(g, str) and "</think>" in g and len(g) <= max_chars
        ]
        if not valid:
            continue
        best = _strip_leading_think(min(valid, key=len))
        if not best.strip():
            continue
        seen.add(norm)
        rows.append(
            {
                "id": f"openr1-{r.get('uuid') or i}",
                "source": "openr1",
                "subsource": r.get("source", ""),
                "prompt": prob + mathgen.MATH_SUFFIX,
                "completion": best,
            }
        )
    rows.sort(key=lambda x: x["id"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in rows), encoding="utf-8")
    data_vol.commit()
    hf_cache.commit()
    print(f"Cached {len(rows)} clean OpenR1-Math rows to {cache_path}", flush=True)
    return rows


def _load_selfgen_rows(data_run: str, extra_runs: str = "", hard_only: bool = False) -> list[dict]:
    rows: list[dict] = []
    raw_dir = Path(f"/data/{data_run}/raw")
    if raw_dir.exists():
        for f in sorted(raw_dir.glob("chunk-*.jsonl")):
            rows += [json.loads(line) for line in f.read_text(encoding="utf-8").split("\n") if line]
    rows = [r for r in rows if r.get("correct") and not r.get("truncated")]
    if hard_only:
        rows = [r for r in rows if r.get("source") == "math" and r.get("level") in ("Level 4", "Level 5")]
    for extra in filter(None, extra_runs.split(",")):
        for f in sorted(Path(f"/data/{extra}/raw").glob("chunk-*.jsonl")):
            rows += [
                r
                for r in (json.loads(line) for line in f.read_text(encoding="utf-8").split("\n") if line)
                if r.get("correct") and not r.get("truncated") and not r.get("mentions_reference")
            ]
    rows.sort(key=lambda r: r["id"])
    return rows


def _prepare_splits(
    data_source: str,
    data_run: str,
    extra_runs: str,
    hard_only: bool,
    max_examples: int,
    mix_selfgen_hard: int,
    val_size: int,
    seed: int,
) -> tuple[list[dict], list[dict]]:
    """Returns deterministic `(train_rows, val_rows)` identical across `loop` and `lora` arms."""
    rng = random.Random(seed)
    if data_source == "openr1":
        openr1 = _load_openr1_rows()
        rng.shuffle(openr1)
        val_openr1 = openr1[: val_size // 2]
        train_openr1 = openr1[val_size // 2 :]
        if max_examples > 0:
            train_openr1 = train_openr1[:max_examples]

        hard_sg = _load_selfgen_rows(data_run, hard_only=True) if data_run else []
        rng.shuffle(hard_sg)
        n_val_sg = min(val_size - len(val_openr1), len(hard_sg) // 4)
        val_sg = hard_sg[:n_val_sg]
        train_sg = hard_sg[n_val_sg : n_val_sg + mix_selfgen_hard] if mix_selfgen_hard > 0 else []

        val_rows = sorted(val_openr1 + val_sg, key=lambda r: r["id"])
        train_rows = sorted(train_openr1 + train_sg, key=lambda r: r["id"])
        return train_rows, val_rows

    # Self-generated dataset mode
    rows = _load_selfgen_rows(data_run, extra_runs=extra_runs, hard_only=hard_only)
    if max_examples > 0 and len(rows) > max_examples + val_size:
        by_src: dict[str, list] = {}
        for r in rows:
            by_src.setdefault(r["source"], []).append(r)
        per = (max_examples + val_size) // len(by_src)
        rows = [r for src in sorted(by_src) for r in rng.sample(by_src[src], min(per, len(by_src[src])))]
    rng.shuffle(rows)
    n_val = min(val_size, max(1, len(rows) // 10))
    val_rows = sorted(rows[:n_val], key=lambda r: r["id"])
    train_rows = sorted(rows[n_val:], key=lambda r: r["id"])
    return train_rows, val_rows


def _build_examples(tok, rows: list[dict], max_len: int) -> list[tuple[list[int], int, str]]:
    """(input_ids, prompt_len, source) tuples; completion follows `<think>` directly."""
    out = []
    for r in rows:
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": r["prompt"]}], add_generation_prompt=True, tokenize=True
        )
        prompt = list(prompt["input_ids"]) if hasattr(prompt, "keys") else list(prompt)
        completion = tok.encode(r["completion"], add_special_tokens=False) + [tok.eos_token_id]
        ids = prompt + completion
        if len(ids) <= max_len:
            out.append((ids, len(prompt), r.get("source", "unknown")))
    return out


def _batches(examples, tokens_per_micro: int, seed: int):
    """Length-bucketed micro-batches (padded size <= tokens_per_micro), shuffled at the batch level."""
    order = sorted(range(len(examples)), key=lambda i: len(examples[i][0]))
    batches, cur, cur_max = [], [], 0
    for i in order:
        n = len(examples[i][0])
        if cur and max(cur_max, n) * (len(cur) + 1) > tokens_per_micro:
            batches.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, n)
    if cur:
        batches.append(cur)
    random.Random(seed).shuffle(batches)
    return batches


def _collate(examples, batch_indices: list[int], pad_id: int):
    import torch

    L = max(len(examples[i][0]) for i in batch_indices)
    ids = torch.full((len(batch_indices), L), pad_id, dtype=torch.long)
    labels = torch.full((len(batch_indices), L), -100, dtype=torch.long)
    mask = torch.zeros((len(batch_indices), L), dtype=torch.long)
    for row, i in enumerate(batch_indices):
        seq, plen, _ = examples[i]
        ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        labels[row, plen : len(seq)] = torch.tensor(seq[plen:], dtype=torch.long)
        mask[row, : len(seq)] = 1
    return ids.cuda(non_blocking=True), labels.cuda(non_blocking=True), mask.cuda(non_blocking=True)


def _eval_val(model, wrapper, chunked_lm_loss, val_examples, val_batches, pad_id: int, passes: int) -> dict[str, float]:
    import torch

    was_training = model.training
    prev_passes = wrapper.active_num_passes
    model.eval()
    wrapper.active_num_passes = passes
    total_loss = 0.0
    total_valid = 0
    with torch.inference_mode():
        for b in val_batches:
            ids, labels, mask = _collate(val_examples, b, pad_id)
            n_valid = int((labels[:, 1:] != -100).sum().item())
            if n_valid == 0:
                continue
            hidden = wrapper(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            loss = chunked_lm_loss(hidden, model.lm_head, labels, chunk_size=1024)
            total_loss += loss.item() * n_valid
            total_valid += n_valid
    wrapper.active_num_passes = prev_passes
    if was_training:
        model.train()
    return {"loss": total_loss / max(total_valid, 1), "valid_tokens": total_valid}


@app.function(
    gpu=["L40S", "A100-40GB", "A10G"],
    timeout=12 * 60 * 60,
    volumes={"/root/.cache/huggingface": hf_cache, "/data": data_vol},
)
def train(
    mode: str,
    name: str,
    data_source: str = "openr1",
    data_run: str = "selfgen-v1",
    extra_runs: str = "",
    hard_only: bool = False,
    epochs: float = 1.0,
    lr: float = 0.0,
    ctrl_lr_mult: float = 1.0,
    max_len: int = 3584,
    tokens_per_micro: int = 8192,
    tokens_per_step: int = 32768,
    lora_rank: int = 21,
    seed: int = 0,
    max_examples: int = 6000,
    mix_selfgen_hard: int = 1500,
    val_size: int = 256,
    val_every: int = 50,
    grad_ckpt: str = "auto",
) -> dict:
    import importlib
    import shutil

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert mode in ("loop", "lora"), mode
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    lr = lr or (5e-4 if mode == "loop" else 2e-4)
    torch.manual_seed(seed)
    random.seed(seed)

    train_rows, val_rows = _prepare_splits(
        data_source=data_source,
        data_run=data_run,
        extra_runs=extra_runs,
        hard_only=hard_only,
        max_examples=max_examples,
        mix_selfgen_hard=mix_selfgen_hard,
        val_size=val_size,
        seed=seed,
    )

    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=torch.bfloat16, trust_remote_code=True
    ).to("cuda")
    hf_cache.commit()
    wrapper = model.model
    lmod = importlib.import_module(type(wrapper).__module__)
    PassAwareLoRALinear, freeze_for_looped_training = lmod.PassAwareLoRALinear, lmod.freeze_for_looped_training
    chunked_lm_loss = lmod.chunked_lm_loss

    class DenseLoRA(nn.Module):
        """Plain LoRA (applied on every pass) for the unlooped control."""

        def __init__(self, base: nn.Linear, rank: int, alpha: float):
            super().__init__()
            self.base = base
            self.scaling = alpha / rank
            self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
            self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def forward(self, x):
            return self.base(x) + (F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scaling).to(x.dtype)

    if mode == "loop":
        _, trainable = freeze_for_looped_training(model)
        for p in model.parameters():
            p.requires_grad_(False)
        for p in trainable:
            p.requires_grad_(True)
        wrapper.active_num_passes = model.config.loop_num_passes
        ctrl_ids = {
            id(p) for mod in (wrapper.readers, wrapper.op_ctrls, wrapper.ffn_ctrls) for p in mod.parameters()
        }
        ctrl_params = [p for p in trainable if id(p) in ctrl_ids]
        lora_params = [p for p in trainable if id(p) not in ctrl_ids]
        param_groups = [
            {"params": lora_params, "lr": lr},
            {"params": ctrl_params, "lr": lr * ctrl_lr_mult},
        ]
    else:
        for p in model.parameters():
            p.requires_grad_(False)
        wrapper.active_num_passes = 1
        dense = []
        for layer in wrapper.layers:
            for parent in list(layer.modules()):
                for child_name, child in list(parent.named_children()):
                    if isinstance(child, PassAwareLoRALinear) and child_name in LORA_TARGETS:
                        child.base = DenseLoRA(child.base, lora_rank, 2.0 * lora_rank)
                        dense.append(child.base)
                    elif type(child) is nn.Linear and child_name in LORA_TARGETS:
                        setattr(parent, child_name, DenseLoRA(child, lora_rank, 2.0 * lora_rank))
                        dense.append(getattr(parent, child_name))
        trainable = [p for m in dense for p in (m.lora_A, m.lora_B)]
        assert len(dense) == 11 * 7 + 13 * 5, f"expected LoRA on all 142 target linears, got {len(dense)}"
        param_groups = [{"params": trainable, "lr": lr}]

    n_trainable = sum(p.numel() for p in trainable)
    model.config.loop_pass0_loss_weight = 0.0

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    use_gc = grad_ckpt != "off"
    if use_gc:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    train_examples = _build_examples(tok, train_rows, max_len)
    val_examples = _build_examples(tok, val_rows, max_len)
    micro = _batches(train_examples, tokens_per_micro, seed)
    val_batches = _batches(val_examples, tokens_per_micro, seed=0)

    n_micro = max(1, int(len(micro) * epochs))
    micro = (micro * math.ceil(epochs))[:n_micro]
    total_tokens = sum(len(train_examples[i][0]) for b in micro for i in b)
    total_valid_tokens = sum(len(train_examples[i][0]) - train_examples[i][1] for b in micro for i in b)
    n_steps = max(1, round(total_valid_tokens / tokens_per_step))

    opt = torch.optim.AdamW(param_groups, weight_decay=0.0, betas=(0.9, 0.95))
    warmup = max(1, n_steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / n_steps)))
    )
    src_counts: dict[str, int] = {}
    for _, _, s in train_examples:
        src_counts[s] = src_counts.get(s, 0) + 1
    print(
        f"[{name}] mode={mode} data_source={data_source} train={len(train_examples)} ({src_counts}) "
        f"val={len(val_examples)} micro_batches={len(micro)} valid_tokens={total_valid_tokens:,} "
        f"steps~{n_steps} trainable={n_trainable:,} lr={lr} ctrl_mult={ctrl_lr_mult if mode=='loop' else 1.0} "
        f"grad_ckpt={use_gc} gpu={torch.cuda.get_device_name(0)} ({vram_gb:.0f}GB)",
        flush=True,
    )

    def run_val(step_idx: int) -> dict:
        if not val_batches:
            return {}
        if mode == "loop":
            v2 = _eval_val(model, wrapper, chunked_lm_loss, val_examples, val_batches, tok.pad_token_id, passes=2)
            v1 = _eval_val(model, wrapper, chunked_lm_loss, val_examples, val_batches, tok.pad_token_id, passes=1)
            rec = {
                "step": step_idx,
                "val_loss": v2["loss"],
                "val_loss_pass0": v1["loss"],
                "val_delta_vs_pass0": v2["loss"] - v1["loss"],
                "val_valid_tokens": v2["valid_tokens"],
            }
        else:
            v1 = _eval_val(model, wrapper, chunked_lm_loss, val_examples, val_batches, tok.pad_token_id, passes=1)
            rec = {"step": step_idx, "val_loss": v1["loss"], "val_valid_tokens": v1["valid_tokens"]}
        print(f"[VAL] {json.dumps(rec)}", flush=True)
        return rec

    val_log = [run_val(0)]
    model.train()
    log, step, acc_valid, acc_loss, t0 = [], 0, 0, 0.0, time.perf_counter()
    for mi, b in enumerate(micro):
        ids, labels, mask = _collate(train_examples, b, tok.pad_token_id)
        n_valid = int((labels[:, 1:] != -100).sum().item())
        if n_valid == 0:
            continue
        hidden = wrapper(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        loss = chunked_lm_loss(hidden, model.lm_head, labels, chunk_size=1024)
        (loss * (n_valid / tokens_per_step)).backward()
        acc_valid += n_valid
        acc_loss += loss.item() * n_valid
        if acc_valid >= tokens_per_step or mi == len(micro) - 1:
            # Exact per-valid-token average regardless of remainder / micro-batch boundary.
            scale = tokens_per_step / max(acc_valid, 1)
            if abs(scale - 1.0) > 1e-6:
                for p in trainable:
                    if p.grad is not None:
                        p.grad.mul_(scale)
            gnorm = torch.nn.utils.clip_grad_norm_(trainable, 1.0).item()
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            entry = {
                "step": step,
                "loss": acc_loss / max(acc_valid, 1),
                "grad_norm": gnorm,
                "lr": sched.get_last_lr()[0],
                "elapsed_s": time.perf_counter() - t0,
            }
            if mode == "loop":
                with torch.no_grad():
                    entry["gain_w_absmean"] = torch.stack(
                        [c.gain_weight.weight.abs().mean() for c in (*wrapper.op_ctrls, *wrapper.ffn_ctrls)]
                    ).mean().item()
                    entry["forget_w_absmean"] = torch.stack(
                        [c.forget_weight.weight.abs().mean() for c in (*wrapper.op_ctrls, *wrapper.ffn_ctrls)]
                    ).mean().item()
            log.append(entry)
            if step % 10 == 0 or step == 1:
                print(json.dumps(entry), flush=True)
            if val_every > 0 and step % val_every == 0:
                val_log.append(run_val(step))
            acc_valid, acc_loss = 0, 0.0

    if not val_log or val_log[-1].get("step") != step:
        val_log.append(run_val(step))

    # Save Hugging Face folder that bench_modal.py can load directly.
    model.eval()
    if mode == "lora":
        with torch.no_grad():
            for m in dense:
                m.base.weight += ((m.lora_B @ m.lora_A) * m.scaling).to(m.base.weight.dtype)
        for layer in wrapper.layers:
            for parent in list(layer.modules()):
                for child_name, child in list(parent.named_children()):
                    if isinstance(child, DenseLoRA):
                        setattr(parent, child_name, child.base)
    out_dir = Path(f"/data/ckpt/{name}")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    for f in REMOTE_CODE_FILES:
        shutil.copy2(f"/root/remote_code/{f}", out_dir / f)
    meta = {
        "mode": mode,
        "data_source": data_source,
        "data_run": data_run,
        "extra_runs": extra_runs,
        "hard_only": hard_only,
        "n_examples": len(train_examples),
        "n_val": len(val_examples),
        "source_counts": src_counts,
        "tokens": total_tokens,
        "valid_tokens": total_valid_tokens,
        "steps": step,
        "trainable_params": n_trainable,
        "lr": lr,
        "ctrl_lr_mult": ctrl_lr_mult if mode == "loop" else 1.0,
        "epochs": epochs,
        "max_len": max_len,
        "max_examples": max_examples,
        "mix_selfgen_hard": mix_selfgen_hard,
        "grad_ckpt": use_gc,
        "eval_passes": 2 if mode == "loop" else 1,
        "base": f"{MODEL_ID}@{MODEL_REVISION}",
        "val_log": val_log,
        "log": log,
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    data_vol.commit()
    return {
        k: v for k, v in meta.items() if k not in ("log", "val_log")
    } | {
        "final_loss": log[-1]["loss"] if log else None,
        "initial_val": val_log[0] if val_log else None,
        "final_val": val_log[-1] if val_log else None,
        "elapsed_s": log[-1]["elapsed_s"] if log else 0.0,
    }


@app.local_entrypoint()
def main(
    mode: str,
    name: str = "",
    data_source: str = "openr1",
    data_run: str = "selfgen-v1",
    extra_runs: str = "",
    hard_only: bool = False,
    epochs: float = 1.0,
    lr: float = 0.0,
    ctrl_lr_mult: float = 1.0,
    max_len: int = 3584,
    tokens_per_micro: int = 8192,
    tokens_per_step: int = 32768,
    seed: int = 0,
    max_examples: int = 6000,
    mix_selfgen_hard: int = 1500,
    val_size: int = 256,
    val_every: int = 50,
    grad_ckpt: str = "auto",
):
    name = name or f"{mode}-{data_source}"
    res = train.remote(
        mode=mode,
        name=name,
        data_source=data_source,
        data_run=data_run,
        extra_runs=extra_runs,
        hard_only=hard_only,
        epochs=epochs,
        lr=lr,
        ctrl_lr_mult=ctrl_lr_mult,
        max_len=max_len,
        tokens_per_micro=tokens_per_micro,
        tokens_per_step=tokens_per_step,
        seed=seed,
        max_examples=max_examples,
        mix_selfgen_hard=mix_selfgen_hard,
        val_size=val_size,
        val_every=val_every,
        grad_ckpt=grad_ckpt,
    )
    print(json.dumps(res, indent=2))
