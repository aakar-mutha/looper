"""Shared math-problem loading, batched generation and answer checking (used by bench_modal.py / datagen_modal.py)."""

from __future__ import annotations

import time
from typing import Any

GSM8K_SUFFIX = "\nPut the final answer in \\boxed{}."
MATH_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
MATH_SUBJECTS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)


def last_boxed(text: str) -> str | None:
    """Contents of the last \\boxed{...} (or \\fbox{...}) in `text`, with nested braces handled."""
    start = max(text.rfind("\\boxed{"), text.rfind("\\fbox{"))
    if start < 0:
        return None
    i = text.index("{", start) + 1
    depth = 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j]
    return None


def load_problems(source: str, split: str, limit: int | None = None) -> list[dict[str, Any]]:
    """Returns [{"source", "id", "problem", "prompt", "gold", ...}] for gsm8k / math (train) / math500 (test)."""
    from datasets import load_dataset

    rows: list[dict[str, Any]] = []
    if source == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split=split)
        for i, r in enumerate(ds):
            rows.append({"source": "gsm8k", "id": f"gsm8k-{split}-{i}", "problem": r["question"],
                         "prompt": r["question"] + GSM8K_SUFFIX, "gold": r["answer"].split("####")[-1].strip(),
                         "solution": r["answer"]})
    elif source == "math":
        for subject in MATH_SUBJECTS:
            ds = load_dataset("EleutherAI/hendrycks_math", subject, split=split)
            for i, r in enumerate(ds):
                gold = last_boxed(r["solution"])
                if gold is None:
                    continue
                rows.append({"source": "math", "id": f"math-{split}-{subject}-{i}", "problem": r["problem"],
                             "prompt": r["problem"] + MATH_SUFFIX, "gold": gold,
                             "level": r["level"], "type": r["type"], "solution": r["solution"]})
    elif source == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        for r in ds:
            rows.append({"source": "math500", "id": f"math500-{r['unique_id']}", "problem": r["problem"],
                         "prompt": r["problem"] + MATH_SUFFIX, "gold": r["answer"],
                         "level": r["level"], "type": r["subject"]})
    else:
        raise ValueError(source)
    return rows[:limit] if limit is not None else rows


def answer_region(text: str) -> str:
    return text.split("</think>")[-1] if "</think>" in text else text


def is_correct(gold: str, completion: str) -> bool:
    from math_verify import parse, verify

    region = answer_region(completion)
    boxed = last_boxed(region)
    try:
        return bool(verify(parse(f"${gold}$"), parse(f"${boxed}$" if boxed is not None else region)))
    except Exception:
        return False


REFERENCE_WORDS = ("reference", "provided solution", "given solution", "the solution says", "the solution shows",
                   "hint", "<reference>")


def mentions_reference(completion: str) -> bool:
    low = completion.lower()
    return any(w in low for w in REFERENCE_WORDS)


def reference_solution(source: str, raw: str) -> str:
    """GSM8K answers: drop the <<calculator>> annotations and turn `#### x` into a final line."""
    if source == "gsm8k":
        import re

        body, _, final = raw.partition("####")
        return re.sub(r"<<[^>]*>>", "", body).strip() + f"\nThe answer is {final.strip()}."
    return raw


def hinted_prompt(prompt: str, solution: str) -> str:
    return (f"{prompt}\n\nA correct reference solution is below, for checking only:\n<reference>\n{solution}\n"
            "</reference>\nNow solve the problem yourself, step by step and concisely, as if you had not seen the "
            "reference. Do not mention it.")


def load_model(model_id: str, revision: str | None, dtype: str = "bfloat16", device: str | None = None):
    """`dtype="float16"` for GPUs without bf16 (e.g. T4). LFM3 activations stay far below the fp16 range (max |h|
    ~30), and fp16 logits match fp32 as closely as bf16 does. Loop params stay FP32 either way."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=True)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=getattr(torch, dtype), trust_remote_code=True
    ).to(device or ("cuda" if torch.cuda.is_available() else "cpu")).eval()
    return tok, model


def solve_rows(tok, model, rows: list[dict[str, Any]], cfg: dict[str, Any], seed: int = 0) -> list[dict[str, Any]]:
    """Generates one completion per problem (1 pass = stock model at step 0) and checks it."""
    res = generate(
        tok, model, [r.get("gen_prompt", r["prompt"]) for r in rows], passes=1, max_new_tokens=cfg["max_new_tokens"],
        batch_size=cfg["batch_size"], do_sample=cfg["temperature"] > 0, temperature=cfg["temperature"] or 1.0,
        seed=seed,
    )
    gen_meta = {k: cfg[k] for k in ("model_id", "revision", "max_new_tokens", "temperature", "dtype") if k in cfg}
    out = []
    for r, comp, n, trunc in zip(rows, res["completions"], res["n_tokens"], res["truncated"]):
        o = {**r, "completion": comp, "correct": is_correct(r["gold"], comp), "truncated": trunc,
             "n_completion_tokens": n, "generator": {**gen_meta, "passes": 1}}
        if "gen_prompt" in r:  # generated with the reference solution shown; trained on with `prompt` only
            o["mentions_reference"] = mentions_reference(comp)
        out.append(o)
    print(f"  {len(rows)} problems, {sum(o['correct'] for o in out)} correct, {res['seconds']:.0f}s, "
          f"{sum(res['n_tokens']) / max(res['seconds'], 1e-9):.0f} tok/s", flush=True)
    return out


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_source = {}
    for src in sorted({r["source"] for r in rows}):
        sub = [r for r in rows if r["source"] == src]
        by_source[src] = {
            "n": len(sub),
            "correct_frac": sum(r["correct"] for r in sub) / len(sub),
            "truncated_frac": sum(r["truncated"] for r in sub) / len(sub),
            "usable (correct, not truncated)": sum(r["correct"] and not r["truncated"] for r in sub),
            "mean_completion_tokens": sum(r["n_completion_tokens"] for r in sub) / len(sub),
        }
    return {"n": len(rows), "by_source": by_source}


def prompt_ids(tok, prompt: str) -> list[int]:
    e = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True)
    return list(e["input_ids"]) if hasattr(e, "keys") else list(e)


def _prune_cache(cache, keep_idx) -> None:
    """Slices every layer of a DynamicCache (attention KV + hybrid conv states) to surviving batch rows."""
    for layer in cache.layers:
        if hasattr(layer, "batch_select_indices"):
            layer.batch_select_indices(keep_idx)
        elif hasattr(layer, "reorder_cache"):
            layer.reorder_cache(keep_idx)
        else:
            raise TypeError(f"Unsupported cache layer for active pruning: {type(layer)}")


def _pick_next_token(logits, do_sample: bool, temperature: float):
    import torch

    if not do_sample:
        return logits.argmax(dim=-1, keepdim=True)
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def _generate_batch_pruned(
    model,
    input_ids,
    attention_mask,
    eos_token_id: int,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    prune_every: int = 16,
) -> tuple[list[list[int]], list[bool]]:
    """Batched autoregressive decode that drops sequences from the KV/conv cache shortly after they emit EOS.

    Eliminates 3-4x straggler padding waste when a few long answers hit `max_new_tokens`, and only syncs GPU->CPU
    once every `prune_every` steps. Produces token-identical greedy outputs to `model.generate`.
    """
    import torch

    batch_size, prompt_len = input_ids.shape
    device = input_ids.device
    generated: list[list[int]] = [[] for _ in range(batch_size)]
    truncated = [True] * batch_size
    if max_new_tokens <= 0:
        return generated, truncated

    pos_ids = attention_mask.long().cumsum(-1) - 1
    pos_ids.masked_fill_(attention_mask == 0, 0)
    next_pos = pos_ids[:, -1:] + 1

    attn_buf = torch.ones((batch_size, prompt_len + max_new_tokens), dtype=attention_mask.dtype, device=device)
    attn_buf[:, :prompt_len] = attention_mask

    with torch.inference_mode():
        out = model(
            input_ids=input_ids,
            attention_mask=attn_buf[:, :prompt_len],
            position_ids=pos_ids,
            use_cache=True,
            logits_to_keep=1,
        )
        cache = getattr(out, "cache", None)
        if cache is None:
            cache = getattr(out, "past_key_values", None)
        next_token = _pick_next_token(out.logits[:, -1, :], do_sample, temperature)

        active = list(range(batch_size))
        pending = [next_token.squeeze(-1)]

        for step in range(1, max_new_tokens):
            out = model(
                input_ids=next_token,
                attention_mask=attn_buf[:, : prompt_len + step],
                position_ids=next_pos,
                cache=cache,
                use_cache=True,
            )
            next_pos = next_pos + 1
            next_token = _pick_next_token(out.logits[:, -1, :], do_sample, temperature)
            pending.append(next_token.squeeze(-1))

            if len(pending) >= prune_every or step == max_new_tokens - 1:
                block = torch.stack(pending, dim=1).tolist()
                pending.clear()
                keep_local: list[int] = []
                for r, orig_idx in enumerate(active):
                    toks = block[r]
                    if eos_token_id in toks:
                        generated[orig_idx].extend(toks[: toks.index(eos_token_id)])
                        truncated[orig_idx] = False
                    else:
                        generated[orig_idx].extend(toks)
                        keep_local.append(r)
                if not keep_local:
                    break
                if len(keep_local) < len(active):
                    keep_t = torch.tensor(keep_local, dtype=torch.long, device=device)
                    _prune_cache(cache, keep_t)
                    attn_buf = attn_buf[keep_t]
                    next_pos = next_pos[keep_t]
                    next_token = next_token[keep_t]
                    active = [active[r] for r in keep_local]

        if pending:
            block = torch.stack(pending, dim=1).tolist()
            for r, orig_idx in enumerate(active):
                toks = block[r]
                if eos_token_id in toks:
                    generated[orig_idx].extend(toks[: toks.index(eos_token_id)])
                    truncated[orig_idx] = False
                else:
                    generated[orig_idx].extend(toks)

    return generated, truncated


def generate(
    tok,
    model,
    prompts: list[str],
    passes: int,
    max_new_tokens: int,
    batch_size: int,
    prefill_token_budget: int = 49152,
    encoded: list[list[int]] | None = None,
    do_sample: bool = False,
    temperature: float = 1.0,
    seed: int = 0,
    use_pruning: bool = True,
    prune_every: int = 16,
) -> dict[str, Any]:
    """Batched generation. Returns completions (special tokens kept, so `<think>...</think>` stays), per-sample
    token counts and truncation flags, and timing."""
    import torch

    model.model.active_num_passes = passes
    if torch.cuda.is_available() and prefill_token_budget == 49152:
        vram_gb = torch.cuda.get_device_properties(model.device).total_memory / (1024**3)
        if vram_gb >= 36.0:
            prefill_token_budget = 98304
    enc = encoded if encoded is not None else [prompt_ids(tok, p) for p in prompts]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))  # less padding per batch
    completions = [""] * len(enc)
    n_tokens = [0] * len(enc)
    truncated = [False] * len(enc)
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    # Batches of up to `batch_size` prompts, shrunk so that (padded prompt length x batch) stays within
    # `prefill_token_budget`: the prefill's FFN activations scale with it and OOM 24 GB GPUs on long MATH prompts.
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) >= batch_size or len(enc[i]) * (len(cur) + 1) > prefill_token_budget):
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    for idx in batches:
        batch = tok.pad({"input_ids": [enc[i] for i in idx]}, return_tensors="pt").to(model.device)
        if use_pruning:
            gen_ids, gen_trunc = _generate_batch_pruned(
                model,
                batch["input_ids"],
                batch["attention_mask"],
                eos_token_id=tok.eos_token_id,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                prune_every=prune_every,
            )
            for row, i in enumerate(idx):
                ids = gen_ids[row]
                n_tokens[i] = len(ids)
                truncated[i] = gen_trunc[row]
                completions[i] = tok.decode(ids, skip_special_tokens=False)
        else:
            kw = dict(do_sample=True, temperature=temperature, top_p=1.0) if do_sample else dict(do_sample=False)
            with torch.no_grad():
                out = model.generate(**batch, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, **kw)
            gen = out[:, batch["input_ids"].shape[1] :].tolist()
            for row, i in enumerate(idx):
                ids = gen[row]
                if tok.eos_token_id in ids:
                    n = ids.index(tok.eos_token_id)
                    truncated[i] = False
                else:
                    n = len(ids)
                    while n and ids[n - 1] == tok.pad_token_id:
                        n -= 1
                    truncated[i] = True
                n_tokens[i] = n
                completions[i] = tok.decode(ids[:n], skip_special_tokens=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return {
        "completions": completions,
        "n_tokens": n_tokens,
        "truncated": truncated,
        "seconds": time.perf_counter() - t0,
    }
