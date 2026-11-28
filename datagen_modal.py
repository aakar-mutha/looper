"""Self-generated math SFT data: the stock-equivalent model (looper step 0, 1 pass) solves GSM8K-train and MATH-train
problems; each completion is checked against the reference answer with math-verify.

    modal run datagen_modal.py --limit 64                 # smoke test
    modal run datagen_modal.py                            # 4000 GSM8K + 4000 MATH train problems over <= 8 GPUs
    modal run datagen_modal.py --per-source 0             # all ~15k train problems

Every completion is kept (with `correct` / `truncated` flags), so the dataset can be published in full; training
filters to `correct and not truncated`. Only train splits are used, so the GSM8K-test / MATH-500 benchmarks stay
held out (MATH-500 is a subset of the MATH test split).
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
app = modal.App("looper-datagen", image=image)


@app.function(timeout=30 * 60, volumes={"/root/.cache/huggingface": hf_cache})
def list_problems(limit: int | None, per_source: int, seed: int) -> list[dict]:
    """GSM8K-train + MATH-train problems; `per_source` > 0 takes a seeded random sample of that many from each.
    The result is shuffled so chunks mix the (shorter) GSM8K and (longer) MATH problems evenly."""
    import random

    import mathgen

    rng = random.Random(seed)
    rows = []
    for source in ("gsm8k", "math"):
        src_rows = mathgen.load_problems(source, "train")
        rows += rng.sample(src_rows, per_source) if 0 < per_source < len(src_rows) else src_rows
    hf_cache.commit()
    rng.shuffle(rows)
    return rows[:limit] if limit else rows


@app.function(
    gpu=["L4", "A10G"],
    timeout=4 * 60 * 60,
    max_containers=10,
    volumes={"/root/.cache/huggingface": hf_cache, "/data": data_vol},
)
def solve_chunk(job: dict) -> list[dict]:
    import mathgen

    run, chunk_idx, rows, cfg = job["run"], job["chunk"], job["rows"], job["cfg"]
    out_path = Path(f"/data/{run}/raw/chunk-{chunk_idx:04d}.jsonl")
    if out_path.exists():  # resumable: a re-run skips finished chunks
        return [json.loads(line) for line in out_path.read_text(encoding="utf-8").split(chr(10)) if line]

    tok, model = mathgen.load_model(cfg["model_id"], cfg["revision"])
    print(f"chunk {chunk_idx}:", flush=True)
    out = mathgen.solve_rows(tok, model, rows, cfg, seed=cfg["seed"] + chunk_idx)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(o, ensure_ascii=False) + chr(10) for o in out), encoding="utf-8")
    data_vol.commit()
    return out


@app.local_entrypoint()
def main(
    run: str = "",
    limit: int = 0,
    per_source: int = 4000,
    chunk_size: int = 256,
    max_new_tokens: int = 3072,
    batch_size: int = 128,
    temperature: float = 0.0,
    seed: int = 0,
):
    run = run or time.strftime("selfgen-%Y%m%d-%H%M%S")
    cfg = dict(model_id=MODEL_ID, revision=MODEL_REVISION, max_new_tokens=max_new_tokens,
               batch_size=batch_size, temperature=temperature, seed=seed, dtype="bfloat16",
               per_source=per_source)
    rows = list_problems.remote(limit or None, per_source, seed)
    jobs = [{"run": run, "chunk": i // chunk_size, "rows": rows[i : i + chunk_size], "cfg": cfg}
            for i in range(0, len(rows), chunk_size)]
    print(f"Run {run}: {len(rows)} problems in {len(jobs)} chunks", flush=True)

    out_dir = HERE / "data" / run
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    for chunk_rows in solve_chunk.map(jobs, order_outputs=False):
        all_rows.extend(chunk_rows)
        print(f"{len(all_rows)}/{len(rows)} problems done", flush=True)
    all_rows.sort(key=lambda r: r["id"])
    (out_dir / "selfgen.jsonl").write_text(
        "".join(json.dumps(o, ensure_ascii=False) + chr(10) for o in all_rows), encoding="utf-8"
    )
    import mathgen

    summary = {"run": run, "config": cfg, **mathgen.summarize(all_rows)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out_dir / 'selfgen.jsonl'}")


@app.function(timeout=30 * 60, volumes={"/root/.cache/huggingface": hf_cache})
def hinted_problems(ids: list[str]) -> list[dict]:
    """The train problems with these ids, each with a `gen_prompt` that shows the official reference solution."""
    import mathgen

    want = set(ids)
    rows = [r for src in ("gsm8k", "math") for r in mathgen.load_problems(src, "train") if r["id"] in want]
    hf_cache.commit()
    for r in rows:
        r["gen_prompt"] = mathgen.hinted_prompt(r["prompt"], mathgen.reference_solution(r["source"], r["solution"]))
    return rows


@app.local_entrypoint()
def star(
    run: str = "star-v1",
    from_run: str = "selfgen-v1",
    limit: int = 0,
    chunk_size: int = 256,
    max_new_tokens: int = 4096,
    batch_size: int = 128,
    seed: int = 0,
):
    """STaR-style rationalization: problems the model failed in `from_run` (wrong or truncated) are solved again with
    the reference solution shown in the prompt. Training uses the plain `prompt`, so the model learns to produce
    these solutions without the reference. Completions that mention the reference are flagged and dropped.

        modal run datagen_modal.py::star --run star-smoke --limit 64
        modal run datagen_modal.py::star
    """
    import random

    import mathgen

    src = HERE / "data" / from_run / "selfgen.jsonl"
    prev = [json.loads(line) for line in src.read_text(encoding="utf-8").split(chr(10)) if line]
    failed = sorted(r["id"] for r in prev if not (r["correct"] and not r["truncated"]))
    random.Random(seed).shuffle(failed)  # mixes GSM8K and MATH across chunks (and in the smoke sample)
    failed = failed[:limit] if limit else failed
    rows = hinted_problems.remote(failed)
    order = {pid: i for i, pid in enumerate(failed)}
    rows.sort(key=lambda r: order[r["id"]])
    cfg = dict(model_id=MODEL_ID, revision=MODEL_REVISION, max_new_tokens=max_new_tokens, batch_size=batch_size,
               temperature=0.0, seed=seed, dtype="bfloat16", hinted_from=from_run)
    jobs = [{"run": run, "chunk": i // chunk_size, "rows": rows[i : i + chunk_size], "cfg": cfg}
            for i in range(0, len(rows), chunk_size)]
    print(f"Run {run}: {len(rows)} failed problems from {from_run} in {len(jobs)} chunks", flush=True)

    out_dir = HERE / "data" / run
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    for chunk_rows in solve_chunk.map(jobs, order_outputs=False):
        all_rows.extend(chunk_rows)
        print(f"{len(all_rows)}/{len(rows)} problems done", flush=True)
    all_rows.sort(key=lambda r: r["id"])
    (out_dir / "selfgen.jsonl").write_text(
        "".join(json.dumps(o, ensure_ascii=False) + chr(10) for o in all_rows), encoding="utf-8"
    )
    usable = [r for r in all_rows if r["correct"] and not r["truncated"] and not r["mentions_reference"]]
    summary = {"run": run, "config": cfg, **mathgen.summarize(all_rows),
               "mentions_reference_frac": sum(r["mentions_reference"] for r in all_rows) / max(len(all_rows), 1),
               "usable (correct, not truncated, no reference mention)": len(usable),
               "usable_mean_tokens": sum(r["n_completion_tokens"] for r in usable) / max(len(usable), 1)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


CLOSE_THINKING = "\n\nI have reasoned about this long enough, so I will stop here and give the final answer.\n</think>\n\n"


@app.function(
    gpu=["L4", "A10G"],
    timeout=4 * 60 * 60,
    max_containers=10,
    volumes={"/root/.cache/huggingface": hf_cache, "/data": data_vol},
)
def force_chunk(job: dict) -> list[dict]:
    """Budget forcing on runs that hit the token cap: the model's own thinking is cut at each of `cuts` tokens,
    closed with CLOSE_THINKING, and the model writes its answer. The shortest cut whose answer verifies is kept."""
    import mathgen

    run, chunk_idx, rows, cfg = job["run"], job["chunk"], job["rows"], job["cfg"]
    out_path = Path(f"/data/{run}/raw/chunk-{chunk_idx:04d}.jsonl")
    if out_path.exists():
        return [json.loads(line) for line in out_path.read_text(encoding="utf-8").split(chr(10)) if line]

    tok, model = mathgen.load_model(cfg["model_id"], cfg["revision"])
    close_ids = tok.encode(CLOSE_THINKING, add_special_tokens=False)
    think_ids = [tok.encode(r["completion"].split("</think>")[0], add_special_tokens=False) for r in rows]
    prompts = [mathgen.prompt_ids(tok, r["prompt"]) for r in rows]
    jobs = [(i, c) for c in cfg["cuts"] for i in range(len(rows)) if len(think_ids[i]) > c]
    res = mathgen.generate(tok, model, [], passes=1, max_new_tokens=cfg["answer_tokens"],
                           batch_size=cfg["batch_size"],
                           encoded=[prompts[i] + think_ids[i][:c] + close_ids for i, c in jobs])
    attempts: dict[int, list] = {}
    for (i, c), ans, n, trunc in zip(jobs, res["completions"], res["n_tokens"], res["truncated"]):
        attempts.setdefault(i, []).append({"cut": c, "answer": ans, "answer_tokens": n, "answer_truncated": trunc,
                                           "correct": (not trunc) and mathgen.is_correct(rows[i]["gold"], ans)})
    out = []
    for i, r in enumerate(rows):
        tries = sorted(attempts.get(i, []), key=lambda a: a["cut"])
        best = next((a for a in tries if a["correct"]), tries[-1] if tries else None)
        o = {k: v for k, v in r.items() if k not in ("completion", "correct", "truncated", "n_completion_tokens")}
        o["original_completion_tokens"] = r["n_completion_tokens"]
        o["attempts"] = [{k: v for k, v in a.items() if k != "answer"} for a in tries]
        if best is None:
            o.update(completion="", correct=False, truncated=True, n_completion_tokens=0, forced_at=None)
        else:
            o.update(completion=tok.decode(think_ids[i][: best["cut"]]) + CLOSE_THINKING + best["answer"],
                     correct=best["correct"], truncated=best["answer_truncated"], forced_at=best["cut"],
                     n_completion_tokens=best["cut"] + len(close_ids) + best["answer_tokens"])
        o["generator"] = {**r.get("generator", {}), "budget_forced": True, "answer_tokens": cfg["answer_tokens"]}
        out.append(o)
    print(f"  {len(rows)} problems, {sum(o['correct'] for o in out)} solved by forcing, {res['seconds']:.0f}s",
          flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(o, ensure_ascii=False) + chr(10) for o in out), encoding="utf-8")
    data_vol.commit()
    return out


@app.local_entrypoint()
def force(run: str = "force-v1", from_run: str = "selfgen-v1", limit: int = 0, chunk_size: int = 256,
          cuts: str = "1024,2048,3072", answer_tokens: int = 768, batch_size: int = 64, seed: int = 0):
    """Budget-forced answers for every run in `from_run` that hit the token cap.

        modal run datagen_modal.py::force --run force-smoke --limit 64
        modal run datagen_modal.py::force
    """
    import random

    src = HERE / "data" / from_run / "selfgen.jsonl"
    rows = [json.loads(line) for line in src.read_text(encoding="utf-8").split(chr(10)) if line]
    rows = sorted((r for r in rows if r["truncated"]), key=lambda r: r["id"])
    random.Random(seed).shuffle(rows)
    rows = rows[:limit] if limit else rows
    cfg = dict(model_id=MODEL_ID, revision=MODEL_REVISION, cuts=[int(c) for c in cuts.split(",")],
               answer_tokens=answer_tokens, batch_size=batch_size, from_run=from_run)
    jobs = [{"run": run, "chunk": i // chunk_size, "rows": rows[i : i + chunk_size], "cfg": cfg}
            for i in range(0, len(rows), chunk_size)]
    print(f"Run {run}: {len(rows)} truncated runs from {from_run} in {len(jobs)} chunks, cuts {cfg['cuts']}", flush=True)
    out_dir = HERE / "data" / run
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    for chunk_rows in force_chunk.map(jobs, order_outputs=False):
        all_rows.extend(chunk_rows)
        print(f"{len(all_rows)}/{len(rows)} done", flush=True)
    all_rows.sort(key=lambda r: r["id"])
    (out_dir / "selfgen.jsonl").write_text(
        "".join(json.dumps(o, ensure_ascii=False) + chr(10) for o in all_rows), encoding="utf-8")
    summary: dict = {"run": run, "config": cfg, "n": len(all_rows)}
    for src_name in sorted({r["source"] for r in all_rows}):
        sub = [r for r in all_rows if r["source"] == src_name]
        ok = [r for r in sub if r["correct"]]
        summary[src_name] = {"n": len(sub), "solved": len(ok),
                             "solved_at_cut": {c: sum(r["forced_at"] == c for r in ok) for c in cfg["cuts"]},
                             "solved_at_any_cut_by_cut": {c: sum(any(a["cut"] == c and a["correct"]
                                                                     for a in r["attempts"]) for r in sub)
                                                          for c in cfg["cuts"]},
                             "mean_tokens_solved": sum(r["n_completion_tokens"] for r in ok) / max(len(ok), 1)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
