"""Self-generated math SFT data on local GPUs (e.g. a free Kaggle notebook with 2x T4). Same data as datagen_modal.py.

    python datagen_local.py --run selfgen-v1 --dtype float16                    # all visible GPUs
    python datagen_local.py --run selfgen-v1 --dtype float16 --hf-repo <user>/<dataset>   # also push each chunk

One worker per GPU takes every n-th chunk. Finished chunks are skipped, so a re-run (for example a new Kaggle session
after the 12 h limit) continues where the last one stopped. With `--hf-repo`, finished chunks are uploaded to a
Hugging Face dataset repo as `<run>/raw/chunk-XXXX.jsonl`, and a new session resumes from the chunks found there.
T4s have no bf16, so use `--dtype float16` there.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

MODEL_ID = "iamaakar/looper"
MODEL_REVISION = "0c7b774cfec0c61c4433650c8b96978a7fe6698a"


def chunk_name(i: int) -> str:
    return f"chunk-{i:04d}.jsonl"


def remote_done(repo: str | None, run: str) -> set[str]:
    if not repo:
        return set()
    from huggingface_hub import HfApi

    api = HfApi()
    if not api.repo_exists(repo, repo_type="dataset"):
        return set()
    prefix = f"{run}/raw/"
    return {f[len(prefix):] for f in api.list_repo_files(repo, repo_type="dataset") if f.startswith(prefix)}


def worker(args: argparse.Namespace) -> None:
    import mathgen

    out_dir = Path(args.out) / args.run / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    problems = json.loads((Path(args.out) / args.run / "problems.json").read_text(encoding="utf-8"))
    cfg = dict(model_id=MODEL_ID, revision=MODEL_REVISION, max_new_tokens=args.max_new_tokens,
               batch_size=args.batch_size, temperature=args.temperature, dtype=args.dtype)
    chunks = [problems[i : i + args.chunk_size] for i in range(0, len(problems), args.chunk_size)]
    mine = [i for i in range(len(chunks)) if i % args.world == args.rank]
    done = remote_done(args.hf_repo, args.run)
    todo = [i for i in mine if not (out_dir / chunk_name(i)).exists() and chunk_name(i) not in done]
    print(f"[gpu {args.rank}] {len(mine)} chunks assigned, {len(todo)} to do", flush=True)
    if not todo:
        return

    tok, model = mathgen.load_model(MODEL_ID, MODEL_REVISION, dtype=args.dtype)
    for i in todo:
        print(f"[gpu {args.rank}] chunk {i}/{len(chunks) - 1}", flush=True)
        rows = mathgen.solve_rows(tok, model, chunks[i], cfg, seed=args.seed + i)
        path = out_dir / chunk_name(i)
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        tmp.replace(path)
        if args.hf_repo:
            from huggingface_hub import HfApi

            HfApi().upload_file(path_or_fileobj=str(path), path_in_repo=f"{args.run}/raw/{chunk_name(i)}",
                                repo_id=args.hf_repo, repo_type="dataset",
                                commit_message=f"{args.run}: {chunk_name(i)}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="selfgen-v1")
    p.add_argument("--out", default="data")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--chunk-size", type=int, default=256)
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16"))
    p.add_argument("--hf-repo", default=None, help="HF dataset repo for per-chunk checkpoints (create it private)")
    p.add_argument("--gpus", default=None, help="comma-separated GPU ids (default: all visible)")
    p.add_argument("--rank", type=int, default=-1, help=argparse.SUPPRESS)
    p.add_argument("--world", type=int, default=1, help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.rank >= 0:
        worker(args)
        return

    import torch

    import mathgen

    run_dir = Path(args.out) / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    problems_path = run_dir / "problems.json"
    if not problems_path.exists():
        rows = mathgen.load_problems("gsm8k", "train") + mathgen.load_problems("math", "train")
        rows = rows[: args.limit] if args.limit else rows
        problems_path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    n_problems = len(json.loads(problems_path.read_text(encoding="utf-8")))

    gpus = args.gpus.split(",") if args.gpus else [str(i) for i in range(torch.cuda.device_count())]
    print(f"Run {args.run}: {n_problems} problems, chunks of {args.chunk_size}, GPUs {gpus}", flush=True)
    base = []
    for key in ("run", "out", "limit", "chunk_size", "max_new_tokens", "batch_size", "temperature", "seed", "dtype",
                "hf_repo"):
        value = getattr(args, key)
        if value is not None:
            base += [f"--{key.replace('_', '-')}", str(value)]
    procs = []
    for rank, gpu in enumerate(gpus):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
        procs.append(subprocess.Popen([sys.executable, __file__, *base, "--rank", str(rank), "--world", str(len(gpus))],
                                      env=env))
    codes = [pr.wait() for pr in procs]
    if any(codes):
        raise SystemExit(f"worker exit codes: {codes}")

    if args.hf_repo:  # chunks finished in earlier sessions may exist only on the Hub
        from huggingface_hub import snapshot_download

        snapshot_download(args.hf_repo, repo_type="dataset", allow_patterns=[f"{args.run}/raw/*.jsonl"],
                          local_dir=args.out)
    raw = sorted((run_dir / "raw").glob("chunk-*.jsonl"))
    all_rows = [json.loads(line) for f in raw for line in f.read_text(encoding="utf-8").split(chr(10)) if line]
    (run_dir / "selfgen.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_rows),
                                          encoding="utf-8")
    summary = {"run": args.run, **mathgen.summarize(all_rows)}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
