"""Runs the verification suite on a Modal GPU.

    modal run modal_app.py                       # all tiers on an L4
    modal run modal_app.py --tier real
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
CODE_FILES = (
    "looped_lfm3.py",
    "configuration_looped_lfm3.py",
    "modeling_looped_lfm3.py",
    "export_hf.py",
    "test_local.py",
)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(HERE / "requirements.txt"))
)
for name in CODE_FILES:
    image = image.add_local_file(str(HERE / name), f"/root/looper/{name}")

hf_cache = modal.Volume.from_name("looper-hf-cache", create_if_missing=True)
app = modal.App("looper-verify", image=image)


@app.function(gpu=["L4", "A10G", "L40S"], timeout=60 * 60, volumes={"/root/.cache/huggingface": hf_cache})
def verify(tier: str = "all") -> int:
    proc = subprocess.run(
        ["python", "-u", "test_local.py", "--tier", tier, "--device", "cuda"],
        cwd="/root/looper",
        check=False,
    )
    hf_cache.commit()
    return proc.returncode


@app.local_entrypoint()
def main(tier: str = "all") -> None:
    code = verify.remote(tier)
    if code != 0:
        raise SystemExit(f"Verification failed on Modal (exit code {code})")
    print("Verification passed on Modal L4.")
