"""Run any experiment in this repo on a cloud GPU via Modal, and copy its results back.

    modal run modal_run.py --script ch03/roofline.py --gpu L4
    modal run modal_run.py --script ch03/roofline.py --gpu H100 --args "--quick"

The repo is copied into the container, the script runs as a module from the repo root
(so `from lab import bench` works), and anything it writes under results/ comes back to
results/<gpu>/ on this machine. GPU names: T4, L4, A10G, A100, A100-80GB, L40S, H100, H200.
"""

import shlex
import subprocess
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).parent
REMOTE_ROOT = "/root/repo"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.7.1", "triton", "numpy", "matplotlib", "transformers", "safetensors")
    .add_local_dir(
        REPO_ROOT,
        REMOTE_ROOT,
        ignore=[".git", ".venv", "**/__pycache__", "results", "*.pyc"],
    )
)

app = modal.App("inference-engineering-lab", image=image)


@app.function(gpu="L4", timeout=30 * 60)
def run(module: str, args: list[str]) -> dict[str, bytes]:
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"], check=False)
    subprocess.run(["python", "-m", module, *args], cwd=REMOTE_ROOT, check=True)

    results_dir = Path(REMOTE_ROOT) / "results"
    return {
        str(p.relative_to(results_dir)): p.read_bytes()
        for p in results_dir.rglob("*")
        if p.is_file()
    }


@app.local_entrypoint()
def main(script: str, gpu: str = "L4", args: str = ""):
    module = script.removesuffix(".py").replace("/", ".")
    files = run.with_options(gpu=gpu).remote(module, shlex.split(args))

    out_dir = REPO_ROOT / "results" / gpu.lower()
    for rel, data in files.items():
        dest = out_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        print(f"saved {dest.relative_to(REPO_ROOT)}")
