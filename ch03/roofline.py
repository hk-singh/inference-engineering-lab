"""Measure where real operations land on this GPU's roofline.

Three experiments, each a different arithmetic intensity (FLOPs per byte moved):

  square    n×n @ n×n matmuls. Intensity grows with n, so big ones should hit the
            compute ceiling (prefill-like).
  decode    (b × d) @ (d × d): b tokens through one weight matrix. Every weight is read
            once whatever b is, so intensity ≈ b. b=1 is single-user decode; raising b
            is batching. Watch where it crosses the GPU's ops:byte ratio.
  elementwise  y = 2·x. One FLOP per element, 0.25 FLOPs/byte in FP16: pure bandwidth
            (activations, residual adds, norms without fusion).

Run:  modal run modal_run.py --script ch03/roofline.py --gpu L4
      python -m ch03.roofline --quick          # CPU smoke test, no roofline lines
Writes results/roofline.png and results/roofline.json.
"""

import argparse
import json
from pathlib import Path

import torch

from lab.bench import device, device_name, time_ms
from lab.specs import lookup


def measure(name, label, flops, bytes_moved, fn, reps):
    ms = time_ms(fn, reps=reps)
    s = ms / 1e3
    return {
        "experiment": name,
        "label": label,
        "ms": ms,
        "intensity": flops / bytes_moved,
        "tflops": flops / s / 1e12,
        "gbs": bytes_moved / s / 1e9,
    }


def run(quick: bool):
    dev = device()
    on_gpu = dev.type == "cuda"
    dtype = torch.float16 if on_gpu else torch.float32
    el = torch.finfo(dtype).bits // 8          # bytes per element
    reps = 10 if quick else 30
    rows = []

    # 1. Square matmuls: 2n³ FLOPs, read A and B, write C.
    sizes = [256, 512, 1024, 2048, 4096, 8192] if on_gpu else [128, 256, 512, 1024]
    if quick:
        sizes = sizes[::2]
    for n in sizes:
        a = torch.randn(n, n, device=dev, dtype=dtype)
        b = torch.randn(n, n, device=dev, dtype=dtype)
        rows.append(measure("square", f"n={n}", 2 * n**3, 3 * n * n * el, lambda: a @ b, reps))

    # 2. Decode-shaped: b tokens × one d×d weight matrix. Weights dominate the bytes.
    d = 4096 if on_gpu else 1024
    w = torch.randn(d, d, device=dev, dtype=dtype)
    batches = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
    if quick:
        batches = batches[::2]
    for bsz in batches:
        x = torch.randn(bsz, d, device=dev, dtype=dtype)
        bytes_moved = (d * d + 2 * bsz * d) * el
        rows.append(measure("decode", f"b={bsz}", 2 * bsz * d * d, bytes_moved, lambda: x @ w, reps))

    # 3. Elementwise: 1 FLOP per element, read + write each element.
    exps = range(20, 29) if on_gpu else range(16, 23)
    if quick:
        exps = list(exps)[::3]
    for e in exps:
        n = 2**e
        x = torch.randn(n, device=dev, dtype=dtype)
        y = torch.empty_like(x)
        rows.append(measure("elementwise", f"2^{e}", n, 2 * n * el,
                            lambda: torch.mul(x, 2.0, out=y), reps))
    return rows


def report(rows, gpu: str):
    spec = lookup(gpu)
    print(f"\nGPU: {gpu}")
    if spec:
        print(f"peak: {spec.fp16_tflops:.0f} TFLOPS FP16, {spec.mem_bw_gbs:.0f} GB/s, "
              f"ops:byte ratio ≈ {spec.ops_per_byte:.0f}")
    print(f"\n{'experiment':<12} {'size':>8} {'ms':>9} {'FLOP/B':>8} {'TFLOPS':>8} {'GB/s':>8} "
          f"{'% compute':>10} {'% bw':>6}")
    for r in rows:
        pc = f"{100 * r['tflops'] / spec.fp16_tflops:.0f}%" if spec else "-"
        pb = f"{100 * r['gbs'] / spec.mem_bw_gbs:.0f}%" if spec else "-"
        print(f"{r['experiment']:<12} {r['label']:>8} {r['ms']:>9.3f} {r['intensity']:>8.1f} "
              f"{r['tflops']:>8.2f} {r['gbs']:>8.0f} {pc:>10} {pb:>6}")
    if spec:
        print(f"\nDecode intensity ≈ batch size, so batching should stop helping per-token cost "
              f"around b ≈ {spec.ops_per_byte:.0f} on this GPU.")


def plot(rows, gpu: str, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    spec = lookup(gpu)
    fig, ax = plt.subplots(figsize=(9, 6))
    if spec:
        xs = [2 ** (i / 4) for i in range(-12, 60)]
        roof = [min(spec.fp16_tflops, spec.mem_bw_gbs * x / 1e3) for x in xs]
        ax.plot(xs, roof, color="black", linewidth=2, label="roofline (spec sheet)")
        ax.axvline(spec.ops_per_byte, color="gray", linestyle=":",
                   label=f"ops:byte ≈ {spec.ops_per_byte:.0f}")

    for name, marker in [("square", "o"), ("decode", "s"), ("elementwise", "^")]:
        pts = [r for r in rows if r["experiment"] == name]
        ax.scatter([r["intensity"] for r in pts], [r["tflops"] for r in pts],
                   marker=marker, s=40, label=name, zorder=3)
        if name == "decode":
            for r in pts:
                ax.annotate(r["label"], (r["intensity"], r["tflops"]), fontsize=7,
                            xytext=(4, -10), textcoords="offset points")

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (FLOPs per byte moved)")
    ax.set_ylabel("achieved TFLOPS")
    ax.set_title(f"Roofline: {gpu}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="fewer sizes and repetitions")
    args = parser.parse_args()

    gpu = device_name()
    rows = run(args.quick)
    report(rows, gpu)

    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / "roofline.json").write_text(json.dumps({"gpu": gpu, "rows": rows}, indent=2))
    plot(rows, gpu, out / "roofline.png")
    print(f"\nwrote {out / 'roofline.json'} and {out / 'roofline.png'}")


if __name__ == "__main__":
    main()
