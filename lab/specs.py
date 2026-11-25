"""Peak spec-sheet numbers for the GPUs we rent, used to draw rooflines.

FLOPS are *dense* FP16/BF16 tensor-core throughput (no 2:4 sparsity), because
inference is dense. Bandwidth is HBM/GDDR bandwidth. Values from NVIDIA datasheets.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class GPUSpec:
    name: str
    fp16_tflops: float   # dense tensor-core FP16/BF16
    mem_bw_gbs: float    # VRAM bandwidth, GB/s

    @property
    def ops_per_byte(self) -> float:
        """Arithmetic intensity at which the GPU switches from memory- to compute-bound."""
        return self.fp16_tflops * 1e12 / (self.mem_bw_gbs * 1e9)


# Matched by substring against torch.cuda.get_device_name(); first match wins,
# so more specific names come first.
SPECS = [
    GPUSpec("H200", 989.0, 4800.0),
    GPUSpec("H100 PCIe", 756.0, 2000.0),
    GPUSpec("H100", 989.0, 3350.0),          # SXM
    GPUSpec("A100-SXM4-80GB", 312.0, 2039.0),
    GPUSpec("A100 80GB PCIe", 312.0, 1935.0),
    GPUSpec("A100", 312.0, 1555.0),          # 40 GB
    GPUSpec("L40S", 362.0, 864.0),
    GPUSpec("L40", 181.0, 864.0),
    GPUSpec("L4", 121.0, 300.0),
    GPUSpec("A10", 125.0, 600.0),            # Modal/AWS "A10G" reports as "NVIDIA A10G"
    GPUSpec("T4", 65.0, 320.0),
]


def lookup(device_name: str) -> GPUSpec | None:
    for spec in SPECS:
        if spec.name.lower() in device_name.lower():
            return spec
    return None
