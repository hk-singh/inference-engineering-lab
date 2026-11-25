"""Timing helpers shared by every experiment in the repo.

GPU work is asynchronous: a kernel launch returns before the kernel finishes, so
wall-clock timing around a launch measures almost nothing. On CUDA we time with
CUDA events and synchronise; on CPU we fall back to perf_counter.
"""

import statistics
import time
from typing import Callable

import torch


def time_ms(fn: Callable[[], object], warmup: int = 5, reps: int = 20) -> float:
    """Median runtime of fn() in milliseconds."""
    for _ in range(warmup):            # first calls pay for compilation, caching, clock ramp-up
        fn()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        times = []
        for _ in range(reps):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
        return statistics.median(times)

    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def device_name() -> str:
    return torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
