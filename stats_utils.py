from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ResourceStats:
    runtime_ms: float
    cpu_peak_kb: int
    gpu_peak_bytes: Optional[int]


class Measure:
    def __init__(self, use_gpu: bool):
        self.use_gpu = bool(use_gpu)
        self._t0: float | None = None
        self._gpu_enabled = False

    def __enter__(self) -> "Measure":
        self._t0 = time.perf_counter()
        tracemalloc.start()
        if self.use_gpu:
            import torch

            assert torch.cuda.is_available()
            self._gpu_enabled = True
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def finish(self) -> ResourceStats:
        if self._t0 is None:
            raise RuntimeError("Measure.finish() called before __enter__")
        if self._gpu_enabled:
            import torch

            torch.cuda.synchronize()
        t1 = time.perf_counter()
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        gpu_peak_bytes: Optional[int] = None
        if self._gpu_enabled:
            import torch

            gpu_peak_bytes = int(torch.cuda.max_memory_allocated())
        return ResourceStats(runtime_ms=(t1 - self._t0) * 1000.0, cpu_peak_kb=int(peak // 1024), gpu_peak_bytes=gpu_peak_bytes)

