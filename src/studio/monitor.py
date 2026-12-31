"""Background sampler for GPU memory/utilisation and host RAM during a generation."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import psutil

try:
    import pynvml

    pynvml.nvmlInit()
    _NVML = True
except Exception:  # noqa: BLE001 - NVML optional
    _NVML = False


@dataclass
class Peaks:
    seconds: float = 0.0
    vram_baseline_mb: float = 0.0
    vram_peak_mb: float = 0.0          # device-wide (includes desktop/other apps)
    vram_peak_delta_mb: float = 0.0    # peak minus baseline before the job
    gpu_util_avg: float = 0.0
    ram_peak_gb: float = 0.0           # system-wide used RAM
    proc_rss_peak_gb: float = 0.0      # backend process (+children) RSS
    samples: int = 0
    power_peak_w: float = 0.0
    temp_peak_c: float = 0.0
    timeline: list[tuple[float, float, float]] = field(default_factory=list)  # (t, vram_mb, ram_gb)

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d.pop("timeline", None)
        return {k: round(v, 2) if isinstance(v, float) else v for k, v in d.items()}


class ResourceMonitor:
    def __init__(self, pid: int | None = None, interval: float = 0.5):
        self.pid = pid
        self.interval = interval
        self.peaks = Peaks()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._util_sum = 0.0
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(0) if _NVML else None

    def _vram_mb(self) -> float:
        if not self._handle:
            return 0.0
        return pynvml.nvmlDeviceGetMemoryInfo(self._handle).used / 2**20

    def _proc_rss_gb(self) -> float:
        if not self.pid:
            return 0.0
        try:
            p = psutil.Process(self.pid)
            procs = [p, *p.children(recursive=True)]
            return sum(x.memory_info().rss for x in procs) / 2**30
        except psutil.Error:
            return 0.0

    def _loop(self) -> None:
        t0 = time.perf_counter()
        while not self._stop.is_set():
            vram = self._vram_mb()
            ram = psutil.virtual_memory().used / 2**30
            rss = self._proc_rss_gb()
            pk = self.peaks
            pk.vram_peak_mb = max(pk.vram_peak_mb, vram)
            pk.ram_peak_gb = max(pk.ram_peak_gb, ram)
            pk.proc_rss_peak_gb = max(pk.proc_rss_peak_gb, rss)
            if self._handle:
                self._util_sum += pynvml.nvmlDeviceGetUtilizationRates(self._handle).gpu
                try:
                    pk.power_peak_w = max(pk.power_peak_w, pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000)
                    pk.temp_peak_c = max(pk.temp_peak_c, pynvml.nvmlDeviceGetTemperature(self._handle, 0))
                except pynvml.NVMLError:
                    pass
            pk.samples += 1
            if pk.samples % 4 == 0:
                pk.timeline.append((round(time.perf_counter() - t0, 1), round(vram), round(ram, 2)))
            self._stop.wait(self.interval)

    def __enter__(self) -> "ResourceMonitor":
        self.peaks.vram_baseline_mb = self._vram_mb()
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        pk = self.peaks
        pk.seconds = time.perf_counter() - self._t0
        pk.vram_peak_delta_mb = pk.vram_peak_mb - pk.vram_baseline_mb
        pk.gpu_util_avg = self._util_sum / pk.samples if pk.samples else 0.0


def gpu_snapshot() -> dict:
    if not _NVML:
        return {"nvml": False}
    h = pynvml.nvmlDeviceGetHandleByIndex(0)
    mem = pynvml.nvmlDeviceGetMemoryInfo(h)
    return {
        "name": pynvml.nvmlDeviceGetName(h),
        "driver": pynvml.nvmlSystemGetDriverVersion(),
        "vram_total_mb": round(mem.total / 2**20),
        "vram_used_mb": round(mem.used / 2**20),
        "temp_c": pynvml.nvmlDeviceGetTemperature(h, 0),
    }
