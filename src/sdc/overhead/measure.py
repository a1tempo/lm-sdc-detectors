"""Per-detector overhead on the Raspberry Pi 5 (proposal §7.2).

Measured in a separate session from the detection runs, with temperature
logged to catch thermal throttling. Needs only the standard library, so it runs on a Pi
without PyTorch.
"""

import re
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable


def time_per_call(fn: Callable[[], object], warmup: int = 10, iterations: int = 100,
                  min_seconds: float = 0.0) -> dict:
    """Mean / p50 / p95 / min latency in seconds (time.perf_counter), after `warmup` calls.

    Runs at least `iterations` calls and keeps going until `min_seconds` have passed, so a
    very fast call still gives a power reading long enough to average. `start_s`/`end_s`
    are the time.monotonic() window of the timed calls (for PowerSampler).
    """
    for _ in range(warmup):
        fn()
    times = []
    begin, window_start = time.perf_counter(), time.monotonic()
    while len(times) < iterations or time.perf_counter() - begin < min_seconds:
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    window_end = time.monotonic()
    iterations = len(times)
    times.sort()
    return {
        "start_s": window_start, "end_s": window_end,
        "mean_s": statistics.fmean(times), "p50_s": times[len(times) // 2],
        "p95_s": times[min(len(times) - 1, int(0.95 * len(times)))], "min_s": times[0],
        "iterations": iterations,
    }


def peak_rss_bytes() -> int:
    """Peak resident memory of this process so far (ru_maxrss: KiB on Linux, bytes on macOS)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def current_rss_bytes() -> int | None:
    """Current resident memory from /proc (Linux only; None elsewhere)."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def peak_memory(fn: Callable[[], object]) -> int:
    """Peak resident memory in bytes after running fn (the process peak, not fn's alone)."""
    fn()
    return peak_rss_bytes()


def read_cpu_temp_c() -> float | None:
    """CPU temperature from /sys/class/thermal/thermal_zone0/temp (None if unavailable)."""
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except (OSError, ValueError):
        return None


def read_throttled() -> str | None:
    """`vcgencmd get_throttled` on a Pi, e.g. "throttled=0xe0006" (None elsewhere)."""
    try:
        return subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True,
                              timeout=5).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


# --- Power from the Pi 5 PMIC -------------------------------------------------------------
#
# `vcgencmd pmic_read_adc` lists the power-management chip's ADC readings, e.g.
#     VDD_CORE_A current(7)=2.10000000A
#     VDD_CORE_V volt(15)=0.82000000V
# Power is the sum over rails of volts x amps, for every rail that reports both. This is the
# SoC and memory rails, not the whole board (no USB, Ethernet or regulator losses), so it is
# lower than wall power; it is meant for comparing workloads on the same Pi.

_PMIC_LINE = re.compile(r"(\S+)_([AV])\s+(?:current|volt)\(\d+\)=([-\d.eE+]+)[AV]")


def parse_pmic(text: str) -> dict[str, float]:
    """Watts per rail from `vcgencmd pmic_read_adc` output (rails with both V and A)."""
    amps, volts = {}, {}
    for rail, kind, value in _PMIC_LINE.findall(text):
        (amps if kind == "A" else volts)[rail] = float(value)
    return {rail: amps[rail] * volts[rail] for rail in amps if rail in volts}


def read_pmic_power() -> float | None:
    """Total PMIC-rail power in watts, or None if vcgencmd/pmic_read_adc is unavailable."""
    try:
        text = subprocess.run(["vcgencmd", "pmic_read_adc"], capture_output=True, text=True,
                              timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    rails = parse_pmic(text)
    return sum(rails.values()) if rails else None


def _sample_power(reader, interval_s, queue, stop):
    """Child process: read power every interval_s and send (monotonic time, watts, temp)."""
    while not stop.is_set():
        watts = reader()
        if watts is not None:
            queue.put((time.monotonic(), watts, read_cpu_temp_c()))
        stop.wait(interval_s)


class PowerSampler:
    """Reads power every `interval_s` seconds in a separate process, into `samples`.

    A separate process, not a thread: a busy main thread (e.g. scikit-learn predicting one
    row at a time) can hold Python's GIL long enough to starve a sampling thread. Samples are
    (time.monotonic(), watts, cpu_temp_c); monotonic time is system-wide, so windows from
    time_per_call (start_s, end_s) line up with them. Use as a context manager and ask for
    mean_watts(start, end).
    """

    def __init__(self, interval_s: float = 0.1, reader: Callable[[], float | None] = read_pmic_power):
        import multiprocessing as mp

        # spawn, not fork: forking a process that already runs threads (LiteRT, BLAS) can
        # deadlock the child. `reader` must therefore be picklable (a module-level function).
        ctx = mp.get_context("spawn")
        self.interval_s = interval_s
        self.samples: list[tuple[float, float, float | None]] = []
        self._queue = ctx.Queue()
        self._stop = ctx.Event()
        self._process = ctx.Process(target=_sample_power, args=(reader, interval_s, self._queue, self._stop),
                                    daemon=True)

    def _drain(self):
        import queue

        while True:
            try:
                self.samples.append(self._queue.get_nowait())
            except queue.Empty:
                return

    def __enter__(self):
        self._process.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._process.join(timeout=10)
        self._drain()

    def window(self, start: float, end: float) -> list[float]:
        time.sleep(min(self.interval_s * 2, 1.0))     # let samples from the window arrive
        self._drain()
        return [w for t, w, _ in self.samples if start <= t <= end]

    def mean_watts(self, start: float, end: float) -> float | None:
        values = self.window(start, end)
        return statistics.fmean(values) if values else None
