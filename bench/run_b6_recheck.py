"""B6 re-check: why was complex128 3.6-3.9x slower than complex64 at 20-24 qubits on the T4?

The first T4 run (bench/results/tesla-t4/b6_precision.json) timed only the H gate, once per size,
always complex64 first. Twice the bytes should mean about 2x the time, and 26 qubits gave 2.0x,
but 20-24 qubits gave 3.6-3.9x while the power-cap flag was set. This script separates the
possible causes:

* bytes vs arithmetic: a plain copy and the X gate (no arithmetic) next to Rz (one complex multiply
  per amplitude) and H (a 2x2 complex matrix per pair). If only the arithmetic-heavy gates lose,
  complex128 is limited by the GPU's double-precision units, not by memory.
* clocks: one long-running `nvidia-smi -lms 100` process is read in a background thread, and
  every timing records the clocks, power and throttle reasons sampled while it ran (or the nearest
  sample).
  Each timing does enough passes (more at small n) to last several sample periods, which also keeps
  Python launch overhead small next to the GPU work. All raw samples are saved.
* order effects: several rounds, alternating which dtype runs first.

    python -m bench.run_b6_recheck                     # 16 GB GPU defaults (20,22,24,26 qubits)
    python -m bench.run_b6_recheck --qubits 20,22,24   # 4 GB laptop
"""

from __future__ import annotations

import argparse
import datetime as dt
import statistics
import subprocess
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from bench.run_env import save_result, time_gpu

DTYPES = {"complex64": np.complex64, "complex128": np.complex128}
OPS = ("copy", "x", "rz", "h", "h_target0")

# Bits of nvidia-smi's clocks_event_reasons.active (NVML clocks event reasons).
REASON_BITS = {
    0x1: "gpu_idle", 0x2: "applications_clocks_setting", 0x4: "sw_power_cap",
    0x8: "hw_slowdown", 0x10: "sync_boost", 0x20: "sw_thermal_slowdown",
    0x40: "hw_thermal_slowdown", 0x80: "hw_power_brake_slowdown", 0x100: "display_clock_setting",
}
_QUERY = ("timestamp,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,"
          "clocks_event_reasons.active")
_SAMPLE_KEYS = ["sm_mhz", "mem_mhz", "power_w", "power_limit_w", "temp_c"]


def pass_bytes(n: int, itemsize: int) -> int:
    """Bytes one full pass moves: every amplitude read once and written once."""
    return 2 * itemsize * (1 << n)


def gbps(nbytes: int, ms: float) -> float:
    return nbytes / ms / 1e6


def passes_per_timing(n: int) -> int:
    """At least 3 passes, and about 2^27 amplitudes per timed call at small n."""
    return max(3, 1 << max(0, 27 - n))


def parse_timestamp(text: str) -> float | None:
    """nvidia-smi's '2026/12/03 10:11:12.345' (local time) -> unix seconds."""
    try:
        return dt.datetime.strptime(text.strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
    except ValueError:
        return None


def reason_names(bits: int) -> list[str]:
    return [name for bit, name in REASON_BITS.items() if bits & bit]


def parse_sample(line: str) -> dict[str, float | int | None] | None:
    """'<timestamp>, sm, mem, power, limit, temp, 0x..reasons' -> dict, or None if unreadable.

    The timestamp is nvidia-smi's local-time string or plain unix seconds.
    """
    parts = [p.strip() for p in line.split(",")]
    if len(parts) != 7:
        return None
    try:
        t: float | None = float(parts[0])
    except ValueError:
        t = parse_timestamp(parts[0])
    if t is None:
        return None
    try:
        reasons: int | None = int(parts[6], 16)
    except ValueError:  # "[N/A]" / "[Not Supported]"
        reasons = None
    # Some GPUs report a field as "[N/A]" (laptops: power.limit); keep the sample, field = None.
    values: list[float | None] = []
    for p in parts[1:6]:
        try:
            values.append(float(p))
        except ValueError:
            values.append(None)
    return {"t": t, **dict(zip(_SAMPLE_KEYS, values, strict=True)), "reasons": reasons}


def summarise_window(samples: list[dict[str, Any]], t0: float, t1: float) -> dict[str, Any]:
    """Clock/power/throttle summary of the samples taken between t0 and t1 (unix seconds)."""
    inside = [s for s in samples if t0 <= s["t"] <= t1]
    out: dict[str, Any] = {"n_samples": len(inside)}
    if not inside:
        if not samples:
            return out
        # Timings of a few ms usually fall between two samples: use the closest one instead.
        mid = (t0 + t1) / 2
        nearest = min(samples, key=lambda s: abs(s["t"] - mid))
        out["nearest_sample_offset_s"] = round(nearest["t"] - mid, 3)
        inside = [nearest]

    def known(key: str) -> list[float]:
        return [s[key] for s in inside if s[key] is not None]

    for key in ("sm_mhz", "mem_mhz"):
        out[f"{key}_min"] = min(known(key), default=None)
        out[f"{key}_max"] = max(known(key), default=None)
    out["power_w_max"] = max(known("power_w"), default=None)
    out["power_limit_w"] = inside[-1]["power_limit_w"]
    out["temp_c_max"] = max(known("temp_c"), default=None)
    bits = 0
    for s in inside:
        bits |= s["reasons"] or 0
    out["reasons_seen"] = reason_names(bits)
    return out


class Sampler:
    """Reads one long-running `nvidia-smi -lms` process in a background thread."""

    def __init__(self, period_ms: int = 100) -> None:
        self.period_ms = period_ms
        self.error: str | None = None
        self._samples: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._thread = threading.Thread(target=self._loop, daemon=True)

    @property
    def samples(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._samples)

    def _loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            sample = parse_sample(line)
            if sample is not None:  # first GPU only: one line per GPU per period
                with self._lock:
                    self._samples.append(sample)

    def __enter__(self) -> Sampler:
        try:
            self._proc = subprocess.Popen(
                ["nvidia-smi", "-i", "0", f"--query-gpu={_QUERY}", "--format=csv,noheader,nounits",
                 f"-lms={self.period_ms}"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True)
        except OSError as exc:
            self.error = f"nvidia-smi could not start: {exc}"
            return self
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        if self._proc is None:
            return
        self._proc.terminate()
        try:
            _, err = self._proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            err = ""
        self._thread.join(timeout=10)
        if not self._samples and self.error is None:
            self.error = f"nvidia-smi gave no readable samples: {err.strip()[:300]}"


Peek = Callable[[], tuple[Any, Any]]


def operations(n: int, dt: type, passes: int | None = None
               ) -> tuple[Callable[[], None], dict[str, Callable[[], None]], Peek]:
    """(cleanup, {label: one timed call}, peek) for one size and dtype.

    Each call does `passes` (default passes_per_timing(n)) full passes over the state. `peek()`
    returns host copies of the state and of the copy target, for tests at small n.
    """
    import cupy as cp

    from qsimgpu import gates
    from qsimgpu.backends.cuda_backend import CudaBackend
    from qsimgpu.circuit import Gate

    b = CudaBackend(n, dt)
    src = cp.ones(1 << n, dtype=dt)
    dst = cp.empty_like(src)
    h = gates.base_matrix("h")
    mid = n // 2
    x_gate, rz_gate = Gate("x", (mid,)), Gate("rz", (mid,), params=(0.3,))

    k = passes if passes is not None else passes_per_timing(n)

    def repeat(f: Callable[[], object]) -> Callable[[], None]:
        def call() -> None:
            for _ in range(k):
                f()
        return call

    ops = {
        "copy": repeat(lambda: cp.copyto(dst, src)),
        "x": repeat(lambda: b.apply(x_gate)),
        "rz": repeat(lambda: b.apply(rz_gate)),
        "h": repeat(lambda: b.apply_1q_matrix(h, mid)),  # what b6_precision timed
        "h_target0": repeat(lambda: b.apply_1q_matrix(h, 0)),
    }

    def peek() -> tuple[Any, Any]:
        return b.statevector(), dst.get()

    def cleanup() -> None:
        nonlocal b, src, dst
        del b, src, dst
        cp.get_default_memory_pool().free_all_blocks()

    return cleanup, ops, peek


def warm_up(seconds: float) -> None:
    """Keep the GPU busy so the first timing does not run at idle clocks."""
    import cupy as cp

    a = cp.ones(1 << 24, dtype=cp.complex64)
    end = time.time() + seconds
    while time.time() < end:
        for _ in range(20):
            a *= 1.0
        cp.cuda.Device().synchronize()
    del a
    cp.get_default_memory_pool().free_all_blocks()


def summarise(rows: list[dict[str, Any]], sizes: list[int]) -> list[dict[str, Any]]:
    """Median over rounds per (n, op, dtype), GB/s at that median, and the c128/c64 ratio."""
    summary: list[dict[str, Any]] = []
    for n in sizes:
        for op in OPS:
            entry: dict[str, Any] = {"n": n, "op": op}
            for name, dtype in DTYPES.items():
                times = [x["ms_per_pass"] for x in rows
                         if x["n"] == n and x["op"] == op and x["dtype"] == name]
                if not times:
                    break
                med = statistics.median(times)
                entry[f"{name}_ms_median"] = med
                entry[f"{name}_round_medians_range_ms"] = [min(times), max(times)]
                entry[f"{name}_GBps"] = gbps(pass_bytes(n, np.dtype(dtype).itemsize), med)
            else:
                entry["ratio_128_over_64"] = (entry["complex128_ms_median"]
                                              / entry["complex64_ms_median"])
                summary.append(entry)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qubits", default="20,22,24,26")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--warmup-seconds", type=float, default=10.0)
    args = ap.parse_args()
    sizes = [int(x) for x in args.qubits.split(",")]

    rows: list[dict[str, Any]] = []
    with Sampler() as sampler:
        warm_up(args.warmup_seconds)
        for r in range(args.rounds):
            order = list(DTYPES) if r % 2 == 0 else list(reversed(DTYPES))
            for n in sizes:
                for name in order:
                    dtype = DTYPES[name]
                    cleanup, ops, _peek = operations(n, dtype)
                    for op, fn in ops.items():
                        t0 = time.time()
                        t = time_gpu(fn, repeats=args.repeats)
                        t1 = time.time()
                        k = passes_per_timing(n)
                        ms = t["median_ms"] / k
                        rows.append({
                            "round": r, "n": n, "dtype": name, "op": op, "passes": k,
                            "ms_per_pass": ms, "min_ms_per_pass": t["min_ms"] / k,
                            "max_ms_per_pass": t["max_ms"] / k,
                            "GBps": gbps(pass_bytes(n, np.dtype(dtype).itemsize), ms),
                            "gpu_during": summarise_window(sampler.samples, t0, t1)})
                    cleanup()
            print(f"round {r + 1}/{args.rounds} done", flush=True)
        whole_run = summarise_window(sampler.samples, 0.0, time.time())

    summary = summarise(rows, sizes)
    for e in summary:
        print(f"n={e['n']:2d} {e['op']:10s} "
              f"c64 {e['complex64_ms_median']:8.3f} ms ({e['complex64_GBps']:6.1f} GB/s)  "
              f"c128 {e['complex128_ms_median']:8.3f} ms ({e['complex128_GBps']:6.1f} GB/s)  "
              f"ratio {e['ratio_128_over_64']:.2f}")
    if sampler.error:
        print(f"WARNING: no clock data: {sampler.error}")
    print("GPU during the whole run:", whole_run)

    path = save_result("b6_recheck", {
        "settings": {"qubits": sizes, "rounds": args.rounds, "repeats": args.repeats,
                     "passes_per_timing": {n: passes_per_timing(n) for n in sizes},
                     "warmup_seconds": args.warmup_seconds,
                     "target": "n // 2 (h_target0: qubit 0)", "sample_period_ms": 100},
        "summary": summary, "gpu_during_run": whole_run, "sampler_error": sampler.error,
        "rows": rows, "gpu_samples": sampler.samples})
    print(f"saved {path}")


if __name__ == "__main__":
    main()
