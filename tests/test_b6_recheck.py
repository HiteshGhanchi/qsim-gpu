"""Helpers of bench/run_b6_recheck.py: byte counts and the nvidia-smi sample summary."""

from __future__ import annotations

import numpy as np
import pytest

from bench import run_b6_recheck as rc


def test_full_pass_bytes_counts_one_read_and_one_write() -> None:
    # 20 qubits complex64: 2^20 amplitudes * 8 bytes, read once and written once.
    assert rc.pass_bytes(20, 8) == 2 * 8 * (1 << 20)
    assert rc.pass_bytes(20, 16) == 2 * rc.pass_bytes(20, 8)


def test_gbps_from_bytes_and_milliseconds() -> None:
    assert rc.gbps(2_000_000_000, 10.0) == pytest.approx(200.0)


def test_parse_sample_line() -> None:
    line = "1733212800.25, 1590, 5000, 68.12, 70.00, 61, 0x0000000000000004"
    s = rc.parse_sample(line)
    assert s == {"t": 1733212800.25, "sm_mhz": 1590.0, "mem_mhz": 5000.0, "power_w": 68.12,
                 "power_limit_w": 70.0, "temp_c": 61.0, "reasons": 0x4}


def test_parse_sample_keeps_samples_with_unavailable_fields() -> None:
    s = rc.parse_sample("1.0, 1500, 5485, 30.1, [N/A], 58, 0x0000000000000000")
    assert s is not None and s["power_limit_w"] is None and s["sm_mhz"] == 1500.0
    w = rc.summarise_window([s], 0.0, 2.0)
    assert w["power_limit_w"] is None and w["sm_mhz_max"] == 1500.0


def test_parse_sample_rejects_unreadable_lines() -> None:
    assert rc.parse_sample("[N/A], 1590") is None
    assert rc.parse_sample("") is None


def test_summarise_window_keeps_only_samples_inside_it() -> None:
    samples = [
        {"t": 0.5, "sm_mhz": 300.0, "mem_mhz": 405.0, "power_w": 10.0, "power_limit_w": 70.0,
         "temp_c": 40.0, "reasons": 0x1},
        {"t": 1.0, "sm_mhz": 1590.0, "mem_mhz": 5000.0, "power_w": 60.0, "power_limit_w": 70.0,
         "temp_c": 60.0, "reasons": 0x0},
        {"t": 1.5, "sm_mhz": 1200.0, "mem_mhz": 5000.0, "power_w": 70.0, "power_limit_w": 70.0,
         "temp_c": 62.0, "reasons": 0x4},
        {"t": 3.0, "sm_mhz": 300.0, "mem_mhz": 405.0, "power_w": 10.0, "power_limit_w": 70.0,
         "temp_c": 50.0, "reasons": 0x1},
    ]
    w = rc.summarise_window(samples, 0.9, 2.0)
    assert w["n_samples"] == 2
    assert w["sm_mhz_min"] == 1200.0 and w["sm_mhz_max"] == 1590.0
    assert w["power_w_max"] == 70.0
    assert w["reasons_seen"] == ["sw_power_cap"]


def test_summarise_empty_window() -> None:
    assert rc.summarise_window([], 0.0, 1.0) == {"n_samples": 0}


def test_short_window_falls_back_to_the_nearest_sample() -> None:
    far = {"t": 0.0, "sm_mhz": 300.0, "mem_mhz": 405.0, "power_w": 10.0, "power_limit_w": None,
           "temp_c": 40.0, "reasons": 0x1}
    near = {**far, "t": 5.2, "sm_mhz": 1500.0, "reasons": 0x0}
    w = rc.summarise_window([far, near], 5.0, 5.01)
    assert w["n_samples"] == 0 and w["sm_mhz_max"] == 1500.0
    assert w["nearest_sample_offset_s"] == pytest.approx(0.195)


def test_reason_names_decode_bits() -> None:
    assert rc.reason_names(0x4 | 0x20) == ["sw_power_cap", "sw_thermal_slowdown"]
    assert rc.reason_names(0) == []


def test_parse_nvidia_smi_timestamp_and_unsupported_reasons() -> None:
    s = rc.parse_sample("2026/12/03 13:20:00.711, 1500, 5485, 14.23, [N/A], 56, [Not Supported]")
    assert s is not None and s["reasons"] is None and s["power_w"] == 14.23
    assert s["t"] == rc.parse_timestamp("2026/12/03 13:20:00.711")
    assert rc.summarise_window([s], 0.0, 2e9)["reasons_seen"] == []


def test_passes_per_timing_grows_at_small_sizes() -> None:
    assert rc.passes_per_timing(20) == 128
    assert rc.passes_per_timing(26) == 3
    assert rc.passes_per_timing(30) == 3


def test_summarise_takes_medians_over_rounds_and_ratios() -> None:
    rows = [{"n": 20, "op": op, "dtype": name, "ms_per_pass": ms}
            for op in rc.OPS
            for name, times in (("complex64", [1.0, 3.0, 2.0]), ("complex128", [4.0, 5.0, 6.0]))
            for ms in times]
    summary = rc.summarise(rows, [20])
    assert [e["op"] for e in summary] == list(rc.OPS)
    e = summary[0]
    assert e["complex64_ms_median"] == 2.0 and e["complex128_ms_median"] == 5.0
    assert e["ratio_128_over_64"] == pytest.approx(2.5)
    assert e["complex64_round_medians_range_ms"] == [1.0, 3.0]
    assert e["complex128_GBps"] == pytest.approx(rc.gbps(rc.pass_bytes(20, 16), 5.0))


def test_summarise_skips_missing_sizes() -> None:
    assert rc.summarise([], [20]) == []


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_each_timed_operation_does_what_its_label_says(dtype: type) -> None:
    import cupy as cp

    from qsimgpu import gates

    n = 12
    mid = n // 2  # the qubit operations() targets
    state_bytes = (1 << n) * np.dtype(dtype).itemsize
    pool = cp.get_default_memory_pool()
    before = pool.used_bytes()  # other tests (or CuPy itself) may hold small blocks
    cleanup, ops, peek = rc.operations(n, dtype, passes=1)
    assert pool.used_bytes() - before >= 3 * state_bytes  # state, copy source, copy target
    ops["copy"]()
    psi, dst = peek()
    assert np.all(dst == 1)
    assert psi[0] == 1 and np.count_nonzero(psi) == 1  # copy left the state alone
    ops["x"]()
    assert peek()[0][1 << mid] == pytest.approx(1.0)
    ops["x"]()
    ops["rz"]()  # |0>: phase e^{-0.15i}
    assert peek()[0][0] == pytest.approx(np.exp(-0.15j), abs=1e-6)
    ops["h"]()
    ref = gates.base_matrix("h")[:, 0] * np.exp(-0.15j)
    assert peek()[0][[0, 1 << mid]] == pytest.approx(ref, abs=1e-6)
    ops["h_target0"]()
    assert abs(peek()[0][1]) == pytest.approx(0.5, abs=1e-6)
    cleanup()
    # The three state-sized buffers are gone. A small block CuPy keeps (1 KiB was seen with
    # Kaggle's preinstalled CuPy) is tolerated; it is far smaller than one state.
    assert pool.used_bytes() - before < state_bytes
