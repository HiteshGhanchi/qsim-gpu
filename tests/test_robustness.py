"""Malformed or hostile input must raise ordinary errors: no crash, no hang, no memory damage.

These tests came from a review of the OpenQASM parser, the circuit IR, fusion, the VQE loader and
the CUDA matrix entry points. Each one failed before its fix.
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pytest

from qsimgpu import views
from qsimgpu.algorithms import vqe
from qsimgpu.backends import NumpyBackend
from qsimgpu.backends.base import check_matrix_targets
from qsimgpu.circuit import Circuit, Gate
from qsimgpu.passes.fusion import fuse
from qsimgpu.qasm import QasmError, from_qasm2, to_qasm2

HEADER = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n'


# --- OpenQASM parser ---------------------------------------------------------------------

def test_redefining_a_gate_is_an_error() -> None:
    with pytest.raises(QasmError, match="already defined"):
        from_qasm2(HEADER + "qreg q[1];\ngate h a { h a; }\nh q[0];\n")
    with pytest.raises(QasmError, match="already defined"):
        from_qasm2(HEADER + "qreg q[1];\ngate g a { h a; }\ngate g a { x a; }\ng q[0];\n")


def test_a_gate_cannot_call_itself() -> None:
    with pytest.raises(QasmError, match="not defined"):
        from_qasm2(HEADER + "qreg q[1];\ngate g a { g a; }\ng q[0];\n")


@pytest.mark.parametrize("expr", [
    "(-8)^(1/3)",   # a complex number in Python
    "2^10000",      # float overflow
    "10^400",
    "sqrt(-1)",     # math domain error
    "ln(0)",
    "exp(1000)",
    "1e308*10",     # infinity
    "0^(-1)",       # division by zero in a power
])
def test_bad_expressions_raise_qasm_error_with_a_position(expr: str) -> None:
    with pytest.raises(QasmError) as info:
        from_qasm2(HEADER + f"qreg q[1];\nrx({expr}) q[0];\n")
    assert info.value.line == 4


def test_bad_expression_inside_a_gate_definition_is_a_qasm_error() -> None:
    src = HEADER + "qreg q[1];\ngate g(t) a { rx(2^t) a; }\ng(10000) q[0];\n"
    with pytest.raises(QasmError):
        from_qasm2(src)


@pytest.mark.parametrize("src", [
    "qreg q[1];\ngate g a { barrier a",          # no ';' and no '}': the end of the input
    "qreg q[1];\ngate g a { barrier a;",         # no closing brace
    "qreg q[1];\ngate g a { barrier",
])
def test_unterminated_gate_body_is_a_qasm_error(src: str) -> None:
    with pytest.raises(QasmError):
        from_qasm2(HEADER + src)


def _nested(depth: int, body: str) -> str:
    src = HEADER + f"qreg q[1];\ngate g0 a {{ {body} }}\n"
    for i in range(1, depth + 1):
        src += f"gate g{i} a {{ g{i - 1} a; g{i - 1} a; }}\n"
    return src + f"g{depth} q[0];\n"


def test_nested_definitions_hit_the_gate_limit_quickly() -> None:
    t0 = time.perf_counter()
    with pytest.raises(QasmError, match="more than"):
        from_qasm2(_nested(40, "h a;"), max_gates=5_000)
    assert time.perf_counter() - t0 < 2.0


def test_nested_definitions_with_no_gates_are_limited_too() -> None:
    # An empty body emits no gates, but 2^40 calls would still never finish.
    t0 = time.perf_counter()
    with pytest.raises(QasmError, match="more than"):
        from_qasm2(_nested(40, "barrier a;"), max_gates=5_000)
    assert time.perf_counter() - t0 < 2.0


def test_the_default_limit_still_allows_ordinary_circuits() -> None:
    assert len(from_qasm2(_nested(10, "h a;")).gates) == 2 ** 10


def test_very_deep_nesting_is_a_qasm_error_not_a_recursion_error() -> None:
    with pytest.raises(QasmError):
        from_qasm2(HEADER + "qreg q[1];\nrx(" + "(" * 5000 + "1" + ")" * 5000 + ") q[0];\n")


# --- the playground bridge never lets an exception escape --------------------------------

def _bridge() -> Any:
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "web" / "site" / "assets" / "bridge.py"
    spec = importlib.util.spec_from_file_location("bridge_under_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("src", [
    HEADER + "qreg q[1];\nrx((-8)^(1/3)) q[0];\n",
    HEADER + "qreg q[1];\ngate h a { h a; }\nh q[0];\n",
    HEADER + "qreg q[1];\ngate g a { barrier a",
    HEADER + "qreg q[1];\nrx(2^10000) q[0];\n",
    "not qasm at all",
])
def test_bridge_import_returns_an_error_message_for_bad_qasm(src: str) -> None:
    out = json.loads(_bridge().import_qasm(src))
    assert out["ok"] is False and out["error"]


def test_bridge_import_limits_expansion_for_the_browser() -> None:
    t0 = time.perf_counter()
    out = json.loads(_bridge().import_qasm(_nested(40, "h a;")))
    assert out["ok"] is False and "more than" in out["error"]
    assert time.perf_counter() - t0 < 3.0


@pytest.mark.parametrize("fn", ["run", "export_qasm"])
def test_bridge_run_and_export_return_errors_for_garbage_circuits(fn: str) -> None:
    bridge = _bridge()
    garbage = {"n_qubits": 2, "gates": [{"name": "rx", "targets": [0], "params": [float("nan")]}]}
    arg = json.dumps({"circuit": garbage}) if fn == "run" else json.dumps(garbage)
    out = json.loads(getattr(bridge, fn)(arg))
    assert out["ok"] is False and out["error"]


# --- circuit IR ----------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_gate_parameters_must_be_finite(bad: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        Gate("rx", (0,), params=(bad,))
    with pytest.raises(ValueError, match="finite"):
        Circuit(1).rz(bad, 0)


def test_measure_rejects_negative_classical_bits() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        Gate("measure", (0,), clbits=(-1,))
    with pytest.raises(ValueError, match="non-negative"):
        Circuit(1, n_clbits=2).measure(0, -1)


def _two_register_circuit() -> Circuit:
    src = (HEADER + "qreg q[2];\ncreg alpha[1];\ncreg beta[1];\nh q[0];\n"
           "measure q[0] -> alpha[0];\nmeasure q[1] -> beta[0];\nif(beta==1) x q[0];\n")
    return from_qasm2(src)


def test_fuse_keeps_classical_register_names() -> None:
    c = _two_register_circuit()
    assert fuse(c, 2).cregs == c.cregs
    exported = to_qasm2(fuse(c, 2))
    assert "creg alpha[1];" in exported and "creg beta[1];" in exported
    assert "if(beta==1)" in exported


def test_dict_round_trip_keeps_classical_register_names() -> None:
    c = _two_register_circuit()
    back = views.circuit_from_dict(json.loads(json.dumps(views.circuit_to_dict(c))))
    assert back.cregs == c.cregs
    assert to_qasm2(back) == to_qasm2(c)


def test_dict_without_register_names_still_loads() -> None:
    d = views.circuit_to_dict(Circuit(1, n_clbits=1).measure(0, 0))
    d.pop("cregs", None)  # circuits written before register names were stored
    assert views.circuit_from_dict(d).n_clbits == 1


def test_bad_register_names_in_a_dict_are_an_error() -> None:
    d = views.circuit_to_dict(Circuit(1, n_clbits=1).measure(0, 0))
    d["cregs"] = {"c": [0, 7]}
    with pytest.raises(ValueError):
        views.circuit_from_dict(d)


# --- backend matrix entry points: validated before anything touches memory -----------------

@pytest.mark.parametrize("targets, controls", [
    ((5,), ()), ((-1,), ()), ((0, 0), ()), ((0,), (0,)), ((0,), (1, 1)), ((0,), (9,)), ((), ()),
])
def test_matrix_targets_are_checked(targets: tuple[int, ...], controls: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        check_matrix_targets(3, targets, controls)


def test_valid_matrix_targets_pass() -> None:
    check_matrix_targets(3, (0, 2), (1,))


def test_numpy_apply_matrix_rejects_bad_targets() -> None:
    b = NumpyBackend(2)
    with pytest.raises(ValueError):
        b.apply_matrix(np.eye(2, dtype=complex), (7,))


# --- VQE -----------------------------------------------------------------------------------

def test_bundled_hamiltonian_files_load_from_the_package() -> None:
    assert len(vqe.load_h2_data()) == 45
    lih = vqe.load_hamiltonians(vqe.bundled_data_file("lih_hamiltonians.json"))
    assert (lih.molecule, lih.n_qubits) == ("LiH", 6)


def test_the_optimiser_reports_whether_it_converged() -> None:
    def energy(t: Any) -> float:
        return float((t[0] - 1.0) ** 2)
    *_, converged = vqe.minimise(energy, np.array([3.0]), maxiter=500)
    assert converged is True
    *_, converged = vqe.minimise(energy, np.array([3.0]), maxiter=1)
    assert converged is False


def test_h2_scan_converges_everywhere() -> None:
    scan = vqe.run_scan(NumpyBackend, stage="4q", points=vqe.load_h2_data()[:3])
    assert scan.all_converged
    assert all(p.converged for p in scan.points)
