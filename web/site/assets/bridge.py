"""Glue between the playground page and qsimgpu, run inside Pyodide (NumPy backend only).

Every function takes and returns JSON text, so the page never touches Python objects.
"""

from __future__ import annotations

import json
import platform
import time

import numpy as np

import qsimgpu
from qsimgpu import NumpyBackend, QasmError, QasmExportError, from_qasm2, to_qasm2, views

MAX_QUBITS = 16
FULL_PROBABILITIES_UP_TO = 10
# A program may expand to at most this many gate applications in the browser. Nested gate
# definitions can ask for billions from a few lines, and Pyodide is several times slower.
MAX_GATES = 20_000


def _fail(e: Exception) -> str:
    """Any error becomes a message for the page; nothing is allowed to escape into JavaScript."""
    known = (QasmError, QasmExportError, ValueError, KeyError, TypeError)
    text = str(e) if isinstance(e, known) else f"unexpected {type(e).__name__}: {e}"
    return json.dumps({"ok": False, "error": text})


def info() -> str:
    return json.dumps({"qsimgpu": qsimgpu.__version__, "numpy": np.__version__,
                       "python": platform.python_version(), "max_qubits": MAX_QUBITS})


def run(spec_json: str) -> str:
    """Run a circuit step by step and return the step trace (views.step_trace) plus timing."""
    spec = json.loads(spec_json)
    try:
        circuit = views.circuit_from_dict(spec["circuit"])
        if circuit.n_qubits > MAX_QUBITS:
            raise ValueError(f"the playground stops at {MAX_QUBITS} qubits")
        backend = NumpyBackend(circuit.n_qubits)
        t0 = time.perf_counter()
        trace = views.step_trace(backend, circuit,
                                 full_probabilities_up_to=FULL_PROBABILITIES_UP_TO,
                                 rng=int(spec.get("seed", 0)))
        trace["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
        return json.dumps({"ok": True, "trace": trace})
    except Exception as e:
        return _fail(e)


def export_qasm(circuit_json: str) -> str:
    try:
        circuit = views.circuit_from_dict(json.loads(circuit_json))
        return json.dumps({"ok": True, "text": to_qasm2(circuit)})
    except Exception as e:
        return _fail(e)


def import_qasm(text: str) -> str:
    try:
        circuit = from_qasm2(text, max_gates=MAX_GATES)
        if circuit.n_qubits > MAX_QUBITS:
            return json.dumps({"ok": False, "error": f"this circuit has {circuit.n_qubits} qubits; "
                               f"the playground stops at {MAX_QUBITS}"})
        return json.dumps({"ok": True, "circuit": views.circuit_to_dict(circuit)})
    except Exception as e:
        return _fail(e)
