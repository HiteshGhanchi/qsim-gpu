"""The Backend interface every simulator implements, plus helpers they share.

Pauli strings: "XIZY" names one Pauli per qubit. The LEFTMOST character is the HIGHEST
qubit index, the same order used to write bit patterns (qubit 0 is the rightmost character).
So for "XIZY": qubit 3 = X, qubit 2 = I, qubit 1 = Z, qubit 0 = Y.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    import numpy as np

    from qsimgpu.circuit import Circuit, Gate

PAULI_CHARS = frozenset("IXYZ")
MAX_MARGINAL_QUBITS = 12  # marginal distributions have 2^k entries; 12 -> 4096

# Called after every gate by Backend.run: (gate index, gate, backend).
StepCallback = Callable[[int, "Gate", "Backend"], None]


@runtime_checkable
class Backend(Protocol):
    n_qubits: int
    classical_bits: tuple[int, ...]  # bits written so far by the current/last run()

    def reset(self, basis_state: int = 0) -> None:
        """Set the state to one basis pattern (default |0...0>)."""
        ...

    def apply(self, gate: Gate) -> None:
        """Apply one unitary gate in place (no measure, reset or condition: use run)."""
        ...

    def run(self, circuit: Circuit, on_step: StepCallback | None = None,
            rng: np.random.Generator | int | None = None) -> tuple[int, ...]:
        """Apply all operations of the circuit in order, in place; return the classical bits.

        If on_step is given it is called after every operation with (index, gate, backend), so
        a caller can inspect the state between gates. `rng` (a Generator or a seed) drives
        measurements; the same seed gives the same bits on every backend. The circuit is run
        exactly as given; apply fusion beforehand only if per-gate steps are not needed.
        """
        ...

    def measure_qubit(self, qubit: int, rng: np.random.Generator) -> int:
        """Measure one qubit: draw the outcome, collapse and renormalise the state."""
        ...

    def reset_qubit(self, qubit: int, rng: np.random.Generator) -> None:
        """Put one qubit into |0> (measure, then flip if the outcome was 1)."""
        ...

    def marginal_probabilities(self, qubits: Sequence[int]) -> np.ndarray:
        """Probabilities of the 2^k outcomes of `qubits` (bit j of the index = qubits[j])."""
        ...

    def statevector(self) -> np.ndarray:
        """Host copy of all 2^n amplitudes. Only sensible for n <= ~26."""
        ...

    def probabilities(self) -> np.ndarray:
        """Host copy of |amplitude|^2 for every pattern. Same size limit."""
        ...

    def sample(self, shots: int, seed: int | None = None) -> dict[int, int]:
        """Measure `shots` times without collapsing; returns {pattern: count}."""
        ...

    def expectation_pauli(self, pauli: str, coeff: complex = 1.0) -> float:
        """Exact <psi| coeff * P |psi> for one Pauli string (real part)."""
        ...

    def expectation_hamiltonian(self, terms: list[tuple[float, str]]) -> float:
        """Exact sum of coeff * <P> over (coeff, pauli) terms. No shot noise."""
        ...

    def amplitude_norm(self) -> float:
        """sqrt(sum |a|^2); should stay 1 after every gate."""
        ...


def check_pauli(pauli: str, n_qubits: int) -> None:
    if len(pauli) != n_qubits:
        raise ValueError(f"Pauli string {pauli!r} has {len(pauli)} chars, need {n_qubits}")
    if not set(pauli) <= PAULI_CHARS:
        raise ValueError(f"Pauli string {pauli!r} may only contain I, X, Y, Z")


def pauli_masks(pauli: str, n_qubits: int) -> tuple[int, int, int]:
    """(x_mask, z_mask, n_y) for a Pauli string.

    x_mask: bit q set where qubit q has X or Y (these flip the bit).
    z_mask: bit q set where qubit q has Z or Y (these give a sign from the bit).
    n_y:    number of Y's (each contributes a factor i).
    With these, P|i> = i^n_y * (-1)^popcount(i & z_mask) * |i ^ x_mask>.
    """
    check_pauli(pauli, n_qubits)
    x_mask = z_mask = n_y = 0
    for pos, ch in enumerate(pauli):
        q = n_qubits - 1 - pos
        if ch in "XY":
            x_mask |= 1 << q
        if ch in "ZY":
            z_mask |= 1 << q
        if ch == "Y":
            n_y += 1
    return x_mask, z_mask, n_y


def check_marginal_qubits(qubits: Sequence[int], n_qubits: int) -> tuple[int, ...]:
    qs = tuple(int(q) for q in qubits)
    if not qs:
        raise ValueError("marginal_probabilities needs at least one qubit")
    if len(set(qs)) != len(qs):
        raise ValueError(f"qubits must be distinct, got {qs}")
    if any(not 0 <= q < n_qubits for q in qs):
        raise ValueError(f"qubits {qs} out of range for {n_qubits} qubits")
    if len(qs) > MAX_MARGINAL_QUBITS:
        raise ValueError(f"at most {MAX_MARGINAL_QUBITS} qubits per marginal, got {len(qs)}")
    return qs


def check_unitary_gate(gate: Gate, n_qubits: int) -> None:
    """Backend.apply only takes unitary gates with qubits in range."""
    if not gate.is_unitary:
        raise ValueError(f"{gate.name} with a measurement, reset or condition must go through "
                         "Backend.run, not apply")
    bad = [q for q in gate.qubits if q >= n_qubits]
    if bad:
        raise ValueError(f"{gate.name}: qubit(s) {bad} out of range")


def check_matrix_targets(n_qubits: int, targets: tuple[int, ...],
                         controls: tuple[int, ...] = ()) -> None:
    """Targets and controls must be distinct qubits inside the register.

    The CUDA kernels index memory from these numbers, so a bad one would write outside the state.
    """
    if not targets:
        raise ValueError("at least one target qubit is needed")
    qubits = (*targets, *controls)
    bad = [q for q in qubits if not 0 <= q < n_qubits]
    if bad:
        raise ValueError(f"qubit(s) {bad} out of range for {n_qubits} qubits")
    if len(set(qubits)) != len(qubits):
        raise ValueError("targets and controls must be different qubits, "
                         f"got {targets} and {controls}")


def check_basis_state(basis_state: int, n_qubits: int) -> None:
    if not 0 <= basis_state < (1 << n_qubits):
        raise ValueError(f"basis state {basis_state} out of range for {n_qubits} qubits")
