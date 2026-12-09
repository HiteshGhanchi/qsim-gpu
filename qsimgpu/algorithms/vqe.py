"""VQE for small molecules (H2, LiH, ...) from precomputed qubit Hamiltonians.

The variational quantum eigensolver: a parameterised circuit prepares a trial state, the
simulator returns its exact energy <psi(theta)|H|psi(theta)>, and a classical optimiser
(SciPy) adjusts theta to minimise it. The lowest energy reached approximates the ground state.

Two stages:
- 2 qubits: the symmetry-reduced Hamiltonian with a small Ry/CX ansatz (plumbing check).
- 4 qubits: the Jordan-Wigner Hamiltonian with a UCCSD ansatz: start from the Hartree-Fock
  state |0011> (spin orbitals 0 and 1 occupied), then apply exp(theta * (T - T^dagger)) for two
  single excitations (0->2, 1->3) and one double excitation (0,1 -> 2,3).

General molecules (any number of spin orbitals / electrons, e.g. LiH in an active space) use the
same UCCSD construction: all spin-conserving singles and doubles from the Hartree-Fock reference
(qsimgpu.algorithms.fermion builds their Jordan-Wigner Pauli form symbolically), one Trotter step.
Hamiltonians are read from JSON files written offline by scripts/gen_hamiltonians.py; the H2 file
in the older format (data/h2_hamiltonians.json) is still read as it is.

Each exp(i*phi*P) becomes a basis change, a CX ladder, one Rz, and the undo. No chemistry library
is needed at run time.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from qsimgpu.algorithms import fermion
from qsimgpu.backends.base import Backend
from qsimgpu.circuit import Circuit


def bundled_data_file(name: str) -> Path:
    """Path of a Hamiltonian file that ships with qsimgpu ("h2_hamiltonians.json", ...).

    In an installed package the files live in `qsimgpu/data/`; in a source checkout they are in
    the top-level `data/` folder.
    """
    try:
        from importlib.resources import files
        path = Path(str(files("qsimgpu.data").joinpath(name)))
        if path.is_file():
            return path
    except ModuleNotFoundError:
        pass
    return Path(__file__).resolve().parents[2] / "data" / name


DATA_FILE = bundled_data_file("h2_hamiltonians.json")
Terms = list[tuple[float, str]]

_P1 = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


# --- data and exact reference -------------------------------------------------------

def load_h2_data(path: Path = DATA_FILE) -> list[dict[str, Any]]:
    """Points of data/h2_hamiltonians.json, with terms as (coeff, pauli) tuples."""
    points: list[dict[str, Any]] = json.loads(path.read_text())["points"]
    for p in points:
        p["terms_4q"] = [(float(c), str(s)) for c, s in p["terms_4q"]]
        p["terms_2q"] = [(float(c), str(s)) for c, s in p["terms_2q"]]
    return points


def pauli_matrix(pauli: str) -> NDArray[np.complex128]:
    """Dense matrix of a Pauli string (leftmost char = highest qubit = first Kronecker factor)."""
    m = np.array([[1.0 + 0j]])
    for ch in pauli:
        m = np.kron(m, _P1[ch])
    return m


def hamiltonian_matrix(terms: Terms) -> NDArray[np.complex128]:
    n = len(terms[0][1])
    h = np.zeros((2**n, 2**n), dtype=complex)
    for c, p in terms:
        h += c * pauli_matrix(p)
    return h


def exact_ground_energy(terms: Terms, n_electrons: int | None = None) -> float:
    """Lowest eigenvalue, optionally only among basis states with n_electrons ones (JW)."""
    if n_electrons is not None:
        return fermion.sector_ground_energy(terms, n_electrons)
    return float(np.linalg.eigvalsh(hamiltonian_matrix(terms)).min())


# --- general Hamiltonian files ---------------------------------------------------------------

@dataclass
class MoleculeData:
    """A set of qubit Hamiltonians for one molecule over a grid of bond lengths."""

    molecule: str
    n_qubits: int
    n_electrons: int
    points: list[dict[str, Any]]  # each: bond_length_angstrom, terms, hf_energy, reference energies
    meta: dict[str, Any] = field(default_factory=dict)


def load_hamiltonians(path: Path) -> MoleculeData:
    """Read a Hamiltonian file in the general format (format "qsimgpu-hamiltonians", version 1),
    or the older H2 file, which becomes the same structure with its 4-qubit terms."""
    raw = json.loads(Path(path).read_text())
    if raw.get("format") != "qsimgpu-hamiltonians":  # the original H2 file
        points = [dict(p, terms=[(float(c), str(s)) for c, s in p["terms_4q"]])
                  for p in raw["points"]]
        return MoleculeData("H2", 4, 2, points, {k: v for k, v in raw.items() if k != "points"})
    if raw.get("version") != 1:
        raise ValueError(f"unsupported Hamiltonian file version {raw.get('version')}")
    points = [dict(p, terms=[(float(c), str(s)) for c, s in p["terms"]]) for p in raw["points"]]
    return MoleculeData(raw["molecule"], raw["n_qubits"], raw["n_electrons"], points,
                        {k: v for k, v in raw.items() if k != "points"})


# --- building blocks -----------------------------------------------------------------

def add_pauli_rotation(c: Circuit, pauli: str, phi: float) -> None:
    """Append exp(i * phi * P) for a Pauli string P (leftmost char = highest qubit).

    Rotate each X/Y qubit into the Z basis, gather the parity onto the lowest active qubit
    with a CX ladder, apply Rz(-2*phi) there (exp(i*phi*Z) = Rz(-2*phi)), then undo.
    """
    n = len(pauli)
    active = [n - 1 - pos for pos, ch in enumerate(pauli) if ch != "I"]
    if not active:
        return  # identity: only a global phase
    active.sort()
    for q in active:
        ch = pauli[n - 1 - q]
        if ch == "X":
            c.h(q)
        elif ch == "Y":
            c.rx(math.pi / 2, q)
    for a, b in zip(active[::-1], active[-2::-1], strict=False):
        c.cx(a, b)
    c.rz(-2 * phi, active[0])
    for a, b in reversed(list(zip(active[::-1], active[-2::-1], strict=False))):
        c.cx(a, b)
    for q in active:
        ch = pauli[n - 1 - q]
        if ch == "X":
            c.h(q)
        elif ch == "Y":
            c.rx(-math.pi / 2, q)


@cache
def uccsd_generators(n_qubits: int = 4, n_electrons: int = 2
                     ) -> tuple[tuple[tuple[float, str], ...], ...]:
    """Pauli form of every UCCSD excitation generator T - T^dagger.

    Each generator G is anti-Hermitian, so G = i * sum g_P P with real g_P. Returned as
    ((g_P, P), ...) per excitation, singles first, in fermion.uccsd_excitations order. For H2
    (4, 2): single 0->2, single 1->3, double 01->23.
    """
    return tuple(tuple(fermion.excitation_generator(e, n_qubits))
                 for e in fermion.uccsd_excitations(n_qubits, n_electrons))


# --- ansatz circuits -------------------------------------------------------------------

HF_STATE_4Q = 0b0011  # spin orbitals 0 (alpha) and 1 (beta) occupied


def uccsd_circuit(theta: Sequence[float], n_qubits: int = 4, n_electrons: int = 2) -> Circuit:
    """HF state, then exp(theta_k * G_k) for every UCCSD excitation (one Trotter step)."""
    c = Circuit(n_qubits)
    for q in range(n_electrons):
        c.x(q)
    for t, gen in zip(theta, uccsd_generators(n_qubits, n_electrons), strict=True):
        for g, p in gen:
            add_pauli_rotation(c, p, t * g)
    return c


def n_uccsd_parameters(n_qubits: int, n_electrons: int) -> int:
    return len(fermion.uccsd_excitations(n_qubits, n_electrons))


def two_qubit_ansatz(theta: Sequence[float]) -> Circuit:
    """Ry layer, CX, Ry layer: reaches any real 2-qubit state (used with the reduced H)."""
    t0, t1, t2, t3 = theta
    return Circuit(2).ry(t0, 0).ry(t1, 1).cx(0, 1).ry(t2, 0).ry(t3, 1)


# --- the optimisation loop ---------------------------------------------------------------

@dataclass
class VQEPoint:
    bond_length: float
    energy: float
    exact: float
    fci: float
    hf: float
    theta: list[float]
    evaluations: int
    iterations: int = 0
    seconds: float = 0.0
    converged: bool = True  # the optimiser said it met its tolerances

    @property
    def error(self) -> float:
        return self.energy - self.exact


@dataclass
class VQEScan:
    stage: str
    points: list[VQEPoint] = field(default_factory=list)

    @property
    def all_converged(self) -> bool:
        return all(p.converged for p in self.points)


Ansatz = Callable[[Sequence[float]], Circuit]


def energy_function(backend: Backend, terms: Terms,
                    ansatz: Ansatz) -> Callable[[NDArray[Any]], float]:
    def energy(theta: NDArray[Any]) -> float:
        backend.reset()
        backend.run(ansatz([float(t) for t in theta]))
        return backend.expectation_hamiltonian(terms)
    return energy


def minimise(energy: Callable[[NDArray[Any]], float], theta0: NDArray[Any],
             fd_step: float = 1e-5,
             maxiter: int = 500) -> tuple[NDArray[Any], float, int, int, bool]:
    """L-BFGS-B with finite-difference gradients.

    Returns (theta, energy, evaluations, iterations, converged). `converged` is the optimiser's own
    success flag: False means it stopped early (iteration limit, or a line search that failed), so
    the energy may be above the minimum.
    """
    try:
        from scipy.optimize import minimize
    except ImportError as exc:
        raise ImportError("VQE's optimiser needs scipy: pip install 'qsim-gpu[vqe]'") from exc

    res = minimize(energy, theta0, method="L-BFGS-B",
                   options={"eps": fd_step, "ftol": 1e-12, "gtol": 1e-8, "maxiter": maxiter})
    return np.asarray(res.x), float(res.fun), int(res.nfev), int(res.nit), bool(res.success)


def run_scan(make_backend: Callable[[int], Backend], stage: str = "4q",
             points: list[dict[str, Any]] | None = None, fd_step: float = 1e-5) -> VQEScan:
    """VQE over the bond-length grid, warm-starting each point from the previous optimum."""
    data = load_h2_data() if points is None else points
    ansatz: Ansatz
    if stage == "4q":
        n, key, ansatz, theta = 4, "terms_4q", uccsd_circuit, np.zeros(3)
    elif stage == "2q":
        n, key, ansatz, theta = 2, "terms_2q", two_qubit_ansatz, np.array([np.pi, 0, 0, 0])
    else:
        raise ValueError("stage must be '2q' or '4q'")
    backend = make_backend(n)
    scan = VQEScan(stage)
    for p in data:
        terms = p[key]
        exact = exact_ground_energy(terms, n_electrons=2 if stage == "4q" else None)
        theta, e, nfev, nit, ok = minimise(energy_function(backend, terms, ansatz), theta, fd_step)
        scan.points.append(VQEPoint(p["bond_length_angstrom"], e, exact, p["fci_energy"],
                                    p["hf_energy"], [float(t) for t in theta], nfev, nit,
                                    converged=ok))
    return scan


def run_molecule_scan(make_backend: Callable[[int], Backend], data: MoleculeData,
                      fd_step: float = 1e-5) -> VQEScan:
    """UCCSD-VQE over every point of a Hamiltonian file, warm-starting from the previous optimum.

    `exact` is the lowest eigenvalue of the same qubit Hamiltonian among states with the right
    electron number (for an active-space Hamiltonian that equals CASCI, not full FCI); `fci` is
    the file's full-FCI energy when present, for context.
    """
    import time

    n, ne = data.n_qubits, data.n_electrons
    backend = make_backend(n)
    theta = np.zeros(n_uccsd_parameters(n, ne))
    scan = VQEScan(f"{data.molecule} {n}q UCCSD")

    def ansatz(t: Sequence[float]) -> Circuit:
        return uccsd_circuit(t, n, ne)

    for p in data.points:
        t0 = time.perf_counter()
        exact = exact_ground_energy(p["terms"], n_electrons=ne)
        theta, e, nfev, nit, ok = minimise(energy_function(backend, p["terms"], ansatz), theta,
                                           fd_step)
        scan.points.append(VQEPoint(p["bond_length_angstrom"], e, exact,
                                    float(p.get("fci_energy", float("nan"))), p["hf_energy"],
                                    [float(t) for t in theta], nfev, nit,
                                    time.perf_counter() - t0, converged=ok))
    return scan
