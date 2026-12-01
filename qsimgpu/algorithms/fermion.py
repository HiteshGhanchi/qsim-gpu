"""Fermion operators as Pauli strings (Jordan-Wigner), without dense matrices.

Needed to build UCCSD ansatz generators for any number of spin orbitals: the dense-matrix route
(16x16 for H2) needs 4^n Pauli traces and stops being practical beyond ~6 qubits.

An operator is a dict {pauli string: complex coefficient}, strings written leftmost = highest
qubit as everywhere in qsimgpu. Jordan-Wigner, with qubit j = spin orbital j and |1> = occupied:
    a_j = Z_0 ... Z_{j-1} (X_j + i Y_j) / 2,    a_j^dagger = Z_0 ... Z_{j-1} (X_j - i Y_j) / 2
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

import numpy as np
from numpy.typing import NDArray

from qsimgpu.backends.base import pauli_masks

Operator = dict[str, complex]

# single-qubit products: (a, b) -> (phase, a*b)
_MUL: dict[tuple[str, str], tuple[complex, str]] = {}
for _p in "IXYZ":
    _MUL[("I", _p)] = (1, _p)
    _MUL[(_p, "I")] = (1, _p)
    _MUL[(_p, _p)] = (1, "I")
for _a, _b, _c in (("X", "Y", "Z"), ("Y", "Z", "X"), ("Z", "X", "Y")):
    _MUL[(_a, _b)] = (1j, _c)
    _MUL[(_b, _a)] = (-1j, _c)


def _mul_strings(a: str, b: str) -> tuple[complex, str]:
    phase: complex = 1
    out = []
    for x, y in zip(a, b, strict=True):
        ph, z = _MUL[(x, y)]
        phase *= ph
        out.append(z)
    return phase, "".join(out)


def multiply(a: Operator, b: Operator, tol: float = 1e-14) -> Operator:
    out: Operator = {}
    for pa, ca in a.items():
        for pb, cb in b.items():
            ph, p = _mul_strings(pa, pb)
            out[p] = out.get(p, 0) + ph * ca * cb
    return {p: c for p, c in out.items() if abs(c) > tol}


def add(a: Operator, b: Operator, scale: complex = 1, tol: float = 1e-14) -> Operator:
    out = dict(a)
    for p, c in b.items():
        out[p] = out.get(p, 0) + scale * c
    return {p: c for p, c in out.items() if abs(c) > tol}


def dagger(a: Operator) -> Operator:
    """Pauli strings are Hermitian, so the adjoint just conjugates the coefficients."""
    return {p: complex(np.conj(c)) for p, c in a.items()}


def ladder(j: int, n: int, create: bool) -> Operator:
    """a_j (create=False) or a_j^dagger (create=True) on n qubits."""
    chars = ["I"] * n
    for q in range(j):
        chars[n - 1 - q] = "Z"
    x, y = list(chars), list(chars)
    x[n - 1 - j], y[n - 1 - j] = "X", "Y"
    sign = -1 if create else 1
    return {"".join(x): 0.5, "".join(y): sign * 0.5j}


def product_of(ops: Sequence[Operator]) -> Operator:
    out = ops[0]
    for op in ops[1:]:
        out = multiply(out, op)
    return out


# --- UCCSD excitations ------------------------------------------------------------------------

Excitation = tuple[tuple[int, ...], tuple[int, ...]]  # (occupied orbitals, virtual orbitals)


def uccsd_excitations(n_qubits: int, n_electrons: int) -> list[Excitation]:
    """Spin-conserving singles then doubles from the Hartree-Fock reference.

    Spin orbitals are interleaved (even = alpha, odd = beta); the reference fills orbitals
    0 .. n_electrons-1. Singles i -> a keep the spin; doubles (i, j) -> (a, b) keep the total
    spin projection. Ordered by occupied then virtual indices, so for H2 (4, 2) the order is
    0->2, 1->3, (0,1)->(2,3).
    """
    if not 0 < n_electrons < n_qubits:
        raise ValueError("need 0 < n_electrons < n_qubits")
    occ, virt = range(n_electrons), range(n_electrons, n_qubits)
    singles: list[Excitation] = [((i,), (a,)) for i in occ for a in virt if i % 2 == a % 2]
    doubles: list[Excitation] = [
        ((i, j), (a, b)) for i, j in combinations(occ, 2) for a, b in combinations(virt, 2)
        if (i % 2) + (j % 2) == (a % 2) + (b % 2)]
    return singles + doubles


def excitation_generator(exc: Excitation, n_qubits: int) -> list[tuple[float, str]]:
    """T - T^dagger for one excitation as i * sum g_P P; returns [(g_P, P)] sorted by P.

    Single i -> a: T = a_a^dagger a_i. Double (i, j) -> (a, b): T = a_b^dagger a_a^dagger a_j a_i.
    """
    occ, virt = exc
    ops = [ladder(v, n_qubits, True) for v in reversed(virt)]
    ops += [ladder(o, n_qubits, False) for o in reversed(occ)]
    t = product_of(ops)
    g = add(t, dagger(t), scale=-1)
    terms = []
    for p, c in sorted(g.items()):
        if abs(c.real) > 1e-12:
            raise AssertionError("an excitation generator must be anti-Hermitian")
        terms.append((float(c.imag), p))
    return terms


def hf_state(n_electrons: int) -> int:
    """Basis index of the Hartree-Fock reference: the lowest n_electrons spin orbitals filled."""
    return (1 << n_electrons) - 1


# --- exact energies in a fixed-electron-number sector -----------------------------------------

def sector_matrix(terms: Sequence[tuple[float, str]], n_electrons: int) -> NDArray[np.complex128]:
    """The Hamiltonian restricted to basis states with exactly n_electrons ones.

    Built term by term from P|i> = i^n_y (-1)^popcount(i & z_mask) |i ^ x_mask>, so it needs
    C(n, n_electrons)^2 numbers instead of 4^n. Exact because the full Hamiltonian conserves the
    electron number: contributions that leave the sector cancel in the sum.
    """
    n = len(terms[0][1])
    basis = [i for i in range(1 << n) if bin(i).count("1") == n_electrons]
    where = {b: k for k, b in enumerate(basis)}
    h = np.zeros((len(basis), len(basis)), dtype=np.complex128)
    for coeff, pauli in terms:
        x, z, ny = pauli_masks(pauli, n)
        phase = 1j**ny
        for col, i in enumerate(basis):
            row = where.get(i ^ x)
            if row is not None:
                h[row, col] += coeff * phase * (-1) ** bin(i & z).count("1")
    return h


def sector_ground_energy(terms: Sequence[tuple[float, str]], n_electrons: int) -> float:
    return float(np.linalg.eigvalsh(sector_matrix(terms, n_electrons)).min())
