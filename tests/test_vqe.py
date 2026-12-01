"""VQE: building blocks, Hamiltonian data, and chemical accuracy for H2 and LiH."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm

from qsimgpu.algorithms import fermion, vqe
from qsimgpu.backends import NumpyBackend
from qsimgpu.circuit import Circuit
from tests.circuits import random_pauli, random_state
from tests.tolerances import CHEMICAL_ACCURACY

DATA = vqe.load_h2_data()


def _apply(c: Circuit, psi: np.ndarray) -> np.ndarray:
    b = NumpyBackend(c.n_qubits)
    b.set_state(psi)
    b.run(c)
    return b.statevector()


@pytest.mark.parametrize("seed", range(20))
def test_pauli_rotation_matches_matrix_exponential(seed: int) -> None:
    n = 1 + seed % 4
    pauli = random_pauli(n, seed)
    phi = 0.37 * (seed + 1)
    c = Circuit(n)
    vqe.add_pauli_rotation(c, pauli, phi)
    psi = random_state(n, 500 + seed)
    expected = expm(1j * phi * vqe.pauli_matrix(pauli)) @ psi
    if set(pauli) == {"I"}:
        expected = psi  # exp(i*phi*I) is a global phase; the circuit drops it
    np.testing.assert_allclose(_apply(c, psi), expected, atol=1e-12)


def test_generator_terms_commute_so_one_trotter_step_is_exact() -> None:
    for gen in vqe.uccsd_generators():
        mats = [vqe.pauli_matrix(p) for _, p in gen]
        for a in mats:
            for b in mats:
                np.testing.assert_allclose(a @ b, b @ a, atol=1e-12)


@pytest.mark.parametrize("k", range(3))
def test_each_excitation_circuit_equals_exp_of_generator(k: int) -> None:
    theta = 0.3
    gen = vqe.uccsd_generators()[k]
    g_matrix = sum(1j * g * vqe.pauli_matrix(p) for g, p in gen)
    hf = np.zeros(16, dtype=complex)
    hf[vqe.HF_STATE_4Q] = 1
    c = Circuit(4)
    for g, p in gen:
        vqe.add_pauli_rotation(c, p, theta * g)
    np.testing.assert_allclose(_apply(c, hf), expm(theta * g_matrix) @ hf, atol=1e-12)


def test_double_excitation_moves_hf_to_doubly_excited_state() -> None:
    sv = _apply(vqe.uccsd_circuit([0, 0, np.pi / 2]), np.eye(16)[0])
    assert abs(sv[0b1100]) == pytest.approx(1, abs=1e-12)


def test_hamiltonian_data_cross_checks() -> None:
    assert len(DATA) == 45
    assert DATA[0]["bond_length_angstrom"] == 0.3 and DATA[-1]["bond_length_angstrom"] == 2.5
    for p in DATA:
        e4 = vqe.exact_ground_energy(p["terms_4q"], n_electrons=2)
        e2 = vqe.exact_ground_energy(p["terms_2q"])
        assert e4 == pytest.approx(p["fci_energy"], abs=1e-8)
        assert e2 == pytest.approx(p["fci_energy"], abs=1e-8)
        hf = vqe.hamiltonian_matrix(p["terms_4q"])[vqe.HF_STATE_4Q, vqe.HF_STATE_4Q].real
        assert hf == pytest.approx(p["hf_energy"], abs=1e-8)


@pytest.mark.slow
@pytest.mark.parametrize("stage", ["2q", "4q"])
def test_vqe_reaches_chemical_accuracy_on_whole_grid(stage: str) -> None:
    scan = vqe.run_scan(NumpyBackend, stage)
    errors = [pt.error for pt in scan.points]
    assert max(abs(e) for e in errors) < CHEMICAL_ACCURACY
    assert min(errors) > -1e-9  # variational: never below the exact energy
    best = min(scan.points, key=lambda pt: pt.energy)
    assert abs(best.bond_length - 0.74) <= 0.05
    assert best.energy == pytest.approx(best.fci, abs=CHEMICAL_ACCURACY)
    if stage == "4q":
        singles = [abs(t) for pt in scan.points for t in pt.theta[:2]]
        assert max(singles) < 1e-3  # singles stay ~0 by symmetry


@pytest.mark.gpu
def test_vqe_on_gpu_selected_points() -> None:
    from qsimgpu.backends.cuda_backend import CudaBackend

    pts = [p for p in DATA if p["bond_length_angstrom"] in (0.3, 0.75, 1.5, 2.5)]
    scan = vqe.run_scan(lambda n: CudaBackend(n), "4q", points=pts, fd_step=1e-4)
    for pt in scan.points:
        assert abs(pt.error) < CHEMICAL_ACCURACY


# --- W8: general molecules ---------------------------------------------------------------

LIH_FILE = Path(__file__).resolve().parents[1] / "data" / "lih_hamiltonians.json"


def _dense_generator(exc: fermion.Excitation, n: int) -> np.ndarray:
    """T - T^dagger built from explicit Jordan-Wigner matrices (independent of fermion.py)."""
    lower = np.array([[0, 1], [0, 0]], dtype=complex)
    z, eye = np.diag([1.0 + 0j, -1.0]), np.eye(2, dtype=complex)

    def annihilate(j: int) -> np.ndarray:
        m = np.array([[1.0 + 0j]])
        for q in reversed(range(n)):
            m = np.kron(m, lower if q == j else (z if q < j else eye))
        return m

    occ, virt = exc
    t = np.eye(2**n, dtype=complex)
    for v in reversed(virt):
        t = t @ annihilate(v).conj().T
    for o in reversed(occ):
        t = t @ annihilate(o)
    return t - t.conj().T


@pytest.mark.parametrize(("n", "ne"), [(4, 2), (6, 2), (6, 4)])
def test_symbolic_generators_match_dense_matrices(n: int, ne: int) -> None:
    for exc in fermion.uccsd_excitations(n, ne):
        sym = sum(1j * g * vqe.pauli_matrix(p) for g, p in fermion.excitation_generator(exc, n))
        np.testing.assert_allclose(sym, _dense_generator(exc, n), atol=1e-14)


def test_h2_excitations_and_generators_are_unchanged() -> None:
    assert fermion.uccsd_excitations(4, 2) == [((0,), (2,)), ((1,), (3,)), ((0, 1), (2, 3))]
    assert len(vqe.uccsd_generators(4, 2)) == 3
    assert vqe.uccsd_generators() == vqe.uccsd_generators(4, 2)


def test_lih_excitations_conserve_spin() -> None:
    excs = fermion.uccsd_excitations(6, 2)
    assert len(excs) == 8
    for occ, virt in excs:
        assert sum(i % 2 for i in occ) == sum(a % 2 for a in virt)


def test_generator_terms_commute_for_six_qubits() -> None:
    for gen in vqe.uccsd_generators(6, 2):
        mats = [vqe.pauli_matrix(p) for _, p in gen]
        for a in mats:
            for b in mats:
                np.testing.assert_allclose(a @ b, b @ a, atol=1e-12)


def test_old_h2_file_loads_in_the_general_structure() -> None:
    d = vqe.load_hamiltonians(vqe.DATA_FILE)
    assert (d.molecule, d.n_qubits, d.n_electrons, len(d.points)) == ("H2", 4, 2, 45)
    assert d.points[10]["terms"] == DATA[10]["terms_4q"]


def test_lih_file_cross_checks() -> None:
    d = vqe.load_hamiltonians(LIH_FILE)
    assert (d.molecule, d.n_qubits, d.n_electrons) == ("LiH", 6, 2)
    assert d.meta["active_space"]["frozen_core_orbitals"] == 1
    hf = fermion.hf_state(2)
    for p in d.points:
        e = vqe.exact_ground_energy(p["terms"], n_electrons=2)
        assert e == pytest.approx(p["casci_energy"], abs=1e-8)
        assert e == pytest.approx(p["exact_energy"], abs=1e-10)
        assert p["fci_energy"] <= e + 1e-10  # the active space can only miss correlation energy
        h = vqe.hamiltonian_matrix(p["terms"])
        assert h[hf, hf].real == pytest.approx(p["hf_energy"], abs=1e-8)


@pytest.mark.slow
def test_general_scan_reproduces_the_h2_results() -> None:
    old = vqe.run_scan(NumpyBackend, "4q", points=DATA[::9])
    d = vqe.load_hamiltonians(vqe.DATA_FILE)
    d.points = d.points[::9]
    new = vqe.run_molecule_scan(NumpyBackend, d)
    for a, b in zip(old.points, new.points, strict=True):
        assert a.energy == pytest.approx(b.energy, abs=1e-10)


def test_lih_vqe_reaches_chemical_accuracy_near_equilibrium() -> None:
    d = vqe.load_hamiltonians(LIH_FILE)
    d.points = [p for p in d.points if p["bond_length_angstrom"] in (1.5, 1.6, 1.7)]
    scan = vqe.run_molecule_scan(NumpyBackend, d)
    for pt in scan.points:
        assert abs(pt.error) < CHEMICAL_ACCURACY
        assert pt.error > -1e-9
    assert min(scan.points, key=lambda p: p.energy).bond_length == 1.6


@pytest.mark.gpu
def test_lih_vqe_on_gpu_in_double_precision() -> None:
    from qsimgpu.backends.cuda_backend import CudaBackend

    d = vqe.load_hamiltonians(LIH_FILE)
    d.points = [p for p in d.points if p["bond_length_angstrom"] in (1.6, 3.0)]
    scan = vqe.run_molecule_scan(lambda n: CudaBackend(n, np.complex128), d)
    for pt in scan.points:
        assert abs(pt.error) < CHEMICAL_ACCURACY


def test_hamiltonian_generator_is_reproducible() -> None:
    pytest.importorskip("pyscf")
    pytest.importorskip("openfermion")
    import importlib.util

    script = Path(__file__).resolve().parents[1] / "scripts" / "gen_hamiltonians.py"
    spec = importlib.util.spec_from_file_location("gen_hamiltonians", script)
    assert spec and spec.loader
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    stored = vqe.load_hamiltonians(LIH_FILE).points[6]
    fresh = gen.one_geometry(gen.MOLECULES["lih"], stored["bond_length_angstrom"], 3)["point"]
    assert [t[1] for t in fresh["terms"]] == [t[1] for t in stored["terms"]]
    np.testing.assert_allclose([t[0] for t in fresh["terms"]], [t[0] for t in stored["terms"]],
                               atol=1e-12)
