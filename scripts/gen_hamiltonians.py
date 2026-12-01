"""Offline: generate qubit Hamiltonians for a molecule over a bond-length grid (general format).

Needs pyscf and openfermion (the `chem` extra), which are not runtime dependencies:
    .venv-chem/bin/python scripts/gen_hamiltonians.py lih            # -> data/lih_hamiltonians.json
    .venv-chem/bin/python scripts/gen_hamiltonians.py h2 --out /tmp/h2.json

For each bond length:
  1. PySCF restricted Hartree-Fock (with point-group symmetry, so orbitals carry irrep labels),
     full CI (FCI) and, with an active space, CASCI in that space.
  2. Molecular-orbital integrals; with an active space, the frozen core is folded into a constant
     and the active orbitals kept (openfermion get_active_space_integrals).
  3. Jordan-Wigner mapping (spin orbitals interleaved: even = alpha, odd = beta).
  4. Self-checks before writing: the qubit Hamiltonian's lowest energy with the right electron
     number equals CASCI (or FCI without an active space), and its Hartree-Fock diagonal element
     equals the HF energy, both within 1e-8 Hartree.

Output format "qsimgpu-hamiltonians", version 1 (read by qsimgpu.algorithms.vqe.load_hamiltonians).
Coefficients come only from these calculations, never typed by hand.

Active spaces are chosen by symmetry, not by index: LiH keeps the Li 1s orbital frozen and the
first `--active-orbitals` sigma (A1) orbitals above it active, so the choice doesn't change when
orbital energies reorder along the bond-length grid.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from openfermion import InteractionOperator, get_fermion_operator, jordan_wigner
from openfermion.chem.molecular_data import spinorb_from_spatial
from openfermion.ops.representations import get_active_space_integrals
from pyscf import ao2mo, fci, gto, mcscf, scf, symm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qsimgpu.algorithms.fermion import hf_state, sector_ground_energy  # noqa: E402
from qsimgpu.algorithms.vqe import hamiltonian_matrix  # noqa: E402

MOLECULES: dict[str, dict[str, Any]] = {
    "h2": {"name": "H2", "atoms": "H 0 0 0; H 0 0 {r}", "grid": (0.30, 2.50, 0.05),
           "frozen": 0, "active_orbitals": None},
    "lih": {"name": "LiH", "atoms": "Li 0 0 0; H 0 0 {r}", "grid": (1.00, 3.00, 0.10),
            "frozen": 1, "active_orbitals": 3},
}


def qubit_terms(qubit_op: Any, n_qubits: int) -> list[list[Any]]:
    terms = []
    for ops, coeff in sorted(qubit_op.terms.items()):
        if abs(coeff) < 1e-12:
            continue
        if abs(complex(coeff).imag) > 1e-12:
            raise ValueError("Hamiltonian coefficients must be real")
        chars = ["I"] * n_qubits
        for q, p in ops:
            chars[n_qubits - 1 - q] = p
        terms.append([float(complex(coeff).real), "".join(chars)])
    return terms


def one_geometry(spec: dict[str, Any], r: float, n_active: int | None) -> dict[str, Any]:
    mol = gto.M(atom=spec["atoms"].format(r=r), basis="sto-3g", unit="Angstrom",
                symmetry=True, verbose=0)
    mf = scf.RHF(mol)
    e_hf = float(mf.kernel())
    e_fci = float(fci.FCI(mf).kernel()[0])
    c = mf.mo_coeff
    n_orb = c.shape[1]
    h1 = c.T @ mf.get_hcore() @ c
    eri = ao2mo.restore(1, ao2mo.kernel(mol, c), n_orb)        # chemist order (pq|rs)
    two_body = np.asarray(eri.transpose(0, 2, 3, 1), order="C")  # OpenFermion's order
    e_nuc = float(mol.energy_nuc())
    n_elec = mol.nelectron
    point: dict[str, Any] = {"bond_length_angstrom": r, "nuclear_repulsion": e_nuc,
                             "hf_energy": e_hf, "fci_energy": e_fci}
    if n_active is None:
        core, one, two = 0.0, h1, two_body
        reference = e_fci
    else:
        frozen = list(range(spec["frozen"]))
        labels = symm.label_orb_symm(mol, mol.irrep_name, mol.symm_orb, c)
        active = [i for i in range(spec["frozen"], n_orb) if labels[i] == "A1"][:n_active]
        core, one, two = get_active_space_integrals(h1, two_body, frozen, active)
        n_elec -= 2 * len(frozen)
        cas = mcscf.CASCI(mf, len(active), n_elec)
        reference = float(cas.kernel(cas.sort_mo([i + 1 for i in active]))[0])
        point.update(casci_energy=reference, active_orbitals=active, frozen_orbitals=frozen,
                     active_orbital_symmetries=[str(labels[i]) for i in active])
    one_sp, two_sp = spinorb_from_spatial(one, two)
    ham = InteractionOperator(e_nuc + float(core), one_sp, 0.5 * two_sp)
    n_qubits = one_sp.shape[0]
    terms = qubit_terms(jordan_wigner(get_fermion_operator(ham)), n_qubits)
    exact = sector_ground_energy([(t[0], t[1]) for t in terms], n_elec)
    hf_diag = float(hamiltonian_matrix([(t[0], t[1]) for t in terms])[hf_state(n_elec),
                                                                       hf_state(n_elec)].real)
    if abs(exact - reference) > 1e-8 or abs(hf_diag - e_hf) > 1e-8:
        raise AssertionError(f"R={r}: exact {exact} vs reference {reference}, "
                             f"HF {hf_diag} vs {e_hf}")
    point.update(exact_energy=exact, terms=terms)
    return {"point": point, "n_qubits": n_qubits, "n_electrons": n_elec}


def main() -> None:
    import openfermion
    import pyscf

    ap = argparse.ArgumentParser()
    ap.add_argument("molecule", choices=sorted(MOLECULES))
    ap.add_argument("--active-orbitals", type=int, help="override the default active space size")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    spec = MOLECULES[args.molecule]
    n_active = args.active_orbitals or spec["active_orbitals"]
    start, stop, step = spec["grid"]
    grid = [round(start + step * i, 4) for i in range(int(round((stop - start) / step)) + 1)]
    out = args.out or ROOT / "data" / f"{args.molecule}_hamiltonians.json"
    points, n_qubits, n_elec = [], 0, 0
    for r in grid:
        res = one_geometry(spec, r, n_active)
        points.append(res["point"])
        n_qubits, n_elec = res["n_qubits"], res["n_electrons"]
        p = res["point"]
        print(f"R={r:.2f}  HF={p['hf_energy']:.6f}  exact={p['exact_energy']:.6f}  "
              f"FCI={p['fci_energy']:.6f}  terms={len(p['terms'])}")
    out.write_text(json.dumps({
        "format": "qsimgpu-hamiltonians", "version": 1, "molecule": spec["name"],
        "basis": "sto-3g", "mapping": "jordan_wigner (spin orbitals interleaved: even alpha)",
        "pauli_order": "leftmost character = highest qubit index",
        "units": {"length": "angstrom", "energy": "hartree"},
        "n_qubits": n_qubits, "n_electrons": n_elec,
        "active_space": None if n_active is None else {
            "frozen_core_orbitals": spec["frozen"], "active_orbitals": n_active,
            "active_electrons": n_elec, "selection": "lowest A1 (sigma) orbitals above the core"},
        "exact_energy_means": ("lowest eigenvalue of this qubit Hamiltonian with n_electrons "
                               "electrons (= CASCI with an active space, = FCI without)"),
        "generated_with": {"script": "scripts/gen_hamiltonians.py", "args": sys.argv[1:],
                           "pyscf": pyscf.__version__, "openfermion": openfermion.__version__},
        "points": points,
    }, indent=1) + "\n")
    print(f"wrote {out}: {n_qubits} qubits, {n_elec} electrons, {len(points)} points")


if __name__ == "__main__":
    main()
