"""UCCSD-VQE over a molecule's bond-length grid, from a general Hamiltonian file.

    python -m bench.run_vqe --molecule lih --backend numpy
    python -m bench.run_vqe --molecule lih --backend cuda

Records, per bond length: VQE energy, exact energy of the same qubit Hamiltonian (CASCI for an
active space), full FCI, Hartree-Fock, optimiser iterations and energy evaluations, and wall time.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path

from bench.run_env import save_result
from qsimgpu.algorithms import vqe

DATA = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--molecule", default="lih")
    ap.add_argument("--backend", choices=["numpy", "cuda"], default="numpy")
    ap.add_argument("--dtype", choices=["complex64", "complex128"], default="complex128",
                    help="GPU precision. complex64 is too noisy for finite-difference gradients on "
                         "LiH (the optimiser stalls), see docs/DECISIONS.md")
    args = ap.parse_args()
    data = vqe.load_hamiltonians(DATA / f"{args.molecule}_hamiltonians.json")
    if args.backend == "numpy":
        from qsimgpu.backends import NumpyBackend as make
        fd_step = 1e-5
    else:
        import numpy as np

        from qsimgpu.backends.cuda_backend import CudaBackend

        def make(n: int) -> CudaBackend:  # type: ignore[misc]
            return CudaBackend(n, np.dtype(args.dtype))
        fd_step = 1e-5 if args.dtype == "complex128" else 1e-4
    t0 = time.perf_counter()
    scan = vqe.run_molecule_scan(make, data, fd_step=fd_step)  # type: ignore[arg-type]
    seconds = time.perf_counter() - t0
    best = min(scan.points, key=lambda p: p.energy)
    worst = max(scan.points, key=lambda p: abs(p.error))
    worst_fci = max(abs(p.energy - p.fci) for p in scan.points)
    print(f"{'R':>5} {'VQE':>11} {'exact':>11} {'FCI':>11} {'HF':>11} {'err':>9} "
          f"{'iters':>5} {'s':>6}")
    for p in scan.points:
        print(f"{p.bond_length:5.2f} {p.energy:11.6f} {p.exact:11.6f} {p.fci:11.6f} {p.hf:11.6f} "
              f"{p.error:9.1e} {p.iterations:5d} {p.seconds:6.2f}")
    print(f"{data.molecule}, {data.n_qubits} qubits, "
          f"{vqe.n_uccsd_parameters(data.n_qubits, data.n_electrons)} parameters: worst "
          f"|VQE-exact| {abs(worst.error):.1e} Ha at R={worst.bond_length}, worst |VQE-FCI| "
          f"{worst_fci:.1e} Ha; minimum R={best.bond_length} E={best.energy:.6f}; {seconds:.1f} s")
    suffix = "" if args.backend == "numpy" else f"_{args.dtype}"
    path = save_result(f"vqe_{args.molecule}_{args.backend}{suffix}", {
        "molecule": data.molecule, "n_qubits": data.n_qubits, "n_electrons": data.n_electrons,
        "dtype": "complex128" if args.backend == "numpy" else args.dtype,
        "active_space": data.meta.get("active_space"), "backend": args.backend,
        "fd_step": fd_step, "wall_seconds": seconds, "max_abs_error_vs_exact": abs(worst.error),
        "max_abs_error_vs_fci": worst_fci,
        "minimum": {"bond_length": best.bond_length, "energy": best.energy},
        "points": [asdict(p) | {"error": p.error} for p in scan.points]})
    print(f"saved {path}")


if __name__ == "__main__":
    main()
