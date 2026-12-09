# qsim-gpu: Round 2 summary

Status as of 2026-12-09. Package `qsim-gpu` (version 0.3.1, about to be released), imported as `qsimgpu`.
Published to PyPI as `qsim-gpu` since 0.3.0.

Round 2 made the validated simulator usable by other code, outside users and a website. It was
planned as eight change requests, W1 to W8, approved together on 2026-11-27. Numbers below are
quoted from the result files in `bench/results/` or the test logs named beside them. Measurements
come from a 16 GB Tesla T4 (Kaggle) and a 4 GB RTX 3050 Laptop GPU. Each result file records the
GPU, driver, CUDA and library versions.

## W1: benchmarks on a 16 GB T4

- **What.** All benchmarks re-run on a Tesla T4 through `scripts/kaggle_run.py`. Each result has a
  64 MiB copy-bandwidth check and is marked `"suspect"` below 50% of the published 320 GB/s.
  Results are stored per GPU under `bench/results/<gpu>/`; `python -m bench.report` builds the README
  tables and refuses suspect files.
- **Why.** The laptop GPU reported a faulty clock state during the first baseline, so its absolute
  numbers could not carry headline figures.
- **Result.** One Kaggle run (driver 580.178.04, CUDA runtime 13.0, Python 3.13.16): **343 passed,
  1 skipped** (`bench/results/tesla-t4/test_log.txt`). Every result passed the bandwidth check at
  195 to 236 GB/s. Copy bandwidth is 251 GB/s (`bench/results/tesla-t4/b0_bandwidth.json`). Capacity
  is 30 qubits in complex64 and 29 in complex128 (`bench/results/tesla-t4/b8_scale_*.json`).

## W2: step-by-step execution and state views

- **What.** `Backend.run(circuit, on_step=None)` calls a hook after each gate. `qsimgpu/views.py`
  gives marginal probabilities, Bloch vectors, snapshots, an entanglement hint (pure states only)
  and a versioned JSON step trace (`trace_version: 1`). GPU marginals use a new reduction kernel.
- **Why.** A front end that shows the state after every gate needs this from the simulator.
- **Result** (`bench/results/nvidia-geforce-rtx-3050-laptop-gpu/w2_steps.json`). An empty hook on the GPU costs
  within ±0.6 µs per gate. On NumPy the extra cost is 7 µs per gate at 16 qubits and about 1.8 ms per
  gate at 20 qubits (6% of a 5.5 s run). A full trace of a 20-gate, 10-qubit circuit takes 30 ms on
  NumPy and 65 ms on the GPU, where launch overhead dominates. NumPy and CUDA traces differ by at
  most 2.4e-7 over 20 random circuits.

## W3: mid-circuit measurement, reset and conditionals

- **What.** Classical bits (`Circuit(n, n_clbits=...)`), `measure`, `reset`, `c_if`, and `run_shots`.
  Teleportation and a 3-qubit bit-flip code are included as demos.
- **Why.** Most real quantum programs measure part-way through and branch on the result.
- **Result.** Both backends return identical bits for the same seed, checked over 25 seeds with 5
  mid-circuit measurements each (`test_numpy_and_cuda_give_identical_bits_for_the_same_seed`).
  Measuring |+⟩ 2000 times passes a two-sided exact binomial test at p > 1e-3. Cost
  (`bench/results/nvidia-geforce-rtx-3050-laptop-gpu/w3_shots.json`, 12 qubits, 60 gates, 1000
  shots): end-only measurement takes 1.6 ms (NumPy) and 1.7 ms (GPU). One mid-circuit measurement
  forces a re-run per shot: 1687 ms and 1559 ms.

## W4: OpenQASM 2 import and export

- **What.** A hand-written parser in `qsimgpu/qasm.py` (`from_qasm2`, `to_qasm2`), with no new
  dependency. New gates `u`, `sx`, `sxdg`. OpenQASM 3 is optional, through Qiskit.
- **Result** (`tests/data/qasm/`). 22 files generated with MQT Bench 2.4.0 (MIT) and 15 random Qiskit
  circuits match Qiskit's statevector, allowing a global phase. Round trips give identical gates.
  Export raises `QasmExportError` for anything OpenQASM 2 cannot express. Malformed input reports
  the line and column.

## W5: packaging

- **What.** Versions 0.2.0 and 0.3.0 with a changelog (0.2.0 was never published; 0.3.0 was published to PyPI on 2026-12-09). The core needs only NumPy; `import qsimgpu` loads
  neither CuPy nor scipy (tested in a subprocess). Extras: `vqe`, `gpu-cuda12`, `gpu-cuda13`,
  `compare`, `chem`, `dev`. The package ships `py.typed`.
- **Why.** The name `qsim` is taken on PyPI. The distribution name `qsim-gpu` was free on 2026-11-27.
- **Result.** CI builds the wheel, checks that it contains the kernels and `py.typed`, and runs a Bell
  circuit in a clean install (`scripts/check_wheel.py`). A `v*` tag publishes to TestPyPI via
  `.github/workflows/release.yml`; PyPI publishing is manual. Both use trusted publishing. The 0.2.0 wheel
  had 33 files (checked locally on 2026-12-09).

## W6: NumPy backend in the browser (Pyodide)

- **What.** The NumPy backend runs unchanged in Pyodide 314.0.8 (Python 3.14.2, NumPy 2.4.6).
  `web/pyodide-check/` holds a Node.js check and a test page (`index.html`).
- **Result.** The Node.js check matches CPython within 1.3e-15 (Bell and GHZ exactly), and CI runs
  it on every push. In a Chromium-based browser (Chrome 156 engine) the Bell, GHZ and last-step Bloch
  values agree with CPython within 3.3e-16. Browser timings, NumPy complex128, ms per gate:

  | Browser run | 10 qubits | 14 | 18 | Startup | Source (`bench/results/browser/`) |
  |---|---|---|---|---|---|
  | Chromium, Chrome 156 engine, 2026-11-27 | 0.050 | 0.156 | 1.684 | 2.1 s | `w6_pyodide_chromium.json` |
  | Chrome 158, 2026-12-03 | 0.11 | 0.421 | 4.124 | 6.3 s | `w6_pyodide_chrome158.json` |

  The Chrome 158 run was 2.2 to 2.7 times slower on the same laptop. Its file notes that the built-in
  browser pane was similarly slow that day, so the machine's state is the more likely cause. The two
  runs do not show a browser difference. The largest state that ran was 26 qubits; 27 qubits needs a
  2 GiB array, which 32-bit WebAssembly refuses.

## W7: golden files and a manual GPU workflow

- **What.** `scripts/make_goldens.py` runs 26 fixed circuits on the GPU (random, QFT, Grover, GHZ,
  one per gate family, fused widths 2 to 5) in complex64 and complex128: 52 stored states, 1.5 MB in
  `tests/data/goldens/`. `metadata.json` records the circuits and the SHA-256 of every kernel file.
- **Why.** The free CI runners have no GPU, but kernel changes should not go unchecked.
- **Result.** `tests/test_goldens.py` runs on CPU. It recomputes each circuit with the NumPy
  reference and fails if a watched kernel file has changed since the goldens were made. Appending a
  comment to `gates.cu` was checked to trigger that failure. The manual Kaggle workflow
  (`.github/workflows/gpu-kaggle.yml`) ran green on a Tesla T4 on 2026-12-09: 571 passed, 2 skipped
  (GitHub Actions run 48238587378). CI checks stored outputs; it does not execute the kernels.

## W8: general VQE and LiH

- **What.** UCCSD for any number of spin orbitals and electrons (`qsimgpu/algorithms/fermion.py`), a
  general Hamiltonian file format (`qsimgpu-hamiltonians` v1) with `scripts/gen_hamiltonians.py`, and
  LiH with a 3-orbital active space: 6 qubits, 2 electrons, 8 parameters, 21 bond lengths from 1.0 to
  3.0 Å (`data/lih_hamiltonians.json`).
- **Result** (`bench/results/nvidia-geforce-rtx-3050-laptop-gpu/vqe_lih_numpy.json`,
  `vqe_lih_cuda_complex128.json`). The worst error against the exact energy of the same active space
  (CASCI) is 1.7e-10 Ha on NumPy and on the GPU in complex128. The minimum is at 1.6 Å, −7.881072 Ha.
  Against full FCI the active space is 0.5 to 2.2 mHa off, which is above chemical accuracy (1.6 mHa)
  at short bond lengths. That gap comes from the active space, not from the VQE.
- **complex64 fails for LiH.** The optimiser stops after 0 to 2 iterations, with errors up to 3.5e-2 Ha
  (`vqe_lih_cuda_complex64_failed.json`). Single-precision energy noise swamps the finite-difference
  gradients, so LiH runs in complex128 on the GPU. H₂ still converges in complex64: worst error
  7.3e-05 Ha over 45 bond lengths on the T4 (`bench/results/tesla-t4/vqe_h2_4q_cuda.json`), against
  the 1.6e-3 Ha requirement.

## Known limits and still open

- **Firefox is not measured.** Browser timings exist only for Chromium-based engines (Chrome 156 and 158).
- **The comparison is narrow.** It covers two GPUs, two circuit families (QFT and random depth-100
  circuits) and cuStateVec's general per-gate API only. It is not a general ranking.
- **The T4 precision anomaly did not reproduce.** The first T4 run gave complex128 / complex64 of
  3.6 to 3.9 at 20 to 24 qubits (`bench/results/tesla-t4/b6_precision.json`). An isolated re-run
  (`bench/results/tesla-t4/b6_recheck.json`) gives 1.97 to 2.09 for every operation tested. The
  original cause is unknown. On the laptop the H gate is 2.7 to 3.1 times slower in complex128, a
  rough figure because the memory clock was unstable in some timings.
- **B7 caveats and source commit.** Every engine returns only ⟨Z0⟩, which is exactly 0 for QFT, so
  "engines agree" is a weak check. Timing is asymmetric (Aer includes job set-up and a fresh state
  allocation per repeat; qsim reuses its state), which favours qsim somewhat. The T4 results come from
  commit `85221cd` (version 0.1.0). The gate kernels have not changed since, but the rest of the code has.
  A reworked B7 (state fingerprint, symmetric timing) and a re-run on the current version are still to do.
- **Fusion width.** The default fused width is 2, changed from 3 after the healthy-GPU re-run. Widths
  4 and 5 are much slower on both GPUs, and width 3 is slower than width 2 for QFT.
- **GPU kernels are not run on the free CI runners.** The manual Kaggle GPU workflow ran green on a
  Tesla T4 on 2026-12-09 (571 passed, 2 skipped).
- **Scope.** Shor's arithmetic is hard-coded for N = 15. The LiH active space is small, and complex64
  VQE does not work for it. There are no noise models or density matrices.
