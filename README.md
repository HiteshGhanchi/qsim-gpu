# qsim-gpu

[![PyPI](https://img.shields.io/pypi/v/qsim-gpu)](https://pypi.org/project/qsim-gpu/)
[![Python versions](https://img.shields.io/pypi/pyversions/qsim-gpu)](https://pypi.org/project/qsim-gpu/)
[![License: MIT](https://img.shields.io/github/license/HiteshGhanchi/qsim-gpu)](https://github.com/HiteshGhanchi/qsim-gpu/blob/main/LICENSE)
[![CPU tests](https://img.shields.io/github/actions/workflow/status/HiteshGhanchi/qsim-gpu/ci.yml?branch=main&label=CPU%20tests)](https://github.com/HiteshGhanchi/qsim-gpu/actions/workflows/ci.yml)
[![Website](https://img.shields.io/badge/website-live-F5A623)](https://hiteshghanchi.github.io/qsim-gpu/)
[![Typed: mypy strict](https://img.shields.io/badge/typing-mypy%20strict-blue)](https://github.com/HiteshGhanchi/qsim-gpu/blob/main/pyproject.toml)

A quantum circuit simulator written from scratch: Python on top, hand-written CUDA kernels
underneath. It is checked against a NumPy reference and against Qiskit Aer, and used to run
Grover search, the quantum Fourier transform, Shor's algorithm for N = 15, and a VQE
calculation of the H₂ molecule.

[![The qsim-gpu website: time per H gate against the number of qubits on a Tesla T4](https://raw.githubusercontent.com/HiteshGhanchi/qsim-gpu/main/docs/img/site-landing.png)](https://hiteshghanchi.github.io/qsim-gpu/)

*The project website. The chart is the time per H gate on a Tesla T4, from a stored benchmark run.*

[Website](https://hiteshghanchi.github.io/qsim-gpu/) · [Playground](https://hiteshghanchi.github.io/qsim-gpu/playground/) · [Results](https://hiteshghanchi.github.io/qsim-gpu/results/) · [PyPI](https://pypi.org/project/qsim-gpu/)

The question behind the project: **where does a GPU statevector simulator spend its time,
and how close can it get to the limit set by memory bandwidth?**

## Try it

**In the browser.** Open the [playground](https://hiteshghanchi.github.io/qsim-gpu/playground/)
and press **Load the engine**. It runs the NumPy backend inside your browser, so nothing needs
to be installed. See [Runs in the browser](#runs-in-the-browser) for which browsers have been tested.

**With pip.**

```bash
pip install qsim-gpu
```

The example below uses the CUDA backend, so it needs the GPU extra described in [Install](#install).
Without a GPU, replace `CudaBackend` with `NumpyBackend`, as the comment on the second line shows.

```python
from qsimgpu.circuit import Circuit
from qsimgpu.backends.cuda_backend import CudaBackend   # or: from qsimgpu.backends import NumpyBackend

bell = Circuit(2).h(0).cx(0, 1)
sim = CudaBackend(2)
sim.run(bell)
print(sim.statevector())          # [0.707, 0, 0, 0.707]
print(sim.sample(1000, seed=1))   # only 0 (|00>) and 3 (|11>)
```

## Why simulating qubits is hard

n qubits are described by 2ⁿ complex numbers (amplitudes), one for every bit pattern. Every
extra qubit doubles the memory and the work: 20 qubits need 8 MB in single precision,
30 qubits need 8 GB. A gate on one qubit only mixes pairs of amplitudes whose indices differ in that qubit's bit,
so it is one streaming pass over the whole array with a few multiplications per element.
That makes the simulator **memory-bound**: the speed of a gate is decided by how fast the
GPU can read and write its memory, not by arithmetic. Most of the engineering here follows
from that one fact.

This is a simulator, not a quantum computer. It doesn't show any quantum speedup. Its value
is in understanding why classical simulation is expensive, and in making it fast and correct.

## Highlights

- **30 qubits in complex64 on a 16 GB Tesla T4.** complex128 reaches 29 qubits. Both are verified by
  norm and sampling; 31 qubits ran out of memory ([capacity](https://github.com/HiteshGhanchi/qsim-gpu/blob/main/bench/results/tesla-t4/b8_scale_complex64.json)).
- **A general single-qubit gate runs at about the speed of a plain copy.** On 26 qubits it reaches
  101.6–102.4% of a copy of the same state, about 234 GB/s on the T4: 73% of its published 320 GB/s peak
  ([bandwidth](https://github.com/HiteshGhanchi/qsim-gpu/blob/main/bench/results/tesla-t4/b3_efficiency_general.json)).
- **Specialised kernels are about 2× faster for gates that move fewer bytes:** phase gates, CZ, CP and
  SWAP (1.98–2.08× at 26 qubits). X, CX and Rz gain nothing ([specialised kernels](https://github.com/HiteshGhanchi/qsim-gpu/blob/main/bench/results/tesla-t4/b4_specialised.json)).
- **Specialised kernels and gate fusion with the default width of 2:** at 24 qubits on the T4, the
  specialised kernels run the QFT 1.78× and a random depth-100 circuit 1.43× faster than the general
  kernels. Fusion at width 2 adds about 1.08× (QFT) and 1.19× (random) on top of them, so the combined
  speed-ups against the general kernels are 1.92× and 1.71× ([fusion](https://github.com/HiteshGhanchi/qsim-gpu/blob/main/bench/results/tesla-t4/b5_fusion.json)).
- **Double precision costs its extra bytes.** complex128 takes 1.97–2.09× the time of complex64 for
  copy, X, Rz and H at 20–26 qubits on the T4. complex64 stays the default ([precision](https://github.com/HiteshGhanchi/qsim-gpu/blob/main/bench/results/tesla-t4/b6_recheck.json)).
- **Chemistry checks.** H₂ VQE on the GPU in complex64 has a worst error of 7.3e-05 Ha against exact
  diagonalisation over 45 bond lengths, against a requirement of 1.6e-3 Ha ([VQE](https://github.com/HiteshGhanchi/qsim-gpu/blob/main/bench/results/tesla-t4/vqe_h2_4q_cuda.json)).
  On the laptop GPU, LiH is within 1.7e-10 Ha of the exact energy of its active space (CASCI) in complex128.
- **Tested and checked against two references.** The full suite (571 passed, 2 skipped) passes on a Tesla T4 in the
  manual [Kaggle GPU workflow](https://github.com/HiteshGhanchi/qsim-gpu/actions/runs/48238587378). The NumPy backend
  matches Qiskit Aer within 1e-9 on random circuits up to 12 qubits, and the GPU matches NumPy up to 20 qubits
  ([how it is checked](#how-correctness-is-established)).

## Screenshots

[![The Results page of the website, with a chart for each benchmark](https://raw.githubusercontent.com/HiteshGhanchi/qsim-gpu/main/docs/img/site-results.png)](https://hiteshghanchi.github.io/qsim-gpu/results/)

*Results. Every chart names its GPU, driver and source file, and has a table with the same data.*

[![The playground after two gates of a Bell pair, showing 50% on 00 and 50% on 11](https://raw.githubusercontent.com/HiteshGhanchi/qsim-gpu/main/docs/img/site-playground.png)](https://hiteshghanchi.github.io/qsim-gpu/playground/)

*Playground. A Bell pair after both gates: 50.0% on 00 and 50.0% on 11, computed in the browser.*

[![The Learn page, which introduces qubits and amplitudes for readers who know classical computing](https://raw.githubusercontent.com/HiteshGhanchi/qsim-gpu/main/docs/img/site-learn.png)](https://hiteshghanchi.github.io/qsim-gpu/learn/)

*Learn. An introduction to qubits, amplitudes and entanglement for readers who know classical computing.*

## What is in it

| Part | What it does |
|---|---|
| `qsimgpu/gates.py` | Exact gate matrices (Qiskit conventions) and which memory-access family each gate belongs to |
| `qsimgpu/circuit.py` | A circuit as plain data: validated `Gate` records, builder methods, `inverse()`, `depth()` |
| `qsimgpu/backends/numpy_backend.py` | The reference simulator: simple, double precision, used to judge everything else |
| `qsimgpu/backends/cuda_backend.py` + `qsimgpu/kernels/*.cu` | The GPU simulator: CUDA C kernels compiled at run time through CuPy |
| `qsimgpu/passes/fusion.py` | Gate fusion: merge consecutive gates into one matrix, so the state is streamed fewer times |
| `qsimgpu/algorithms/` | GHZ, Grover, QFT, Shor (N = 15), teleportation, bit-flip code, VQE for H₂ and LiH |
| `bench/` | Benchmarks; every result is stored as JSON with the GPU, driver, CUDA and library versions |
| `tests/` | 300+ tests: CPU tests run anywhere, GPU tests skip themselves without a GPU |
| `docs/` | Decisions with evidence, environment, interview write-up, a file-by-file guide |
| `lessons/` | Beginner notes on qubits, gates and entanglement, with a small plain-Python simulator |

## How correctness is established

- **Two independent references.** The NumPy backend applies every gate with one general
  tensor contraction. Qiskit Aer is a separate, widely used simulator. The NumPy backend
  matches Aer exactly (tolerance 1e-9, no reordering or phase fixes) on random circuits up to
  12 qubits, and the GPU backend matches NumPy on random circuits up to 20 qubits.
- **Explicit matrices.** For small n, every gate on the GPU is compared with its full 2ⁿ × 2ⁿ
  matrix, built bit by bit.
- **Invariants.** The norm stays 1 after every gate, and running a circuit followed by its
  inverse returns the starting state.
- **Known answers.** H-H gives back |0⟩. Grover's success probability follows sin²((2k+1)θ).
  The QFT of a basis state matches the Fourier formula. Shor recovers period 4 for a = 7 and the
  factors 3 × 5. VQE matches exact diagonalisation of the H₂ Hamiltonian at all 45 bond
  lengths.
- **Measured tolerance.** The single-precision tolerance (1e-5) came from a measurement. The
  worst observed error over random depth-100 circuits up to 20 qubits was 5.5e-7.
- **Engines agree.** In the simulator comparison, qsim, Qiskit Aer and cuStateVec return the
  same ⟨Z⟩ value within 2.2e-7 on every circuit.

## Results

What the measurements show, in words (the numbers are in the generated tables below):

- **Memory bandwidth is the limit.** A general single-qubit gate runs at essentially the speed of a
  plain copy of the state (within a few percent either way; the copy kernel is a yardstick, not a
  strict ceiling). Once the state no longer fits in the GPU's L2 cache (around 18–20 qubits on
  these GPUs), each extra qubit doubles the time per gate. Below that, launch overhead dominates.
- **Moving fewer bytes is what helps.** Specialised kernels speed up exactly the gates where they
  read or write less memory (phase gates, CZ/CP, SWAP). Removing multiplications alone (X, CX, Rz)
  changes nothing.
- **Fusion helps at small widths only.** Merging gates on up to 2–3 qubits gives the best results;
  wider blocks probably need more arithmetic than the memory savings are worth on these GPUs (not
  profiled). The first fusion kernel was slower than no fusion at all, probably because its per-thread
  arrays didn't fit in registers; one compiled kernel per matrix size fixed it.
- **Double precision costs about its extra bytes on the T4.** complex128 takes 1.97–2.09× the time
  of complex64 for every operation tested (copy, X, Rz, H) at 20–26 qubits, so the H gate stays
  memory-bound. On the RTX 3050 Laptop, copy, X and Rz are about 2×, but H is 2.7–3.1×, because
  its FP64 arithmetic is slow on that GPU. An earlier T4 figure of 3.6–3.9× did not reproduce
  and should not be used. complex64 stays the default; its error stays around 1e-7.
- **Comparison with other simulators** uses the same circuits, the same precision and the same
  returned value on every engine, with Aer's qubit truncation off. It covers two GPUs, two circuit
  families and cuStateVec's general per-gate API only, so it isn't a general ranking.
  Two caveats. Each engine returns only one number, ⟨Z⟩ on qubit 0, which is exactly 0 for the QFT
  circuits, so agreement between engines is a weak check: an engine running the wrong circuit could
  still agree on 0. And the timing is not symmetric: Aer's timed region includes the job set-up
  (`sim.run(...).result()`) and a fresh state allocation on every repeat, while qsim reuses its
  allocated state and only resets it, so the comparison favours qsim somewhat. A reworked comparison
  (a fingerprint of the whole state, symmetric timing) and a re-run are planned but not done.

The tables below come from a 16 GB **Tesla T4** (Kaggle). The same tables for the 4 GB RTX 3050
Laptop GPU: `python -m bench.report --gpu nvidia-geforce-rtx-3050-laptop-gpu --print`.
They are generated from the JSON files by `python -m bench.report`. Each file also records
the GPU, driver, CUDA and library versions, live clocks and a bandwidth sanity check; files from an
unhealthy GPU are marked `"suspect"` and refused by the report. Results live in one folder per GPU
under `bench/results/`.

The T4 tables were measured on commit `85221cd` (version 0.1.0). The gate kernels in
`qsimgpu/kernels/gates.cu` have not changed since, but the backend, fusion and measurement code have,
so a re-run of all benchmarks on the current version is still to do.

<!-- report:start -->
_Generated by `python -m bench.report` from `bench/results/tesla-t4/`. Do not edit by hand._

**Hardware:** Tesla T4 (15360 MiB), driver 580.178.04, CUDA runtime 13000, Python 3.13.16, commit `85221cd`.
Bandwidth check: a 64 MiB copy reached 236 GB/s, 74% of the published 320 GB/s (NVIDIA T4 Tensor Core product brief (2020): 'up to 320 GB/s').

Copy bandwidth (B0): **251 GB/s**. The general single-qubit kernel on 26 qubits runs at **101.6–102.4% of a copy of the same state** (B3). Sources: `bench/results/tesla-t4/b0_bandwidth.json`, `bench/results/tesla-t4/b3_efficiency_general.json`.

Time for one H gate vs number of qubits (B2, `bench/results/tesla-t4/b2_scaling_complex64.json`):

| Qubits | ms per gate | effective GB/s |
|---|---|---|
| 10 | 0.016 | 1 |
| 14 | 0.018 | 14 |
| 18 | 0.016 | 266 |
| 20 | 0.076 | 219 |
| 22 | 0.291 | 230 |
| 24 | 1.2 | 233 |
| 26 | 4.6 | 234 |
| 28 | 18.6 | 231 |
| 30 | 76.0 | 226 |

Specialised kernels vs the general kernel, 26 qubits, same run (B4, `bench/results/tesla-t4/b4_specialised.json`):

| Gate | General (ms) | Specialised (ms) | Speedup |
|---|---|---|---|
| h (general both ways) | 4.6 | 4.6 | 1.00× |
| x | 4.6 | 4.6 | 1.00× |
| z | 4.6 | 2.2 | 2.08× |
| t | 4.6 | 2.2 | 2.08× |
| rz | 4.6 | 4.5 | 1.02× |
| cx | 2.3 | 2.3 | 1.00× |
| cz | 2.3 | 1.1 | 2.07× |
| cp | 2.3 | 1.1 | 2.07× |
| ccx | 1.1 | 1.1 | 0.99× |
| swap | 4.5 | 2.3 | 1.98× |
| mcz (all other qubits control) | 0.022 | 0.016 | 1.33× |

Gate fusion, 24 qubits (B5, `bench/results/tesla-t4/b5_fusion.json`):

| Circuit | Variant | Passes | Time (ms) | vs general |
|---|---|---|---|---|
| qft | unfused, general kernels | 312 | 236 | 1.00× |
| qft | unfused, specialised kernels | 312 | 132 | 1.78× |
| qft | fused m=1 | 312 | 132 | 1.78× |
| qft | fused m=2 | 288 | 123 | 1.92× |
| qft | fused m=3 | 155 | 187 | 1.26× |
| qft | fused m=4 | 104 | 1394 | 0.17× |
| qft | fused m=5 | 76 | 2778 | 0.08× |
| random_d100 | unfused, general kernels | 100 | 86.5 | 1.00× |
| random_d100 | unfused, specialised kernels | 100 | 60.3 | 1.43× |
| random_d100 | fused m=1 | 97 | 59.2 | 1.46× |
| random_d100 | fused m=2 | 79 | 50.6 | 1.71× |
| random_d100 | fused m=3 | 60 | 49.3 | 1.75× |
| random_d100 | fused m=4 | 44 | 281 | 0.31× |
| random_d100 | fused m=5 | 34 | 856 | 0.10× |

Precision (B6, `bench/results/tesla-t4/b6_precision.json`). Largest complex64 error vs the complex128 reference: 1.1e-07.

complex128 time ÷ complex64 time, median of 5 rounds (`bench/results/tesla-t4/b6_recheck.json`):

| Qubits | copy | X | Rz | H | H complex64 (ms) | H complex128 (ms) |
|---|---|---|---|---|---|---|
| 20 | 1.97× | 2.06× | 1.99× | 2.09× | 0.070 | 0.147 |
| 22 | 2.01× | 2.04× | 2.03× | 2.03× | 0.283 | 0.575 |
| 24 | 1.99× | 2.04× | 2.05× | 2.01× | 1.1 | 2.3 |
| 26 | 2.01× | 2.02× | 2.05× | 2.02× | 4.6 | 9.2 |

Same circuits on other simulators, single precision, every engine returns the same ⟨Z⟩ value, full state simulated, median of 7 runs, times in ms (B7, `bench/results/tesla-t4/b7_compare_*.json`; engines run: aer-cpu, aer-cpu-nofusion, aer-gpu, aer-gpu-nofusion, custatevec, qsim, qsim-fused):

| Circuit | Qubits | Aer CPU¹ | Aer GPU¹ | cuStateVec² | qsim | qsim + fusion |
|---|---|---|---|---|---|---|
| qft | 18 | 45.0 | 17.3 | 1.9 | 3.1 | 8.8 |
| qft | 20 | 169 | 34.1 | 10.6 | 4.9 | 10.9 |
| qft | 22 | 756 | 77.6 | 51.7 | 29.6 | 33.4 |
| qft | 24 | 3480 | 298 | 239 | 134 | 131 |
| random_d100 | 18 | 40.4 | 10.2 | 1.1 | 1.7 | 6.2 |
| random_d100 | 20 | 154 | 18.3 | 5.8 | 4.3 | 10.1 |
| random_d100 | 22 | 645 | 55.4 | 23.5 | 17.9 | 20.4 |
| random_d100 | 24 | 2473 | 213 | 89.2 | 62.7 | 57.5 |

¹ Faster of the runs with and without Aer's gate fusion. ² cuStateVec driven gate by gate through its general `apply_matrix` call.

Capacity (B8):

- complex64: **30 qubits** verified by norm and sampling; 31 qubits ran out of memory (`bench/results/tesla-t4/b8_scale_complex64.json`).
- complex128: **29 qubits** verified by norm and sampling; 30 qubits ran out of memory (`bench/results/tesla-t4/b8_scale_complex128.json`).

H₂ VQE (chemical accuracy is 1.6e-3 Ha):

- GPU, complex64: worst |VQE − exact| over 45 bond lengths **7.3e-05 Ha**, minimum at 0.75 Å (`bench/results/tesla-t4/vqe_h2_4q_cuda.json`).

<!-- report:end -->

**VQE for LiH** (STO-3G, Li 1s frozen, 2 electrons in 3 σ orbitals = 6 qubits, 8 UCCSD
parameters; `data/lih_hamiltonians.json`, 21 bond lengths from 1.0 to 3.0 Å). Measured on the
laptop (`bench/results/nvidia-geforce-rtx-3050-laptop-gpu/vqe_lih_*.json`):
- VQE matches the exact energy of the same active-space Hamiltonian (= CASCI) within **1.7e-10 Ha**
  at every point, on NumPy and on the GPU in complex128. The minimum is at 1.6 Å.
- Compared with *full* FCI it is off by up to 2.2e-3 Ha (at 1.0 Å, 1.3e-3 Ha at the minimum). That
  is the cost of the small active space, not of the VQE; it is above chemical accuracy at short
  bond lengths.
- On the GPU in complex64 the optimiser stalls (errors up to 3.5e-2 Ha). Single-precision energy
  noise (around 1e-6 Ha for 118 terms of an 8 Ha energy) swamps the finite-difference gradients.
  So LiH runs in complex128, which the GPU backend supports. H₂ (smaller energies, 15 terms) works
  in complex64.

## Install

Install from PyPI. The core needs only NumPy; extras add the rest:

```bash
pip install qsim-gpu                       # CPU only (NumPy backend)
pip install "qsim-gpu[gpu-cuda12,vqe]"     # + GPU backend and VQE
```

Pick `gpu-cuda12` or `gpu-cuda13` to match the CUDA version `nvidia-smi` shows for your driver
(Colab's current runtime is CUDA 13). Other extras: `vqe` (scipy), `compare` (Qiskit, Aer),
`chem` (PySCF, OpenFermion, only for regenerating Hamiltonians), `dev` (tests and tools).

**From source (development).** Clone the repository and install it in editable mode with the
development tools. Any Python from 3.12 works; the commands below use 3.14 with
[uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/HiteshGhanchi/qsim-gpu
cd qsim-gpu
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -e ".[dev,compare,gpu-cuda12]"
```

## Quick start

The package installs as `qsim-gpu` and is imported as `qsimgpu` (the shorter name `qsim` is
already taken on PyPI). The examples below continue from the `sim` and `bell` objects in
[Try it](#try-it).

Step-by-step views, for front ends that show the state after every gate:

```python
from qsimgpu import views

views.bloch_vector(sim, 0)              # (<X>, <Y>, <Z>) of qubit 0: (0, 0, 0) for half a Bell pair
views.marginal_probabilities(sim, [1])  # distribution of chosen qubits, reduced on the GPU
trace = views.step_trace(CudaBackend(2), bell)   # JSON-ready: probabilities + Bloch vectors per step
sim.run(bell, on_step=lambda i, gate, backend: print(i, gate.name))
```

Mid-circuit measurement, reset and classical conditions (teleportation, error correction):

```python
from qsimgpu.execution import run_shots

c = Circuit(2, n_clbits=2).h(0).measure(0, 0)   # measure qubit 0 into classical bit 0
c.x(1).c_if([0], 1).measure(1, 1)              # flip qubit 1 only if that bit was 1
bits = CudaBackend(2).run(c, rng=42)           # same seed -> same bits on every backend
counts = run_shots(CudaBackend(2), c, shots=1000, seed=1)   # {0b00: ~500, 0b11: ~500}
```

Bring your own circuits as OpenQASM 2 (hand-written parser, no extra dependency):

```python
from qsimgpu.qasm import from_qasm2, to_qasm2

circuit = from_qasm2(open("my_circuit.qasm").read())   # errors name the line and column
print(to_qasm2(circuit))
# With qiskit installed: qsimgpu.interop.qiskit.from_qiskit / to_qiskit / from_qasm3
```

## Runs in the browser

The NumPy backend (pure Python + NumPy) runs unchanged in [Pyodide](https://pyodide.org), Python
compiled to WebAssembly. `web/pyodide-check/` holds a test page and a Node.js script that install the
built wheel into Pyodide 314.0.8 (Python 3.14.2, NumPy 2.4.6) and compare its results with CPython:
they agree to 1e-15, and CI runs this check on every push. In a Chromium-based browser (Chrome 156
engine) on this laptop (`bench/results/browser/w6_pyodide_chromium.json`):

| Qubits | ms per gate (NumPy backend in the browser) |
|---|---|
| 10 | 0.050 |
| 14 | 0.156 |
| 18 | 1.684 |

The largest state that ran was 26 qubits. At 27 qubits the 2 GiB complex128 array is over 32-bit
WebAssembly's limit, so the NumPy backend in the browser tops out at 26 qubits. CUDA kernels never
run in the browser; the GPU numbers in this README are from stored runs on the named GPUs.

### Browser compatibility

| Browser | Status | Evidence |
|---|---|---|
| Chromium-based (Chrome 156 engine) | Works. Measured. Bell, GHZ and last-step Bloch values agree with CPython within 3.3e-16. | Timings above; `bench/results/browser/w6_pyodide_chromium.json` |
| Chrome 158 | Works. Measured on the same laptop on another day, 2.2–2.7× slower than Chrome 156. | `bench/results/browser/w6_pyodide_chrome158.json`. The stored note says the machine's state is the likelier cause than the browser. |
| Firefox | Not tested yet. Unmeasured: it may or may not work. | None |
| Safari and mobile browsers | Not tested. | None |

### Help test Firefox and other browsers

1. Open https://hiteshghanchi.github.io/qsim-gpu/playground/ in the browser.
2. Press **Load the engine**.
3. Keep **Bell pair** selected and press **Next gate** twice. The result should be 50.0% on 00 and
   50.0% on 11.
4. Open the [Browser report](https://github.com/HiteshGhanchi/qsim-gpu/issues/new?template=browser-report.yml)
   issue form and fill it in: the browser and version, whether the engine loaded, the
   "Engine ready" line, the result, and the largest qubit count you tried.

## Development

Tests and benchmarks:

<details>
<summary>Commands</summary>

```bash
.venv/bin/pytest -m "not gpu"        # CPU tests (run anywhere)
.venv/bin/pytest -m gpu              # GPU tests (NVIDIA GPU + CuPy)
.venv/bin/python -m bench.run_all    # every benchmark, results in bench/results/
```

`scripts/gpu_cloud_run.sh` runs the tests and all benchmarks on a cloud GPU: on a free Kaggle T4
with `python scripts/kaggle_run.py push`, or on Colab with `notebooks/colab_run.ipynb` (the notebook
has not been run on Colab yet; the manual Kaggle workflow has been run).
`python -m bench.report` then rewrites the result tables in this README from the JSON files.

</details>

## How GPU code is checked without a GPU in CI

GitHub's free runners have no GPU. `scripts/make_goldens.py` stores the GPU's outputs for a fixed
set of circuits, plus a SHA-256 of every kernel file, in `tests/data/goldens/`. CI recomputes each
circuit with the NumPy reference and compares, and it fails if a kernel changed since the goldens
were made. The goldens are regenerated on a GPU (`python scripts/make_goldens.py`, locally or
through the manual Kaggle workflow).

## Conventions

- Qubit 0 is the least significant bit of a state index (same as Qiskit).
- Pauli strings are written with the highest qubit first: `"XIZY"` means Y on qubit 0.
- Gate definitions follow Qiskit. Rz(θ) = diag(e^{−iθ/2}, e^{iθ/2}).
- GPU state is complex64 by default (complex128 optional). The reference is complex128.

## Limitations

- The comparison above covers two GPUs, two circuit families and cuStateVec's general
  per-gate API only. It doesn't show that qsim beats these libraries in general. Aer and
  cuStateVec do much more (noise, shots, batching, multi-GPU, many specialised routines).
- Shor's multiplication circuits are hard-coded for N = 15. It demonstrates the algorithm, not
  general factoring.
- H₂ in a minimal basis is exactly solvable classically, which is why it's the validation case.
  With two electrons, UCCSD can represent the exact ground state, so matching it shows correctness,
  not quantum advantage.
- Single GPU only. No noise models or density matrices.
- Benchmarks come from two GPUs only: a 4 GB RTX 3050 Laptop and a 16 GB Tesla T4 on Kaggle.

## Contributing

Bug reports, questions and feedback are welcome in the
[issue tracker](https://github.com/HiteshGhanchi/qsim-gpu/issues). For browser results, use the
[Browser report](https://github.com/HiteshGhanchi/qsim-gpu/issues/new?template=browser-report.yml) form.
