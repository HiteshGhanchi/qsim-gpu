# qsim-gpu: one-page summary

**What.** A GPU statevector quantum circuit simulator written from scratch (Python + CUDA C via
CuPy), checked against a NumPy reference and Qiskit Aer, running Grover, QFT, Shor for N = 15
and VQE for the H₂ molecule.

**Why.** Simulating n qubits takes 2ⁿ complex numbers, so each qubit doubles memory and time.
The project asks where a GPU simulator spends its time and how close it gets to the hardware's
memory-bandwidth limit.

**Key insight.** A gate is one streaming pass over the state with about one flop per byte, so
the simulator is memory-bound. The minimum time per gate is 16 · 2ⁿ bytes (complex64) divided by
achievable bandwidth, measured with a copy kernel.

**How it works.** A circuit is plain data (validated `Gate` records). Two backends implement
one interface: a double-precision NumPy reference that applies every gate with one tensor
contraction, and a CUDA backend where each thread owns one independent group of amplitudes (the
"insert a zero bit" index trick, 64-bit indices, no synchronisation). Measurement uses two-pass
chunked sampling, so it never needs a second full-size array. Pauli expectations are one pass
using bit masks, summed in double.

**Correctness.** The NumPy reference matches Aer exactly on random circuits (no reordering or
phase fixes), and the GPU matches NumPy on random circuits up to 20 qubits. Every gate is checked
against explicit matrices. Norm and inverse invariants hold. Algorithms give their known answers.
VQE matches exact diagonalisation of H₂ at 45 bond lengths (within 1.4e-10 Ha on CPU and
7.3e-5 Ha on the T4 in single precision, against a 1.6e-3 Ha requirement). The single-precision tolerance came from
a measurement (worst error 5.5e-7).

**Optimisations, each measured before/after** (headline GPU: 16 GB Tesla T4 on Kaggle; files in
`bench/results/tesla-t4/`, laptop results in `bench/results/nvidia-geforce-rtx-3050-laptop-gpu/`).
0. Baseline: a general single-qubit gate on 26 qubits moves data at 234 GB/s, the same as a plain
   copy of the state measured in the same run (230 GB/s) and 73% of the T4's published 320 GB/s
   peak. On the laptop GPU: 99.5–99.8% of copy speed.
1. Specialised kernels per gate family. Cutting arithmetic gained nothing; cutting bytes gained
   about 2× (T4: 2.07–2.08× for phase gates, CZ, CP; 1.98× for SWAP). That's the proof of
   memory-boundness.
2. Gate fusion. The first version was slower despite fewer passes, probably because of register
   spills (not profiled). With one compiled kernel per matrix size, the two optimisations separate
   as follows on the T4 (24 qubits, against the general-kernel baseline). Specialised kernels run
   the QFT 1.78× and a random circuit 1.43× faster. Fusion at the default width of 2 adds about
   1.08× (QFT) and 1.19× (random) on top of them. Together they give 1.92× (QFT) and 1.71×
   (random). Width 3 is slower than width 2 for the QFT (1.26× against the baseline).
3. Precision: complex128 costs one qubit of capacity. On the T4 it costs its extra bytes, about 2×
   per operation (1.97–2.09×, re-checked; an earlier 3.6–3.9× did not reproduce). On the laptop the
   H gate is 2.7–3.1× because its FP64 arithmetic is slow.

**Fair comparison** (T4, same circuits, single precision, same returned value, full state on every
engine; each engine's time is the best of its runs, so qsim's unfused and fused runs and Aer's runs
with and without fusion): from 20 qubits up qsim was 1.3–2.2× faster than cuStateVec driven through
its general per-gate API and 2.3–6.9× faster than Qiskit Aer GPU. At 18 qubits and below cuStateVec
was faster.

Two caveats. Each engine returns only one number, ⟨Z0⟩, which is exactly 0 for the QFT circuits, so
"the engines agree" is a weak check: an engine running the wrong circuit could still agree on 0.
Timing is also not symmetric. Aer's timed region includes job set-up and a fresh state allocation on
every repeat, while qsim reuses its allocated state and only resets it, so the comparison favours qsim
somewhat. A reworked comparison (a fingerprint of the whole state, symmetric timing) and a re-run are
planned but not done. The T4 numbers come from commit `85221cd` (version 0.1.0); the gate kernels have
not changed since, but the rest of the code has, so the benchmarks need a re-run on the current version.

**Scale.** 30 qubits in complex64 and 29 in complex128 on the 16 GB T4 (28 and 27 on the 4 GB
laptop GPU), each verified by norm and sampling.

**Honest limits.** Two GPUs, two circuit families, and cuStateVec's general API only, so this is
not a general ranking of simulators.
Shor's arithmetic is hard-coded for 15. H₂ is a validation case, not a quantum advantage.
