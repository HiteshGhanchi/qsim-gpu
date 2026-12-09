# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack
Plain static HTML, CSS and ES modules, no framework and no bundler. One small Python script turns
`bench/results/` JSON into the data files the pages read. Deploys to GitHub Pages from a workflow,
under the path `/qsim-gpu/`, so every URL is relative. (Assumed from the owner's brief; labelled as inferred.)

## Users
- Primary: a hiring manager, engineer or researcher who opens the link from a CV or the GitHub repo and
  has about one minute. They want proof that the project is real, measured and honest.
- Secondary: a curious developer new to quantum (the owner is one) who wants to click a circuit and see
  what the state does, with classical analogies.
- Tertiary: a performance-minded GPU reader who wants the methodology and the raw result files.

## Product Purpose
Show and let people try qsim-gpu, a from-scratch GPU quantum circuit simulator (Python plus hand-written
CUDA kernels). The research question: where does a GPU statevector simulator spend its time, and how close
can it get to memory bandwidth? Success: a visitor sees a real measured chart in the first screen, believes
it because the GPU, driver and source file are named, and can run a circuit in the browser.

## Positioning
A measured study, not a marketing claim. Every figure traces to a stored result file; limits are stated up
front. A neighbouring project could not truthfully copy the combination of per-gate memory-bandwidth
analysis, a fair comparison with stated caveats, and a live NumPy backend running in the visitor's browser.

## Operating Context
- The package is version 0.3.1, published on PyPI as `qsim-gpu` (`pip install qsim-gpu`).
- Benchmarks ran on a 16 GB Tesla T4 (Kaggle) and a 4 GB RTX 3050 Laptop GPU. The visitor's browser runs
  only the NumPy backend through Pyodide (limit 26 qubits; the UI stops at a smaller number).
- Browser timings exist only for Chromium-based engines. Firefox is unmeasured.

## Capabilities and Constraints
- Pages: landing, playground, results, learn.
- Playground: circuit builder, live state view (marginal probabilities, Bloch vectors, step trace v1),
  step-through, presets (Bell, GHZ, H-H interference, Grover, QFT, teleportation), OpenQASM 2 paste/export.
- No cookies, no third-party scripts, fonts or trackers. Refuses `file://`. Works without JavaScript as a
  readable static site (the playground shows a proper no-JS state).
- No invented numbers: figures come from `bench/results/` or a passing test through a committed script.
- Never claim speedup over Aer or cuStateVec beyond the stored comparison and its caveats. Never use the
  T4 complex128 figure of 3.6-3.9x (did not reproduce). No quantum-speedup claim. Shor is hard-coded for N = 15.

## Brand Commitments
Name `qsim-gpu`, import `qsimgpu`, MIT licence. Voice: plain, confident, specific; limits stated without
apology. No AI attribution anywhere in the site, its code or its copy.

## Evidence on Hand
`bench/results/tesla-t4/`, `bench/results/nvidia-geforce-rtx-3050-laptop-gpu/`, `bench/results/browser/`
(each file records GPU, driver, CUDA, library versions); `docs/WRITEUP.md`, `docs/ROUND2_SUMMARY.md`,
`lessons/teaching.md`; `web/pyodide-check/`. Absent: user testimonials, download counts, PyPI stats. Do not fabricate.

## Product Principles
1. Proof before prose: a stored measurement leads the first screen.
2. Every number names its source file and its machine.
3. State the limits next to the claim, in the same plain voice.
4. Intuition first, jargon second, for a reader new to quantum.
5. Nothing loads or runs until it is needed (Pyodide only on request).

## Accessibility & Inclusion
Semantic HTML, keyboard operable, visible focus, contrast checked in both themes, light and dark follow the
system, reduced motion respected, every chart has a table equivalent. Readable on a phone.
