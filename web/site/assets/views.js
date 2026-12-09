// Turns data/results.json into chart configurations. Nothing here contains a measured number.
import { fmtMs, fmtX, fmtSci } from "./chart.js";

export async function loadData() {
  const res = await fetch(new URL("../data/results.json", import.meta.url));
  if (!res.ok) throw new Error(`data/results.json: HTTP ${res.status}`);
  return res.json();
}

export const ENGINE_LABEL = {
  qsim: "qsim-gpu", "qsim-fused": "qsim-gpu + fusion", custatevec: "cuStateVec (per-gate API)",
  "aer-gpu": "Aer GPU", "aer-cpu": "Aer CPU",
};

/** One row per engine for a circuit at n qubits. Aer = faster of its fusion-on and fusion-off runs. */
export function compareRows(cmp, circuit, n) {
  const at = (key) => cmp.series[key]?.find((r) => r.circuit === circuit && r.n === n)?.ms;
  const best = (a, b) => {
    const v = [at(a), at(b)].filter((x) => x != null);
    return v.length ? Math.min(...v) : undefined;
  };
  const rows = [
    { key: "qsim", ms: at("qsim") }, { key: "qsim-fused", ms: at("qsim-fused") },
    { key: "custatevec", ms: at("custatevec") },
    { key: "aer-gpu", ms: best("aer-gpu", "aer-gpu-nofusion") },
    { key: "aer-cpu", ms: best("aer-cpu", "aer-cpu-nofusion") },
  ].filter((r) => r.ms != null);
  return rows.map((r) => ({ ...r, label: ENGINE_LABEL[r.key] })).sort((a, b) => a.ms - b.ms);
}

export const comparisonSizes = (cmp) =>
  [...new Set(cmp.series.qsim.map((r) => r.n))].sort((a, b) => a - b);
export const comparisonCircuits = (cmp) => [...new Set(cmp.series.qsim.map((r) => r.circuit))];
export const circuitName = (c) => (c === "qft" ? "QFT" : c.startsWith("random") ? "random circuit" : c);

/** Config for the time-per-gate bar chart of one GPU. */
export function timeBars(gpuData) {
  const rows = gpuData.scaling.rows;
  const base = rows[0].ms;
  const knee = rows.find((r) => r.ms > 2 * base)?.n ?? rows[0].n;
  const last = rows.at(-1);
  const bars = rows.map((r) => ({ label: String(r.n), value: r.ms, cls: r.n >= knee ? "bar-a" : "bar-4",
    text: `${fmtMs(r.ms)} ms` }));
  const refStart = rows.findIndex((r) => r.n >= knee);
  const ref = rows.slice(refStart).map((r, i) => ({ x: refStart + i, y: last.ms / 2 ** (last.n - r.n) }));
  return { bars, ref, knee, last, valueLabels: [bars.length - 1], base };
}

/** The headline sentences for the landing page, as arrays of text/strong parts with sources. */
export function facts(d) {
  const t4 = d.gpus.t4, hl = d.headlines;
  const pct = (x) => `${(100 * x).toFixed(1)}%`;
  const spec = Object.fromEntries(t4.specialised.rows.map((r) => [r.case, r.speedup]));
  const fus = (circuit, variant) => t4.fusion.rows.find((r) => r.circuit === circuit && r.variant === variant)?.speedup;
  const sc = t4.scaling.rows;
  const r29 = sc.find((r) => r.n === 29), r30 = sc.find((r) => r.n === 30);
  const h2 = d.vqe.h2;
  const numpyH2 = h2.find((v) => v.backend === "numpy"), gpuH2 = h2.find((v) => v.backend === "cuda");
  const [lo, hi] = hl.h_fraction_of_copy;
  const [bwFile, effFile] = [t4.bandwidth.sources[0], t4.bandwidth.sources[1]];
  return [
    { parts: ["A general single-qubit gate on ", t4.bandwidth.efficiency_n, " qubits runs at ", ["strong", `${pct(lo)}–${pct(hi)}`],
      " of the speed of simply copying the same state, and at ", ["strong", pct(hl.h_fraction_of_published)],
      ` of the ${t4.machine.name}'s published ${hl.published_GBps} GB/s. Memory, not arithmetic, sets the speed.`],
      src: [bwFile, effFile, t4.scaling.source] },
    { parts: ["Once the state outgrows the cache, every extra qubit doubles the time: going from ", r29.n, " to ", r30.n,
      " qubits takes a gate from ", ["strong", `${fmtMs(r29.ms)} ms`], " to ", ["strong", `${fmtMs(r30.ms)} ms`], ", a factor of ",
      ["strong", fmtX(r30.ms / r29.ms)], "."], src: [t4.scaling.source] },
    { parts: ["Gates that can leave half the state untouched (phase gates, CZ) run ", ["strong", fmtX(spec.z)],
      " faster with a specialised kernel. Removing only arithmetic (X, Rz) changed nothing: ", fmtX(spec.x), " and ",
      fmtX(spec.rz), "."], src: [t4.specialised.source] },
    { parts: ["Specialised kernels plus fusing neighbouring gates into one pass sped the ", t4.fusion.n, "-qubit QFT up by ",
      ["strong", fmtX(hl.best_fusion_qft.speedup)], " and a random circuit by ", ["strong", fmtX(hl.best_fusion_random.speedup)],
      " over the general-kernel baseline. Specialised kernels alone gave ", fmtX(fus("qft", "unfused, specialised kernels")), " and ",
      fmtX(fus("random_d100", "unfused, specialised kernels")), ". Fusion helped only for narrow blocks: width 4 ran at ", fmtX(fus("qft", "fused m=4")),
      " of the baseline speed on the QFT."], src: [t4.fusion.source] },
    { parts: [["strong", `${hl.max_qubits_c64} qubits`], " in single precision (complex64) and ", ["strong", `${hl.max_qubits_c128}`],
      ` in double precision fit on the ${t4.machine.memory.replace(" MiB", "")} MiB ${t4.machine.name}, verified by norm and sampling.`],
      src: [t4.capacity.complex64.source, t4.capacity.complex128.source] },
    { parts: ["VQE for H₂ matches exact diagonalisation to ", ["strong", `${fmtSci(numpyH2.max_abs_error)} Ha`],
      " on the NumPy backend and to ", ["strong", `${fmtSci(gpuH2.max_abs_error)} Ha`], " in single precision on the T4 GPU, against a chemical-accuracy target of ",
      `${fmtSci(d.chemical_accuracy_Ha)} Ha.`], src: [numpyH2.source, gpuH2.source] },
  ];
}
