import { h, mount, figure, logBars, hBars, lineChart, dataTable, gpuCaption, REPO, cudaStr, fmtMs, fmtX, fmtSci } from "./chart.js";
import { loadData, timeBars, compareRows, comparisonSizes, comparisonCircuits, circuitName, ENGINE_LABEL } from "./views.js";

const $ = (id) => document.getElementById(id);
const pct = (x, d = 1) => `${(100 * x).toFixed(d)}%`;
const GiB = (b) => `${(b / 2 ** 30).toFixed(b >= 2 ** 30 ? (b % 2 ** 30 ? 1 : 0) : 2)} GiB`;
const srcLink = (path) => h("a", { href: `${REPO}/blob/main/${path}` }, h("code", { text: path }));
const sourcesLine = (list) => h("p", { class: "sources" }, "Source: ", list.flatMap((s, i) => [i ? ", " : "", srcLink(s)]));
const machineOf = (d, source) => (source.includes("tesla-t4") ? d.gpus.t4.machine : d.gpus.laptop.machine);
const setFinding = (id, ...nodes) => { $(`find-${id}`).replaceChildren(...nodes.flat().map((n) => (n?.nodeType ? n : document.createTextNode(String(n))))); };
const strong = (t) => h("strong", { text: t });

function select(label, id, options, value, onChange) {
  const sel = h("select", { id }, options.map(([v, t]) => h("option", { value: String(v), text: t, selected: String(v) === String(value) })));
  sel.addEventListener("change", () => onChange(sel.value));
  return h("div", {}, h("label", { for: id, text: label }), sel);
}
function seg(label, name, options, value, onChange) {
  const lab = h("span", { class: "muted", style: "font-size:.92rem", id: `${name}-lbl`, text: label });
  const box = h("div", { class: "seg", role: "radiogroup", "aria-labelledby": `${name}-lbl` }, options.map(([v, t]) => {
    const input = h("input", { type: "radio", name, value: String(v), checked: String(v) === String(value) });
    input.addEventListener("change", () => onChange(v));
    return h("label", {}, input, h("span", { text: t }));
  }));
  return h("div", {}, lab, box);
}
const controlsRow = (...kids) => h("div", { class: "controls" }, ...kids);

/** Mounts a fig with a draw function that is redrawn on resize and theme change. */
function chartFig(title, id, draw) {
  const fig = figure({ title, id });
  const handle = mount(fig.mount, draw);
  return { fig, redraw: handle.redraw };
}

const state = { gpu: "t4", cmpCircuit: "qft", cmpN: 24, precN: null, fusionCircuit: "qft" };

/* ---------------- sections ---------------- */

function renderMethod(d) {
  const rows = Object.values(d.gpus).map((g) => {
    const m = g.machine;
    return [m.name, m.memory.replace(" MiB", " MiB"), m.driver, cudaStr(m.cuda_runtime), m.date, m.git_commit,
      m.published_GBps ? `${m.copy_64MiB_GBps.toFixed(0)} GB/s (${pct(m.copy_64MiB_GBps / m.published_GBps, 0)} of published ${m.published_GBps})`
        : `${m.copy_64MiB_GBps.toFixed(0)} GB/s (no published figure recorded)`];
  });
  const t = dataTable(["GPU", "Memory", "Driver", "CUDA runtime", "Run date", "Commit", "64 MiB copy check"], rows,
    "The two machines behind every GPU chart");
  t.classList.add("machines-table");
  $("figs-method").replaceChildren(t, h("p", { class: "sources" }, "Source: ",
    Object.values(d.gpus).flatMap((g, i) => [i ? ", " : "", srcLink(g.machine.env_source)]),
    ". The T4 is a Kaggle machine and the laptop GPU is the development machine. Published bandwidth: ",
    Object.values(d.gpus).map((g) => `${g.machine.name}: ${g.machine.published_source ?? "not recorded"}`).join("; "), "."));
  $("find-method").replaceChildren();
}

function renderBandwidth(d, gk) {
  const g = d.gpus[gk], bw = g.bandwidth, m = g.machine;
  const gen = bw.efficiency.filter((e) => /^(h|rz|x)_/.test(e.case));
  const lo = Math.min(...gen.filter((e) => e.case.startsWith("h_")).map((e) => e.fraction_of_copy));
  const hi = Math.max(...gen.filter((e) => e.case.startsWith("h_")).map((e) => e.fraction_of_copy));
  setFinding("bandwidth", `On the ${m.name} a copy of a ${bw.efficiency_n}-qubit state reaches `, strong(`${bw.achievable_GBps.toFixed(0)} GB/s`),
    `. A general single-qubit H gate on the same state runs at `, strong(`${pct(lo)}–${pct(hi)}`), " of that, whichever qubit it targets: it is memory-bound.");

  const A = chartFig(`Copy bandwidth against state size, ${m.name}`, "fig-copy", (w) => lineChart(w, {
    series: [{ k: "a", pts: bw.copy_curve.map((r) => ({ x: r.n, y: r.GBps })), dots: true }],
    xTitle: "qubits (state size doubles per qubit)", yTitle: "GB/s of a copy kernel",
    desc: `Line chart: copy kernel bandwidth from ${bw.copy_curve[0].n} to ${bw.copy_curve.at(-1).n} qubits on a ${m.name}, rising then levelling near ${bw.achievable_GBps.toFixed(0)} GB/s.`,
  }));
  A.fig.setLegend([]);
  A.fig.setTable(["Qubits", "Copy GB/s"], bw.copy_curve.map((r) => [r.n, r.GBps.toFixed(1)]));
  A.fig.setCaption(...gpuCaption(m, [bw.sources[0]], `Small buffers are limited by launch cost, large ones by memory. “Achievable” is the best copy at ${bw.definition}.`));

  const label = { h_high_target: "H, highest qubit", h_low_target: "H, qubit 0", rz_high_target: "Rz", x_high_target: "X", cz: "CZ", cx: "CX", swap: "SWAP" };
  const B = chartFig(`Gate speed as a share of copy speed, ${bw.efficiency_n} qubits, ${m.name}`, "fig-eff", (w) => hBars(w, {
    rows: bw.efficiency.map((e) => ({ label: label[e.case] ?? e.case, value: 100 * e.fraction_of_copy, cls: "bar-a", text: pct(e.fraction_of_copy) })),
    xTitle: "% of copy speed (effective GB/s)",
    desc: "Bar chart of each gate's effective bandwidth as a percentage of the copy kernel: " + bw.efficiency.map((e) => `${label[e.case] ?? e.case} ${pct(e.fraction_of_copy)}`).join(", "),
  }));
  B.fig.setLegend([]);
  B.fig.setTable(["Gate", "Effective GB/s", "Share of copy"], bw.efficiency.map((e) => [label[e.case] ?? e.case, e.GBps.toFixed(1), pct(e.fraction_of_copy)]));
  B.fig.setCaption(...gpuCaption(m, [bw.sources[1]],
    "“Effective” counts every amplitude as read and written once. Gates that touch only half the state finish in about half the time, so they score well above 100% on this yardstick."));
  const frag = [A.fig.root, B.fig.root, sourcesLine(bw.sources)];
  $("figs-bandwidth").replaceChildren(...frag);
  A.redraw(); B.redraw();
}

function renderScaling(d, gk) {
  const g = d.gpus[gk], m = g.machine, sc = g.scaling;
  const t = timeBars(g);
  const post = sc.rows.filter((r) => r.n >= t.knee);
  const ratios = post.slice(1).map((r, i) => r.ms / post[i].ms);
  setFinding("scaling", `From ${t.knee} qubits up, going one qubit larger multiplies the time per gate by `, strong(`${Math.min(...ratios).toFixed(2)}–${Math.max(...ratios).toFixed(2)}×`),
    ` (${sc.rows.at(-1).n} qubits: ${fmtMs(sc.rows.at(-1).ms)} ms). Below ${t.knee} qubits the time is flat at about ${fmtMs(t.base)} ms.`);
  const A = chartFig(`Time per ${sc.gate.toUpperCase()} gate, ${m.name}`, "fig-time", (w) => logBars(w, {
    rows: t.bars, ref: t.ref, refLabel: "doubles per qubit", yTitle: "ms per gate (log scale)", xTitle: "qubits", labelEvery: w < 480 ? 4 : 2, valueLabels: t.valueLabels,
    desc: `Log-scale bar chart of the time per H gate on a ${m.name}, ${sc.rows[0].n} to ${t.last.n} qubits.`,
  }));
  A.fig.setLegend([{ name: `doubling regime, from ${t.knee} qubits`, color: "accent" }, { name: "flat regime", color: "s4" }]);
  A.fig.setTable(["Qubits", "ms per gate", "Effective GB/s", "Step ratio"], sc.rows.map((r, i) => [r.n, fmtMs(r.ms), r.GBps.toFixed(0), i ? (r.ms / sc.rows[i - 1].ms).toFixed(2) : ""]));
  A.fig.setCaption(...gpuCaption(m, [sc.source], "Dashed line: exact doubling per qubit anchored at the largest size. Complex64, one H gate on a middle qubit."));
  const B = chartFig(`Effective bandwidth against qubits, ${m.name}`, "fig-gbps", (w) => lineChart(w, {
    series: [{ k: "a", pts: sc.rows.map((r) => ({ x: r.n, y: r.GBps })), dots: true }], xTitle: "qubits", yTitle: "effective GB/s",
    desc: `Line chart: effective bandwidth of the H gate against qubits on a ${m.name}, rising to a plateau.`,
  }));
  B.fig.setLegend([]);
  B.fig.setTable(["Qubits", "Effective GB/s"], sc.rows.map((r) => [r.n, r.GBps.toFixed(1)]));
  B.fig.setCaption(...gpuCaption(m, [sc.source], "The same data as above, as bytes moved per second. It climbs while the state is small and levels off once the GPU is streaming from memory."));
  $("figs-scaling").replaceChildren(A.fig.root, B.fig.root);
  A.redraw(); B.redraw();
}

function renderSpecialised(d, gk) {
  const g = d.gpus[gk], m = g.machine, sp = g.specialised;
  const by = Object.fromEntries(sp.rows.map((r) => [r.case.split(" ")[0], r]));
  const half = sp.rows.filter((r) => Math.abs(r.touched - 0.5) < 1e-9 && r.speedup > 1.3);
  setFinding("specialised", `Kernels that touch half of the state run `, strong(`${Math.min(...half.map((r) => r.speedup)).toFixed(2)}–${Math.max(...half.map((r) => r.speedup)).toFixed(2)}×`), " faster. ",
    `Kernels that only cut arithmetic (X ${fmtX(by.x.speedup)}, Rz ${fmtX(by.rz.speedup)}) gain nothing. Bytes decide the speed, arithmetic does not.`);
  const A = chartFig(`Speedup of specialised over general kernels, ${sp.n} qubits, ${m.name}`, "fig-spec", (w) => hBars(w, {
    rows: sp.rows.map((r) => ({ label: r.case.replace(/ \(.*\)/, ""), value: r.speedup, cls: r.speedup > 1.3 ? "bar-a" : "bar-2", text: fmtX(r.speedup) })),
    xTitle: "speedup (higher is better; 1× = no change)",
    desc: "Bar chart of speedups: " + sp.rows.map((r) => `${r.case} ${fmtX(r.speedup)}`).join(", "),
  }));
  A.fig.setLegend([{ name: "kernel reads and writes fewer bytes", color: "accent" }, { name: "same bytes, less or equal arithmetic", color: "s2" }]);
  A.fig.setTable(["Gate", "General ms", "Specialised ms", "State touched", "Speedup"], sp.rows.map((r) => [r.case, fmtMs(r.general_ms), fmtMs(r.specialised_ms), pct(r.touched, 0), fmtX(r.speedup)]));
  A.fig.setCaption(...gpuCaption(m, [sp.source], "General and specialised kernels timed back to back on the same state, so both saw the same clocks. “State touched” is the share of amplitudes the specialised kernel reads and writes."));
  $("figs-specialised").replaceChildren(A.fig.root);
  A.redraw();
}

function renderFusion(d, gk) {
  const g = d.gpus[gk], m = g.machine, fu = g.fusion;
  const circuits = [...new Set(fu.rows.map((r) => r.circuit))];
  if (!circuits.includes(state.fusionCircuit)) state.fusionCircuit = circuits[0];
  const rowsFor = (rows, c) => rows.filter((r) => r.circuit === c);
  const best = (rows) => rows.reduce((a, b) => (b.speedup > a.speedup ? b : a));
  const cur = rowsFor(fu.rows, state.fusionCircuit), b = best(cur);
  const spec = cur.find((r) => r.variant === "unfused, specialised kernels");
  const split = spec && b.speedup > spec.speedup
    ? `That includes the specialised kernels, which alone give ${fmtX(spec.speedup)}; fusing adds ${fmtX(b.speedup / spec.speedup)} on top. ` : "";
  setFinding("fusion", `On ${fu.n} qubits the best setting for the ${circuitName(state.fusionCircuit)} is `, strong(b.variant), `, ${fmtX(b.speedup)} over the general-kernel baseline. `, split,
    `Variants slower than not fusing at all (below 1×): ${cur.filter((r) => r.speedup < 1).map((r) => r.variant).join(", ") || "none"}.`);
  const ctl = controlsRow(select("Circuit", "fusion-circuit", circuits.map((c) => [c, circuitName(c)]), state.fusionCircuit, (v) => { state.fusionCircuit = v; renderFusion(d, state.gpu); $("fusion-circuit").focus(); }));
  const A = chartFig(`Speedup from fusion, ${fu.n}-qubit ${circuitName(state.fusionCircuit)}, ${m.name}`, "fig-fusion", (w) => hBars(w, {
    rows: cur.map((r) => ({ label: r.variant.replace("unfused, ", "").replace(" kernels", ""), value: r.speedup, cls: r.speedup >= b.speedup - 1e-9 ? "bar-a" : "bar-2", text: fmtX(r.speedup) })),
    xTitle: "speedup over unfused, general kernels (higher is better)",
    desc: "Bar chart of speedups: " + cur.map((r) => `${r.variant} ${fmtX(r.speedup)}`).join(", "),
  }));
  A.fig.setLegend([{ name: "best variant", color: "accent" }, { name: "others", color: "s2" }]);
  A.fig.setTable(["Variant", "Passes over the state", "ms", "Speedup"], cur.map((r) => [r.variant, r.passes, fmtMs(r.ms), fmtX(r.speedup)]));
  A.fig.setCaption(...gpuCaption(m, [fu.source], "“m” is the width of the fused block in qubits. Complex64. “Passes” counts how many times the whole state is streamed."));
  const nodes = [ctl, A.fig.root];

  // Before and after the kernel fix: the stored "before" run exists for one GPU only.
  const lap = d.gpus.laptop.fusion;
  if (lap.v1_rows) {
    const lm = d.gpus.laptop.machine;
    const widths = lap.rows.filter((r) => r.circuit === state.fusionCircuit && /^fused m=[2-9]/.test(r.variant));
    const rowsB = widths.map((r) => {
      const v1 = lap.v1_rows.find((x) => x.circuit === r.circuit && x.variant === r.variant);
      return { variant: r.variant, before: v1.speedup, after: r.speedup, beforeMs: v1.ms, afterMs: r.ms };
    });
    const w3 = rowsB.find((r) => r.variant === "fused m=3");
    const B = chartFig(`Fusion before and after the kernel fix, ${circuitName(state.fusionCircuit)}, ${lm.name}`, "fig-v1", (w) => hBars(w, {
      rows: rowsB.flatMap((r) => [
        { label: `${r.variant.replace("fused ", "")} before`, value: r.before, cls: "bar-2", text: fmtX(r.before) },
        { label: `${r.variant.replace("fused ", "")} after`, value: r.after, cls: "bar-a", text: fmtX(r.after) }]),
      xTitle: "speedup over unfused general kernels (higher is better)",
      desc: "Bar chart comparing the first fusion kernel with the fixed one for each fused width: " + rowsB.map((r) => `${r.variant}: ${fmtX(r.before)} before, ${fmtX(r.after)} after`).join("; "),
    }));
    B.fig.setLegend([{ name: "first kernel (before the fix)", color: "s2" }, { name: "one compiled kernel per matrix size", color: "accent" }]);
    B.fig.setTable(["Variant", "Before: ms", "Before: speedup", "After: ms", "After: speedup"],
      lap.rows.filter((r) => r.circuit === state.fusionCircuit && r.variant.startsWith("fused")).map((r) => {
        const v1 = lap.v1_rows.find((x) => x.circuit === r.circuit && x.variant === r.variant);
        return [r.variant, fmtMs(v1.ms), fmtX(v1.speedup), fmtMs(r.ms), fmtX(r.speedup)];
      }));
    B.fig.setCaption(...gpuCaption(lm, [lap.v1_source, lap.source], `Only this GPU has a stored “before” run, so this figure does not follow the GPU selector. `
      + `Read the ratios, not the milliseconds: the “before” run was taken while the GPU's clocks were faulty (“${lap.v1_warning}”), so only the ratios inside each run are comparable. `
      + `Width 1 is not shown because it needs no fused kernel; it is in the table.`));
    nodes.push(h("h3", { text: "Before and after the kernel fix" }),
      h("p", { class: "fig-note" }, `At width 3 the speedup went from ${fmtX(w3.before)} to ${fmtX(w3.after)} (${circuitName(state.fusionCircuit)}, ${lap.n} qubits, ${lm.name}). Variants below 1× are slower than not fusing; see the table.`),
      B.fig.root);
    queueMicrotask(() => B.redraw());
  }
  $("figs-fusion").replaceChildren(...nodes);
  A.redraw();
}

function renderPrecision(d, gk) {
  const g = d.gpus[gk], m = g.machine, pr = g.precision;
  const sizes = [...new Set(pr.recheck.map((r) => r.n))].sort((a, b) => a - b);
  if (!sizes.includes(state.precN)) state.precN = sizes.at(-1);
  const cur = pr.recheck.filter((r) => r.n === state.precN);
  const all = pr.recheck.filter((r) => r.op !== "h_target0");
  const memLo = pr.gpu_during?.mem_mhz_min, memHi = pr.gpu_during?.mem_mhz_max;
  const nonH = all.filter((r) => r.op !== "h"), hOnly = all.filter((r) => r.op === "h");
  const rng = (rows) => `${Math.min(...rows.map((r) => r.ratio)).toFixed(2)}–${Math.max(...rows.map((r) => r.ratio)).toFixed(2)}×`;
  setFinding("precision", `complex128 takes `, strong(rng(nonH)), " the time of complex64 for a plain copy, X and Rz, and ", strong(rng(hOnly)), " for the H gate (",
    sizes[0], "–", sizes.at(-1), " qubits). Largest complex64 error against the complex128 reference: ", strong(fmtSci(pr.max_complex64_error)), ". ",
    memLo ? `During the re-check the memory clock moved between ${memLo.toFixed(0)} and ${memHi.toFixed(0)} MHz. ` : "");
  const ctl = controlsRow(select("Qubits", "prec-n", sizes.map((n) => [n, `${n} qubits`]), state.precN, (v) => { state.precN = +v; renderPrecision(d, state.gpu); $("prec-n").focus(); }));
  const opName = { copy: "copy (no arithmetic)", x: "X", rz: "Rz", h: "H", h_target0: "H, qubit 0" };
  const A = chartFig(`complex128 time ÷ complex64 time, ${state.precN} qubits, ${m.name}`, "fig-prec", (w) => hBars(w, {
    rows: cur.map((r) => ({ label: opName[r.op] ?? r.op, value: r.ratio, cls: r.op.startsWith("h") ? "bar-2" : "bar-a", text: fmtX(r.ratio) + (r.ratio > 3 ? " *" : "") })),
    xTitle: "time ratio (2× = just the extra bytes)",
    desc: "Bar chart of time ratios complex128 over complex64: " + cur.map((r) => `${opName[r.op] ?? r.op} ${fmtX(r.ratio)}`).join(", "),
  }));
  A.fig.setLegend([{ name: "bytes only", color: "accent" }, { name: "arithmetic involved", color: "s2" }]);
  A.fig.setTable(["Qubits", "Operation", "complex64 ms", "complex128 ms", "Ratio"], pr.recheck.map((r) => [r.n, opName[r.op] ?? r.op, fmtMs(r.c64_ms), fmtMs(r.c128_ms), fmtX(r.ratio) + (r.ratio > 3 ? " *" : "")]));
  A.fig.setCaption(...gpuCaption(m, [pr.sources[1]], `Median of ${pr.rounds} rounds, isolated runs with the GPU clocks logged. A ratio of 2× means the time follows the doubled bytes. On a GPU with slow double-precision arithmetic, H is higher because arithmetic shows.`
    + (pr.recheck.some((r) => r.ratio > 3) ? ` * A ratio above 3× is an outlier: the memory clock moved between ${memLo?.toFixed(0)} and ${memHi?.toFixed(0)} MHz during this run, so treat those rows as unreliable and not as a precision cost.` : "")));
  $("figs-precision").replaceChildren(ctl, A.fig.root, sourcesLine(pr.sources));
  A.redraw();
}

function cmpTable(cmp, circuit) {
  const sizes = comparisonSizes(cmp);
  const rows = sizes.map((n) => {
    const r = Object.fromEntries(compareRows(cmp, circuit, n).map((x) => [x.key, x.ms]));
    const f = (k) => (r[k] != null ? fmtMs(r[k]) : "–");
    const ratio = r.custatevec && r.qsim ? `${(r.custatevec / r.qsim).toFixed(2)}×` : "–";
    return [n, f("qsim"), f("qsim-fused"), f("custatevec"), f("aer-gpu"), f("aer-cpu"), ratio];
  });
  return rows;
}

function renderComparison(d, gk) {
  const g = d.gpus[gk], m = g.machine, cmp = g.comparison;
  const circuits = comparisonCircuits(cmp), sizes = comparisonSizes(cmp);
  if (!circuits.includes(state.cmpCircuit)) state.cmpCircuit = circuits[0];
  if (!sizes.includes(state.cmpN)) state.cmpN = sizes.filter((n) => n <= 24).at(-1) ?? sizes.at(-1);
  const rows = compareRows(cmp, state.cmpCircuit, state.cmpN);
  const ratios = sizes.map((n) => {
    const r = Object.fromEntries(compareRows(cmp, state.cmpCircuit, n).map((x) => [x.key, x.ms]));
    return { n, cuq: r.custatevec && r.qsim ? r.custatevec / r.qsim : null };
  }).filter((x) => x.cuq != null);
  const qsimWins = ratios.filter((x) => x.cuq > 1), cuqWins = ratios.filter((x) => x.cuq < 1);
  let zdiff = 0;
  const ref = new Map(cmp.series.qsim.map((r) => [`${r.circuit}/${r.n}`, r.z0]));
  for (const k of Object.keys(cmp.series)) for (const r of cmp.series[k]) { const q = ref.get(`${r.circuit}/${r.n}`); if (q != null) zdiff = Math.max(zdiff, Math.abs(r.z0 - q)); }
  const range = (xs) => (xs.length ? `${Math.min(...xs.map((x) => x.cuq)).toFixed(2)}–${Math.max(...xs.map((x) => x.cuq)).toFixed(2)}×` : "");
  setFinding("comparison", `${circuitName(state.cmpCircuit)}, ${m.name}: `,
    qsimWins.length ? [`at ${qsimWins.map((x) => x.n).join(", ")} qubits cuStateVec took `, strong(`${range(qsimWins)} as long`), " as qsim-gpu"] : "",
    cuqWins.length ? [qsimWins.length ? "; at " : "at ", `${cuqWins.map((x) => x.n).join(", ")} qubits cuStateVec was `, strong("the faster one"), ` (${range(cuqWins)} as long as qsim-gpu)`] : "", ". ",
    `All engines returned the same ${cmp.observable} to within ${fmtSci(zdiff)}.`);
  const ctl = controlsRow(
    seg("Circuit", "cmp-circuit", circuits.map((c) => [c, circuitName(c)]), state.cmpCircuit, (v) => { state.cmpCircuit = v; renderComparison(d, state.gpu); document.querySelector("input[name=cmp-circuit]:checked")?.focus(); }),
    select("Qubits", "cmp-n", sizes.map((n) => [n, `${n} qubits`]), state.cmpN, (v) => { state.cmpN = +v; renderComparison(d, state.gpu); $("cmp-n").focus(); }));
  const A = chartFig(`${circuitName(state.cmpCircuit)}, ${state.cmpN} qubits, ${m.name}: time for the whole circuit`, "fig-cmp", (w) => hBars(w, {
    rows: rows.map((r) => ({ label: r.label, value: r.ms, cls: r.key.startsWith("qsim") ? "bar-a" : "bar-2", text: `${fmtMs(r.ms)} ms` })),
    xTitle: "milliseconds, lower is better",
    desc: `Bar chart, ${circuitName(state.cmpCircuit)} on ${state.cmpN} qubits: ` + rows.map((r) => `${r.label} ${fmtMs(r.ms)} ms`).join(", "),
  }));
  A.fig.setLegend([{ name: "qsim-gpu", color: "accent" }, { name: "other simulators", color: "s2" }]);
  A.fig.setTable(["Qubits", "qsim-gpu ms", "qsim-gpu + fusion ms", "cuStateVec ms", "Aer GPU ms", "Aer CPU ms", "cuStateVec ÷ qsim-gpu"], cmpTable(cmp, state.cmpCircuit),
    `${circuitName(state.cmpCircuit)}, every stored size`);
  A.fig.setCaption(...gpuCaption(m, cmp.sources, `Complex64, ${cmp.observable} returned by every engine, median of ${cmp.repeats} runs, Aer truncation off. Two GPUs, two circuit families, cuStateVec through its general per-gate API only. “–” means the engine was not run at that size.`));
  $("figs-comparison").replaceChildren(ctl, A.fig.root);
  A.redraw();
}

function renderScale(d, gk) {
  const g = d.gpus[gk], m = g.machine, cap = g.capacity;
  const c64 = cap.complex64, c128 = cap.complex128;
  const big = (c) => c.rows.filter((r) => r.ok).at(-1);
  setFinding("scale", `The ${m.name} (${m.memory}) ran `, strong(`${c64.max_qubits} qubits`), ` in complex64 (a ${GiB(big(c64).state_bytes)} state) and `, strong(`${c128.max_qubits}`),
    ` in complex128 (${GiB(big(c128).state_bytes)}); the next size ran out of memory in both.`);
  const rowsFor = (c, name) => c.rows.map((r) => ({ label: `${r.n} qubits ${name}`, value: r.state_bytes / 2 ** 30, ok: r.ok, state: r.state_bytes }));
  const all = [...rowsFor(c64, "c64"), ...rowsFor(c128, "c128")].sort((a, b) => a.value - b.value || a.label.localeCompare(b.label));
  const A = chartFig(`Largest states tried, ${m.name}`, "fig-scale", (w) => hBars(w, {
    rows: all.map((r) => ({ label: r.label, value: r.value, cls: r.ok ? "bar-a" : "bar-4", text: `${GiB(r.state)}${r.ok ? "" : " – out of memory"}` })),
    xTitle: "GiB of state vector",
    desc: "Bar chart of state size per tried circuit with its result: " + all.map((r) => `${r.label}: ${GiB(r.state)} ${r.ok ? "ran" : "out of memory"}`).join("; "),
  }));
  A.fig.setLegend([{ name: "ran, norm and sampling verified", color: "accent" }, { name: "out of memory", color: "s4" }]);
  const tbl = [];
  const sizes = [...new Set([...c64.rows, ...c128.rows].map((r) => r.n))].sort((a, b) => a - b);
  for (const n of sizes) {
    const a = c64.rows.find((r) => r.n === n), b = c128.rows.find((r) => r.n === n);
    tbl.push([n, a ? `${GiB(a.state_bytes)}: ${a.ok ? "ran" : "out of memory"}` : "–", b ? `${GiB(b.state_bytes)}: ${b.ok ? "ran" : "out of memory"}` : "–"]);
  }
  A.fig.setTable(["Qubits", "complex64", "complex128"], tbl);
  A.fig.setCaption(...gpuCaption(m, [c64.source, c128.source], "State vector only; the rest of the card's memory goes to the CUDA context and scratch buffers."));
  $("figs-scale").replaceChildren(A.fig.root);
  A.redraw();
}

function renderVqe(d) {
  const [h2np, h2gpu] = [d.vqe.h2.find((v) => v.backend === "numpy"), d.vqe.h2.find((v) => v.backend === "cuda")];
  const [linp, ligpu] = [d.vqe.lih.find((v) => v.backend === "numpy"), d.vqe.lih.find((v) => v.backend === "cuda")];
  const chem = d.chemical_accuracy_Ha;
  setFinding("vqe", "H₂: worst error against exact diagonalisation ", strong(`${fmtSci(h2np.max_abs_error)} Ha`), ` (NumPy) and `, strong(`${fmtSci(h2gpu.max_abs_error)} Ha`),
    ` (T4 GPU, complex64), against ${fmtSci(chem)} Ha for chemical accuracy. LiH: `, strong(`${fmtSci(linp.max_abs_error)} Ha`), " (NumPy) and ", strong(`${fmtSci(ligpu.max_abs_error)} Ha`),
    " (GPU, complex128) against the exact energy of the same active space.");
  const energyFig = (v, id, title) => {
    const m = machineOf(d, v.source);
    const F = chartFig(title, id, (w) => lineChart(w, {
      series: [
        { k: "2", pts: v.points.map((p) => ({ x: p.R, y: p.hf })) },
        { k: "3", pts: v.points.map((p) => ({ x: p.R, y: p.exact })) },
        { k: "a", pts: v.points.map((p) => ({ x: p.R, y: p.vqe })), dots: true, dotsOnly: true }],
      xTitle: "bond length (Å)", yTitle: "energy (Ha)", yFmt: (t) => t.toFixed(2),
      desc: `${title}: Hartree-Fock energy, exact energy and VQE energy against bond length. VQE lies on the exact curve.`,
    }));
    F.fig.setLegend([{ name: "VQE", color: "accent" }, { name: "exact (diagonalisation)", color: "s3", line: true, k: "3" }, { name: "Hartree-Fock", color: "s2", line: true, k: "2" }]);
    F.fig.setTable(["Bond length (Å)", "VQE (Ha)", "Exact (Ha)", "Hartree-Fock (Ha)", "|VQE − exact|"], v.points.map((p) => [p.R.toFixed(2), p.vqe.toFixed(6), p.exact.toFixed(6), p.hf.toFixed(6), fmtSci(Math.abs(p.vqe - p.exact))]));
    F.fig.setCaption(h("span", {}, `${v.label}. VQE lies on the exact curve at this scale; the error plot below shows the difference. `), ...gpuCaption(m, [v.source]).slice(1));
    return F;
  };
  const errFig = (list, id, title) => {
    const F = chartFig(title, id, (w) => lineChart(w, {
      series: list.map((v, i) => ({ k: i === 0 ? "2" : "a", pts: v.points.map((p) => ({ x: p.R, y: Math.max(Math.abs(p.vqe - p.exact), 1e-13) })), dots: true })),
      logY: true, xTitle: "bond length (Å)", yTitle: "|VQE − exact| (Ha, log scale)",
      desc: `${title}: error of VQE against exact energy per bond length.`,
    }));
    F.fig.setLegend(list.map((v, i) => ({ name: v.label, color: i === 0 ? "s2" : "accent" })));
    F.fig.setTable(["Series", "Backend", "Precision", "Worst error (Ha)", "Minimum at (Å)", "Minimum energy (Ha)", "Wall time (s)"], list.map((v) => [v.label, v.backend, v.dtype ?? "complex128", fmtSci(v.max_abs_error), v.minimum.bond_length, v.minimum.energy.toFixed(6), v.wall_seconds?.toFixed(0) ?? "–"]));
    F.fig.setCaption(h("span", {}, "Errors at the optimiser's tolerance, not hardware noise. "), ...list.flatMap((v, i) => [i ? " " : "", ...gpuCaption(machineOf(d, v.source), [v.source])]));
    return F;
  };
  const f1 = energyFig(h2np, "fig-h2", "H₂ energy against bond length"), f2 = errFig([h2np, h2gpu], "fig-h2e", "H₂: VQE error");
  const f3 = energyFig(linp, "fig-lih", "LiH energy against bond length"), f4 = errFig([linp, ligpu], "fig-lihe", "LiH: VQE error");
  const f64 = d.vqe.lih_c64_failed;
  const notes = h("div", { class: "callout" },
    h("p", {}, strong("LiH in single precision fails. "), `The optimiser stops after almost no iterations, with errors up to ${fmtSci(f64.max_abs_error_vs_exact)} Ha, because single-precision energy noise swamps the finite-difference gradients. LiH is run in complex128; H₂ converges in complex64. `, srcLink(f64.source), "."),
    h("p", {}, strong("The LiH active space is small. "), `Against full configuration interaction the worst error is ${fmtSci(ligpu.max_abs_error_vs_fci)} Ha, ${ligpu.max_abs_error_vs_fci > chem ? "above" : "within"} the chemical-accuracy target of ${fmtSci(chem)} Ha. That gap comes from the active space (${ligpu.n_qubits} qubits), not from the VQE.`));
  $("figs-vqe").replaceChildren(f1.fig.root, f2.fig.root, f3.fig.root, f4.fig.root, notes);
  [f1, f2, f3, f4].forEach((f) => f.redraw());
}

function renderBrowser(d) {
  const runs = d.browser;
  const sizes = [...new Set(runs.flatMap((r) => r.timings.map((t) => t.n)))].sort((a, b) => a - b);
  const rows = runs.map((r) => [r.browser, r.startup_ms != null ? `${(r.startup_ms / 1000).toFixed(1)} s` : "–", ...sizes.map((n) => {
    const t = r.timings.find((x) => x.n === n); return t ? `${t.ms_per_gate} ms` : "–"; }), r.largest_qubits]);
  const t = dataTable(["Browser", "Startup", ...sizes.map((n) => `${n} qubits, per gate`), "Largest state that ran (qubits)"], rows, "NumPy backend, complex128, inside Pyodide, on a laptop CPU");
  const big = Math.max(...sizes);
  const at = runs.map((r) => r.timings.find((x) => x.n === big)?.ms_per_gate).filter((v) => v != null);
  const spread = at.length > 1 ? Math.max(...at) / Math.min(...at) : null;
  $("find-browser").replaceChildren("Both runs are on the same laptop CPU, in Chromium-based browsers. ", spread ? `At ${big} qubits the slower run took ${spread.toFixed(1)}× as long as the faster one, so treat the timings as rough. ` : "", "The largest state that ran is limited by 32-bit WebAssembly, which refuses arrays of 2 GiB or more.");
  $("figs-browser").replaceChildren(t, sourcesLine(runs.map((r) => r.source)));
}

/* ---------------- boot ---------------- */

function renderGpuSections(d) {
  renderBandwidth(d, state.gpu); renderScaling(d, state.gpu); renderSpecialised(d, state.gpu); renderFusion(d, state.gpu);
  renderPrecision(d, state.gpu); renderComparison(d, state.gpu); renderScale(d, state.gpu);
}

try {
  const d = await loadData();
  const ctl = $("gpu-controls");
  const segBox = $("gpu-seg");
  const opts = [["t4", d.gpus.t4.machine.name], ["laptop", d.gpus.laptop.machine.name]];
  segBox.replaceChildren(...opts.map(([v, t]) => {
    const input = h("input", { type: "radio", name: "gpu", value: v, checked: v === state.gpu });
    input.addEventListener("change", () => { state.gpu = v; renderGpuSections(d); });
    return h("label", {}, input, h("span", { text: t }));
  }));
  ctl.hidden = false;
  renderMethod(d);
  renderGpuSections(d);
  renderVqe(d);
  renderBrowser(d);
  if (location.hash) document.getElementById(location.hash.slice(1))?.scrollIntoView();
} catch (e) {
  console.error(e);
  document.querySelector("article.results").prepend(h("div", { class: "callout", role: "alert" },
    h("p", {}, `The measurements could not be loaded (${e.message ?? e}). The stored files are in `, h("a", { href: `${REPO}/tree/main/bench/results`, text: "bench/results" }), " on GitHub.")));
}
