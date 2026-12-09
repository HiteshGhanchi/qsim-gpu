// Small interactive illustrations for the Learn page. They use plain arithmetic in JavaScript;
// the simulator itself (Python) runs in the playground. Machine facts come from data/results.json.
import { h, gpuCaption, fmtMs } from "./chart.js";
import { loadData } from "./views.js";

const SQ = Math.SQRT1_2;
const bin = (i, n) => i.toString(2).padStart(n, "0");
const amp = (v) => (Math.abs(v) < 5e-13 ? "0" : (v < 0 ? "−" : "") + Math.abs(v).toFixed(3));
const chance = (v) => `${(100 * v * v).toFixed(1)}%`;

function human(bytes) {
  const units = ["bytes", "KiB", "MiB", "GiB", "TiB", "PiB", "EiB"];
  let i = 0, v = bytes;
  while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
  return `${v >= 100 || i === 0 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2)} ${units[i]}`;
}
const big = (x) => (x < 1e15 ? x.toLocaleString("en-US") : x.toExponential(2));

/** Apply H to qubit t of a real state array (in place copy). Returns {state, pairs}. */
function applyH(state, t) {
  const out = state.slice();
  const pairs = [];
  const half = state.length / 2;
  for (let k = 0; k < half; k++) {
    const i0 = ((k >> t) << (t + 1)) | (k & ((1 << t) - 1)), i1 = i0 | (1 << t);
    const a = state[i0], b = state[i1];
    out[i0] = (a + b) * SQ;
    out[i1] = (a - b) * SQ;
    pairs.push({ k, i0, i1, a, b, a2: out[i0], b2: out[i1] });
  }
  return { state: out, pairs };
}
const applyZ = (state, t) => state.map((v, i) => ((i >> t) & 1 ? -v : v));
const applyX = (state, t) => state.map((_, i) => state[i ^ (1 << t)]);
const applyCX = (state, c, t) => state.map((_, i) => ((i >> c) & 1 ? state[i ^ (1 << t)] : state[i]));

function stateTable(state, n, caption) {
  const rows = state.map((v, i) => h("tr", {},
    h("th", { scope: "row", class: "mono", text: bin(i, n) }),
    h("td", { class: "mono", text: amp(v) }),
    h("td", { class: "mono", text: chance(v) }),
    h("td", { style: "text-align:start;inline-size:40%" }, h("span", { "aria-hidden": "true", style: `display:block;block-size:.7rem;border-radius:2px;background:var(--accent);inline-size:${Math.round(100 * v * v)}%` }))));
  return h("div", { class: "tablewrap" }, h("table", {}, h("caption", { text: caption }),
    h("thead", {}, h("tr", {}, ["Pattern", "Score", "Chance", ""].map((t) => h("th", { scope: "col", text: t })))), h("tbody", {}, rows)));
}

const btn = (text, onClick, cls = "btn btn-sm") => { const b = h("button", { type: "button", class: cls, text }); b.addEventListener("click", onClick); return b; };
const body = (id) => document.querySelector(`#${id} .fig-body`);

/* ---------------- memory doubling ---------------- */
function memoryWidget(d) {
  const host = body("mem-widget");
  let n = 30, dtype = 8;
  const range = h("input", { type: "range", min: 1, max: 50, value: n, id: "mem-n", "aria-describedby": "mem-out" });
  const out = h("output", { id: "mem-out", for: "mem-n", class: "mono", "aria-live": "polite", style: "display:block;font-size:1.15rem;margin:.75rem 0" });
  const sel = h("select", { id: "mem-dtype" }, h("option", { value: 8, text: "complex64: 8 bytes per amplitude" }), h("option", { value: 16, text: "complex128: 16 bytes per amplitude" }));
  const fits = h("div");
  const gpus = Object.values(d.gpus);
  function update() {
    const amps = 2 ** n, bytes = amps * dtype;
    out.textContent = `${n} qubits: ${big(amps)} amplitudes, ${human(bytes)}`;
    const rows = gpus.map((g) => {
      const mem = parseInt(g.machine.memory, 10) * 2 ** 20;
      const key = dtype === 8 ? "complex64" : "complex128";
      const ran = g.capacity[key].max_qubits;
      return [g.machine.name, g.machine.memory, bytes < mem ? "smaller than the card's memory" : "not smaller than the card's memory", `${ran} qubits (stored run, ${key})`];
    });
    fits.replaceChildren(h("div", { class: "tablewrap" }, h("table", {}, h("caption", { text: "State size against the GPUs measured for this project (card memory also holds the CUDA context)" }),
      h("thead", {}, h("tr", {}, ["GPU", "Memory", `State of ${n} qubits`, "Largest size that ran"].map((t) => h("th", { scope: "col", text: t })))),
      h("tbody", {}, rows.map((r) => h("tr", {}, r.map((c, i) => h(i === 0 ? "th" : "td", i === 0 ? { scope: "row" } : {}, c))))))));
  }
  range.addEventListener("input", () => { n = +range.value; update(); });
  sel.addEventListener("change", () => { dtype = +sel.value; update(); });
  const ladder = [10, 20, 30, 40, 50].map((k) => [k, big(2 ** k), human(2 ** k * 8), human(2 ** k * 16)]);
  host.replaceChildren(
    h("div", { class: "controls" }, h("div", { style: "flex:1 1 16rem" }, h("label", { for: "mem-n", text: "Number of qubits" }), range), h("div", {}, h("label", { for: "mem-dtype", text: "Precision" }), sel)),
    out, fits,
    h("div", { class: "tablewrap" }, h("table", {}, h("caption", { text: "Every added qubit doubles it" }),
      h("thead", {}, h("tr", {}, ["Qubits", "Amplitudes", "complex64", "complex128"].map((t) => h("th", { scope: "col", text: t })))),
      h("tbody", {}, ladder.map((r) => h("tr", {}, r.map((c, i) => h(i === 0 ? "th" : "td", i === 0 ? { scope: "row" } : {}, c))))))));
  update();
}

/* ---------------- pair trick ---------------- */
function pairWidget() {
  const host = body("pair-widget");
  const n = 3;
  let state = Array.from({ length: 8 }, (_, i) => (i === 0 ? 1 : 0)), target = 0, last = null, count = 0;
  const live = h("p", { class: "fine", "aria-live": "polite" });
  const out = h("div");
  const seg = h("div", { class: "seg", role: "radiogroup", "aria-labelledby": "pair-lbl" }, [0, 1, 2].map((t) => {
    const input = h("input", { type: "radio", name: "pair-q", value: t, checked: t === 0 });
    input.addEventListener("change", () => { target = t; last = null; draw(); });
    return h("label", {}, input, h("span", { text: `qubit ${t}` }));
  }));
  function draw() {
    const half = state.length / 2;
    const pre = Array.from({ length: half }, (_, k) => {
      const i0 = ((k >> target) << (target + 1)) | (k & ((1 << target) - 1));
      return { k, i0, i1: i0 | (1 << target) };
    });
    const pairs = last ?? pre.map((p) => ({ ...p, a: state[p.i0], b: state[p.i1] }));
    const tbl = h("div", { class: "tablewrap" }, h("table", {}, h("caption", { text: `Pairs for qubit ${target}: indices that differ only in bit ${target}` }),
      h("thead", {}, h("tr", {}, ["Thread", "Pair", "Scores now", last ? "Before this H" : ""].map((t) => h("th", { scope: "col", text: t })))),
      h("tbody", {}, pairs.map((p) => h("tr", {}, h("th", { scope: "row", class: "mono", text: `k = ${p.k}` }),
        h("td", { class: "mono", text: `${bin(p.i0, n)} & ${bin(p.i1, n)}` }),
        h("td", { class: "mono", text: `(${amp(state[p.i0])}, ${amp(state[p.i1])})` }),
        h("td", { class: "mono", text: last ? `(${amp(p.a)}, ${amp(p.b)})` : "" }))))));
    out.replaceChildren(stateTable(state, n, `The eight scores after ${count} H gate${count === 1 ? "" : "s"}`), tbl,
      h("p", { class: "fine" }, "Thread ", h("code", { text: "k" }), " finds its pair by inserting a 0 bit at position ", h("code", { text: String(target) }), ": ",
        h("code", { text: `i0 = ((k >> ${target}) << ${target + 1}) | (k & ${(1 << target) - 1}); i1 = i0 | ${1 << target}` }), ". This is the index trick the CUDA kernels use."));
  }
  const apply = btn("Apply H", () => {
    const r = applyH(state, target);
    last = r.pairs.map((p) => ({ k: p.k, i0: p.i0, i1: p.i1, a: p.a, b: p.b }));
    state = r.state; count++;
    live.textContent = `Applied H to qubit ${target}. ${r.pairs.length} independent pairs were mixed.`;
    draw();
  }, "btn btn-primary btn-sm");
  const reset = btn("Reset to 000", () => { state = state.map((_, i) => (i === 0 ? 1 : 0)); last = null; count = 0; live.textContent = "State reset."; draw(); });
  host.replaceChildren(h("div", { class: "controls" }, h("div", {}, h("span", { id: "pair-lbl", class: "muted", style: "font-size:.92rem", text: "Gate target" }), seg), apply, reset), live, out);
  draw();
}

/* ---------------- interference ---------------- */
function interferenceWidget() {
  const host = body("interference-widget");
  let state = [1, 0], log = [];
  const out = h("div"), live = h("p", { class: "fine", "aria-live": "polite" });
  function draw() {
    out.replaceChildren(stateTable(state, 1, log.length ? `After ${log.join(" → ")}` : "Start: one qubit at 0"),
      h("p", { class: "fine", text: "Score of 0, score of 1. The chance is the score squared, so a minus sign is invisible in the chance but not in what happens next." }));
  }
  const act = (name, fn) => btn(name, () => { state = fn(state); log.push(name); live.textContent = `After ${log.join(", then ")}: chance of 0 is ${chance(state[0])}, chance of 1 is ${chance(state[1])}.`; draw(); },
    name === "H" ? "btn btn-primary btn-sm" : "btn btn-sm");
  const reset = btn("Reset", () => { state = [1, 0]; log = []; live.textContent = "Reset to 0."; draw(); });
  host.replaceChildren(h("div", { class: "controls" }, act("H", (s) => applyH(s, 0).state), act("Z", (s) => applyZ(s, 0)), act("X", (s) => applyX(s, 0)), reset), live, out);
  draw();
}

/* ---------------- Bell pair ---------------- */
function bellWidget() {
  const host = body("bell-widget");
  const s0 = [1, 0, 0, 0], s1 = applyH(s0, 0).state, s2 = applyCX(s1, 0, 1);
  const rows = [["Start", s0], ["After H on qubit 0", s1], ["After CX (control 0, target 1)", s2]];
  host.replaceChildren(h("div", { class: "tablewrap" }, h("table", {}, h("caption", { text: "Scores for the patterns 00, 01, 10, 11 (qubit 0 is the rightmost bit)" }),
    h("thead", {}, h("tr", {}, ["Step", "00", "01", "10", "11"].map((t) => h("th", { scope: "col", text: t })))),
    h("tbody", {}, rows.map(([name, s]) => h("tr", {}, h("th", { scope: "row", text: name }), ...s.map((v) => h("td", { class: "mono", text: amp(v) }))))))));
}

/* ---------------- memory-bound prediction ---------------- */
function boundWidget(d) {
  const host = body("bound-widget");
  const g = d.gpus.t4, rows = g.scaling.rows.filter((r) => r.n >= 18);
  const bw = g.bandwidth.achievable_GBps;
  const range = h("input", { type: "range", min: rows[0].n, max: rows.at(-1).n, value: rows.at(-1).n, id: "bound-n" });
  const out = h("div", { "aria-live": "polite" });
  const cap = h("p", { class: "fine" }, ...gpuCaption(g.machine, [g.scaling.source, g.bandwidth.sources[0]], `Prediction: bytes moved (16 bytes per amplitude, read plus write) divided by the copy bandwidth measured on the same GPU (${bw.toFixed(0)} GB/s).`));
  function update() {
    const n = +range.value, r = rows.find((x) => x.n === n);
    const bytes = 16 * 2 ** n, pred = (bytes / (bw * 1e9)) * 1e3;
    out.replaceChildren(h("div", { class: "tablewrap" }, h("table", {}, h("caption", { text: `One H gate on ${n} qubits, complex64` }),
      h("thead", {}, h("tr", {}, ["Bytes moved", "Predicted at copy bandwidth", "Measured", "Measured ÷ predicted"].map((t) => h("th", { scope: "col", text: t })))),
      h("tbody", {}, h("tr", {}, h("td", { class: "mono", text: human(bytes) }), h("td", { class: "mono", text: `${fmtMs(pred)} ms` }), h("td", { class: "mono", text: `${fmtMs(r.ms)} ms` }),
        h("td", { class: "mono", text: `${(r.ms / pred).toFixed(2)}×` }))))));
  }
  range.addEventListener("input", update);
  host.replaceChildren(h("div", { class: "controls" }, h("div", { style: "flex:1 1 16rem" }, h("label", { for: "bound-n", text: "Number of qubits" }), range)), out, cap);
  update();
}

try {
  const d = await loadData();
  memoryWidget(d); boundWidget(d);
} catch (e) {
  console.error(e);
  for (const id of ["mem-widget", "bound-widget"]) body(id).replaceChildren(h("p", { class: "callout", role: "alert", text: `The data for this widget could not be loaded (${e.message ?? e}).` }));
}
pairWidget(); interferenceWidget(); bellWidget();
