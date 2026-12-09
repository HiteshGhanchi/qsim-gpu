// The playground: circuit builder, step-through and state view on top of qsim-gpu's NumPy backend,
// which runs in Pyodide inside a Web Worker. Nothing is downloaded until the visitor presses the button.
import { h, svgEl } from "./chart.js";

const BASE = new URL("../", import.meta.url).href;
const MAX_Q = 16;
const $ = (id) => document.getElementById(id);

/* ---------------- gate catalogue (names are those of qsimgpu.gates) ---------------- */
const SPEC = {
  h: { label: "H", t: 1, group: "One qubit" }, x: { label: "X", t: 1, group: "One qubit" }, y: { label: "Y", t: 1, group: "One qubit" },
  z: { label: "Z", t: 1, group: "One qubit" }, s: { label: "S", t: 1, group: "One qubit" }, sdg: { label: "S†", t: 1, group: "One qubit" },
  t: { label: "T", t: 1, group: "One qubit" }, tdg: { label: "T†", t: 1, group: "One qubit" }, sx: { label: "√X", t: 1, group: "One qubit" },
  sxdg: { label: "√X†", t: 1, group: "One qubit" },
  rx: { label: "Rx", t: 1, p: ["θ"], group: "Rotations" }, ry: { label: "Ry", t: 1, p: ["θ"], group: "Rotations" },
  rz: { label: "Rz", t: 1, p: ["θ"], group: "Rotations" }, p: { label: "P", t: 1, p: ["φ"], group: "Rotations" },
  u: { label: "U", t: 1, p: ["θ", "φ", "λ"], group: "Rotations" },
  cx: { label: "CX", c: 1, t: 1, group: "Several qubits" }, cz: { label: "CZ", c: 1, t: 1, group: "Several qubits" },
  cp: { label: "CP", c: 1, t: 1, p: ["φ"], group: "Several qubits" }, ccx: { label: "CCX", c: 2, t: 1, group: "Several qubits" },
  swap: { label: "SWAP", t: 2, group: "Several qubits" },
  measure: { label: "M", t: 1, clbit: true, group: "Measurement" }, reset: { label: "Reset", t: 1, group: "Measurement" },
};
const GATE_NAME = (n) => SPEC[n]?.label ?? n;

function fmtAngle(v) {
  const r = v / Math.PI;
  for (let d = 1; d <= 8; d++) {
    const n = Math.round(r * d);
    if (Math.abs(r * d - n) < 1e-9) {
      if (n === 0) return "0";
      const sign = n < 0 ? "−" : "";
      const a = Math.abs(n);
      return `${sign}${a === 1 ? "" : a}π${d === 1 ? "" : `/${d}`}`;
    }
  }
  return v.toFixed(3);
}
const q = (i) => `q${i}`;
function describe(g) {
  const l = GATE_NAME(g.name);
  const prm = g.params?.length ? `(${g.params.map(fmtAngle).join(", ")})` : "";
  let s;
  if (g.name === "measure") s = `Measure ${q(g.targets[0])} into c${g.clbits[0]}`;
  else if (g.name === "reset") s = `Reset ${q(g.targets[0])} to 0`;
  else if (g.name === "swap") s = `SWAP ${q(g.targets[0])} and ${q(g.targets[1])}`;
  else if (g.controls?.length) s = `${l}${prm} control ${g.controls.map(q).join(", ")}, target ${q(g.targets[0])}`;
  else s = `${l}${prm} on ${g.targets.map(q).join(", ")}`;
  if (g.condition) s += `, only if c${g.condition.clbits.join(",c")} = ${g.condition.value}`;
  return s;
}
const shortLabel = (g) => GATE_NAME(g.name);

/** Tiny arithmetic parser for angles: numbers, pi, + - * / and parentheses. No eval. */
function parseAngle(text) {
  const src = text.trim().toLowerCase().replace(/π/g, "pi");
  if (!src) throw new Error("empty");
  const tok = src.match(/pi|\d+\.?\d*(?:e[+-]?\d+)?|\.\d+|[()+\-*/]/g);
  if (!tok || tok.join("") !== src.replace(/\s+/g, "")) throw new Error("use numbers, pi, + − * / and brackets, such as pi/2");
  let i = 0;
  const peek = () => tok[i], next = () => tok[i++];
  const atom = () => {
    const t = next();
    if (t === "(") { const v = expr(); if (next() !== ")") throw new Error("missing )"); return v; }
    if (t === "-") return -atom();
    if (t === "+") return atom();
    if (t === "pi") return Math.PI;
    const v = parseFloat(t);
    if (Number.isNaN(v)) throw new Error(`cannot read “${t ?? "end"}”`);
    return v;
  };
  const term = () => { let v = atom(); while (peek() === "*" || peek() === "/") v = next() === "*" ? v * atom() : v / atom(); return v; };
  const expr = () => { let v = term(); while (peek() === "+" || peek() === "-") v = next() === "+" ? v + term() : v - term(); return v; };
  const v = expr();
  if (i !== tok.length || !Number.isFinite(v)) throw new Error("cannot read this angle");
  return v;
}

/* ---------------- state ---------------- */
const S = {
  presets: [], preset: null, dirty: false,
  circ: { n_qubits: 2, gates: [] },
  step: 0, trace: null, runError: "", seed: 0,
  engine: "idle", info: null, pyodideVersion: "", worker: null, calls: new Map(), nextId: 1,
  running: false, again: false, playTimer: null, loadedMs: null,
};
const nClbits = (c) => Math.max(0, ...c.gates.flatMap((g) => [...(g.clbits ?? []), ...(g.condition?.clbits ?? [])]).map((b) => b + 1));
const spec = () => ({ circuit: { n_qubits: S.circ.n_qubits, n_clbits: nClbits(S.circ), gates: S.circ.gates }, seed: S.seed });
const hasMeasure = () => S.circ.gates.some((g) => g.name === "measure" || g.name === "reset");
const say = (id, msg) => { $(id).textContent = msg; };

/* ---------------- engine ---------------- */
function capability() {
  const missing = [];
  if (typeof WebAssembly !== "object") missing.push("WebAssembly");
  if (typeof Worker === "undefined") missing.push("Web Workers");
  if (typeof fetch !== "function") missing.push("fetch");
  return missing;
}
const isFirefox = /Firefox\//.test(navigator.userAgent);

function engineCall(fn, arg) {
  return new Promise((resolve, reject) => {
    const id = S.nextId++;
    S.calls.set(id, { resolve, reject });
    S.worker.postMessage({ type: "call", id, fn, arg });
  });
}

async function loadEngine() {
  if (S.engine === "loading" || S.engine === "ready") return;
  S.engine = "loading";
  renderEngine(); renderState();
  const t0 = performance.now();
  try {
    S.worker = new Worker(new URL("./py-worker.js", import.meta.url), { type: "module" });
  } catch (e) {
    return failEngine(`The worker could not start: ${e.message}`);
  }
  let lastProgress = performance.now();
  clearInterval(S.stallTimer);
  const stall = S.stallTimer = setInterval(() => { if (S.engine === "loading" && performance.now() - lastProgress > 45000) { S.stalled = true; renderEngine(); } }, 5000);
  S.worker.onmessage = (e) => {
    const m = e.data;
    if (m.type === "progress") { lastProgress = performance.now(); S.stage = m; S.stalled = false; renderEngine(); }
    else if (m.type === "ready") {
      clearInterval(stall);
      S.engine = "ready"; S.info = m.info; S.loadedMs = performance.now() - t0;
      renderEngine(); updateButtons(); scheduleRun();
    } else if (m.type === "result") S.calls.get(m.id)?.resolve(m.value), S.calls.delete(m.id);
    else if (m.type === "error") {
      if (m.id) { S.calls.get(m.id)?.reject(new Error(m.message)); S.calls.delete(m.id); }
      else { clearInterval(stall); failEngine(m.message); }
    }
  };
  S.worker.onerror = (e) => { clearInterval(stall); failEngine(e.message || "The worker stopped unexpectedly."); };
  S.worker.postMessage({ type: "init", base: BASE });
  fetch(`${BASE}pyodide/package.json`).then((r) => r.json()).then((j) => { S.pyodideVersion = j.version; if (S.engine === "ready") renderEngine(); }).catch(() => {});
}

/** Stop the worker, settle every call still waiting on it and forget the stall timer. */
function stopWorker() {
  clearInterval(S.stallTimer);
  S.worker?.terminate();
  S.worker = null;
  for (const c of S.calls.values()) c.reject(new Error("The engine stopped."));
  S.calls.clear();
  S.running = false; S.again = false;
}

function failEngine(message) {
  stopWorker();
  S.engine = "failed";
  S.error = message;
  renderEngine(); updateButtons(); renderState();
}

function cancelLoad() { stopWorker(); S.engine = "idle"; S.stalled = false; renderEngine(); updateButtons(); renderState(); }

let sizeText = "";
async function loadSize() {
  try {
    const j = await (await fetch(`${BASE}pyodide/size.json`)).json();
    const w = await (await fetch(`${BASE}wheel/wheel.json`)).json();
    sizeText = ` It downloads about ${(j.bytes / 2 ** 20).toFixed(0)} MB (Python, NumPy and the ${w.file.split("-")[0].replace("_", "-")} wheel, uncompressed) from this site only the first time, then your browser caches it.`;
  } catch { sizeText = ""; }
  if (S.engine === "idle") renderEngine();
}

function renderEngine() {
  const host = $("engine-body");
  const miss = capability();
  if (miss.length) {
    S.engine = "unsupported";
    host.replaceChildren(h("div", { class: "callout", role: "alert" },
      h("p", {}, h("strong", { text: "This browser cannot run the engine. " }), `It lacks ${miss.join(" and ")}, which Pyodide needs. Presets and the circuit diagram still work; to compute states, use a current Chromium-based browser, or install the package and run it locally:`),
      h("pre", {}, h("code", { text: 'pip install "qsim-gpu @ git+https://github.com/HiteshGhanchi/qsim-gpu"' }))));
    return;
  }
  if (S.engine === "idle") {
    host.replaceChildren(h("div", { class: "engine-card" },
      h("div", {}, h("p", { style: "margin:0 0 .25rem" }, h("strong", { text: "The engine is not loaded." }),
        " Press the button to run qsim-gpu in this tab (Python through WebAssembly). Nothing you build here is sent anywhere.", sizeText),
        isFirefox ? h("p", { class: "fine", style: "margin:.25rem 0 0" }, "Firefox has not been tested with this site. It may work, but no timings exist for it.") : null),
      h("button", { type: "button", class: "btn btn-primary", id: "load-btn", text: "Load the engine" })));
    $("load-btn").addEventListener("click", loadEngine);
  } else if (S.engine === "loading") {
    const st = S.stage?.text ?? "Starting…";
    host.replaceChildren(h("div", { class: "engine-card", role: "status" },
      h("div", {}, h("p", { style: "margin:0 0 .35rem" }, h("strong", { text: st })), h("progress", { "aria-label": "Loading the engine", style: "inline-size:min(24rem,100%)" }),
        S.stalled ? h("p", { class: "fine", style: "margin:.4rem 0 0" }, "This is taking longer than usual. Check your connection, or cancel and try again.") : null),
      h("button", { type: "button", class: "btn btn-sm", id: "cancel-btn", text: "Cancel" })));
    $("cancel-btn").addEventListener("click", cancelLoad);
  } else if (S.engine === "failed") {
    host.replaceChildren(h("div", { class: "callout", role: "alert" },
      h("p", {}, h("strong", { text: "The engine did not start. " }), "Your circuit is safe; it is only the computing part that failed. Try again, and if it keeps failing, serve the site over HTTP and check the browser console."),
      h("p", { class: "fine" }, h("code", { text: S.error })),
      h("button", { type: "button", class: "btn btn-sm", id: "retry-btn", text: "Try again" })));
    $("retry-btn").addEventListener("click", () => { S.engine = "idle"; S.stage = null; loadEngine(); });
  } else if (S.engine === "ready") {
    host.replaceChildren(h("p", { class: "fine engine-ok" }, "Engine ready: qsim-gpu ", S.info.qsimgpu, " (NumPy backend, NumPy ", S.info.numpy, ", Python ", S.info.python,
      S.pyodideVersion ? `, Pyodide ${S.pyodideVersion}` : "", `). Loaded in ${(S.loadedMs / 1000).toFixed(1)} s in this browser.`));
  }
}

/* ---------------- running ---------------- */
function scheduleRun() {
  if (S.engine !== "ready") { renderState(); return; }
  clearTimeout(scheduleRun.t);
  scheduleRun.t = setTimeout(doRun, 120);
}
async function doRun() {
  if (S.running) { S.again = true; return; }
  S.running = true; S.again = false;
  $("state-body").setAttribute("aria-busy", "true");
  const snapshot = spec();
  try {
    const r = await engineCall("run", JSON.stringify(snapshot));
    if (!S.again) {
      if (r.ok) { S.trace = r.trace; S.runError = ""; S.step = Math.min(S.step, r.trace.steps.length - 1); }
      else { S.trace = null; S.runError = r.error; }
    }
  } catch (e) { S.trace = null; S.runError = e.message; }
  S.running = false;
  $("state-body").removeAttribute("aria-busy");
  if (S.again) return doRun();
  renderState();
}

/* ---------------- circuit editing ---------------- */
function touch(msg) {
  if (S.preset) S.dirty = true;
  S.trace = null;
  S.circ.n_clbits = nClbits(S.circ);
  renderCircuit(); renderPresetCard();
  if (msg) { say("g-error", ""); live(msg); }
  scheduleRun(); renderState();
}
function live(msg) { $("step-desc-live").textContent = msg; }

function setCircuit(circ, { preset = null } = {}) {
  S.circ = { n_qubits: circ.n_qubits, gates: structuredClone(circ.gates) };
  S.preset = preset; S.dirty = false; S.step = 0; S.trace = null; S.seed = 0;
  $("n-qubits").value = S.circ.n_qubits;
  renderCircuit(); renderPresetCard(); renderGateForm(); renderState();
  scheduleRun();
}

function changeQubits(n) {
  if (!Number.isInteger(n) || n < 1 || n > MAX_Q) { $("n-hint").textContent = `Choose a whole number from 1 to ${MAX_Q}.`; return; }
  const keep = S.circ.gates.filter((g) => [...g.targets, ...g.controls].every((x) => x < n));
  const dropped = S.circ.gates.length - keep.length;
  S.circ = { n_qubits: n, gates: keep };
  $("n-hint").textContent = dropped ? `Removed ${dropped} gate${dropped === 1 ? "" : "s"} that used a qubit above q${n - 1}.` : `Up to ${MAX_Q}. Above 10 the state view shows each qubit instead of every outcome.`;
  S.step = Math.min(S.step, keep.length);
  if (S.preset) S.dirty = true;
  S.trace = null;
  renderCircuit(); renderPresetCard(); renderGateForm(); scheduleRun(); renderState();
}

function moveGate(i, d) {
  const j = i + d;
  if (j < 0 || j >= S.circ.gates.length) return;
  [S.circ.gates[i], S.circ.gates[j]] = [S.circ.gates[j], S.circ.gates[i]];
  S.step = j + 1; touch(`Moved gate to position ${j + 1}.`);
  document.querySelector(`#gate-list li:nth-child(${j + 1}) button[aria-label^="Move gate ${j + 1} ${d < 0 ? "earlier" : "later"}"]`)?.focus();
}
function removeGate(i) {
  const [g] = S.circ.gates.splice(i, 1);
  S.step = Math.min(S.step, S.circ.gates.length); touch(`Removed: ${describe(g)}.`);
  (document.querySelector(`#gate-list li:nth-child(${Math.min(i + 1, S.circ.gates.length)}) .gate-pick`) ?? $("g-name")).focus();
}

/* ---------------- circuit views ---------------- */
function renderCircuit() {
  const gates = S.circ.gates, n = S.circ.n_qubits;
  const list = $("gate-list");
  list.replaceChildren(...gates.map((g, i) => {
    const sel = h("button", { type: "button", class: "gate-pick", text: describe(g), "aria-current": S.step === i + 1 ? "step" : null });
    sel.addEventListener("click", () => { S.step = i + 1; renderState(); });
    const mk = (txt, label, fn, dis) => { const b = h("button", { type: "button", class: "btn btn-sm gate-ctl", "aria-label": label, text: txt, disabled: dis }); b.addEventListener("click", fn); return b; };
    return h("li", {}, sel, mk("↑", `Move gate ${i + 1} earlier`, () => moveGate(i, -1), i === 0), mk("↓", `Move gate ${i + 1} later`, () => moveGate(i, 1), i === gates.length - 1),
      mk("✕", `Remove gate ${i + 1}`, () => removeGate(i)));
  }));
  $("gate-empty").hidden = gates.length > 0;
  drawDiagram(gates, n);
  $("step-range").max = gates.length;
}

/** Cheap update when only the selected step changed: no list rebuild, so keyboard focus stays put. */
function markStep() {
  document.querySelectorAll("#gate-list .gate-pick").forEach((b, i) => {
    if (S.step === i + 1) b.setAttribute("aria-current", "step"); else b.removeAttribute("aria-current");
  });
  drawDiagram(S.circ.gates, S.circ.n_qubits);
}

function drawDiagram(gates, n) {
  const W = 46, H = 34, L = 34, T = 8;
  const w = L + (gates.length + 1) * W, hgt = T + n * H + 4;
  const svg = $("diagram");
  svg.replaceChildren();
  svg.setAttribute("viewBox", `0 0 ${w} ${hgt}`);
  svg.setAttribute("width", w); svg.setAttribute("height", hgt);
  const y = (qb) => T + qb * H + H / 2;
  if (S.step > 0 && S.step <= gates.length) svg.append(svgEl("rect", { class: "d-hl", x: L + (S.step - 1) * W + 2, y: 2, width: W - 4, height: hgt - 4, rx: 4 }));
  for (let qb = 0; qb < n; qb++) {
    svg.append(svgEl("line", { class: "d-wire", x1: L, x2: w - 6, y1: y(qb), y2: y(qb) }), svgEl("text", { class: "d-q", x: 4, y: y(qb) + 4 }, `q${qb}`));
  }
  gates.forEach((g, i) => {
    const x = L + i * W + W / 2, all = [...g.controls, ...g.targets];
    if (all.length > 1) svg.append(svgEl("line", { class: "d-link", x1: x, x2: x, y1: y(Math.min(...all)), y2: y(Math.max(...all)) }));
    for (const c of g.controls) svg.append(svgEl("circle", { class: "d-ctl", cx: x, cy: y(c), r: 4.5 }));
    for (const t of g.targets) {
      const cy = y(t);
      if ((g.name === "cx" || g.name === "ccx") || (g.name === "x" && g.controls.length)) {
        svg.append(svgEl("circle", { class: "d-box", cx: x, cy, r: 9 }), svgEl("path", { class: "d-link", d: `M${x - 9},${cy}H${x + 9}M${x},${cy - 9}V${cy + 9}` }));
      } else if (g.name === "swap") {
        svg.append(svgEl("path", { class: "d-link", d: `M${x - 6},${cy - 6}L${x + 6},${cy + 6}M${x + 6},${cy - 6}L${x - 6},${cy + 6}` }));
      } else if (g.name === "cz" || (g.name === "z" && g.controls.length)) {
        svg.append(svgEl("circle", { class: "d-ctl", cx: x, cy, r: 4.5 }));
      } else {
        const lab = shortLabel(g);
        const ww = Math.max(24, lab.length * 8 + 10);
        svg.append(svgEl("rect", { class: "d-box", x: x - ww / 2, y: cy - 11, width: ww, height: 22, rx: 3 }), svgEl("text", { class: "d-lbl", x, y: cy + 4, "text-anchor": "middle" }, lab));
      }
    }
    if (g.condition) svg.append(svgEl("text", { class: "d-q", x, y: 8, "text-anchor": "middle" }, "if"));
  });
}

/* ---------------- gate form ---------------- */
function qubitSelect(id, label, value) {
  const sel = h("select", { id, "aria-label": label }, Array.from({ length: S.circ.n_qubits }, (_, i) => h("option", { value: i, text: `q${i}`, selected: i === value })));
  return h("div", {}, h("label", { for: id, text: label }), sel);
}
function renderGateForm() {
  const name = $("g-name").value || "h", sp = SPEC[name], n = S.circ.n_qubits, fields = [];
  const used = [];
  const pick = (id, label) => { const v = Math.min(used.length, n - 1); used.push(v); return qubitSelect(id, label, v); };
  for (let k = 0; k < (sp.c ?? 0); k++) fields.push(pick(`g-c${k}`, sp.c > 1 ? `Control ${k + 1}` : "Control"));
  if (sp.t === 2) { fields.push(pick("g-t0", "Qubit A")); fields.push(pick("g-t1", "Qubit B")); }
  else fields.push(pick("g-t0", sp.c ? "Target" : "Qubit"));
  (sp.p ?? []).forEach((lab, k) => fields.push(h("div", {}, h("label", { for: `g-p${k}`, text: `${lab} (radians)` }),
    h("input", { type: "text", id: `g-p${k}`, value: k === 0 ? "pi/2" : "0", autocomplete: "off", style: "inline-size:6.5rem", "aria-describedby": "g-hint" }))));
  if (sp.clbit) fields.push(h("div", {}, h("label", { for: "g-clbit", text: "Into classical bit" }), h("input", { type: "number", id: "g-clbit", min: 0, max: 15, value: 0, style: "inline-size:5rem" })));
  if (sp.p) fields.push(h("p", { class: "fine", id: "g-hint", style: "margin:0;align-self:center" }, "Angles accept pi, such as pi/4 or 2*pi/3."));
  $("g-fields").replaceChildren(...fields);
}
function submitGate(e) {
  e.preventDefault();
  const name = $("g-name").value, sp = SPEC[name], err = $("g-error");
  const val = (id) => +$(id).value;
  const controls = Array.from({ length: sp.c ?? 0 }, (_, k) => val(`g-c${k}`));
  const targets = sp.t === 2 ? [val("g-t0"), val("g-t1")] : [val("g-t0")];
  if (new Set([...controls, ...targets]).size !== controls.length + targets.length) { err.textContent = "Each qubit can appear only once in a gate. Pick different qubits."; return; }
  const params = [];
  for (let k = 0; k < (sp.p?.length ?? 0); k++) {
    try { params.push(parseAngle($(`g-p${k}`).value)); } catch (ex) { err.textContent = `Angle ${sp.p[k]}: ${ex.message}.`; $(`g-p${k}`).focus(); return; }
  }
  const g = { name, targets, controls, params };
  if (sp.clbit) {
    const c = val("g-clbit");
    if (!Number.isInteger(c) || c < 0 || c > 15) { err.textContent = "The classical bit must be a whole number from 0 to 15."; return; }
    g.clbits = [c];
  }
  S.circ.gates.push(g);
  S.step = S.circ.gates.length;
  err.textContent = "";
  touch(`Added: ${describe(g)}.`);
}

/* ---------------- presets ---------------- */
function renderPresets() {
  const seg = $("preset-seg");
  if (seg.children.length) { seg.querySelectorAll("input").forEach((i) => { i.checked = i.value === S.preset; }); return; }
  seg.replaceChildren(...S.presets.map((p) => {
    const input = h("input", { type: "radio", name: "preset", value: p.id, checked: S.preset === p.id });
    input.addEventListener("change", () => setCircuit(p.circuit, { preset: p.id }));
    return h("label", {}, input, h("span", { text: p.title.replace(/ \(.*\)/, "") }));
  }));
}
function renderPresetCard() {
  const p = S.presets.find((x) => x.id === S.preset);
  const card = $("preset-card");
  if (!p) { card.replaceChildren(h("p", { class: "fine", text: "Custom circuit. Choose a preset above for an explained example." })); return; }
  renderPresets();
  card.replaceChildren(h("h3", { text: p.title, style: "margin-block:0 .5rem" }),
    h("p", {}, p.what), h("p", {}, h("strong", { text: "Classical analogy. " }), p.analogy), h("p", { style: "margin:0" }, h("strong", { text: "What to watch. " }), p.watch),
    ...(S.dirty ? [h("p", { class: "fine", style: "margin:.6rem 0 0" }, "You have changed this circuit, so the notes above may no longer match.")] : []));
}

/* ---------------- state view ---------------- */
const bin = (i, n) => i.toString(2).padStart(n, "0");
const pc = (v) => (v >= 0.9995 ? "100%" : v < 5e-7 ? "0%" : `${(100 * v).toFixed(v < 0.1 ? 2 : 1)}%`);

function stepDescription() {
  const t = S.trace, N = S.circ.gates.length;
  if (S.step === 0) return N ? `Start: every qubit at 0. ${N} gate${N === 1 ? "" : "s"} to go; press Next gate.` : "Start: every qubit at 0. Add a gate to begin.";
  const g = S.circ.gates[S.step - 1];
  return `After step ${S.step} of ${N}: ${g ? describe(g) : ""}`;
}

function blochSvg(v, label) {
  const R = 38, cx = 48, cy = 48, ph = 0.6, th = 0.38;
  const [x, yv, z] = v;
  const x1 = x * Math.cos(ph) - yv * Math.sin(ph), y1 = x * Math.sin(ph) + yv * Math.cos(ph);
  const sx = cx + R * x1, sy = cy - R * (z * Math.cos(th) - y1 * Math.sin(th));
  const len = Math.hypot(x, yv, z);
  return svgEl("svg", { viewBox: "0 0 96 96", width: 96, height: 96, role: "img", "aria-label": label, class: "bloch" },
    svgEl("circle", { class: "b-ring", cx, cy, r: R }), svgEl("ellipse", { class: "b-eq", cx, cy, rx: R, ry: R * Math.sin(th) }),
    svgEl("line", { class: "b-eq", x1: cx, x2: cx, y1: cy - R, y2: cy + R }),
    svgEl("text", { class: "b-t", x: cx, y: 8, "text-anchor": "middle" }, "0"), svgEl("text", { class: "b-t", x: cx, y: 94, "text-anchor": "middle" }, "1"),
    len > 0.02 ? svgEl("line", { class: "b-arrow", x1: cx, y1: cy, x2: sx, y2: sy }) : null,
    svgEl("circle", { class: "b-dot", cx: len > 0.02 ? sx : cx, cy: len > 0.02 ? sy : cy, r: 3.5 }));
}

function renderState() {
  const body = $("state-body"), grid = $("bloch-grid");
  $("step-range").value = S.step;
  $("step-first").disabled = $("step-prev").disabled = S.step === 0;
  $("step-next").disabled = $("step-last").disabled = S.step >= S.circ.gates.length;
  $("step-range").setAttribute("aria-valuetext", `step ${S.step} of ${S.circ.gates.length}`);
  say("step-desc", stepDescription());
  markStep();
  const n = S.circ.n_qubits;
  if (S.engine !== "ready") {
    const msg = S.engine === "loading" ? "The engine is loading. The state will appear here." : "Load the engine to compute the state after every gate.";
    body.replaceChildren(h("div", { class: "empty-state" }, h("p", { text: msg }),
      S.engine === "idle" || S.engine === "failed" ? h("button", { type: "button", class: "btn btn-primary btn-sm", id: "load-btn-2", text: S.engine === "failed" ? "Try loading again" : "Load the engine" }) : null));
    $("load-btn-2")?.addEventListener("click", () => { if (S.engine === "failed") S.engine = "idle"; loadEngine(); });
    grid.replaceChildren(); $("clbits").replaceChildren(); $("run-info").textContent = "";
    return;
  }
  if (S.runError) {
    body.replaceChildren(h("div", { class: "callout", role: "alert" }, h("p", { style: "margin:0" }, h("strong", { text: "This circuit could not be run. " }), S.runError)));
    grid.replaceChildren(); $("clbits").replaceChildren(); $("run-info").textContent = ""; return;
  }
  const st = S.trace?.steps[S.step];
  if (!st) { body.replaceChildren(h("p", { class: "muted", text: "Computing…" })); grid.replaceChildren(); $("clbits").replaceChildren(); $("run-info").textContent = ""; return; }
  // classical bits
  const cl = $("clbits");
  if (st.clbits?.length) {
    const again = h("button", { type: "button", class: "btn btn-sm", text: "Measure again (new random outcome)" });
    again.addEventListener("click", () => { S.seed += 1; scheduleRun(); });
    cl.replaceChildren(h("span", {}, "Classical bits: ", h("strong", { class: "mono", text: st.clbits.map((b, i) => `c${i}=${b}`).join("  ") }), "  "), again);
  } else cl.replaceChildren();
  // probabilities
  let view;
  if (st.probabilities) {
    const probs = st.probabilities;
    let idx = probs.map((p, i) => [i, p]);
    let note = "";
    if (n > 5) {
      idx = idx.filter(([, p]) => p > 1e-9).sort((a, b) => b[1] - a[1]);
      const shown = idx.slice(0, 16), rest = idx.slice(16);
      note = rest.length ? `Showing the 16 most likely of ${idx.length} possible outcomes; the other ${rest.length} share ${pc(rest.reduce((s, [, p]) => s + p, 0))}.` : `${idx.length} outcome${idx.length === 1 ? "" : "s"} can occur; the rest have chance 0.`;
      idx = shown;
    }
    view = h("div", { class: "tablewrap" }, h("table", { class: "probs" }, h("caption", { text: `Chance of each outcome (qubit 0 is the rightmost bit)` }),
      h("thead", {}, h("tr", {}, [h("th", { scope: "col", text: "Outcome" }), h("th", { scope: "col", text: "Chance" }), h("th", { scope: "col" }, h("span", { class: "visually-hidden", text: "Bar" }))])),
      h("tbody", {}, idx.map(([i, p]) => h("tr", {}, h("th", { scope: "row", class: "mono", text: bin(i, n) }), h("td", { class: "mono", text: pc(p) }),
        h("td", { class: "barcell" }, h("span", { class: "pbar", "aria-hidden": "true", style: `inline-size:${(100 * p).toFixed(1)}%` })))))),
      note ? h("p", { class: "fine", text: note }) : null);
  } else {
    view = h("div", { class: "tablewrap" }, h("table", { class: "probs" }, h("caption", { text: `Chance that each qubit reads 1 (the full list of ${2 ** n} outcomes is not shown above 10 qubits)` }),
      h("thead", {}, h("tr", {}, [h("th", { scope: "col", text: "Qubit" }), h("th", { scope: "col", text: "Chance of 1" }), h("th", { scope: "col" }, h("span", { class: "visually-hidden", text: "Bar" }))])),
      h("tbody", {}, st.bloch.map((v, i) => { const p = (1 - v[2]) / 2; return h("tr", {}, h("th", { scope: "row", class: "mono", text: `q${i}` }), h("td", { class: "mono", text: pc(p) }),
        h("td", { class: "barcell" }, h("span", { class: "pbar", "aria-hidden": "true", style: `inline-size:${(100 * p).toFixed(1)}%` }))); }))));
  }
  body.replaceChildren(view);
  $("run-info").textContent = `Computed in ${S.trace.elapsed_ms.toFixed(0)} ms in this browser for all ${S.trace.steps.length - 1} step${S.trace.steps.length === 2 ? "" : "s"} (NumPy, double precision). This is a browser timing, not a GPU result.`;
  // Bloch vectors
  grid.replaceChildren(...st.bloch.map((v, i) => {
    const len = Math.hypot(...v);
    const status = len > 0.999 ? "alone" : len < 0.001 ? "fully entangled" : "partly entangled";
    const lab = `q${i}: x ${v[0].toFixed(2)}, y ${v[1].toFixed(2)}, z ${v[2].toFixed(2)}, length ${len.toFixed(2)}, ${status}`;
    return h("figure", { class: "bloch-card" }, blochSvg(v, lab), h("figcaption", {}, h("strong", { text: `q${i}` }), h("span", { class: "mono", text: ` length ${len.toFixed(2)}` }), h("br"),
      h("span", { class: "mono fine", text: `x ${v[0].toFixed(2)} y ${v[1].toFixed(2)} z ${v[2].toFixed(2)}` }), h("br"), h("span", { class: "fine", text: status })));
  }));
}

/* ---------------- stepping ---------------- */
function goto(i) { S.step = Math.max(0, Math.min(S.circ.gates.length, i)); renderState(); }
function stopPlay() { clearInterval(S.playTimer); S.playTimer = null; const b = $("step-play"); b.textContent = "Play"; b.setAttribute("aria-pressed", "false"); }
function togglePlay() {
  if (S.playTimer) return stopPlay();
  if (S.step >= S.circ.gates.length) S.step = 0;
  const b = $("step-play"); b.textContent = "Pause"; b.setAttribute("aria-pressed", "true");
  renderState();
  S.playTimer = setInterval(() => { if (S.step >= S.circ.gates.length) return stopPlay(); goto(S.step + 1); if (S.step >= S.circ.gates.length) stopPlay(); }, 900);
}

/* ---------------- OpenQASM ---------------- */
function updateButtons() {
  const ready = S.engine === "ready";
  $("qasm-import").disabled = !ready; $("qasm-export").disabled = !ready;
}
async function qasmImport() {
  const msg = $("qasm-msg"); msg.textContent = "";
  try {
    const r = await engineCall("import_qasm", $("qasm-text").value);
    if (!r.ok) { msg.textContent = r.error; return; }
    setCircuit(r.circuit); msg.textContent = ""; live("Circuit loaded from OpenQASM.");
  } catch (e) { msg.textContent = e.message; }
}
async function qasmExport() {
  const msg = $("qasm-msg"); msg.textContent = "";
  try {
    const r = await engineCall("export_qasm", JSON.stringify({ n_qubits: S.circ.n_qubits, n_clbits: nClbits(S.circ), gates: S.circ.gates }));
    if (!r.ok) { msg.textContent = `This circuit cannot be written as OpenQASM 2: ${r.error}`; return; }
    $("qasm-text").value = r.text; live("OpenQASM exported below.");
  } catch (e) { msg.textContent = e.message; }
}
async function qasmCopy() {
  const t = $("qasm-text"), b = $("qasm-copy");
  try { await navigator.clipboard.writeText(t.value); b.textContent = "Copied"; } catch { t.select(); b.textContent = "Selected: press Ctrl+C"; }
  setTimeout(() => { b.textContent = "Copy"; }, 2000);
}

/* ---------------- boot ---------------- */
async function boot() {
  const gsel = $("g-name");
  const groups = [...new Set(Object.values(SPEC).map((s) => s.group))];
  gsel.replaceChildren(...groups.map((gr) => h("optgroup", { label: gr }, Object.entries(SPEC).filter(([, s]) => s.group === gr).map(([k, s]) => h("option", { value: k, text: `${s.label}${s.label.toLowerCase() === k ? "" : ` (${k})`}`, selected: k === "h" })))));
  gsel.addEventListener("change", renderGateForm);
  $("gate-form").addEventListener("submit", submitGate);
  $("n-qubits").addEventListener("change", () => changeQubits(+$("n-qubits").value));
  $("clear-btn").addEventListener("click", () => { S.circ.gates = []; S.step = 0; touch("Circuit cleared."); });
  $("step-first").addEventListener("click", () => { stopPlay(); goto(0); });
  $("step-prev").addEventListener("click", () => { stopPlay(); goto(S.step - 1); });
  $("step-next").addEventListener("click", () => { stopPlay(); goto(S.step + 1); });
  $("step-last").addEventListener("click", () => { stopPlay(); goto(S.circ.gates.length); });
  $("step-play").addEventListener("click", togglePlay);
  $("step-range").addEventListener("input", () => { stopPlay(); goto(+$("step-range").value); });
  $("qasm-import").addEventListener("click", qasmImport);
  $("qasm-export").addEventListener("click", qasmExport);
  $("qasm-copy").addEventListener("click", qasmCopy);
  $("qasm-text").addEventListener("input", () => { $("qasm-msg").textContent = ""; });
  $("app").append(h("p", { class: "visually-hidden", id: "step-desc-live", "aria-live": "polite" }));
  try {
    const res = await fetch(`${BASE}data/presets.json`);
    if (!res.ok) throw new Error(`presets.json: HTTP ${res.status}`);
    S.presets = (await res.json()).presets;
  } catch (e) {
    $("preset-card").replaceChildren(h("p", { class: "callout", role: "alert", text: `Presets could not be loaded (${e.message}). You can still build a circuit.` }));
  }
  renderEngine(); loadSize();
  const want = new URLSearchParams(location.search).get("preset");
  const first = S.presets.find((p) => p.id === want) ?? S.presets[0];
  if (first) setCircuit(first.circuit, { preset: first.id }); else { renderCircuit(); renderPresetCard(); renderGateForm(); renderState(); }
}
boot();
