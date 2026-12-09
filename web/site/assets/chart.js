// Small SVG chart helpers. Charts redraw at the width they are shown at, so text keeps its size.
// Every chart is created together with a data table (see figure()) so nothing depends on colour or sight.

const NS = "http://www.w3.org/2000/svg";

export function svgEl(name, attrs = {}, ...kids) {
  const n = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) n.setAttribute(k, v);
  for (const k of kids.flat()) if (k != null) n.append(k.nodeType ? k : document.createTextNode(String(k)));
  return n;
}
export function h(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") n.className = v;
    else if (k === "text") n.textContent = v;
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat()) if (k != null) n.append(k.nodeType ? k : document.createTextNode(String(k)));
  return n;
}

/** Number formatting for milliseconds and rates. */
export function fmtMs(v) {
  if (v >= 100) return v.toFixed(0);
  if (v >= 10) return v.toFixed(1);
  if (v >= 1) return v.toFixed(2);
  if (v >= 0.1) return v.toFixed(3);
  return v.toFixed(4);
}
export const fmtX = (v) => `${v.toFixed(2)}×`;
export const fmtSci = (v) => v.toExponential(1);

/** Draw `draw(width)` into container, and again whenever the container's width changes. */
export function mount(container, draw) {
  let lastW = 0;
  let ro = null;
  const render = () => {
    if (!container.isConnected && ro) { ro.disconnect(); return; }
    const w = Math.max(280, Math.round(container.clientWidth));
    if (w === lastW) return;
    lastW = w;
    container.replaceChildren(draw(w));
  };
  render();
  if ("ResizeObserver" in window) { ro = new ResizeObserver(render); ro.observe(container); }
  return { redraw() { lastW = 0; render(); } };
}

const pow10Ticks = (lo, hi) => {
  const out = [];
  for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) out.push(10 ** e);
  return out;
};
const tickLabel = (v) => (v >= 1 ? String(v) : String(+v.toPrecision(1)));
export const niceTicks = (lo, hi, count = 5) => {
  const span = hi - lo, raw = span / count, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= count + 1);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-12; v += step) out.push(+v.toFixed(10));
  return out;
};

/**
 * Vertical bars on a log y axis. rows: [{label, value, cls, show}], ref: [{x: index, y}] dashed line.
 */
export function logBars(width, { rows, ref, yTitle, desc, refLabel, labelEvery = 2, valueLabels = [], xTitle }) {
  const m = { t: 18, r: 14, b: 44, l: 52 }, H = 280;
  const W = width, iw = W - m.l - m.r, ih = H - m.t - m.b;
  const vals = rows.map((r) => r.value);
  const lo = 10 ** Math.floor(Math.log10(Math.min(...vals))), hi = 10 ** Math.ceil(Math.log10(Math.max(...vals)));
  const y = (v) => m.t + ih - ((Math.log10(v) - Math.log10(lo)) / (Math.log10(hi) - Math.log10(lo))) * ih;
  const step = iw / rows.length, bw = Math.max(3, step * 0.68);
  const svg = svgEl("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": desc, width: W, height: H });
  for (const t of pow10Ticks(lo, hi)) {
    svg.append(svgEl("line", { class: "grid", x1: m.l, x2: W - m.r, y1: y(t), y2: y(t) }),
      svgEl("text", { x: m.l - 8, y: y(t) + 4, "text-anchor": "end" }, tickLabel(t)));
  }
  svg.append(svgEl("text", { class: "ttl", x: 0, y: 12 }, yTitle));
  rows.forEach((r, i) => {
    const x = m.l + i * step + (step - bw) / 2;
    svg.append(svgEl("rect", { class: r.cls, x, y: y(r.value), width: bw, height: m.t + ih - y(r.value), rx: 1 }));
    if (i % labelEvery === 0) {
      svg.append(svgEl("text", { x: x + bw / 2, y: H - m.b + 16, "text-anchor": "middle" }, r.label));
    }
  });
  svg.append(svgEl("line", { class: "axis", x1: m.l, x2: W - m.r, y1: m.t + ih, y2: m.t + ih }));
  if (xTitle) svg.append(svgEl("text", { class: "ttl", x: m.l + iw / 2, y: H - 4, "text-anchor": "middle" }, xTitle));
  if (ref?.length) {
    const d = ref.map((p, k) => `${k ? "L" : "M"}${m.l + p.x * step + step / 2},${y(p.y)}`).join(" ");
    svg.append(svgEl("path", { class: "ref", d }));
    if (refLabel) {
      const p = ref[Math.floor(ref.length / 2)];
      svg.append(svgEl("text", { class: "lbl-strong", x: m.l + p.x * step + step / 2 - 8, y: y(p.y) - 10, "text-anchor": "end" }, refLabel));
    }
  }
  for (const i of valueLabels) {
    const r = rows[i], x = m.l + i * step + step / 2;
    svg.append(svgEl("text", { class: "lbl-accent", x, y: y(r.value) - 6, "text-anchor": i > rows.length - 3 ? "end" : "middle" }, r.text));
  }
  return svg;
}

/** Horizontal bars with the value written at the end of each bar. rows: [{label, value, cls, text}] */
export function hBars(width, { rows, desc, xTitle }) {
  const m = { t: 8, r: 10, b: 36, l: Math.min(150, width * 0.34) }, bh = 26, gap = 10;
  const H = m.t + rows.length * (bh + gap) + m.b, W = width, iw = W - m.l - m.r;
  const max = Math.max(...rows.map((r) => r.value));
  const x = (v) => (v / max) * (iw - 74);
  const svg = svgEl("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": desc, width: W, height: H });
  const ticks = niceTicks(0, max, 4).filter((t) => x(t) <= iw - 70);
  for (const t of ticks) {
    svg.append(svgEl("line", { class: "grid", x1: m.l + x(t), x2: m.l + x(t), y1: m.t, y2: H - m.b }),
      svgEl("text", { x: m.l + x(t), y: H - m.b + 16, "text-anchor": "middle" }, String(t)));
  }
  if (xTitle) svg.append(svgEl("text", { class: "ttl", x: m.l, y: H - 4 }, xTitle));
  rows.forEach((r, i) => {
    const y = m.t + i * (bh + gap);
    const strong = r.cls === "bar-a";
    svg.append(svgEl("text", { class: strong ? "lbl-accent" : "lbl-strong", x: m.l - 10, y: y + bh / 2 + 4, "text-anchor": "end" }, r.label),
      svgEl("rect", { class: r.cls, x: m.l, y, width: Math.max(2, x(r.value)), height: bh, rx: 2 }),
      svgEl("text", { class: strong ? "lbl-accent" : "lbl-strong", x: m.l + x(r.value) + 7, y: y + bh / 2 + 4 }, r.text));
  });
  svg.append(svgEl("line", { class: "axis", x1: m.l, x2: m.l, y1: m.t, y2: H - m.b }));
  return svg;
}

/** Line chart. series: [{name, cls, pts:[{x,y}], dots}], opts: logY, xTitle, yTitle, desc */
export function lineChart(width, { series, logY = false, xTitle, yTitle, desc, height = 280, yFmt }) {
  const m = { t: 22, r: 16, b: 44, l: 62 }, W = width, H = height, iw = W - m.l - m.r, ih = H - m.t - m.b;
  const xs = series.flatMap((s) => s.pts.map((p) => p.x)), ys = series.flatMap((s) => s.pts.map((p) => p.y));
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  let y0 = Math.min(...ys), y1 = Math.max(...ys);
  let yticks;
  if (logY) { y0 = 10 ** Math.floor(Math.log10(y0)); y1 = 10 ** Math.ceil(Math.log10(y1)); yticks = pow10Ticks(y0, y1); }
  else { yticks = niceTicks(y0, y1, 5); y0 = Math.min(y0, yticks[0]); y1 = Math.max(y1, yticks.at(-1)); }
  const sx = (v) => m.l + ((v - x0) / (x1 - x0)) * iw;
  const sy = (v) => m.t + ih - (logY ? (Math.log10(v) - Math.log10(y0)) / (Math.log10(y1) - Math.log10(y0))
    : (v - y0) / (y1 - y0)) * ih;
  const svg = svgEl("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": desc, width: W, height: H });
  for (const t of yticks) {
    svg.append(svgEl("line", { class: "grid", x1: m.l, x2: W - m.r, y1: sy(t), y2: sy(t) }),
      svgEl("text", { x: m.l - 8, y: sy(t) + 4, "text-anchor": "end" }, yFmt ? yFmt(t) : logY ? t.toExponential(0) : String(t)));
  }
  for (const t of niceTicks(x0, x1, Math.max(3, Math.floor(iw / 80)))) {
    svg.append(svgEl("text", { x: sx(t), y: H - m.b + 18, "text-anchor": "middle" }, String(t)));
  }
  svg.append(svgEl("line", { class: "axis", x1: m.l, x2: W - m.r, y1: m.t + ih, y2: m.t + ih }));
  if (xTitle) svg.append(svgEl("text", { class: "ttl", x: m.l + iw / 2, y: H - 6, "text-anchor": "middle" }, xTitle));
  if (yTitle) svg.append(svgEl("text", { class: "ttl", x: 0, y: 12 }, yTitle));
  for (const s of series) {
    if (!s.dotsOnly) {
      const d = s.pts.map((p, i) => `${i ? "L" : "M"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
      svg.append(svgEl("path", { class: `ln-${s.k}`, d }));
    }
    if (s.dots) for (const p of s.pts) svg.append(svgEl("circle", { class: `dot-${s.k}`, cx: sx(p.x), cy: sy(p.y), r: 3 }));
  }
  return svg;
}

export function legend(items) {
  return h("ul", { class: "legend" }, items.map((it) => h("li", {},
    it.line
      ? svgEl("svg", { width: 22, height: 10, "aria-hidden": "true" }, svgEl("line", { x1: 0, x2: 22, y1: 5, y2: 5, class: `ln-${it.k}`,
        style: "stroke-width:2.5" }))
      : h("i", { style: `background:var(--${it.color})` }),
    it.name)));
}

export function dataTable(columns, rows, caption) {
  const t = h("table", {},
    caption ? h("caption", { text: caption }) : null,
    h("thead", {}, h("tr", {}, columns.map((c) => h("th", { scope: "col", text: c })))),
    h("tbody", {}, rows.map((r) => h("tr", {}, r.map((c, i) => h(i === 0 ? "th" : "td", i === 0 ? { scope: "row" } : {}, c))))));
  return h("div", { class: "tablewrap" }, t);
}

/**
 * A figure: title, optional controls, the chart mount, a legend, a caption and a data table.
 * Returns {root, mount: HTMLElement, setTable(columns, rows), setCaption(nodes)}.
 */
export function figure({ title, id }) {
  const mountEl = h("div", { class: "fig-body" });
  const legendHost = h("div");
  const tableHost = h("div");
  const cap = h("figcaption");
  const det = h("details", {}, h("summary", { text: "Data table" }), tableHost);
  const controls = h("div", { class: "fig-head" }, h("p", { class: "fig-title", text: title, id: id && `${id}-t` }));
  const root = h("figure", { class: "fig", id }, controls, mountEl, legendHost, cap, det);
  return {
    root, mount: mountEl, controls,
    setLegend(items) { legendHost.replaceChildren(items?.length ? legend(items) : ""); },
    setTable(columns, rows, caption) { tableHost.replaceChildren(dataTable(columns, rows, caption)); },
    setCaption(...nodes) { cap.replaceChildren(...nodes.flat()); },
  };
}

export const REPO = "https://github.com/HiteshGhanchi/qsim-gpu";
export const cudaStr = (v) => (typeof v === "number" ? `${Math.floor(v / 1000)}.${Math.floor((v % 1000) / 10)}` : String(v));

/** Collapse a long list of sibling files into one pattern link: dir/prefix*.json (N files). */
function sourceLinks(sources) {
  if (sources.length <= 3) return sources.flatMap((s, i) => [i ? ", " : "", h("a", { href: `${REPO}/blob/main/${s}` }, h("code", { text: s }))]);
  const dir = sources[0].slice(0, sources[0].lastIndexOf("/"));
  const names = sources.map((s) => s.slice(s.lastIndexOf("/") + 1));
  let prefix = names[0];
  for (const n of names) while (!n.startsWith(prefix)) prefix = prefix.slice(0, -1);
  return [h("a", { href: `${REPO}/tree/main/${dir}` }, h("code", { text: `${dir}/${prefix}*.json` })), ` (${sources.length} files)`];
}

export const gpuCaption = (machine, sources, extra) => [
  h("span", {}, h("strong", { text: `${machine.name} ` }), `(${machine.memory}), driver ${machine.driver}, CUDA runtime ${cudaStr(machine.cuda_runtime)}, `
    + `run ${machine.date}, commit ${machine.git_commit}. `),
  h("span", {}, "Measured on that GPU, not in your browser. Source: ", ...sourceLinks(sources)),
  extra ? h("span", {}, " ", extra) : null,
];
