import { h, mount, figure, logBars, hBars, gpuCaption, REPO, fmtMs } from "./chart.js";
import { loadData, timeBars, compareRows, facts, circuitName } from "./views.js";

const heroHost = document.getElementById("hero-chart");

function srcLink(path) {
  return h("a", { href: `${REPO}/blob/main/${path}` }, h("code", { text: path }));
}

function renderBadges(d) {
  const ul = document.getElementById("badges");
  const add = (k, v) => ul.append(h("li", {}, h("b", { text: k }), h("span", { text: v })));
  add("version", d.package.version);
  add("python", d.package.requires_python);
}

function renderFacts(d) {
  const ul = document.getElementById("facts");
  ul.replaceChildren(...facts(d).map((f) => h("li", {},
    f.parts.map((p) => (Array.isArray(p) ? h("strong", { text: p[1] }) : String(p))),
    h("span", { class: "src" }, "Source: ", f.src.flatMap((s, i) => [i ? ", " : "", srcLink(s)])))));
}

function renderHero(d) {
  const t4 = d.gpus.t4;
  const fig = figure({ title: "Time per H gate", id: "hero-fig" });
  let view = "time";
  const seg = h("div", { class: "seg", role: "radiogroup", "aria-label": "Chart view" },
    ...[["time", "Time per gate"], ["compare", "Versus other simulators"]].map(([v, label]) => {
      const input = h("input", { type: "radio", name: "hero-view", value: v, checked: v === view });
      input.addEventListener("change", () => { view = v; update(); });
      return h("label", {}, input, h("span", { text: label }));
    }));
  fig.controls.append(seg);
  const compareCfg = () => {
    const sizes = [...new Set(t4.comparison.series.qsim.filter((r) => r.circuit === "qft").map((r) => r.n))];
    return compareRows(t4.comparison, "qft", sizes.includes(24) ? 24 : Math.max(...sizes));
  };
  const cmpRows = compareCfg();
  const handle = mount(fig.mount, (w) => {
    if (view === "time") {
      const t = timeBars(t4);
      return logBars(w, {
        rows: t.bars, ref: t.ref, refLabel: "doubles per qubit", yTitle: "ms per gate (log scale)", xTitle: "qubits",
        labelEvery: w < 480 ? 4 : 2, valueLabels: t.valueLabels,
        desc: `Bar chart, log scale: time per H gate on a ${t4.machine.name} from ${t4.scaling.rows[0].n} to ${t.last.n} qubits. `
          + `Flat below ${t.knee} qubits, then roughly doubling per qubit up to ${fmtMs(t.last.ms)} ms at ${t.last.n} qubits.`,
      });
    }
    return hBars(w, {
      rows: cmpRows.map((r) => ({ label: r.label, value: r.ms, cls: r.key === "qsim" ? "bar-a" : r.key === "qsim-fused" ? "bar-a" : "bar-2",
        text: `${fmtMs(r.ms)} ms` })),
      xTitle: "milliseconds for the whole circuit, lower is better",
      desc: `Bar chart of time for a 24-qubit ${circuitName("qft")} on a ${t4.machine.name} for each simulator. ` + cmpRows.map((r) => `${r.label}: ${fmtMs(r.ms)} ms`).join("; "),
    });
  });
  function update() {
    const note = h("p", { class: "fine", style: "margin:0 0 0.2rem" });
    if (view === "time") {
      const t = timeBars(t4);
      fig.root.querySelector(".fig-title").textContent = `Time per H gate vs number of qubits, ${t4.machine.name}`;
      fig.setLegend([{ name: `state larger than cache: time doubles per qubit (from ${t.knee} qubits)`, color: "accent" },
        { name: "small states: launch cost dominates", color: "s4" }]);
      fig.setTable(["Qubits", "ms per gate", "GB/s moved"], t4.scaling.rows.map((r) => [r.n, fmtMs(r.ms), r.GBps.toFixed(0)]),
        "Time for one H gate, complex64");
      fig.setCaption(...gpuCaption(t4.machine, [t4.scaling.source],
        "Dashed line: an exact doubling per qubit, anchored at the largest size."));
    } else {
      fig.root.querySelector(".fig-title").textContent = `24-qubit QFT, ${t4.machine.name}: time for the whole circuit`;
      fig.setLegend([{ name: "qsim-gpu", color: "accent" }, { name: "other simulators", color: "s2" }]);
      fig.setTable(["Engine", "ms"], cmpRows.map((r) => [r.label, fmtMs(r.ms)]), "Median of repeated runs");
      fig.setCaption(...gpuCaption(t4.machine, t4.comparison.sources,
        `Same circuit, complex64, same returned value (${t4.comparison.observable}) on every engine; Aer's truncation off; median of ${t4.comparison.repeats} runs. `
        + "Aer is the faster of its fusion-on and fusion-off runs; cuStateVec is driven through its general per-gate API. "
        + "Two GPUs and two circuit families only: not a ranking."));
    }
    handle.redraw();
  }
  heroHost.replaceChildren(fig.root, h("p", { class: "fine", style: "margin-block:.5rem 0" },
    h("a", { href: "results/#method", text: "How this was measured and what it does not show" })));
  update();
}

try {
  const d = await loadData();
  renderBadges(d);
  renderFacts(d);
  renderHero(d);
} catch (e) {
  heroHost.replaceChildren(h("div", { class: "callout", role: "alert" },
    h("p", {}, "The measurements could not be loaded (", String(e.message ?? e), "). The same numbers are in ",
      h("a", { href: `${REPO}/tree/main/bench/results`, text: "bench/results" }), " on GitHub.")));
  document.getElementById("facts").replaceChildren(h("li", { class: "muted", text: "Not loaded." }));
}
