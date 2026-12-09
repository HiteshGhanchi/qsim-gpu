// Shared behaviour: theme button, search, copy buttons, contents highlighting.
// Everything here is optional: the pages read fine without it.

const ROOT = new URL("../", import.meta.url);

/* ---------------- theme ---------------- */
const themeBtn = document.querySelector("[data-theme-toggle]");
function currentScheme() {
  const set = document.documentElement.dataset.theme;
  if (set) return set;
  return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}
function syncThemeButton() {
  if (!themeBtn) return;
  const dark = currentScheme() === "dark";
  themeBtn.setAttribute("aria-label", dark ? "Switch to light theme" : "Switch to dark theme");
  themeBtn.setAttribute("aria-pressed", String(dark));
  themeBtn.title = themeBtn.getAttribute("aria-label");
}
themeBtn?.addEventListener("click", () => {
  const next = currentScheme() === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("qsim-theme", next); } catch { /* storage may be blocked: fine */ }
  syncThemeButton();
  document.dispatchEvent(new CustomEvent("themechange"));
});
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", syncThemeButton);
syncThemeButton();

/* ---------------- search over page titles and sections ---------------- */
const INDEX = [
  ["Home", "What this project is and why", "", "overview research question memory bandwidth"],
  ["Install", "pip install from the repository", "#install", "pip git wheel pypi extras cuda"],
  ["Honest limits", "What the results do not show", "#limits", "caveats aer custatevec shor speedup"],
  ["Playground", "Run circuits in your browser", "playground/", "pyodide numpy circuit builder qasm bloch step"],
  ["Playground presets", "Bell, GHZ, interference, Grover, QFT, teleportation", "playground/#presets",
    "bell ghz hadamard grover qft teleportation example"],
  ["OpenQASM 2 import and export", "Paste or export a circuit", "playground/#qasm", "qasm openqasm paste export"],
  ["Results", "The benchmark study", "results/", "benchmarks measured gpu t4 rtx 3050"],
  ["How to read these results", "Machines, method, caveats", "results/#method", "methodology driver cuda suspect"],
  ["Bandwidth baseline", "How fast can the GPU copy the state?", "results/#bandwidth", "copy gb/s roofline memory bound"],
  ["Scaling with qubits", "Time per gate doubles per qubit", "results/#scaling", "doubling l2 cache launch overhead"],
  ["Specialised kernels", "Moving fewer bytes", "results/#specialised", "phase cz swap diagonal permutation"],
  ["Gate fusion", "Before and after the kernel fix", "results/#fusion", "fusion register spill qft width"],
  ["Precision", "complex64 versus complex128", "results/#precision", "single double fp64 error"],
  ["Simulator comparison", "qsim-gpu, cuStateVec, Aer", "results/#comparison", "aer cuquantum custatevec qiskit compare"],
  ["Scale limit", "Largest state that fits in GPU memory", "results/#scale", "memory capacity 30 qubits oom"],
  ["VQE: H2 and LiH", "Chemistry on the simulator", "results/#vqe", "vqe hydrogen lithium energy chemical accuracy"],
  ["Learn", "Quantum computing for classical programmers", "learn/", "tutorial intuition beginner"],
  ["Why n qubits need 2^n numbers", "The memory doubling table", "learn/#why-2n", "exponential amplitudes memory table"],
  ["The pair trick", "How a one-qubit gate touches memory", "learn/#pair-trick", "gate pairs index bit kernel"],
  ["Interference", "Why H then H gives back the start", "learn/#interference", "hadamard amplitudes cancel negative"],
  ["Entanglement", "Bell state and shared outcomes", "learn/#entanglement", "bell cnot correlation"],
];
const box = document.querySelector("[data-search]");
if (box) {
  box.hidden = false;
  const input = box.querySelector("input");
  const list = box.querySelector("ul");
  let active = -1;
  const url = (p) => new URL(p, ROOT).href;
  const render = () => {
    const q = input.value.trim().toLowerCase();
    list.replaceChildren();
    active = -1;
    input.removeAttribute("aria-activedescendant");
    if (!q) { list.hidden = true; input.setAttribute("aria-expanded", "false"); return; }
    const words = q.split(/\s+/);
    const hits = INDEX.filter(([t, d, , k]) => {
      const hay = `${t} ${d} ${k}`.toLowerCase();
      return words.every((w) => hay.includes(w));
    }).slice(0, 8);
    if (!hits.length) {
      const li = document.createElement("li");
      li.className = "empty";
      li.textContent = "No page or section matches.";
      list.append(li);
    }
    hits.forEach(([t, d, p], i) => {
      const li = document.createElement("li");
      li.id = `sr-${i}`;
      li.setAttribute("role", "option");
      const a = document.createElement("a");
      a.href = url(p);
      a.textContent = t;
      const s = document.createElement("small");
      s.textContent = d;
      a.append(s);
      li.append(a);
      list.append(li);
    });
    list.hidden = false;
    input.setAttribute("aria-expanded", "true");
  };
  const move = (d) => {
    const items = [...list.querySelectorAll("li[role=option]")];
    if (!items.length) return;
    active = (active + d + items.length) % items.length;
    items.forEach((li, i) => li.setAttribute("aria-selected", String(i === active)));
    input.setAttribute("aria-activedescendant", items[active].id);
  };
  input.addEventListener("input", render);
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { e.preventDefault(); move(1); }
    else if (e.key === "ArrowUp") { e.preventDefault(); move(-1); }
    else if (e.key === "Enter") {
      const li = list.querySelector("li[aria-selected=true] a") || list.querySelector("li[role=option] a");
      if (li) location.href = li.href;
    } else if (e.key === "Escape") { input.value = ""; render(); }
  });
  document.addEventListener("click", (e) => { if (!box.contains(e.target)) { list.hidden = true; input.setAttribute("aria-expanded", "false"); } });
  input.addEventListener("focus", () => { if (input.value) render(); });
  document.addEventListener("keydown", (e) => {
    if (e.key === "/" && !/^(input|textarea|select)$/i.test(document.activeElement?.tagName ?? "")
        && !document.activeElement?.isContentEditable) {
      e.preventDefault();
      input.focus();
    }
  });
}

/* ---------------- copy buttons ---------------- */
document.querySelectorAll("[data-copy]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const target = document.getElementById(btn.dataset.copy);
    const text = target?.textContent ?? "";
    try {
      await navigator.clipboard.writeText(text);
      btn.textContent = "Copied";
    } catch {
      const r = document.createRange();
      r.selectNodeContents(target);
      getSelection().removeAllRanges();
      getSelection().addRange(r);
      btn.textContent = "Selected: press Ctrl+C";
    }
    setTimeout(() => { btn.textContent = "Copy"; }, 2000);
  });
});

/* ---------------- contents highlighting ---------------- */
const toc = document.querySelector(".toc");
if (toc && "IntersectionObserver" in window) {
  const links = new Map([...toc.querySelectorAll("a[href^='#']")].map((a) => [a.hash.slice(1), a]));
  const obs = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (e.isIntersecting) {
        links.forEach((a) => a.removeAttribute("aria-current"));
        links.get(e.target.id)?.setAttribute("aria-current", "true");
      }
    }
  }, { rootMargin: "-20% 0px -70% 0px" });
  links.forEach((_, id) => { const s = document.getElementById(id); if (s) obs.observe(s); });
}
