// A module worker (so it can import Pyodide's ES module). Runs Pyodide and the qsim-gpu NumPy backend off the main thread.
// Messages in:  {type: "init", base} | {type: "call", id, fn, arg}
// Messages out: {type: "progress", stage, text} | {type: "ready", info} | {type: "result", id, value}
//               | {type: "error", id?, message}

let py = null, bridge = null;

async function init(base) {
  const post = (stage, text) => postMessage({ type: "progress", stage, text });
  post("python", "Loading Python (WebAssembly)…");
  const { loadPyodide } = await import(`${base}pyodide/pyodide.mjs`);
  py = await loadPyodide({ indexURL: `${base}pyodide/` });
  post("numpy", "Loading NumPy…");
  await py.loadPackage(["numpy", "micropip"]);
  post("wheel", "Installing the qsim-gpu wheel…");
  const meta = await (await fetch(`${base}wheel/wheel.json`)).json();
  const micropip = py.pyimport("micropip");
  await micropip.install(`${base}wheel/${meta.file}`, { deps: false });
  const code = await (await fetch(`${base}assets/bridge.py`)).text();
  py.FS.writeFile("/tmp/bridge.py", code);
  py.runPython("import sys; sys.path.insert(0, '/tmp')");
  bridge = py.pyimport("bridge");
  postMessage({ type: "ready", info: JSON.parse(bridge.info()) });
}

onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === "init") await init(m.base);
    else if (m.type === "call") postMessage({ type: "result", id: m.id, value: JSON.parse(bridge[m.fn](m.arg)) });
  } catch (err) {
    postMessage({ type: "error", id: m.id, message: String(err?.message ?? err) });
  }
};
