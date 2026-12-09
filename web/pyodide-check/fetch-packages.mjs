// Makes sure the numpy and micropip wheels sit next to the pinned Pyodide in node_modules.
// The npm package ships the runtime but not these two wheels; loadPackage downloads them
// (checking the hashes in pyodide-lock.json) into the same folder. scripts/build_site.sh copies them
// into the site so visitors never contact another server.
import { loadPyodide } from "pyodide";

const py = await loadPyodide();
await py.loadPackage(["numpy", "micropip"]);
console.log("numpy and micropip wheels are in place");
