# qsim-gpu website

Static site for qsim-gpu. Plain HTML, CSS and ES modules; no framework, no bundler.

- `index.html`: landing page. A measured chart, the install command, the limits.
- `playground/`: circuit builder, state view, step-through, presets, OpenQASM 2 import and export.
- `results/`: the benchmark study. One chart per question, each with its machine and source file.
- `learn/`: short explanations for a reader new to quantum, with small interactive widgets.

Visual and product rules are in `PRODUCT.md` and `DESIGN.md` in this folder.

## Build and serve locally

From the repository root:

    scripts/build_site.sh
    python3 -m http.server 8765 --directory web/site

Open http://localhost:8765/. Opening a page as a file (`file://`) is refused: the page shows a message, because browsers block data files, scripts and WebAssembly on `file://`.

`build_site.sh` needs `npm install` run once in `web/pyodide-check`, which supplies the pinned Pyodide. It uses `.venv/bin/python` if it exists, otherwise `python3`. Set `PYTHON` to choose another interpreter.

## Data flow

    bench/results/<gpu>/*.json  ->  scripts/build_site_data.py  ->  web/site/data/results.json
                                                                    web/site/data/presets.json

- The script copies or computes every figure from the stored result files. Each dataset records its source paths, and the pages link to them.
- Files marked `suspect` are refused.
- Presets are built with the `qsimgpu` library. Their text is in `scripts/site_preset_text.json`.
- `python scripts/build_site_data.py --check` exits 1 if the committed data files are out of date. The Pages workflow runs this check.
- Never type a figure into a page. If a number is missing, add it to the script and regenerate.

## Generated and git-ignored

`web/site/wheel/` (the qsim-gpu wheel and `wheel.json`) and `web/site/pyodide/` (self-hosted Pyodide files) are written by `build_site.sh` and listed in `.gitignore`. Do not commit them. `web/site/data/` is committed.

## Files in assets/

- `shell.js`: theme button, search, copy buttons. Optional.
- `chart.js` (SVG helpers, `figure()`, `gpuCaption()`), `views.js` (reads the data), `landing.js`, `results.js`, `learn.js`: charts and page scripts.
- `playground.js` (UI), `py-worker.js` (module worker that loads Pyodide), `bridge.py` (Python glue, JSON in and out).
- `site.css`: all styles, light and dark.

## Playground

- Pyodide, NumPy and the wheel load only after the visitor presses "Load the engine". At page load the page reads two small JSON files (`pyodide/size.json`, `wheel/wheel.json`) to show the download size.
- Python runs in a module worker, so the page stays responsive.
- NumPy backend only. The GPU is not used in the browser.
- Up to 16 qubits. The limit is `MAX_Q` in `playground.js` and `MAX_QUBITS` in `bridge.py`; change both together.
- Without JavaScript the page shows the install command instead of the builder.

## Add a result chart

1. In `scripts/build_site_data.py`, add a loader that calls `load(gpu, name)` for the stored file, and add its output to `build_results()`.
2. Run `python scripts/build_site_data.py` and commit the changed `data/*.json`.
3. In `results/index.html`, add a `<section id="...">` with an `<h2>`, then `<p class="finding" id="find-...">` and `<div class="figs" id="figs-...">`.
4. In `assets/results.js`, write a render function. Build the chart with `chartFig(title, id, draw)`, where `draw(width)` returns an SVG from `chart.js`. Set the legend, call `setTable()` (every chart has a table), and set the caption with `gpuCaption(machine, sources, note)`. Mount the figure into `figs-...`, call `redraw()`, and call the function from `renderGpuSections` or the boot block.
5. If the section should be searchable, add an entry to `INDEX` in `shell.js`.
6. Rebuild, check the page in a browser, and run `--check`.

## Accessibility and privacy

- Semantic HTML and native controls, so the keyboard reaches everything. Focus is a 3 px amber outline.
- Every chart has a label and a "Data table" disclosure with the same numbers.
- Light and dark follow the system; the theme button overrides it. Reduced motion, more contrast and forced colours are handled in `site.css`.
- No cookies. No third-party scripts, fonts, images or trackers. GitHub links are ordinary links.
- The only stored value is the theme choice, in `localStorage` under `qsim-theme`. A new external request is a change to these rules.

## Deployment

- `.github/workflows/pages.yml` runs on pushes to `main` that touch `web/site/`, `scripts/build_site*`, the preset text, `bench/results/`, `qsimgpu/` or the workflow itself. It checks the data files, builds the site and uploads `web/site` as a Pages artifact.
- The site is served under `/qsim-gpu/`. Every URL in it is relative, so no base path is set.
- Before the first deploy, the repository owner must set Settings > Pages > Source to "GitHub Actions". Until then nothing is published, and a push changes no setting.
