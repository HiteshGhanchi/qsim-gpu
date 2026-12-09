#!/usr/bin/env bash
# Prepare web/site/ for serving: data files, the qsim-gpu wheel and a self-hosted Pyodide.
#
#   scripts/build_site.sh            # then: python3 -m http.server 8765 --directory web/site
#
# Needs: python (the repo .venv works), uv or pip, and `npm install` once in web/pyodide-check
# (that is where the pinned Pyodide package comes from). Nothing is fetched from a CDN at run time.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SITE="$ROOT/web/site"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
command -v "$PY" >/dev/null 2>&1 || PY=python3

"$PY" "$ROOT/scripts/build_site_data.py"

# The wheel is built outside the repo root: the repo's build/ folder shadows `python -m build`.
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
if command -v uv >/dev/null 2>&1; then
  BUILD=(uv build --wheel --out-dir "$TMP/dist" "$ROOT")
else
  BUILD=("$PY" -m pip wheel --no-deps --wheel-dir "$TMP/dist" "$ROOT")
fi
(cd "$TMP" && "${BUILD[@]}") >"$TMP/build.log" 2>&1 || { cat "$TMP/build.log" >&2; exit 1; }
rm -rf "$SITE/wheel"; mkdir -p "$SITE/wheel"
cp "$TMP"/dist/qsim_gpu-*.whl "$SITE/wheel/"
WHEEL="$(basename "$SITE"/wheel/qsim_gpu-*.whl)"
printf '{"file": "%s"}\n' "$WHEEL" > "$SITE/wheel/wheel.json"

PYO="$ROOT/web/pyodide-check/node_modules/pyodide"
[ -d "$PYO" ] || { echo "run 'npm install' in web/pyodide-check first" >&2; exit 1; }
# The npm package has no numpy or micropip wheel; fetch them once (hash-checked by Pyodide itself).
if ! ls "$PYO"/numpy-*.whl "$PYO"/micropip-*.whl >/dev/null 2>&1; then
  (cd "$ROOT/web/pyodide-check" && node fetch-packages.mjs)
fi
rm -rf "$SITE/pyodide"; mkdir -p "$SITE/pyodide"
cp "$PYO"/pyodide.js "$PYO"/pyodide.mjs "$PYO"/pyodide.asm.mjs "$PYO"/pyodide.asm.wasm \
   "$PYO"/python_stdlib.zip "$PYO"/pyodide-lock.json "$PYO"/numpy-*.whl "$PYO"/micropip-*.whl \
   "$PYO"/package.json "$SITE/pyodide/"
"$PY" - "$SITE/pyodide" <<'PYEOF'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
total = sum(f.stat().st_size for f in d.iterdir() if f.name != "size.json")
(d / "size.json").write_text(json.dumps({"bytes": total}) + "\n")
PYEOF
echo "site ready: $SITE ($WHEEL)"
