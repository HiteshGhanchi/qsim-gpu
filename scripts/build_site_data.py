"""Turn the stored benchmark JSON in bench/results/ into the data files the website reads.

    python scripts/build_site_data.py            # writes web/site/data/*.json
    python scripts/build_site_data.py --check    # exit 1 if the committed files are out of date

Every number on the site comes from here: copied from a result file, or computed from values in one
(ratios, ranges). Each dataset names its source files. Files marked "suspect" are refused.
Presets are built with the qsimgpu library itself, so their gates are not typed by hand in the page.
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench" / "results"
OUT = ROOT / "web" / "site" / "data"
GPUS = {"t4": "tesla-t4", "laptop": "nvidia-geforce-rtx-3050-laptop-gpu"}
ENGINES = ["aer-cpu", "aer-cpu-nofusion", "aer-gpu", "aer-gpu-nofusion", "custatevec", "qsim",
           "qsim-fused"]


def load(gpu: str, name: str, allow_suspect: bool = False) -> dict[str, Any] | None:
    path = RESULTS / GPUS[gpu] / f"{name}.json"
    if not path.exists():
        return None
    data: dict[str, Any] = json.loads(path.read_text())
    # Same rule as bench/report.py: an explicit flag, else a driver warning in the environment.
    gpu_env = data.get("environment", {}).get("gpu", {})
    suspect = data.get("suspect", "warning" in gpu_env)
    if suspect and not allow_suspect:
        sys.exit(f"{path} is marked suspect; refusing to publish it")
    data["_suspect_warning"] = gpu_env.get("warning") if suspect else None
    data["_source"] = f"bench/results/{GPUS[gpu]}/{name}.json"
    return data


def src(*datasets: dict[str, Any] | None) -> list[str]:
    return [d["_source"] for d in datasets if d]


def machine(gpu: str) -> dict[str, Any]:
    env = (load(gpu, "env") or {})["environment"]
    g = env["gpu"]
    bw = env.get("bandwidth_check", {})
    return {
        "key": gpu, "name": g.get("nvidia_smi_name") or g.get("name"),
        "memory": g.get("memory_total"), "driver": g.get("driver"),
        "cuda_runtime": g.get("cuda_runtime"), "compute_capability": g.get("compute_capability"),
        "python": env.get("python"), "date": env.get("timestamp_utc", "")[:10],
        "git_commit": env.get("git_commit"),
        "copy_64MiB_GBps": bw.get("copy_64MiB_GBps"), "published_GBps": bw.get("published_GBps"),
        "published_source": bw.get("published_source"),
        "env_source": f"bench/results/{GPUS[gpu]}/env.json",
    }


def scaling(gpu: str) -> dict[str, Any]:
    b2 = load(gpu, "b2_scaling_complex64")
    assert b2
    return {"source": b2["_source"], "dtype": b2["dtype"], "gate": b2["gate"],
            "rows": [{"n": r["n"], "ms": r["ms_per_gate"], "GBps": r["GBps"]} for r in b2["rows"]]}


def bandwidth(gpu: str) -> dict[str, Any]:
    b0, b3 = load(gpu, "b0_bandwidth"), load(gpu, "b3_efficiency_general")
    assert b0 and b3
    return {
        "sources": src(b0, b3), "achievable_GBps": b0["achievable_GBps"],
        "definition": b0["achievable_definition"],
        "copy_curve": [{"n": r["n"], "GBps": r["copy_kernel"]["GBps"]} for r in b0["rows"]],
        "efficiency_n": b3["n"],
        "efficiency": [{"case": r["case"], "fraction_of_copy": r["fraction_of_copy"],
                        "GBps": r["effective_GBps"]} for r in b3["rows"]],
    }


def specialised(gpu: str) -> dict[str, Any]:
    b4 = load(gpu, "b4_specialised")
    assert b4
    return {"source": b4["_source"], "n": b4["n"],
            "rows": [{"case": r["case"], "general_ms": r["general"]["ms_per_gate"],
                      "specialised_ms": r["specialized"]["ms_per_gate"],
                      "touched": r["touched_fraction_specialised"], "speedup": r["speedup"]}
                     for r in b4["rows"]]}


def fusion(gpu: str) -> dict[str, Any]:
    b5 = load(gpu, "b5_fusion")
    assert b5
    out: dict[str, Any] = {"source": b5["_source"], "n": b5["n"], "rows": [
        {"circuit": r["circuit"], "variant": r["variant"], "passes": r["passes"],
         "ms": r["timing"]["median_ms"], "speedup": r["speedup_vs_unfused_general"]}
        for r in b5["rows"]]}
    # The "before" run was taken while the laptop GPU's clocks were faulty, so the site shows it
    # only as within-run ratios and says why (see docs/DECISIONS.md).
    v1 = load(gpu, "b5_fusion_v1_untemplated", allow_suspect=True)
    if v1:
        out["v1_source"] = v1["_source"]
        out["v1_warning"] = v1["_suspect_warning"]
        out["v1_rows"] = [{"circuit": r["circuit"], "variant": r["variant"], "passes": r["passes"],
                           "ms": r["timing"]["median_ms"],
                           "speedup": r["speedup_vs_unfused_general"]} for r in v1["rows"]]
    return out


def precision(gpu: str) -> dict[str, Any]:
    b6, rc = load(gpu, "b6_precision"), load(gpu, "b6_recheck")
    assert b6 and rc
    return {
        "sources": src(b6, rc), "rounds": rc["settings"]["rounds"],
        "max_complex64_error": max(x["complex64_max_abs_error"] for x in b6["accuracy"]),
        "recheck": [{"n": s["n"], "op": s["op"], "c64_ms": s["complex64_ms_median"],
                     "c128_ms": s["complex128_ms_median"], "ratio": s["ratio_128_over_64"]}
                    for s in rc["summary"]],
        "gpu_during": rc["gpu_during_run"],
    }


def comparison(gpu: str) -> dict[str, Any]:
    data = {e: load(gpu, f"b7_compare_{e}") for e in ENGINES}
    series: dict[str, list[dict[str, Any]]] = {}
    for e, d in data.items():
        if d:
            series[e] = [{"circuit": r["circuit"], "n": r["n"], "ms": r["timing"]["median_ms"],
                          "z0": r["z0"]} for r in d["rows"]]
    anyd = next(d for d in data.values() if d)
    return {"sources": src(*data.values()), "observable": anyd["observable"],
            "repeats": anyd["repeats"], "dtype": anyd["dtype"], "series": series}


def capacity(gpu: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for dt in ("complex64", "complex128"):
        d = load(gpu, f"b8_scale_{dt}")
        assert d
        out[dt] = {"source": d["_source"], "max_qubits": d["max_qubits"],
                   "rows": [{"n": r["n"], "ok": r["ok"], "state_bytes": r["state_bytes"],
                             "ghz_seconds": r.get("ghz_seconds")} for r in d["rows"]]}
    return out


def vqe_series(gpu: str, name: str, label: str) -> dict[str, Any] | None:
    d = load(gpu, name)
    if not d:
        return None
    err = d.get("max_abs_error", d.get("max_abs_error_vs_exact"))
    return {"label": label, "source": d["_source"], "backend": d.get("backend"),
            "n_qubits": d.get("n_qubits"),
            "dtype": d.get("dtype"), "max_abs_error": err,
            "max_abs_error_vs_fci": d.get("max_abs_error_vs_fci"), "minimum": d["minimum"],
            "wall_seconds": d.get("wall_seconds"),
            "points": [{"R": p["bond_length"], "vqe": p["energy"], "exact": p["exact"],
                        "fci": p["fci"], "hf": p["hf"]} for p in d["points"]]}


def browser() -> list[dict[str, Any]]:
    out = []
    for f in sorted((RESULTS / "browser").glob("*.json")):
        d = json.loads(f.read_text())
        out.append({"source": f"bench/results/browser/{f.name}", "browser": d.get("browser"),
                    "startup_ms": d.get("startup_ms"), "timings": d.get("timings"),
                    "largest_qubits": d.get("largest_qubits_that_ran"),
                    "note": d.get("note")})
    return out


def headlines(t4: dict[str, Any]) -> dict[str, Any]:
    rows = {r["n"]: r for r in t4["scaling"]["rows"]}
    eff = [e["fraction_of_copy"] for e in t4["bandwidth"]["efficiency"]
           if e["case"].startswith("h_")]
    spec = {r["case"]: r["speedup"] for r in t4["specialised"]["rows"]}
    qft = [r for r in t4["fusion"]["rows"] if r["circuit"] == "qft"]
    rnd = [r for r in t4["fusion"]["rows"] if r["circuit"] != "qft"]
    best_qft = max(qft, key=lambda r: r["speedup"])
    best_rnd = max(rnd, key=lambda r: r["speedup"])
    return {
        "doubling_ratio_29_to_30": rows[30]["ms"] / rows[29]["ms"],
        "h_fraction_of_copy": [min(eff), max(eff)],
        "h_GBps_n30": rows[30]["GBps"], "h_ms_n30": rows[30]["ms"],
        "published_GBps": t4["machine"]["published_GBps"],
        "h_fraction_of_published": (rows[t4["bandwidth"]["efficiency_n"]]["GBps"]
                                    / t4["machine"]["published_GBps"]),
        "phase_gate_speedup": spec.get("z"),
        "best_fusion_qft": {"variant": best_qft["variant"], "speedup": best_qft["speedup"]},
        "best_fusion_random": {"variant": best_rnd["variant"], "speedup": best_rnd["speedup"]},
        "max_qubits_c64": t4["capacity"]["complex64"]["max_qubits"],
        "max_qubits_c128": t4["capacity"]["complex128"]["max_qubits"],
        "sources": [t4["scaling"]["source"], t4["bandwidth"]["sources"][1],
                    t4["specialised"]["source"], t4["fusion"]["source"],
                    t4["capacity"]["complex64"]["source"]],
    }


def build_results() -> dict[str, Any]:
    gpus: dict[str, Any] = {}
    for g in GPUS:
        gpus[g] = {
            "machine": machine(g), "scaling": scaling(g), "bandwidth": bandwidth(g),
            "specialised": specialised(g), "fusion": fusion(g), "precision": precision(g),
            "comparison": comparison(g), "capacity": capacity(g),
        }
    vqe: dict[str, Any] = {
        "h2": [v for v in (
            vqe_series("laptop", "vqe_h2_4q_numpy", "H₂, NumPy, complex128 (RTX 3050 Laptop host)"),
            vqe_series("t4", "vqe_h2_4q_cuda", "H₂, GPU, complex64 (Tesla T4)")) if v],
        "lih": [v for v in (
            vqe_series("laptop", "vqe_lih_numpy", "LiH, NumPy, complex128"),
            vqe_series("laptop", "vqe_lih_cuda_complex128",
                       "LiH, GPU, complex128 (RTX 3050 Laptop)")
        ) if v],
    }
    failed_name = "vqe_lih_cuda_complex64_failed"
    failed = json.loads((RESULTS / GPUS["laptop"] / f"{failed_name}.json").read_text())
    vqe["lih_c64_failed"] = {
        "source": f"bench/results/{GPUS['laptop']}/{failed_name}.json",
        "max_abs_error_vs_exact": failed["max_abs_error_vs_exact"]}
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    package = {"name": project["name"], "version": project["version"],
               "requires_python": project["requires-python"],
               "license": project.get("license", {}).get("text") if isinstance(
                   project.get("license"), dict) else project.get("license")}
    return {"schema": 1, "package": package, "gpus": gpus, "vqe": vqe, "browser": browser(),
            "headlines": headlines(gpus["t4"]),
            "chemical_accuracy_Ha": 1.6e-3}


# ---------------------------------------------------------------- presets, built with qsimgpu

PRESET_TEXT: dict[str, dict[str, str]] = json.loads(
    (ROOT / "scripts" / "site_preset_text.json").read_text())


def build_presets() -> dict[str, Any]:
    sys.path.insert(0, str(ROOT))
    from qsimgpu import Circuit, algorithms, views

    circuits: dict[str, Circuit] = {
        "bell": Circuit(2).h(0).cx(0, 1),
        "ghz": Circuit(3).h(0).cx(0, 1).cx(1, 2),
        "hh": Circuit(1).h(0).h(0),
        "grover": algorithms.grover.grover(3, marked=5),
        "qft": Circuit(3).x(0).x(2).extend(algorithms.qft.qft(3)),
    }
    tp = Circuit(3, n_clbits=2)
    tp.ry(1.1, 0)
    tp.h(1).cx(1, 2).cx(0, 1).h(0)
    tp.measure(0, 0).measure(1, 1)
    tp.x(2).c_if([1], 1)
    tp.z(2).c_if([0], 1)
    circuits["teleport"] = tp
    out = []
    for key, text in PRESET_TEXT.items():
        c = circuits[key]
        out.append({"id": key, **text, "circuit": views.circuit_to_dict(c)})
    return {"schema": 1, "presets": out}


def render(obj: dict[str, Any]) -> str:
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    files = {"results.json": render(build_results()), "presets.json": render(build_presets())}
    OUT.mkdir(parents=True, exist_ok=True)
    stale = []
    for name, text in files.items():
        path = OUT / name
        if args.check:
            if not path.exists() or path.read_text() != text:
                stale.append(name)
        else:
            path.write_text(text)
            print(f"wrote {path.relative_to(ROOT)} ({len(text) // 1024} KiB)")
    if stale:
        sys.exit(f"out of date: {', '.join(stale)} (run python scripts/build_site_data.py)")


if __name__ == "__main__":
    main()
