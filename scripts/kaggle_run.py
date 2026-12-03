"""Run the GPU tests and benchmarks on a free Kaggle T4 and download the results.

Needs the Kaggle CLI and your own credentials in ~/.kaggle/ (this script never reads them; the
CLI does). Phone verification on Kaggle is required for GPUs.

    python scripts/kaggle_run.py push      # upload and start a run at the current commit
    python scripts/kaggle_run.py push --tests-only   # only the test suite (faster)
    python scripts/kaggle_run.py push --bench "bench.run_b6_recheck --rounds 5"   # one benchmark
    python scripts/kaggle_run.py wait      # block until the run finishes (for CI)
    python scripts/kaggle_run.py status
    python scripts/kaggle_run.py fetch     # download results.zip into kaggle_out/

The commit must already be on GitHub, because the Kaggle machine clones it from there.
The kernel is private and named <your-username>/qsim-gpu-benchmarks.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KAGGLE = os.environ.get("KAGGLE_CLI", "kaggle")
SLUG = "qsim-gpu-benchmarks"


def kaggle(*args: str) -> str:
    return subprocess.run([KAGGLE, *args], check=True, capture_output=True, text=True).stdout


def username() -> str:
    if os.environ.get("KAGGLE_USERNAME"):  # set in CI, where there is no ~/.kaggle config
        return os.environ["KAGGLE_USERNAME"]
    match = re.search(r"username:\s*(\S+)", kaggle("config", "view"))
    if not match:
        sys.exit("could not find your Kaggle username; is the Kaggle CLI configured?")
    return match.group(1)


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True,
                          text=True).stdout.strip()


def check_commit_is_runnable(commit: str, only_bench: str) -> None:
    """Kaggle clones the commit from GitHub, so it must be clean, pushed and complete."""
    if git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("uncommitted changes: commit (and push) them first; Kaggle runs the commit")
    if not git("branch", "-r", "--contains", commit):
        sys.exit(f"commit {commit[:7]} is not on any remote branch: push it first")
    if only_bench:
        module = only_bench.split()[0]
        path = module.replace(".", "/") + ".py"
        if subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", f"{commit}:{path}"],
                          capture_output=True).returncode != 0:
            sys.exit(f"{path} is not in commit {commit[:7]}")


def substitute(script: str, old: str, new: str) -> str:
    if script.count(old) != 1:
        sys.exit(f"run_on_kaggle.py no longer contains exactly one {old!r}")
    return script.replace(old, new)


def push(tests_only: bool, only_bench: str = "") -> None:
    commit = git("rev-parse", "HEAD")
    check_commit_is_runnable(commit, only_bench)
    with tempfile.TemporaryDirectory() as tmp:
        script = (ROOT / "notebooks/kaggle/run_on_kaggle.py").read_text()
        script = substitute(script, 'REF = "main"', f'REF = "{commit}"')
        if tests_only:
            script = substitute(script, 'TESTS_ONLY = "0"', 'TESTS_ONLY = "1"')
        if only_bench:
            script = substitute(script, 'ONLY_BENCH = ""', f"ONLY_BENCH = {only_bench!r}")
        Path(tmp, "run_on_kaggle.py").write_text(script)
        Path(tmp, "kernel-metadata.json").write_text(json.dumps({
            "id": f"{username()}/{SLUG}", "title": SLUG, "code_file": "run_on_kaggle.py",
            "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": True, "enable_internet": True, "dataset_sources": [],
            "competition_sources": [], "kernel_sources": []}, indent=2))
        print(kaggle("kernels", "push", "-p", tmp, "--accelerator", "NvidiaTeslaT4"))
    print(f"started run at commit {commit[:7]}")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    ref = f"{username()}/{SLUG}"
    if cmd == "push":
        bench = ""
        if "--bench" in sys.argv:
            i = sys.argv.index("--bench") + 1
            if i >= len(sys.argv) or sys.argv[i].startswith("--"):
                sys.exit('--bench needs a module, e.g. --bench "bench.run_b6_recheck"')
            bench = sys.argv[i]
        if bench and "--tests-only" in sys.argv:
            sys.exit("--bench and --tests-only cannot be combined")
        push("--tests-only" in sys.argv, bench)
    elif cmd == "wait":
        for _ in range(120):  # up to 2 hours, checking once a minute
            status = kaggle("kernels", "status", ref)
            print(status.strip(), flush=True)
            if any(s in status.upper() for s in ("COMPLETE", "ERROR", "CANCEL")):
                sys.exit(0 if "COMPLETE" in status.upper() else 1)
            time.sleep(60)
        sys.exit("timed out waiting for the Kaggle run")
    elif cmd == "status":
        print(kaggle("kernels", "status", ref))
    elif cmd == "fetch":
        out = ROOT / "kaggle_out"
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir()
        print(kaggle("kernels", "output", ref, "-p", str(out)))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
