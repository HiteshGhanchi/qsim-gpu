"""The release workflow refuses mismatched versions (scripts/check_release_version.py)."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _module():
    spec = importlib.util.spec_from_file_location(
        "check_release_version", ROOT / "scripts" / "check_release_version.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_matching_tag_is_fine() -> None:
    assert _module().problem("0.3.1", "v0.3.1", "testpypi", []) is None


def test_a_tag_that_does_not_match_the_version_is_refused() -> None:
    assert "v0.3.2" in _module().problem("0.3.1", "v0.3.2", "testpypi", [])


def test_manual_publish_to_pypi_needs_the_tag_on_this_commit() -> None:
    problem = _module().problem
    assert problem("0.3.1", "", "pypi", []) is not None
    assert problem("0.3.1", "", "pypi", ["v0.3.0"]) is not None
    assert problem("0.3.1", "", "pypi", ["v0.3.1"]) is None


def test_manual_trial_run_to_testpypi_is_allowed_anywhere() -> None:
    assert _module().problem("0.3.1", "", "testpypi", []) is None


def test_the_release_workflow_runs_the_check_before_building() -> None:
    text = (ROOT / ".github" / "workflows" / "release.yml").read_text()
    assert "scripts/check_release_version.py" in text
    assert text.index("check_release_version.py") < text.index("python -m build")


def test_reduction_block_size_matches_between_python_and_cuda() -> None:
    py = (ROOT / "qsimgpu" / "backends" / "cuda_backend.py").read_text()
    block = int(re.search(r"^BLOCK = (\d+)", py, re.M).group(1))  # type: ignore[union-attr]
    for name in ("measure.cu", "expect.cu"):
        cu = (ROOT / "qsimgpu" / "kernels" / name).read_text()
        match = re.search(r"#define REDUCE_BLOCK (\d+)", cu)
        assert match is not None, f"{name} has no REDUCE_BLOCK"
        assert int(match.group(1)) == block, f"{name}: REDUCE_BLOCK differs from BLOCK in Python"
