"""Refuse to publish a package whose version does not match the commit it is built from.

    python scripts/check_release_version.py --tag v0.3.1 --target testpypi
    python scripts/check_release_version.py --tag "" --target pypi

A tag build must carry the tag `v<version>`. A manual publish to the real PyPI must run on a commit
that carries that tag, so untagged code can never become a permanent release. A manual run to
TestPyPI is a trial and is allowed anywhere.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def problem(version: str, tag: str, target: str, tags_at_head: list[str]) -> str | None:
    """Why this publish must not go ahead, or None if it is fine."""
    expected = f"v{version}"
    if tag:
        if tag != expected:
            return (f"the tag is {tag!r} but pyproject.toml says version {version} "
                    f"(expected {expected!r})")
        return None
    if target == "pypi" and expected not in tags_at_head:
        return (f"publishing to PyPI needs a commit tagged {expected!r}; this commit carries "
                f"{tags_at_head or 'no tags'}")
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="the tag being built, empty for a manual run")
    ap.add_argument("--target", default="testpypi", choices=["testpypi", "pypi"])
    args = ap.parse_args()
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    tags = subprocess.run(["git", "tag", "--points-at", "HEAD"], capture_output=True, text=True,
                          cwd=ROOT, check=True).stdout.split()
    why = problem(version, args.tag, args.target, tags)
    if why:
        sys.exit(f"refusing to publish: {why}")
    print(f"version {version} ok for {args.target}")


if __name__ == "__main__":
    main()
