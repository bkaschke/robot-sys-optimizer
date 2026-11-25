"""Write environment.lock.yml: the exact package versions and builds of the env ``rso`` (v14 #15).

    python scripts/lock_env.py [--prefix ENV_FOLDER]

``environment.yml`` says what the project needs (lower bounds); this lock says what was tested.
CI and a fresh setup use the lock (``conda env create -f environment.lock.yml``), so they get the
same versions as this PC instead of whatever is newest that day. After changing
``environment.yml``: ``conda env update -n rso -f environment.yml --prune``, run the tests, then
run this script and commit both files.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = """# Exact versions of the conda env `rso` (written by scripts/lock_env.py; do not edit by hand).
# Fresh setup / CI: conda env create -f environment.lock.yml
# What the project needs (lower bounds) is in environment.yml.
"""


def find_conda() -> str:
    for c in (shutil.which("conda"), str(Path.home() / "miniforge3" / "Scripts" / "conda.exe")):
        if c and Path(c).exists():
            return c
    sys.exit("conda not found")


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", default=sys.prefix, help="env folder (default: the running one)")
    a = ap.parse_args(argv)
    out = subprocess.run(
        [find_conda(), "env", "export", "-p", a.prefix], check=True, capture_output=True, text=True
    ).stdout
    # no local path; conda-forge only (as environment.yml: the export lists the base's defaults too)
    lines = [ln for ln in out.splitlines() if not ln.startswith("prefix:") and ln.strip() != "- defaults"]
    lines = ["name: rso" if ln.startswith("name:") else ln for ln in lines]
    if not any(ln.startswith("name:") for ln in lines):
        lines.insert(0, "name: rso")
    path = ROOT / "environment.lock.yml"
    path.write_text(HEADER + "\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    n = sum(1 for ln in lines if ln.strip().startswith("- ") and "=" in ln)
    print(f"wrote {path.name}: {n} pinned packages")
    return path


if __name__ == "__main__":
    main()
