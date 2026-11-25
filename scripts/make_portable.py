"""Build a portable zip for a PC without conda or internet access.

    python scripts/make_portable.py [--prefix ENV_FOLDER] [--out dist]

The zip holds the committed repo files (``git archive HEAD``) plus the conda environment packed
with conda-pack under ``env/``, and the reachability maps already built on this PC
(``cache/reachability/*.npz``; keyed by robot + tool geometry, so the target PC reuses them).
On the target PC: unzip anywhere writable and double-click
``Start Robot Optimizer.bat``. The first start runs ``conda-unpack`` once to fix the paths
inside the environment; nothing is installed and no admin rights or network are needed.

Needs conda-pack in the Miniforge base env (``conda install -n base -c conda-forge conda-pack``).
Uncommitted changes are NOT included: commit first.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOP = "robot-sys-optimizer"
START = """@echo off
rem Portable Robot Cell Optimizer: starts the app with the bundled Python in env\\.
rem Options are passed on, e.g. "Start Robot Optimizer.bat" --dark --port 8090
call "%~dp0scripts\\run_app.bat" %*
pause
"""


def find_conda_pack() -> str:
    for c in (
        os.environ.get("CONDA_PACK"),
        shutil.which("conda-pack"),
        str(Path.home() / "miniforge3" / "Scripts" / "conda-pack.exe"),
    ):
        if c and Path(c).exists():
            return c
    sys.exit("conda-pack not found: conda install -n base -c conda-forge conda-pack (or set CONDA_PACK)")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


# v14 #15: files of the env the app never uses at run time (headers, import libraries, build
# metadata, the test and lint tools, packages' own test folders); left out of the zip
DEV_DIRS = (
    "Library/include/",
    "include/",
    "Library/lib/cmake/",
    "Library/lib/pkgconfig/",
    "Library/share/doc/",
    "Library/share/man/",
    "Lib/site-packages/pytest/",
    "Lib/site-packages/_pytest/",
    "Lib/site-packages/ruff/",
)
DEV_FILES = ("Library/bin/ruff.exe", "Scripts/ruff.exe", "Scripts/pytest.exe", "Scripts/py.test.exe")
KEEP_TESTS = ("numpy/testing/",)  # imported at run time by numpy / scipy


def runtime_only(name: str) -> bool:
    """True for an env file the portable app needs (``name``: its path inside the env)."""
    n = name.replace("\\", "/")
    if n.startswith(DEV_DIRS) or n in DEV_FILES:
        return False
    low = n.lower()
    if low.endswith((".lib", ".a")) and (low.startswith(("library/lib/", "libs/"))):
        return False  # static / import libraries: only for building extensions
    if "/site-packages/" in n and "/tests/" in n and not any(k in n for k in KEEP_TESTS):
        return False
    return True


UNPACK_SCRIPT = "Scripts/conda-unpack-script.py"
_RECORD = re.compile(r"^\('(?P<path>(?:[^'\\]|\\.)+)', '.*', '(?:text|binary)'\),\s*$")


def without_left_out(script: str, keep) -> str:
    """conda-unpack's script without the prefix records of files left out of the zip (it stops
    at the first missing file, so the files after it were not fixed: found 2026-11-24)."""
    out = []
    for line in script.splitlines(keepends=True):
        m = _RECORD.match(line)
        if m and not keep(m.group("path").replace("\\\\", "/")):
            continue
        out.append(line)
    return "".join(out)


def copy_entries(
    src: zipfile.ZipFile, dst: zipfile.ZipFile, prefix: str, keep=lambda name: True
) -> tuple[int, int]:
    n = skipped = 0
    for info in src.infolist():
        if info.is_dir():
            continue
        if not keep(info.filename):
            skipped += info.file_size
            continue
        if info.filename.replace("\\", "/") == UNPACK_SCRIPT:
            text = without_left_out(src.read(info).decode("utf-8"), keep)
            out = zipfile.ZipInfo(prefix + info.filename, date_time=info.date_time)
            out.external_attr = info.external_attr
            out.compress_type = zipfile.ZIP_DEFLATED
            dst.writestr(out, text.encode("utf-8"))
            n += 1
            continue
        out = zipfile.ZipInfo(prefix + info.filename, date_time=info.date_time)
        out.external_attr = info.external_attr
        out.compress_type = zipfile.ZIP_DEFLATED
        with src.open(info) as fi, dst.open(out, "w", force_zip64=True) as fo:
            shutil.copyfileobj(fi, fo, 1 << 20)
        n += 1
    return n, skipped


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--prefix", default=sys.prefix, help="conda env folder to pack (default: the running one)"
    )
    ap.add_argument("--out", type=Path, default=ROOT / "dist", help="output folder (default dist/)")
    ap.add_argument(
        "--no-maps", dest="maps", action="store_false", help="leave out the cached reachability maps (cache/)"
    )
    ap.add_argument(  # v14 #15
        "--full", dest="slim", action="store_false", help="keep the development files (headers, pytest, ruff)"
    )
    a = ap.parse_args(argv)

    if git("status", "--porcelain", "--untracked-files=no"):
        print("WARNING: uncommitted changes are not included (the bundle uses the last commit).")
    sha = git("rev-parse", "--short", "HEAD")
    a.out.mkdir(parents=True, exist_ok=True)
    final = a.out / f"{TOP}-portable-{sha}.zip"

    with tempfile.TemporaryDirectory() as tmp:
        env_zip, repo_zip = Path(tmp) / "env.zip", Path(tmp) / "repo.zip"
        print(f"Packing conda env {a.prefix} (a few minutes)...", flush=True)
        subprocess.run(
            [find_conda_pack(), "-p", a.prefix, "-o", str(env_zip), "--format", "zip", "--quiet"], check=True
        )
        subprocess.run(["git", "archive", "--format=zip", "-o", str(repo_zip), "HEAD"], cwd=ROOT, check=True)
        print(f"Writing {final} ...", flush=True)
        tmp_final = final.with_suffix(".part")
        with zipfile.ZipFile(tmp_final, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as z:
            with zipfile.ZipFile(repo_zip) as r:
                n_repo, _ = copy_entries(r, z, f"{TOP}/")
            with zipfile.ZipFile(env_zip) as e:
                n_env, skipped = copy_entries(
                    e, z, f"{TOP}/env/", runtime_only if a.slim else (lambda _: True)
                )
            z.writestr(f"{TOP}/Start Robot Optimizer.bat", START.replace("\n", "\r\n"))
            maps = sorted((ROOT / "cache" / "reachability").glob("*.npz")) if a.maps else []
            for m in maps:  # prebuilt reachability maps: no ~1 min build on the target PC
                z.write(m, f"{TOP}/cache/reachability/{m.name}")
        tmp_final.replace(final)
    print(
        f"Done: {final} ({final.stat().st_size / 2**20:.0f} MB; {n_repo} repo files, {n_env} env files, "
        f"{len(maps)} reachability maps; {skipped / 2**20:.0f} MB of development files left out)"
    )
    return final


if __name__ == "__main__":
    main()
