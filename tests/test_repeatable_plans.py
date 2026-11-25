"""v14 #9: the same project planned twice, each in a fresh process (other hash seed), gives the
same plans; every plan says how its set cover ended and which inputs it was made from."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = r"""
import hashlib, os, sys, tempfile
sys.path.insert(0, {repo!r})
os.environ["RSO_WORKSPACE"] = tempfile.mkdtemp()
import viser
from app import build_app
from ui.staleness import STEP_COMPONENTS, confirm_step
server = viser.ViserServer(host="127.0.0.1", port={port}, verbose=False)
app = build_app(server)
assert app["project"].load_example({name!r})
for step in STEP_COMPONENTS:
    confirm_step(app["session"], step)
app["stations"].start(block=True)
for r in app["session"].results:
    st = ";".join(f"{{x:.9f}}" for s in r.stations for x in s.xyz)
    print("PLAN", r.label, f"{{r.cost:.9f}}", st, sorted(r.unreached), sorted(r.assignment.items()))
    print("PROV", r.provenance.get("cover"), r.provenance.get("setup"))
server.stop()
"""


def _plan(name: str, port: int, hash_seed: str) -> list[str]:
    env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONUTF8": "1"}
    code = SCRIPT.format(repo=str(REPO), port=port, name=name)
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, timeout=900
    )
    assert out.returncode == 0, out.stderr[-2000:]
    return [ln for ln in out.stdout.splitlines() if ln.startswith(("PLAN", "PROV"))]


@pytest.mark.slow
def test_rail_plans_are_repeatable():
    a = _plan("rail_long_part", 8993, "1")
    b = _plan("rail_long_part", 8994, "2")
    assert a and a == b
    provs = [ln for ln in a if ln.startswith("PROV")]
    assert all(p.split()[1] != "None" and p.split()[-1] != "None" for p in provs)
