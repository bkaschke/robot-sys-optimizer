"""v14 #6: the stop's main configuration does not depend on the process's hash seed."""

import os
import subprocess
import sys
from pathlib import Path

from opt.zoning import major_config

REPO = Path(__file__).resolve().parents[1]
CODE = "from opt.zoning import major_config; print(major_config(['RDF', 'LUN', 'RUF', 'LUN', 'RDF', 'RUF']))"


def test_ties_are_sorted_and_hash_seed_free():
    assert major_config(["b", "a", "b", "a"]) == "a"
    assert major_config(["x", "y", "y"]) == "y"
    seen = set()
    for seed in ("0", "1", "2", "3"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        out = subprocess.run(
            [sys.executable, "-c", CODE], cwd=REPO, env=env, capture_output=True, text=True, check=True
        )
        seen.add(out.stdout.strip())
    assert seen == {"LUN"}
