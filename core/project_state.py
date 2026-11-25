"""Inputs and derived data in separate files (v14 #18, file version 2).

``project.json`` holds what the user set up (robot, base, tool, part, targets, optimizer
settings, stay-out zones). What the program computed or the GUI remembered lives in
``state.json`` beside it: the plans (``results``), the compared setups (``compared``) and the work
state (``work``: joint pose, selection, panel settings). The state file carries a hash of the
inputs it was saved with (``inputs``), so a project.json edited by hand or swapped shows as such.

``core.schema.load_project`` / ``save_project`` split and merge, so callers still see one
``Project``. Version-1 files with those sections inline load as before.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path

STATE = "state.json"
DERIVED = ("results", "compared", "work")


def inputs_hash(inputs: dict) -> str:
    return hashlib.sha1(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:12]


def split(data: dict) -> tuple[dict, dict]:
    """(inputs, state) of a project's JSON data."""
    inputs = {k: v for k, v in data.items() if k not in DERIVED}
    state = {k: data[k] for k in DERIVED if k in data}
    state = {"version": data.get("version"), "inputs": inputs_hash(inputs), **state}
    return inputs, state


def state_path(project_path: Path) -> Path:
    """state.json beside a project file (also beside a ``project.json.tmp`` being written)."""
    return Path(project_path).parent / STATE


def write_state(state: dict, project_path: Path) -> None:
    path = state_path(project_path)
    tmp = path.with_name(f"{STATE}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def merge(data: dict, project_path: Path) -> tuple[dict, str | None]:
    """``data`` with the derived sections of the state.json beside ``project_path`` (they win
    over inline ones of a version-1 file). Returns the data and a note when the state was saved
    for other inputs (None otherwise)."""
    path = state_path(project_path)
    if not path.is_file():
        return data, None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return data, f"{STATE} could not be read: the plans of this project are not loaded"
    out = dict(data)
    for k in DERIVED:
        if k in state:
            out[k] = state[k]
    inputs = {k: v for k, v in data.items() if k not in DERIVED}
    note = None
    if state.get("inputs") and state["inputs"] != inputs_hash(inputs):
        note = f"{STATE} was saved with other inputs (project.json changed since): check the plans"
    return out, note
