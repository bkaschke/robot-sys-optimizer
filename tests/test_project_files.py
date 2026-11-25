"""v14 #17-18: numbered project-file versions with migrations, and the plans / compared setups /
work state in state.json beside project.json (inputs only)."""

import json
from pathlib import Path

import pytest

from core import schema
from core.migrate import SCHEMA_VERSION, NewerVersionError

REPO = Path(__file__).resolve().parents[1]
RAIL = REPO / "examples" / "rail_long_part" / "project.json"


def test_version_1_files_load_and_save_as_the_current_version(tmp_path):
    raw = json.loads(RAIL.read_text(encoding="utf-8"))
    assert raw["version"] == 1  # the shipped examples are version-1 files
    p = schema.load_project(RAIL)
    assert p.version == SCHEMA_VERSION == 2
    out = tmp_path / "project.json"
    schema.save_project(p, out)
    inputs = json.loads(out.read_text(encoding="utf-8"))
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert inputs["version"] == 2 and not {"results", "work", "compared"} & set(inputs)
    assert {"results", "work", "compared", "inputs"} <= set(state)
    again = schema.load_project(out)
    assert again == p and not schema.LOAD_NOTES


def test_newer_file_says_so(tmp_path):
    f = tmp_path / "project.json"
    f.write_text(json.dumps({"version": SCHEMA_VERSION + 1}), encoding="utf-8")
    with pytest.raises(NewerVersionError, match="newer version"):
        schema.load_project(f)


def test_state_saved_for_other_inputs_is_noted(tmp_path):
    p = schema.load_project(RAIL)
    out = tmp_path / "project.json"
    schema.save_project(p, out)
    inputs = json.loads(out.read_text(encoding="utf-8"))
    inputs["optimizer"]["max_stations"] = 7  # edited by hand after the save
    out.write_text(json.dumps(inputs), encoding="utf-8")
    q = schema.load_project(out)
    assert q.results == p.results  # the plans still load
    assert schema.LOAD_NOTES and "other inputs" in schema.LOAD_NOTES[0]


def test_autosave_sees_no_change_right_after_a_save(tmp_path):
    import viser

    from app import build_app
    from tests.helpers import free_port

    server = viser.ViserServer(host="127.0.0.1", port=free_port(), verbose=False)
    try:
        st = build_app(server)
        project = st["project"]
        assert project.load_example("rail_long_part")
        project.save_now(tmp_path / "copy")
        assert (tmp_path / "copy" / "state.json").is_file()
        assert project.autosave_tick(force=True) is False  # nothing changed since the save
    finally:
        server.stop()


def test_a_crashed_write_never_leaves_inputs_without_their_state(tmp_path, monkeypatch):
    p = schema.load_project(RAIL)
    out = tmp_path / "project.json"
    from core import project_state

    def broken(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(project_state, "write_state", broken)
    with pytest.raises(OSError):
        schema.save_project(p, out)
    assert not out.exists()  # the state is written first
