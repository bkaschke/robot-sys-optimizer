"""Project file versions and their migrations (v14 #17).

``SCHEMA_VERSION`` was 1 for thirteen rounds: fields were only ever added, or dropped through
``REMOVED_FIELDS``, and a file from a newer version failed with "unsupported version". Now each
change of the file format gets a number and a function that turns the previous version's data
into the next one's; ``migrate`` runs them in order on the raw JSON before validation, so a file
of any older version opens, and a file of a newer version says so.

Versions:
  1  everything in project.json (up to v13).
  2  (v14 #18) results, compared setups and the work state are kept in ``state.json`` next to
     ``project.json`` (core.project_state); project.json holds the inputs only. Version-1 data
     with those sections inline still loads (they move to state.json on the next save).
"""

from __future__ import annotations

from collections.abc import Callable

SCHEMA_VERSION = 2


class NewerVersionError(ValueError):
    """The file was written by a newer version of the program."""


def _v1_to_v2(d: dict) -> dict:
    # nothing to rewrite: version 2 only moves derived sections to state.json, and inline
    # sections are still accepted (core.project_state.merge)
    return d


MIGRATIONS: dict[int, Callable[[dict], dict]] = {1: _v1_to_v2}  # from version -> next version


def migrate(data: dict) -> dict:
    """``data`` (a project file's JSON object) brought to ``SCHEMA_VERSION``."""
    if not isinstance(data, dict):
        return data
    v = int(data.get("version", 1))
    if v > SCHEMA_VERSION:
        raise NewerVersionError(
            f"this project was saved by a newer version of the program (file version {v}, this "
            f"program reads up to {SCHEMA_VERSION}): update the program to open it"
        )
    while v < SCHEMA_VERSION:
        data = MIGRATIONS[v](dict(data))
        v += 1
        data["version"] = v
    return data
