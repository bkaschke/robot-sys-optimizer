"""Shared test helpers."""

import socket

from ui.staleness import STEP_COMPONENTS, confirm_step


def free_port() -> int:
    """A TCP port nobody listens on now (v14 #14: tests took hand-picked ports, and two files
    shared 8772)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def confirm_all(target) -> None:
    """Confirm setup steps 1-4 (the optimizers refuse to run before that, v7 round 2 T5).
    ``target`` is a Session or anything with one as ``.s`` (a panel)."""
    s = getattr(target, "s", target)
    for step in STEP_COMPONENTS:
        confirm_step(s, step)
