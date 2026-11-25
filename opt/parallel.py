"""Parallel exact checks (v8 T2).

A ``CheckPool`` is a process pool whose workers each build their own ``FeasibilityChecker``
once from a picklable ``CheckerSpec`` (Pinocchio / Coal objects don't pickle). The planner
code stays serial: before a loop of checks it calls ``prefetch(checker, calls)``, which runs
the calls the plan's ``CheckMemo`` doesn't have yet in the pool and stores them in the memo;
the serial loop then reads them from the memo. Results are identical to the serial path
(same inputs, same deterministic checker).

``calls`` are ``(T_world_base, kind, pid, p, n, group, max_poses, clearance)`` with kind
"point" (``check_point``) or "configs" (``check_point_configs``; clearance ignored), and an
optional 9th entry, the part pose for that call (tolerance samples, ``opt.tolerance``).

Workers are kept between runs (v10 #7): one process pool (``_executor``, per worker count) lives
as long as the process that made it, and a ``CheckPool`` is a light handle for one setup. Its spec
is pickled once to a file; each task carries the setup's key and that file, and a worker whose
current setup has another key re-targets (loads the spec, builds that checker) before it runs the
calls. Compare (one setup per robot) and Gantry placement (one per frame) therefore start the
processes once instead of once per robot / frame (a Windows spawn is ~3 s per worker). Workers end
themselves when the process that made the pool ends (watchdog on the parent).
"""

from __future__ import annotations

import atexit
import hashlib
import multiprocessing as mp
import os
import pickle
import shutil
import tempfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MIN_CALLS = 24  # fewer calls than this: not worth the round trip
CHUNK = 8  # calls per task


def default_workers() -> int:
    """Default pool size: CPU count - 1, at most 4 (each worker holds a robot + scene)."""
    return max(1, min(4, (os.cpu_count() or 2) - 1))


@dataclass
class CheckerSpec:
    """Everything a worker needs to build the planner's checker."""

    robot_spec: object  # core.robot.RobotSpec
    tool: object  # core.tool.ToolModel
    mesh: object  # trimesh.Trimesh (part)
    T_world_base: np.ndarray
    T_world_part: np.ndarray
    base_bodies: list = field(default_factory=list)
    world_bodies: list = field(default_factory=list)
    obstacles: list = field(default_factory=list)
    collision: object = None  # v12 #10: the parent's core.collision_config.CollisionConfig
    check: object = None  # v14 #5: core.feasibility.CheckSettings (clearance -> scene margins)

    def build(self):
        from core.collision import CollisionScene, Margins
        from core.feasibility import CheckSettings, FeasibilityChecker
        from core.ik import make_ik
        from core.robot import Robot

        robot = Robot(self.robot_spec)
        check = self.check or CheckSettings()
        scene = CollisionScene(
            robot,
            self.tool,
            self.mesh,
            self.T_world_base,
            self.T_world_part,
            Margins(clearance=check.clearance),
            base_bodies=self.base_bodies,
            world_bodies=self.world_bodies,
            obstacles=self.obstacles,
            config=self.collision,
        )
        return FeasibilityChecker(
            robot, make_ik(robot), self.tool, scene, self.T_world_base, self.T_world_part, check
        )

    def __setattr__(self, name, value):  # v14 #12: a changed field gives a new key
        if name != "_key":
            object.__setattr__(self, "_key", None)
        object.__setattr__(self, name, value)

    def key(self) -> str:
        """Hash of the setup, computed once (v14 #12: every ``pool_for`` pickled and hashed the
        whole spec, part mesh included)."""
        k = getattr(self, "_key", None)
        if k is None:
            k = hashlib.sha1(pickle.dumps(self, protocol=5)).hexdigest()
            object.__setattr__(self, "_key", k)
        return k

    def __getstate__(self):  # the cached key is not part of the setup
        d = dict(self.__dict__)
        d.pop("_key", None)
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)
        object.__setattr__(self, "_key", None)


_CHECKER = None  # in a pool worker: the checker of the current setup
_KEY = None  # its key


def _watch_parent() -> None:  # pragma: no cover - runs in pool workers
    parent = mp.parent_process()
    if parent is not None:
        parent.join()
        os._exit(0)


def _init() -> None:  # pragma: no cover - runs in pool workers
    threading.Thread(target=_watch_parent, daemon=True).start()
    import core.collision  # noqa: F401  (warm imports: the first re-target is faster)
    import core.feasibility  # noqa: F401


def _target(key: str, path: str):  # pragma: no cover - runs in pool workers
    """This worker's checker for setup ``key`` (built from the spec file when it changed)."""
    global _CHECKER, _KEY
    if key != _KEY:
        with open(path, "rb") as f:
            spec = pickle.load(f)
        _CHECKER, _KEY = None, None  # the old setup's robot / scene go first (memory)
        _CHECKER, _KEY = spec.build(), key
    return _CHECKER


def _run(key: str, path: str, settings, calls: list) -> list:  # pragma: no cover - in pool workers
    from opt.tolerance import set_part

    c = _target(key, path)
    c.settings = settings
    T_part0 = getattr(c, "_T_part0", None)
    if T_part0 is None:
        T_part0 = c._T_part0 = c.T_world_part.copy()
    out = []
    for call in calls:  # an optional 9th entry moves the part (v8 T5 tolerance samples)
        T, kind, pid, p, n, group, max_poses, clearance = call[:8]
        set_part(c, call[8] if len(call) > 8 and call[8] is not None else T_part0)
        c.set_base(T)
        if kind == "point":
            out.append(c._check_point(pid, p, n, group, max_poses, clearance))
        else:
            out.append(c._check_point_configs(pid, p, n, group, max_poses))
    return out


def _noop() -> None:  # pragma: no cover - runs in pool workers
    return None


def warm(workers: int) -> None:
    """Start the pool's processes in the background (a spawn blocks ~3 s per worker): the caller
    goes on with work that needs no pool (set cover, frame scoring) meanwhile."""
    if workers > 1:
        threading.Thread(target=lambda: _executor(workers).submit(_noop), daemon=True).start()


_EXECUTORS: dict[int, ProcessPoolExecutor] = {}
_LOCK = threading.Lock()
SPEC_DIR = Path(tempfile.gettempdir()) / f"rso_check_specs_{os.getpid()}"


def _executor(workers: int) -> ProcessPoolExecutor:
    """The persistent process pool with ``workers`` processes (one at a time: each worker holds a
    robot + scene). A pool that broke (a worker died) is replaced."""
    with _LOCK:
        ex = _EXECUTORS.get(workers)
        if ex is not None and not getattr(ex, "_broken", False):
            return ex
        for old in _EXECUTORS.values():
            old.shutdown(wait=False, cancel_futures=True)
        _EXECUTORS.clear()
        ex = _EXECUTORS[workers] = ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context("spawn"), initializer=_init
        )
        return ex


class CheckPool:
    """The check pool for one setup (a handle on the shared processes, see the module docstring)."""

    def __init__(self, spec: CheckerSpec, workers: int):
        self.workers = int(workers)
        self.key = spec.key()
        if not SPEC_DIR.exists():
            _clean_old_spec_dirs()
        SPEC_DIR.mkdir(parents=True, exist_ok=True)
        self.path = str(SPEC_DIR / f"{self.key}.pkl")
        if not os.path.exists(self.path):
            tmp = f"{self.path}.{threading.get_ident()}.tmp"
            with open(tmp, "wb") as f:
                pickle.dump(spec, f, protocol=5)
            os.replace(tmp, self.path)
        self._ex = _executor(self.workers)

    def run(self, settings, calls: list, cancelled=None) -> list:
        """Results of ``calls`` in order (``cancelled`` is polled between chunks)."""
        if getattr(self._ex, "_broken", False):
            self._ex = _executor(self.workers)
        chunks = [calls[i : i + CHUNK] for i in range(0, len(calls), CHUNK)]
        futs = [self._ex.submit(_run, self.key, self.path, settings, ch) for ch in chunks]
        out = []
        for f in futs:
            if cancelled is not None and cancelled():
                for g in futs:
                    g.cancel()
                from core.feasibility import CancelledError

                raise CancelledError()
            out += f.result()
        return out

    def shutdown(self) -> None:
        """Forget this setup (the processes stay for the next one: ``shutdown_all`` ends them)."""
        try:
            os.remove(self.path)
        except OSError:
            pass


_POOLS: dict[str, CheckPool] = {}  # newest last
_POOLS_LOCK = threading.Lock()  # v14 #12: two jobs (e.g. a plan and a compare) may ask at once
KEEP_SPECS = 4  # spec files kept: a job still running on an older setup must find its file


def pool_for(spec: CheckerSpec, workers: int) -> CheckPool | None:
    """The pool for this setup (re-targets the shared workers), or None for ``workers <= 1``.
    v14 #12: switching setups no longer deletes the previous setup's spec file (a worker of a
    job still running on it hit FileNotFoundError); the oldest files go beyond ``KEEP_SPECS``."""
    if workers <= 1:
        return None
    key = spec.key()
    with _POOLS_LOCK:
        p = _POOLS.get(key)
        if p is not None and p.workers == workers and os.path.exists(p.path):
            _POOLS[key] = _POOLS.pop(key)  # most recently used last
            return p
        p = CheckPool(spec, workers)
        _POOLS.pop(key, None)
        _POOLS[key] = p
        while len(_POOLS) > KEEP_SPECS:
            _POOLS.pop(next(iter(_POOLS))).shutdown()
    warm(workers)  # v10 #7: the processes start while the planner's first steps run
    return p


def shutdown_all() -> None:
    with _POOLS_LOCK:
        for p in _POOLS.values():
            p.shutdown()
        _POOLS.clear()
    with _LOCK:
        for ex in _EXECUTORS.values():
            ex.shutdown(wait=False, cancel_futures=True)
        _EXECUTORS.clear()
    shutil.rmtree(SPEC_DIR, ignore_errors=True)


def _clean_old_spec_dirs(max_age_s: float = 86400.0) -> None:
    """Spec folders of processes that ended without ``shutdown_all`` (a crash), a day old."""
    now = time.time()
    for d in Path(tempfile.gettempdir()).glob("rso_check_specs_*"):
        try:
            if d != SPEC_DIR and now - d.stat().st_mtime > max_age_s:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass


atexit.register(shutdown_all)


def prefetch(checker, calls: list) -> None:
    """Fill the checker's memo with ``calls`` computed in its pool (no-op without a pool or
    a memo, or for a handful of calls)."""
    pool, memo = getattr(checker, "pool", None), checker.memo
    if pool is None or memo is None or len(calls) < MIN_CALLS:
        return
    todo, keys, seen = [], [], set()
    for c in calls:
        T, kind, pid, _p, _n, _g, max_poses, clearance = c
        call = ("point", pid, max_poses, clearance) if kind == "point" else ("configs", pid, max_poses)
        k = (memo.key(T), *call)
        if k in memo.data or k in seen:
            continue
        seen.add(k)
        todo.append(c)
        keys.append(k)
    if len(todo) < MIN_CALLS:
        return
    for k, r in zip(keys, pool.run(checker.settings, todo, checker.cancelled), strict=True):
        memo.data[k] = r
