# V14 plan: correctness, reproducibility, one evaluation path, and a Qt/VTK prototype

Branch `v14` (local, from v13 at 7e35dff). Source: the code review of 2026-11-22 (three read-only
reviewers over `core/`, `opt/`, `ui/` + tests + tooling; the main claims were checked against the
code before this plan was written). Commit locally, one commit per task; no push, merge or release
unless the user asks.

## User decisions

- 2026-11-23: add a **PySide6 + pyvistaqt prototype** (Phase G) to decide whether the GUI moves off
  the browser. It is measured against Viser on the user's PC before anything in `ui/` is rewritten.
- Still open (asked 2026-11-22, not answered yet; ask before the phase that needs them):
  1. Phase order A -> G as written, or reordered?
  2. `--host` default `0.0.0.0` -> `127.0.0.1` (task 7)? Recommended unless the app is used from
     another PC.
  3. Phase E changes the project file format (with migration of old files). OK?
  4. Where the prototype's packages go: a separate conda env `rso-qt` (recommended: `rso` and
     `environment.yml` stay untouched) or added to `rso`.

## Phase A: correctness (bugs confirmed in the code)

1. **Load / new study / new cell during a run.** `ui/session.py:419`, `ui/project_panel.py:230,252`
   swap the session in place (`__dict__.update`) with no check for running jobs; the planner thread
   then writes the old run's results into the new project. Also `project_panel.py:248` swallows a
   failed save before *New cell*.
   - *Plan:* a session generation counter bumped on every swap; every job carries the generation it
     started on and `on_msg` / `_show` drop messages from an older one. Load / new asks to cancel the
     running jobs first (stations, tool optimizer, paths, compare, frame, edge, tolerance, batch).
     A failed save before *New* is shown, and the user chooses to continue or stop.
   - *Done when:* tests start a plan and a tool optimization, load another project mid-run, and the
     new project has none of the old results; a save failure before *New cell* shows a message.
2. **Double start.** `ui/stations.py:190` checks `_thread.is_alive()` but sets `_thread` at `:374`
   after the payload dump; same in `ui/tool_opt.py:216/312`. *Plan:* claim a `starting` flag under
   the lock at the top of `start()`. *Done when:* two concurrent `start()` calls start one job.
3. **Numeric IK is unseeded** (`core/ik/numeric.py:79`): plans for URDF robots differ run to run.
   *Plan:* derive the rng from a hash of the pose (and the plan seed, task 9). *Done when:* the same
   numeric-IK project planned twice gives identical results.
4. **Self-collision pairs disabled from the neutral pose only** (`core/collision.py:373`).
   *Plan:* disable only pairs that are adjacent in the URDF tree or that collide at every one of N
   sampled poses (an allowed-collision matrix cached per robot); `robot_self` keeps its clearance.
   *Done when:* a test robot folded at q=0 still detects a non-adjacent self collision; plan
   results on the examples are unchanged or differences explained.
5. **Tool optimizer ignores the user's check settings** (`opt/tool_eval.py:82` builds
   `CheckSettings()` and a scene without `Margins`). *Plan:* pass the user's settings, margins and
   the check pool through `_Evaluator`. *Done when:* a test with a 20 mm clearance gives a tool that
   passes the station planner's check with the same settings.
6. **Zoning tie order and plans keyed by station count.** `opt/zoning.py:82`
   (`max(set(labels), key=labels.count)`) depends on hash order; `opt/placement.py:364` keys plans
   by `len(stations)` so a later plan replaces an earlier one. *Plan:* `Counter` with a sorted
   tie-break; key by plan id and keep the best by `rank`; uncovered targets get station -1, not 0
   (`placement.py:233`). *Done when:* zoning is identical under two `PYTHONHASHSEED` values.
7. **Network exposure.** `app.py:524` defaults `--host` to `0.0.0.0` with no login. *Plan (pending
   decision 2):* default `127.0.0.1`, `--host 0.0.0.0` opt-in, with a log line saying so.
8. **Silent geometry fallbacks.** `core/collision_config.py:126`, `core/collision.py:56`,
   `core/carrier.py:276`, `core/tool.py:60` replace a broken collision mesh with the visual one (or
   nothing) without a word. *Plan:* a warning in the log and on the result's provenance.

## Phase B: reproducibility

9. One plan seed in the job spec, split per stage (`numpy.random.SeedSequence`); CP-SAT with a fixed
   seed and 1 worker for the final solve (`opt/set_cover.py:19`); every result records setup hash,
   seed and solver status (optimal / feasible).
10. Reach-map cache key gets the IK solver name and a code version derived from the IK and
    reachability sources; temp files get unique names (`opt/reachability.py:157-193`) so batch part
    processes building the same map cannot collide.
    - *Done when (9-10):* each example planned twice in fresh processes gives byte-identical results.

## Phase C: one evaluation path

11. One `evaluate_plan()` used by the station planner, the tool optimizer (`cost_at_stations`
    today, without standoff, carrier travel and areas) and the Pareto / robust finishers. Fixes the
    two-cost comparison in `opt/tool_alternate.py:36`.
12. A frozen `Setup` (robot, tool, part, check settings, collision config, weights, seed) that
    builds the checker and the worker pool and hashes once (`opt/parallel.py` re-pickles the mesh
    per call; `_POOLS` gets a lock).
13. CMA-ES behind the same ask/tell interface as TPE / GP (`opt/methods.make_search`); one driver
    replaces the four loops in `refine.py`, `tool_geometry._shape_search`, `tool_pose.py`,
    `robust.py`.
    - *Done when:* example results within the stated tolerance of v13 (or better), measurements in
      Status.

## Phase D: tests and tooling

14. Tests renamed and grouped by feature (not `test_vN_*`); one session-scoped app on a free port
    for GUI tests instead of ~98 app builds with hand-picked ports (8772 is used twice); slow tests
    moved to small scenes where the assertion allows. *Done when:* fast suite time stated before /
    after.
15. Lock file (conda-lock) for `rso`; a slim runtime env for the portable zip (no pytest, ruff,
    docs tooling); zip size stated.
16. `scripts/profile_plan.py` appends to `docs/perf_history.csv` for every example; run at the end
    of each round.

## Phase E: project file (pending decision 3)

17. Real versioned migrations (`SCHEMA_VERSION` has been 1 for 13 rounds; `REMOVED_FIELDS` and
    `carrier.migrate` become numbered migrations run before validation).
18. Derived data (results, compared, work, per-robot joint solutions) moves to a separate file
    stamped with the input hash; `project.json` holds inputs only.
19. Discriminated unions for the tool extension (legacy / pose / bent2) and the base (static /
    carrier), so invalid combinations cannot be saved.

## Phase F: speed (measure first, keep only what measures better)

20. Exact checks: all candidate branches of one pose in one collision call with geometries placed
    once (88 % of plan time is collision checks).
21. `ReachMap.lookup` chunked by rows (~50k) instead of 1024 bases x all targets (~2.5 GB at 500
    targets); optionally a cone-dilated map so a lookup is 4 scalar fetches.
22. Tool shape search reuses one collision scene and swaps the tool geometry only; memo + pool on.

## Phase G: PySide6 + pyvistaqt prototype (user, 2026-11-23)

Goal: decide with measurements on the user's PC whether the GUI should move from Viser (browser)
to a native Qt window with a VTK 3D view. The prototype is throwaway: it lives in `proto/qt_viewer/`,
is not imported by `app.py`, `core/` or `opt/`, and is excluded from the test suite and the
portable zip.

23. **Environment.** Per decision 4: preferably a separate conda env `rso-qt` = `rso` + `pyside6`,
    `pyvista`, `pyvistaqt` from conda-forge (OpenBLAS kept). Record versions and install size.
24. **Prototype window** (`proto/qt_viewer/app.py`, one module per concern, each < 500 lines):
    - main window with a dock panel and a 3D view (pyvistaqt `QtInteractor`);
    - loads an existing project (`core.schema`) with the UR20 from the registry and the part mesh;
      the user's own part mesh if they supply one (the open question since M4);
    - **face picking**: click a face -> highlight it and region-grow with `core.mesh_select`;
      **box select** of faces; hover highlight; right-click context menu (things viser cannot do);
    - **one gizmo**: move the robot base with a VTK transform widget;
    - **path playback**: play a planned path of the project (joint solutions from the saved plan)
      with a slider and play button;
    - a planner run in a worker (`QThread` or the existing worker process) with progress via
      signals, to show the single-thread state flow.
25. **Same scenario in Viser** with the current app, as the baseline.
26. **Measurements** (written to the Status table): window open to robot + part shown (s); frame
    rate while orbiting and during playback; picking: does a click land on the intended face on
    the real mesh, and box select time on ~100k faces; memory use; gizmo usability (user's
    judgement); env / zip size delta.
27. **Decision write-up** (in this file): stay on Viser, go hybrid (Qt shell + embedded Viser view,
    then panels to Qt one by one), or go full Qt/VTK; with the cost in modules to rewrite. The user
    decides; nothing in `ui/` changes in v14 because of the prototype.
    - *Done when:* the user has run the prototype and the Viser baseline on their PC and the
      measurements are recorded.

## Order and checkpoints

A (1-8) -> B (9-10) -> **stop for the user** -> C (11-13) -> D (14-16) -> E (17-19, needs decision
3) -> F (20-22). G (23-27) is independent of A-F and can run before or beside them; it needs
decision 4 first and the user's hands for task 26.

Fast suite in foreground chunks (`scripts/test_batches.py --fast`); full fast suite at the end of
each phase.

## Status

| Task | State | Commit | Notes |
|---|---|---|---|
| 1-27 | planned | | |
