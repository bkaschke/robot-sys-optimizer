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

All on branch `v14` (local, not pushed). Decisions 1-4 answered 2026-11-24 (order as written;
`--host` 127.0.0.1; the project-file change; "whatever is fastest" for the prototype's env = a
venv `rso-qt-venv` on top of `rso`). The user asked for every task without stopping, so the stop
after Phase B was skipped. Full fast suite at the end of A-C: 629 passed (946 s); after D-F: 634
passed + 1 test whose expectation predated the contour fix (fixed, 061fb7d), 996 s.

| Task | State | Commit | Notes |
|---|---|---|---|
| 1-2 | done | 9ab805f | `ui/job_guard.py`: one start at a time; load / new study / new cell stop the session's jobs first; `Session.generation` drops late results; *New* refuses when the current project cannot be saved. |
| 3 | done | c1ec23a, 8e229fb | numeric IK seeded from the pose: repeatable; one kinematics pass per iteration: 168 -> 130 ms per solve (UR20, 20 poses). |
| 4 | done | 24ccb98 | self pairs disabled only when touching at q=0 AND in >= 90 % of 64 random poses. None of the 10 library robots has such a pair (checked): their plans are unchanged. |
| 5 | done | 0aa2983 | **Both** planners used the default 5 deg / 10 mm, not only the tool optimizer: Optimize -> Check's values now reach the check, the station planner, its workers and the tool optimizer. |
| 6 | done | 43e9963 | zoning ties in sorted order; a later plan with as many stops replaces an earlier one only when better; refinement finds each job by its own k. Uncovered targets -> -1 not done: `verify` tries each stop once for them either way. |
| 7 | done | 3f50df0 | `--host` 127.0.0.1 by default; 0.0.0.0 prints a warning. |
| 8 | done | 13988b6 | `core/geom_warnings.py`: unreadable collision meshes logged and in the plan's provenance / Results card. Found: a corrupt part collision STL loaded as an **empty** mesh (trimesh does not raise), so the part never collided; now rejected. |
| 9 | done | e63360c, e0adf23 | CP-SAT seeded; provenance gains `cover` (optimal / feasible at the time limit / greedy) and `setup` (input hash); the card warns when a cover was not proven optimal. Measured: 1 CP-SAT worker 3.5x slower, interleaved search 2.5x slower -> kept 8 workers. Equal-cost covers went to whichever worker finished first (mobile_amr differed 1 run in 3): a last tie-break on candidate index fixed it. rail_long_part / mobile_amr repeat exactly; gantry_overhead's best plan repeats, its 3- and 4-stop alternatives hit the 10 s limit and still vary (flagged). |
| 10 | done | 5ebb150 | reach-map key includes the IK solver and a hash of the map / IK code; per-writer temp files. Existing cached maps rebuild once (~1 min per tool). |
| 11 | done | 9f5b5b0 | `opt/evaluate.py` `plan_cost`: one J for the planner and the tool optimizer (its J left out travel, standoff and areas). Plans unchanged (rail, mobile identical; gantry best identical). |
| 12 | done | 803aa01 | `build_checker` builds through `CheckerSpec`; key computed once; `pool_for` locked, keeps the last 4 spec files, cleans up at exit and after crashes. A frozen `Setup` for every planner input: not done (CheckerSpec covers checker + pool). |
| 13 | done | 83179f8 | `make_search("cmaes", ...)`: CMA-ES behind ask / tell (same proposals, tested point by point); `minimize` drives the station refinement. Shape / pose loops keep their own bookkeeping; robust.py keeps its loop. |
| 14 | done | d71059e, b466955 | 14a: tests take `free_port()` (113 servers; 8772 was used twice). 14b: 105 test files renamed by feature (list below). A shared session-scoped app and smaller slow scenes: not done (a shared app risks state leaking between test files; the suite takes 996 s with 37 batches). |
| 15 | done | 6362426, 75cf20d | `environment.lock.yml` (`scripts/lock_env.py`; CI builds from it). Slim portable zip: 593 MB vs 653 MB (341 MB of headers, import libs, pytest, ruff, test folders left out); **found and fixed**: conda-unpack stopped at the first left-out file, now its record list is filtered; verified: unpack exits 0, the heavy imports load, rail_long_part plans (8.3937, as in the dev env). VTK (264 MB) stays: CadQuery needs it. |
| 16 | done | 8dec2a6 | `profile_plan.py --record --all`; plan times below. |
| 17-18 | done | 5962a7a | `core/migrate.py` (version 2, migrations before validation, "newer version" message); `core/project_state.py`: `project.json` = inputs, `state.json` = plans, compared setups, work state (stamped with the inputs' hash). `load_project` / `save_project` keep their interface. Found: autosave would have re-saved every tick (it compared against project.json only); fixed. **Older program versions (v13 zip) cannot open version-2 projects.** |
| 19 | not done | - | The invalid combinations it targeted are already rejected (`Base._carrier`, `Extension._ranges`); the rest are unused leftovers that existing project files carry. Tagged union types would change 21 + 26 modules that read those fields, with no behaviour change. |
| 20 | measured, dropped | d96b72c (notes) | pairs ordered tool / wrist first: rail 7.4 -> 7.5 s, mobile 12.7 -> 12.7 s, gantry within noise. Most candidate poses are collision-free, so every pair is tested anyway (gantry profile: 185559 `collides` calls = 66 s of 144 s; CP-SAT limits 25 s). |
| 21 | done | d96b72c | lookups in chunks of 16384 points: peak 1188 -> 164 MB on 120k points, same time, identical results. |
| 22 | done | 3f44bbb | tool optimizer's checks in the check processes: 702 -> 403 ms (mobile_amr), 1545 -> 764 ms (gantry_overhead) per shape evaluation, identical costs. Reusing one scene: not done (a build is 38 ms). |
| fix | done | bea7cbc, 061fb7d | **Mobile contour stops were not held to the base's x / y travel ranges** (a hard constraint): the tie-break of task 9 made mobile_amr plan both stops at y = 1.85 with y <= 0.5; v13 passed by chance. `ContourSites.accept` checks them now. |
| 23-26 | done | 5007e23 | prototype `proto/qt_viewer` (run.bat), measurements below; left out of the portable zip. |
| 27 | done | this file | write-up below; the decision is the user's. |

### Plan times (scripts/profile_plan.py --record --all, 2026-11-24)

| example | plan (s) | plans | best cost |
|---|---|---|---|
| rail_long_part | 7.4 | 3 | 8.394 (v13: 8.400, 7.7 s) |
| mobile_amr | 12.8 | 3 | 7.376 |
| floor_xy_rails | 33.1 | 3 | 8.945 |
| gantry_overhead | 126.6 | 3 | 12.738 |
| mobile_lift | 191.5 | 3 | 3.074 |

The rows in `docs/perf_history.csv` say `e554e92+dirty`: the "dirty" file was perf_history.csv
itself, written by the run.

### Prototype (tasks 23-27): Qt / VTK vs Viser on this PC

| | Qt / VTK prototype | Viser app |
|---|---|---|
| start -> scene shown | 7.7 s (rail, mobile), 8.8 s (gantry), robot + part drawn | 10.2-10.4 s until the server has the project loaded; the browser then receives the meshes (not timed here) |
| memory | 500-540 MB at start, 620-630 MB after the measurements | 230 MB server + the browser's own (Edge, not measured) |
| orbit | 640-720 frames/s (each frame rendered) | not measured: headless Edge hung (CDP websocket EOF); compare by eye |
| playback | 140-340 frames/s (stop by stop, joint solutions) | the app's playback, by eye |
| face pick + region grow | 0.8-1.1 ms, hit at the part centre | a browser round trip per click |
| box select, 81920 faces | 59-71 ms (hardware selector) | two-click box mode |
| right click / modifier keys | yes / any | none (Alt+click) / only registered ones |
| a background plan | QThread, results by signals to the GUI thread: no lock | thread pool callbacks + `session_lock.LOCK` + job guard |
| file dialogs | native | upload / download |

Not measured (needs your hands): the part picking on **your own part mesh** (`run.bat <project>
--part-mesh your_part.stl`), how the 3D handle feels next to Viser's, and Viser's frame rate in
a visible window.

**Options** (your call; nothing in `ui/` changed because of the prototype):
1. **Stay on Viser.** Cheapest. The v14 job guard removes the races found; the browser limits
   stay (no right click, registered modifiers, uploads instead of file dialogs).
2. **Hybrid**: a Qt main window (menus, docks, tables, file dialogs) with Viser's 3D view in an
   embedded browser widget (QWebEngine, ~+150 MB), then panels moved to Qt one at a time. The
   3D interaction limits stay until the view itself moves.
3. **Full Qt / VTK**: the prototype's direction. Faster to show (7.7 vs 10+ s), native picking
   and dialogs, one-thread state; costs a rewrite of the 99 `ui/` modules (16k lines), VTK-style
   handles instead of Viser's gizmos, and browser access from another PC.

My recommendation: run the prototype on your own part (the open M4 question). If picking and
handles feel right, option 3 done as option 2's sequence (shell first, then panels, the 3D view
last) keeps the app working at every step.

### Test files renamed in v14 (old -> new)

`test_v8_alternate.py` -> `test_alternate.py`; `test_v5_areas.py` -> `test_areas.py`; `test_v7_phase_c.py` -> `test_axis_lengths_quick_rules.py`; `test_v13_batch.py` -> `test_batch.py`; `test_v13_batch_cli.py` -> `test_batch_cli.py`; `test_v13_batch_ui.py` -> `test_batch_ui.py`; `test_v13_batch_view.py` -> `test_batch_view.py`; `test_v8_bayes.py` -> `test_bayes.py`; `test_v12_builder_frames.py` -> `test_builder_frames.py`; `test_v9_phase3.py` -> `test_builder_geometry.py`; `test_v6_feedback.py` -> `test_carrier_moves_and_log.py`; `test_v8_cell_ui.py` -> `test_cell_ui.py`; `test_v12_clearance_grad.py` -> `test_clearance_grad.py`; `test_v8_cobots.py` -> `test_cobots.py`; `test_v12_collision_config.py` -> `test_collision_config.py`; `test_v8_collision_geom.py` -> `test_collision_geom.py`; `test_v10_collision_opts.py` -> `test_collision_opts.py`; `test_v8_compare.py` -> `test_compare.py`; `test_v11_compare_axes.py` -> `test_compare_axes.py`; `test_v10_compare_setups.py` -> `test_compare_setups.py`; `test_v9_phase4.py` -> `test_compared_robots_view.py`; `test_v8_cones.py` -> `test_cones.py`; `test_v10_contacts.py` -> `test_contacts.py`; `test_v10_coordinated.py` -> `test_coordinated.py`; `test_v5_costs.py` -> `test_costs.py`; `test_v8_cycle.py` -> `test_cycle.py`; `test_v11_direction.py` -> `test_direction.py`; `test_v12_edge_cases.py` -> `test_edge_cases.py`; `test_v10_edges.py` -> `test_edges.py`; `test_v10_frame.py` -> `test_frame.py`; `test_v12_frame_cache.py` -> `test_frame_cache.py`; `test_v11_frame_fixes.py` -> `test_frame_fixes.py`; `test_v12_gantry_frames.py` -> `test_gantry_frames.py`; `test_v6_gantry_paths.py` -> `test_gantry_paths.py`; `test_v9_phase5.py` -> `test_gantry_placement.py`; `test_v8_gtsp.py` -> `test_gtsp.py`; `test_v2_phase2.py` -> `test_guided_steps.py`; `test_v8_heatmap.py` -> `test_heatmap.py`; `test_v8_home_search.py` -> `test_home_search.py`; `test_v10_import.py` -> `test_import.py`; `test_v11_ui.py` -> `test_inspect_and_confirm_all.py`; `test_v8_jobs.py` -> `test_jobs.py`; `test_v8_jog_drive.py` -> `test_jog_drive.py`; `test_v2_phase1.py` -> `test_jog_smoothing_and_moves.py`; `test_v12_layers.py` -> `test_layers.py`; `test_v6_lift.py` -> `test_lift.py`; `test_v12_lock.py` -> `test_lock.py`; `test_v8_manufacture.py` -> `test_manufacture.py`; `test_v8_mesh_tool.py` -> `test_mesh_tool.py`; `test_v8_methods.py` -> `test_methods.py`; `test_v3_phase3.py` -> `test_mobile_contour_and_quick_plan.py`; `test_v11_mobile_stage.py` -> `test_mobile_stage.py`; `test_v8_motion.py` -> `test_motion.py`; `test_v6_moves.py` -> `test_moves.py`; `test_v8_between.py` -> `test_moves_between_groups.py`; `test_v5_nav.py` -> `test_nav.py`; `test_v8_package_collision.py` -> `test_package_collision.py`; `test_v8_packages.py` -> `test_packages.py`; `test_v8_parallel.py` -> `test_parallel.py`; `test_v8_pareto.py` -> `test_pareto.py`; `test_v13_part_package.py` -> `test_part_package.py`; `test_v13_part_tab.py` -> `test_part_tab.py`; `test_v5_paths.py` -> `test_path_patterns_and_lifts.py`; `test_v12_path_sample.py` -> `test_path_sample.py`; `test_v10_paths.py` -> `test_path_spin_and_edges.py`; `test_v5_phase5.py` -> `test_paths_and_playback.py`; `test_v4_quick.py` -> `test_paths_clear_uploads_gizmo.py`; `test_v12_rows.py` -> `test_pattern_rows.py`; `test_v10_patterns.py` -> `test_patterns.py`; `test_v12_plan_ids.py` -> `test_plan_ids.py`; `test_v10_speed.py` -> `test_plan_speed_v10.py`; `test_v5_speed.py` -> `test_plan_speed_v5.py`; `test_v7_speed.py` -> `test_plan_speed_v7.py`; `test_v4_phase4.py` -> `test_pose_tools.py`; `test_v10_programs.py` -> `test_programs.py`; `test_v10_radius.py` -> `test_radius.py`; `test_v10_bugs.py` -> `test_regressions_v9_review.py`; `test_v8_report.py` -> `test_report_pdf.py`; `test_v10_report.py` -> `test_report_setups.py`; `test_v8_repro.py` -> `test_repro.py`; `test_v11_review.py` -> `test_review_edge_cases.py`; `test_v8_robust.py` -> `test_robust.py`; `test_v8_safety.py` -> `test_safety.py`; `test_v12_settings.py` -> `test_settings.py`; `test_v8_shapes.py` -> `test_shapes.py`; `test_v8_shoulder.py` -> `test_shoulder.py`; `test_v4_sides.py` -> `test_sides.py`; `test_v8_followups.py` -> `test_speed_zones_and_point_order.py`; `test_v12_spin_when_needed.py` -> `test_spin_when_needed.py`; `test_v8_standoff_range.py` -> `test_standoff_range.py`; `test_v4_stayout.py` -> `test_stayout.py`; `test_v11_step_frames.py` -> `test_step_frames.py`; `test_v9_phase1.py` -> `test_step_import_and_project_files.py`; `test_v4_study.py` -> `test_study.py`; `test_v13_sweep.py` -> `test_sweep.py`; `test_v5_targets.py` -> `test_target_selection_tools.py`; `test_v13_textures.py` -> `test_textures.py`; `test_v10_timing.py` -> `test_timing.py`; `test_v8_tolerance.py` -> `test_tolerance.py`; `test_v10_traj.py` -> `test_traj.py`; `test_v12_transforms.py` -> `test_transforms.py`; `test_v4_tree.py` -> `test_tree.py`; `test_v8_unreached_why.py` -> `test_unreached_why.py`; `test_v5_userframe.py` -> `test_userframe.py`; `test_v7_round2.py` -> `test_workflow_gating.py`
