"""Tool-geometry panel (Optimize tab, M8): shortest tool length, then bend/offset/roll,
with the coverage-vs-length samples and an "apply to tool" action."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

import viser

from core.feasibility import CancelledError
from core.ik import make_ik
from core.schema import ExtensionValues, Optimizer
from opt.tool_geometry import GeometryResult, GeometrySettings
from ui import job_guard
from ui.log_panel import log
from ui.session import Session
from ui.session_lock import locked
from ui.staleness import stamp_for
from ui.widgets import notify


class ToolOptPanel:
    def __init__(
        self,
        server: viser.ViserServer,
        session: Session,
        apply_values: Callable[[ExtensionValues], None],
        on_solution: Callable[[], None],
        settings=None,
    ):
        self.settings = settings  # v9: the Optimize tab's Settings folder (its costs go there)
        self.planner_options = None  # set by the app: StationsPanel.options
        self.s = session
        self.apply_values = apply_values
        self.on_solution = on_solution
        self.result: GeometryResult | None = None
        self._thread: threading.Thread | None = None
        self._cancel = threading.Event()
        self.on_start: Callable[[], None] | None = None  # set by app.py: e.g. clear old paths
        gui = server.gui
        self.confirm_tool: Callable[[], None] | None = None  # app.py: confirm step 3 Tool
        self.tool_state: Callable[[], str] | None = None  # app.py: step 3's state
        self.folder = gui.add_folder("Tool geometry")
        with self.folder:
            # a copy of 3 Tool -> Extension (ui.tool_ext_mirror, filled by app.py)
            self.ext_slot = gui.add_folder("Tool extension", expand_by_default=False)
            opt = session.extra.get("optimizer") or Optimizer()
            self.max_stations = gui.add_number("Max stations", opt.max_stations, min=1, max=40, step=1)
            self.tol = gui.add_number(
                "Length tolerance (mm)", 1.0, min=0.01, step=0.5
            )  # user-defined, no upper limit
            self.shape_evals = gui.add_number(
                "Shape / pose evaluations",
                30,
                min=0,
                max=500,
                step=5,
                hint="candidate tool geometries to try",
            )
            from ui.method_picker import MethodPicker

            self.shape = MethodPicker(gui, "tool_shape", "Shape search")  # v8 T10
            self.start_shape = MethodPicker(gui, "tool_start", "Start shape")  # v8 T15
            self.family = gui.add_text(  # v8 T16
                "Part family (folders)",
                "",
                hint="other project folders, separated by ;  the tool must work on their parts too",
            )
            self.family_cost = gui.add_dropdown("Family cost", ("sum", "worst"), hint="over all the parts")
            from core.step_export import BEND_STEPS, TUBE_OD_MM

            self.tube = gui.add_dropdown(  # v8 T17
                "Tube OD (mm)",
                ("tool's own radius", *(f"{d:g}" for d in TUBE_OD_MM)),
                hint="a standard tube as the extension (its collision radius = OD / 2)",
            )
            self.bend_step = gui.add_dropdown(
                "Bend angle steps", BEND_STEPS, hint="bend angles the optimizer may use (inside the search)"
            )
            self.loop = MethodPicker(gui, "tool_loop", "Tool and stations")  # v8 T13
            self.tolerance_settings = None  # app.py: Results -> Tolerance check offsets (T12)
            self.objective = MethodPicker(gui, "tool_objective", "Objective")  # v8 T11 / T12
            from ui.pareto_ui import pareto_keys_widgets

            self.pareto_keys = pareto_keys_widgets(gui, ("length", "stations", "cycle"))

            def keys_visible(_e=None) -> None:
                for cb in self.pareto_keys.values():
                    cb.visible = self.objective.key == "pareto"

            self.objective.dropdown.on_update(keys_visible)
            from contextlib import nullcontext

            from ui.costs_ui import CostPanel

            with getattr(self, "settings", None) or nullcontext():  # v9: in the Settings folder
                self.costs = CostPanel(server, session, field="tool_weights")  # its own costs (v6)
            self.run = gui.add_button("Optimize tool", color="green")
            self.gate_md = gui.add_markdown("", visible=False)  # why Run is disabled (T5)
            self.stop = gui.add_button("Cancel", visible=False)
            self.progress = gui.add_progress_bar(0.0, visible=False)
            self.info = gui.add_markdown(
                "_Pose tools: the head pose (x y z rx ry rz within its ranges) with the best overall cost. "
                "Straight / bent tools: the shortest L, then θ / d / roll._"
            )
            self.legacy_hint = gui.add_markdown(
                "_This tool is the legacy type: the optimizer only changes L / θ / d / roll. For x y z / "
                "W P R limits set **Tool → Extension → Type = pose**._",
                visible=False,
            )
            self.design = gui.add_dropdown(
                "Design",
                ("—",),
                visible=False,
                hint="the best designs found (also ones that miss points); each is listed in Results",
            )
            self.apply = gui.add_button("Apply to tool", disabled=True)
            self.confirm_md = gui.add_markdown("", visible=False)
            self.confirm_btn = gui.add_button(
                "Confirm tool",
                color="green",
                visible=False,
                hint="confirm step 3 Tool with the applied design (the planners need it confirmed)",
            )
            self.save_name = gui.add_text("Save as tool", "", hint="library name for the optimized tool")
            self.save_lib = gui.add_button("Save optimized tool to library", disabled=True)
        self.run.on_click(lambda e: self.start(e))
        self.stop.on_click(lambda e: self._cancel.set())

        @self.apply.on_click
        def _(e) -> None:
            d = self.chosen()
            if d is not None:
                self.apply_values(d.values)
                notify(
                    e,
                    "Applied",
                    f"design {d.solution.label.split(':')[0]} is now the tool's rough placement",
                    ok=True,
                )
                self.update_confirm()

        self.confirm_widgets = [(self.confirm_md, self.confirm_btn)]  # + the extension copy's
        self.confirm_btn.on_click(self.confirm_now)

        @self.save_lib.on_click
        def _(e) -> None:
            try:
                path = self.save_to_library(self.save_name.value)
            except (OSError, ValueError) as err:
                return notify(e, "Save failed", str(err))
            notify(e, "Saved", str(path), ok=True)

    def confirm_now(self, event=None) -> None:
        """*Confirm tool*: confirm step 3 Tool from the Optimize tab."""
        if self.confirm_tool is not None:
            self.confirm_tool()
            notify(event, "Confirmed", "step 3 Tool is confirmed with the current tool", ok=True)
        self.update_confirm()

    def update_confirm(self) -> None:
        """Show every *Confirm tool* (under Apply to tool and in the Tool extension copy) while
        step 3 Tool is not confirmed in its current state (after **Apply to tool**, or any tool
        edit); the line says what the step's state is."""
        state = self.tool_state() if self.tool_state is not None else "confirmed"
        show = state != "confirmed" and self.s.tool is not None
        why = "changed since you confirmed it" if state == "changed" else "not confirmed yet"
        for md, btn in self.confirm_widgets:
            btn.visible = md.visible = show
            if show:
                md.content = f"_Step **3 Tool**: {why}. Confirm it here or in the Tool tab._"

    def tube_od(self) -> float | None:
        """The chosen standard tube OD (mm), or None (the tool's own radius)."""
        try:
            return float(self.tube.value)
        except ValueError:
            return None

    def save_to_library(self, name: str):
        """The current tool with the optimized values as its nominal, saved as a new
        library entry (tools/<name>.yaml); the tool in use is not changed."""
        from core.tool import save_tool

        d = self.chosen()
        if d is None or self.s.tool is None:
            raise ValueError("run Optimize tool first")
        name = name.strip() or f"{self.s.tool.name}_opt"
        x = self.s.tool.extension.model_copy(update={"nominal": d.values})
        ee = self.s.tool.model_copy(update={"name": name, "extension": x})
        return save_tool(ee, name)

    def chosen(self):
        """The design picked in the dropdown (opt.tool_geometry.Design), else the result's
        best feasible geometry, else None."""
        from opt.tool_geometry import Design

        r = self.result
        if r is None:
            return None
        ds = r.designs
        if ds:
            opts = list(self.design.options)
            k = opts.index(self.design.value) if self.design.value in opts else 0
            return ds[min(k, len(ds) - 1)]
        return Design(r.values, r.solution, r.point_results, True) if r.feasible else None

    def update_hint(self) -> None:
        """Show the pose-limits hint while the tool is a legacy (L / theta / d) tool."""
        tool = self.s.tool
        self.legacy_hint.visible = tool is not None and tool.extension.type != "pose"

    @job_guard.exclusive  # v14 #2: one start at a time
    def start(self, event=None, block: bool = False) -> None:
        s = self.s
        if self._thread is not None and self._thread.is_alive():
            return notify(event, "Busy", "Already running")
        from ui.workflow import setup_reason

        if reason := setup_reason(s):
            return notify(event, "Setup not confirmed", reason)
        if s.tool is None or s.part is None or not s.targets.points:
            return notify(event, "Cannot optimize", "Need a tool, a part and targets")
        if s.robot is None:
            return notify(event, "No robot", "Choose a robot first (tab 1 Robot & cell)")
        if not getattr(make_ik(s.robot), "batch", False):
            return notify(
                event,
                "Not supported",
                "Tool optimization needs an analytic IK solver (spec.yaml: ik ur_analytic, opw "
                "or offset_wrist). "
                "See the user guide, Adding a robot.",
            )
        opts = self.planner_options() if self.planner_options else {"zoning": False}
        st = GeometrySettings(
            L_tol=self.tol.value / 1000, shape_evals=int(self.shape_evals.value), shape_method=self.shape.key
        )
        st.objective = self.objective.key
        from ui import jobs as _jobs

        st.workers = int(_jobs.CHECK_WORKERS)  # v14 #22: as the station planner
        st.check = self.check_settings() if getattr(self, "check_settings", None) else None  # v14 #5
        st.loop = self.loop.key
        st.start = self.start_shape.key
        if self.tolerance_settings is not None:  # v8 T12: robust objective (Results tolerance offsets)
            from dataclasses import replace

            st.robust = {"tolerance": replace(self.tolerance_settings(), samples=10), "measure": "Worst case"}
        st.pareto_keys = tuple(k for k, cb in self.pareto_keys.items() if cb.value) or ("length",)
        req = self.costs.requirements()
        st.planner.zoning = opts["zoning"] or req["require_one_config"]
        st.planner.require_all = req["require_all"]
        st.planner.require_one_config = req["require_one_config"]
        self._require_all = req["require_all"]
        st.planner.areas = opts.get("areas", True)
        st.planner.cycle = getattr(s, "cycle", None)  # v8 T6
        if getattr(self, "cable", None) is not None:  # v8 T18
            st.planner.wrap_limit_deg = float(self.cable.wrap.value)

        spec = {
            "weights": self.costs.commit(),  # the tool optimizer's own cost weights
            "skip": __import__("ui.radius_ui", fromlist=["skip_ids"]).skip_ids(s),  # v10 T12
            "max_stations": int(self.max_stations.value),
            "st": st,
            "tube_od_mm": self.tube_od(),
            "family_dirs": [d.strip() for d in self.family.value.split(";") if d.strip()],
        }
        st.family_cost = self.family_cost.value
        from core.step_export import step_deg

        st.bend_step = step_deg(self.bend_step.value)
        if self.on_start is not None:
            self.on_start()
        self._cancel.clear()
        self.run.visible, self.stop.visible, self.progress.visible = False, True, True
        self.apply.disabled = True
        self.save_lib.disabled = True
        self._stamp = stamp_for(s, "tool")  # the setup this search ran on
        gen = s.generation  # v14 #1
        self._pose = s.tool.extension.type == "pose"

        def say(msg: str, f: float) -> None:
            self.info.content = f"_{msg}_"
            self.progress.value = 100.0 * f

        from ui import jobs
        from ui.plan_job import payload_for

        in_process = block or not jobs.USE_WORKER
        payload = payload_for(s, spec, live=in_process)

        @locked  # v12 #9
        def on_msg(kind: str, data) -> None:
            if kind == "progress":
                say(*data)
            elif kind == "warn":  # v14 #8: e.g. a collision mesh that could not be read
                log(f"Tool optimization: {data}.", "warn")

        def work() -> None:
            try:
                result = jobs.call("ui.plan_job:tool_job", payload, on_msg, self._cancel.is_set, in_process)
                if not job_guard.current(s, gen):
                    return  # another project was opened meanwhile
                self.result = result
                self._show()
            except jobs.JobCancelledError as err:  # the worker was ended after Cancel
                self.info.content = f"**Cancelled** ({err})."
                log(f"Tool optimization cancelled: {err}.", "warn", self._t0)
            except CancelledError:  # Cancel while a reachability map was being built
                self.info.content = "**Cancelled** (while building the reachability map)."
                log("Tool optimization cancelled (while building the reachability map).", "warn")
            except Exception as err:
                self.info.content = f"⚠ tool optimization failed: {err}"
                log(f"Tool optimization failed: {err}", "error")
                raise
            finally:
                self.run.visible, self.stop.visible, self.progress.visible = True, False, False

        self._t0 = time.monotonic()
        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()
        if block:
            self._thread.join()

    @locked  # v12 #9: the designs go into the session's results
    def _show(self) -> None:
        r = self.result
        pose = self._pose
        rows = "\n".join(
            f"| {i + 1} | {x.L * 1000:.0f} | {'✔' if x.feasible else '✘'} | {x.reached}/{x.total} | "
            f"{x.stations} | {x.cost:.2f} |"
            if pose
            else f"| {x.L * 1000:.1f} | {'✔' if x.feasible else '✘'} | {x.reached}/{x.total} | {x.stations} |"
            for i, x in enumerate(r.samples)
        )
        head = (
            "| # | connector (mm) | full | reached | stations | cost |\n|---|---|---|---|---|---|\n"
            if pose
            else "| L (mm) | full | reached | stations |\n|---|---|---|---|\n"
        )
        table = head + rows
        n = len(self.s.targets.points)
        ds = r.designs
        if not ds and r.feasible and r.solution is not None:  # older results: just the best
            from opt.tool_geometry import Design

            ds = r.designs = [Design(r.values, r.solution, r.point_results, True)]
        if getattr(self, "_require_all", False):  # must be met: only designs reaching every point
            ds = r.designs = [d for d in ds if d.feasible]
        names = [
            f"#{i + 1} {'✔' if d.feasible else '✘'} {n - len(d.solution.unreached)}/{n} pts · "
            f"cost {d.solution.cost:.2f} · {d.solution.label.split(':')[0]}"
            for i, d in enumerate(ds)
        ]
        self.design.options = tuple(names) if names else ("—",)
        self.design.value = self.design.options[0]
        self.design.visible = bool(names)
        self.apply.disabled = self.save_lib.disabled = not names
        listing = "  \n".join(names)
        if not r.feasible:
            pick = f"\n\n**Best designs (they miss points)**, pick one under *Design*:  \n{listing}"
            self.info.content = f"⚠ {r.message}" + (pick if names else "") + f"\n\n{table}"
            log(f"Tool optimization finished: {r.message}", "warn", getattr(self, "_t0", None))
        else:
            v = r.values
            shape = "" if pose else f"θ {v.theta_deg:.1f}°, d {v.d * 1000:.0f} mm, roll {v.roll_deg:.1f}° · "
            self.info.content = (
                f"**{r.message}**  \n{shape}cost {r.solution.cost:.2f} · "
                f"{len(r.solution.stations)} station(s)"
                "  \nNext: **Apply to tool**, then **Results → Paths & simulation → Build paths**."
                f"\n\n**Best designs:**  \n{listing}\n\n{table}"
            )
            log(f"Tool optimization finished: {r.message}.", "done", getattr(self, "_t0", None))
        run_s = round(time.monotonic() - self._t0, 1) if hasattr(self, "_t0") else None
        from ui.plan_ids import give_ids, key

        labels = {d.solution.label for d in ds}
        keep = [x for x in self.s.results if x.label not in labels]  # a new run replaces its designs
        for x in self.s.results if ds else []:
            if x.label in labels:
                self.s.stamps.pop(key(x), None)
                self.s.result_points.pop(key(x), None)
        give_ids([d.solution for d in ds], keep)  # v12 #8: designs copied from one plan get own ids
        for d in ds:  # every offered design is a result to inspect / build paths for
            d.solution.planner, d.solution.run_s = "tool", run_s  # the Results summary card
            self.s.stamps[key(d.solution)] = self._stamp
            self.s.result_points[key(d.solution)] = d.point_results
        if ds:
            self.s.results = sorted([*keep, *(d.solution for d in ds)], key=lambda x: x.cost)
            self.on_solution()
