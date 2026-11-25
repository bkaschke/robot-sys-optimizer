"""Qt + VTK prototype of the cell view (v14 Phase G, docs/V14_PLAN.md tasks 23-27).

A throwaway window to compare a native desktop GUI with the Viser (browser) app on this PC:

    proto\\qt_viewer\\run.bat [project folder or example name] [--part-mesh my_part.stl]
    proto\\qt_viewer\\run.bat rail_long_part --measure      # timings, printed and saved

What it shows (each a thing Viser does differently or not at all):
  - the project's robot, tool, part and carrier, re-placed by Pinocchio (same code as the app);
  - Ctrl+click a part face: the face and its region (core.mesh_select); Shift+Ctrl+click removes;
    hover highlights the face under the cursor; *Box select* then drag a rectangle;
  - right click: a context menu; *Move base handle*: a 3D handle on the robot base;
  - *Plan stations*: the app's planner on a worker thread, progress by Qt signals;
  - *Play*: steps through the selected plan stop by stop with its joint solutions;
  - native file dialogs (*Open folder*, *Part mesh*).

Nothing in the app imports this package. It runs in the separate venv rso-qt-venv (rso plus
PySide6, pyvista, pyvistaqt), so the app's env and the portable zip are unchanged.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

T_START = time.perf_counter()
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("RSO_WORKSPACE", tempfile.mkdtemp())  # never the user's workspace/

import numpy as np  # noqa: E402
import pyvista as pv  # noqa: E402
from PySide6.QtCore import Qt, QTimer  # noqa: E402
from PySide6.QtGui import QAction, QCursor  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QCheckBox,
    QDockWidget,
    QFileDialog,
    QLabel,
    QListWidget,
    QMainWindow,
    QMenu,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from pyvistaqt import QtInteractor  # noqa: E402

from proto.qt_viewer.measure import rss_mb  # noqa: E402
from proto.qt_viewer.picking import PartPicker  # noqa: E402
from proto.qt_viewer.playback import Playback  # noqa: E402
from proto.qt_viewer.scene import Scene  # noqa: E402


def open_session(where: str, part_mesh: str | None = None):
    """A Session for a project folder, or a working copy of a shipped example."""
    import shutil

    from ui.session import Session, load_project

    d = Path(where)
    if not (d / "project.json").is_file():
        src = ROOT / "examples" / where
        if not (src / "project.json").is_file():
            raise SystemExit(f"no project folder or example: {where}")
        d = Path(os.environ["RSO_WORKSPACE"]) / where
        shutil.copytree(src, d, dirs_exist_ok=True)
    s = Session()
    load_project(s, d)
    if part_mesh:  # the user's own part (Viser vs VTK picking on a real mesh, open since M4)
        import trimesh

        m = trimesh.load(part_mesh, force="mesh")
        s.part_mesh = lambda m=m: m
    return s, d


class Window(QMainWindow):
    def __init__(self, session, folder: Path):
        super().__init__()
        self.s, self.folder = session, folder
        self.setWindowTitle(f"Robot cell (Qt / VTK prototype): {folder.name}")
        self.resize(1500, 950)
        self.plotter = QtInteractor(self)
        self.setCentralWidget(self.plotter.interactor)
        self.plotter.set_background("#20242b", top="#3a414c")
        self.plotter.add_axes()
        self.scene = Scene(self.plotter, session)
        self.status = QLabel("")
        self.statusBar().addWidget(self.status, 1)
        self.picker = PartPicker(self.plotter, self.scene, self.status.setText)
        self.playback = Playback(self.scene, session)
        self._thread = self._worker = None
        self._gizmo = False
        self._build_dock()
        self._menus()
        self.plotter.track_click_position(self._context_menu, side="right")
        self.plotter.reset_camera()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.refresh_plans()

    # --- panels ------------------------------------------------------------------------------

    def _build_dock(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addWidget(QLabel(f"<b>{self.folder.name}</b>: {len(self.s.targets.points)} targets"))
        b = QPushButton("Open folder...")
        b.clicked.connect(self.open_folder)
        lay.addWidget(b)
        lay.addWidget(QLabel("<b>Part faces</b> (Ctrl+click; Shift+Ctrl+click removes)"))
        self.hover = QCheckBox("Hover highlight")
        self.hover.setChecked(True)
        self.hover.toggled.connect(lambda on: setattr(self.picker, "hover_on", on))
        lay.addWidget(self.hover)
        b = QPushButton("Box select (then drag)")
        b.clicked.connect(self.start_box)
        lay.addWidget(b)
        b = QPushButton("Clear selection")
        b.clicked.connect(self.picker.clear)
        lay.addWidget(b)
        g = QCheckBox("Move base handle")
        g.toggled.connect(self.toggle_gizmo)
        lay.addWidget(g)
        lay.addWidget(QLabel("<b>Plan</b> (the app's planner, quick, on a worker thread)"))
        self.max_st = QSpinBox()
        self.max_st.setRange(1, 10)
        self.max_st.setValue(3)
        self.max_st.setPrefix("max stations ")
        lay.addWidget(self.max_st)
        self.plan_btn = QPushButton("Plan stations")
        self.plan_btn.clicked.connect(self.plan)
        lay.addWidget(self.plan_btn)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel)
        lay.addWidget(self.cancel_btn)
        self.progress = QProgressBar()
        lay.addWidget(self.progress)
        self.plans = QListWidget()
        self.plans.currentRowChanged.connect(self.select_plan)
        lay.addWidget(self.plans)
        self.play_btn = QPushButton("Play")
        self.play_btn.clicked.connect(self.toggle_play)
        lay.addWidget(self.play_btn)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self.playback.show)
        lay.addWidget(self.slider)
        lay.addStretch(1)
        dock = QDockWidget("Cell", self)
        dock.setWidget(w)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)

    def _menus(self) -> None:
        m = self.menuBar().addMenu("&File")
        a = QAction("Open folder...", self)
        a.setShortcut("Ctrl+O")
        a.triggered.connect(self.open_folder)
        m.addAction(a)
        a = QAction("Screenshot...", self)
        a.triggered.connect(self.screenshot)
        m.addAction(a)

    def _context_menu(self, *_pos) -> None:
        menu = QMenu(self)
        menu.addAction("Clear selection", self.picker.clear)
        menu.addAction("Reset camera", self.plotter.reset_camera)
        menu.addAction("View from top", self.plotter.view_xy)
        menu.addAction("Screenshot...", self.screenshot)
        menu.exec(QCursor.pos())

    # --- actions -----------------------------------------------------------------------------

    def open_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Project folder", str(self.folder))
        if d:
            self._stop_jobs()  # never let a late result land in the other project
            s, folder = open_session(d)
            w = Window(s, folder)
            w.show()
            self.close()

    def screenshot(self) -> None:
        f, _ = QFileDialog.getSaveFileName(self, "Screenshot", "cell.png", "PNG (*.png)")
        if f:
            self.plotter.screenshot(f)

    def start_box(self) -> None:
        def done(sel):
            x0, y0, x1, y1 = (int(v) for v in sel.viewport)
            self.picker.box_select(x0, y0, x1, y1)

        self.plotter.enable_rectangle_picking(callback=done, show_message=False, start=True)

    def toggle_gizmo(self, on: bool) -> None:
        if on and not self._gizmo:
            base_actor = self.scene.robot_actors()[0]
            M0 = np.array(base_actor.user_matrix, float)
            T0 = self.scene.T_world_base.copy()

            def moved(user_matrix) -> None:
                M = np.asarray(user_matrix, float)
                self.scene.set_base(M @ np.linalg.inv(M0) @ T0)

            self._gizmo = self.plotter.add_affine_transform_widget(base_actor, interact_callback=moved)
            self.status.setText("drag the handle's arrows / rings to move the robot base")
        elif not on and self._gizmo:
            self._gizmo.remove()
            self._gizmo = None

    def plan(self) -> None:
        from proto.qt_viewer.jobs import start_plan

        if self._thread is not None and self._thread.isRunning():
            return
        self.s.results, self.s.result_points = [], {}
        self.refresh_plans()
        self.plan_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self._t_plan = time.perf_counter()
        self._thread, self._worker = start_plan(
            self, self.s, self.max_st.value(), self._on_progress, self._on_solution, self._on_done
        )

    def cancel(self) -> None:
        if self._worker is not None:
            self._worker.cancel.set()

    def _stop_jobs(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            self._worker.cancel.set()
            self._thread.wait(20000)

    def _on_progress(self, msg: str, f: float) -> None:
        self.progress.setValue(int(100 * f))
        self.status.setText(msg)

    def _on_solution(self, sol, res) -> None:  # GUI thread: the only writer of the session
        from ui.plan_ids import give_id

        k = give_id(sol, self.s.results)
        self.s.result_points[k] = res
        self.s.results = sorted([*self.s.results, sol], key=lambda x: x.cost)
        self.refresh_plans()

    def _on_done(self, msg: str) -> None:
        self.plan_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress.setValue(100)
        self.status.setText(f"{msg} ({time.perf_counter() - self._t_plan:.1f} s)")

    def refresh_plans(self) -> None:
        self.plans.clear()
        for r in self.s.results:
            self.plans.addItem(f"{r.label} (cost {r.cost:.2f})")
        if self.s.results:
            self.plans.setCurrentRow(0)

    def select_plan(self, row: int) -> None:
        n = self.playback.load(self.s.results[row] if 0 <= row < len(self.s.results) else None)
        self.slider.setRange(0, max(0, n - 1))
        self.slider.setValue(0)
        if n == 0 and self.s.results:
            self.status.setText("this plan has no joint solutions saved: Plan stations first")

    def toggle_play(self) -> None:
        if self.timer.isActive():
            self.timer.stop()
            self.play_btn.setText("Play")
        else:
            self.timer.start(40)
            self.play_btn.setText("Pause")

    def _tick(self) -> None:
        n = self.slider.maximum() + 1
        self.slider.setValue((self.slider.value() + 1) % max(n, 1))

    def closeEvent(self, e) -> None:  # noqa: N802 - Qt's name
        self._stop_jobs()
        self.plotter.close()
        super().closeEvent(e)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("where", nargs="?", default="rail_long_part", help="project folder or example name")
    ap.add_argument("--part-mesh", default=None, help="show this mesh as the part (STL / OBJ / PLY, metres)")
    ap.add_argument("--measure", action="store_true", help="time the scene and print / save the numbers")
    a = ap.parse_args()
    app = QApplication.instance() or QApplication(sys.argv)
    pv.global_theme.smooth_shading = True
    s, folder = open_session(a.where, a.part_mesh)
    w = Window(s, folder)
    w.show()
    app.processEvents()
    w.plotter.render()
    t_shown = time.perf_counter() - T_START
    w.status.setText(f"shown {t_shown:.1f} s after start; memory {rss_mb():.0f} MB")
    if a.measure:
        from proto.qt_viewer.measure import run_measurements

        QTimer.singleShot(500, lambda: run_measurements(w, t_shown, app))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
