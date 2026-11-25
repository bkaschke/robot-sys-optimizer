"""Face picking on the part in the VTK view (v14 Phase G): click = the face under the cursor and
the region grown from it (core.mesh_select.grow_region, as the app's Targets tab), hover =
highlight the face under the cursor, box = every visible face inside a dragged rectangle, right
click = a context menu. These are the interactions Viser cannot do or does with workarounds
(no right click; modifier keys only when registered; box select by a two-click mode)."""

from __future__ import annotations

import time

import numpy as np
import vtk

from core.mesh_select import grow_region


class PartPicker:
    def __init__(self, plotter, scene, on_status):
        self.p, self.scene, self.say = plotter, scene, on_status
        self.selected: set[int] = set()
        self.hover_on = True
        self._hover_face = None
        self._picker = vtk.vtkCellPicker()
        self._picker.SetTolerance(0.0005)
        self._picker.PickFromListOn()
        if scene.part_actor is not None:
            self._picker.AddPickList(scene.part_actor)
        self.last_pick_ms = None
        self.last_box_ms = None
        iren = plotter.iren.interactor
        iren.AddObserver("LeftButtonPressEvent", self._on_left, 1.0)
        iren.AddObserver("MouseMoveEvent", self._on_move, 1.0)

    # --- picking ------------------------------------------------------------------------------

    def face_at(self, x: int, y: int) -> int | None:
        if self.scene.part_actor is None:
            return None
        ok = self._picker.Pick(x, y, 0, self.p.renderer)
        if not ok or self._picker.GetActor() is not self.scene.part_actor:
            return None
        cid = self._picker.GetCellId()
        return int(cid) if cid >= 0 else None

    def _on_left(self, obj, _event) -> None:
        if not obj.GetControlKey():  # Ctrl+click picks; a plain drag still orbits the camera
            return
        x, y = obj.GetEventPosition()
        t0 = time.perf_counter()
        f = self.face_at(x, y)
        if f is None:
            return
        region = grow_region(self.scene.part_mesh, f, 15.0)
        self.last_pick_ms = 1000 * (time.perf_counter() - t0)
        if obj.GetShiftKey():
            self.selected -= set(int(i) for i in region)
        else:
            self.selected |= set(int(i) for i in region)
        self._paint()
        self.say(
            f"face {f}: region of {len(region)} faces in {self.last_pick_ms:.0f} ms "
            f"({len(self.selected)} selected; Shift+Ctrl+click removes)"
        )

    def _on_move(self, obj, _event) -> None:
        if not self.hover_on or self.scene.part_actor is None:
            return
        x, y = obj.GetEventPosition()
        f = self.face_at(x, y)
        if f == self._hover_face:
            return
        self._hover_face = f
        self._paint()

    # --- box select ---------------------------------------------------------------------------

    def box_select(self, x0: int, y0: int, x1: int, y1: int) -> int:
        """Visible part faces whose centre projects inside the screen rectangle (display px)."""
        if self.scene.part_actor is None:
            return 0
        t0 = time.perf_counter()
        sel = vtk.vtkHardwareSelector()
        sel.SetRenderer(self.p.renderer)
        sel.SetArea(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        sel.SetFieldAssociation(vtk.vtkDataObject.FIELD_ASSOCIATION_CELLS)
        res = sel.Select()
        ids: set[int] = set()
        for k in range(res.GetNumberOfNodes()):
            node = res.GetNode(k)
            prop = node.GetProperties().Get(vtk.vtkSelectionNode.PROP())
            if prop is not self.scene.part_actor:
                continue
            arr = node.GetSelectionList()
            ids |= {int(arr.GetValue(i)) for i in range(arr.GetNumberOfTuples())}
        self.selected |= ids
        self.last_box_ms = 1000 * (time.perf_counter() - t0)
        self._paint()
        self.say(f"box: {len(ids)} faces in {self.last_box_ms:.0f} ms ({len(self.selected)} selected)")
        return len(ids)

    # --- drawing ------------------------------------------------------------------------------

    def clear(self) -> None:
        self.selected.clear()
        self._paint()

    def _paint(self) -> None:
        pd = getattr(self.scene, "part_pd", None)
        if pd is None:
            return
        v = np.zeros(pd.n_cells)
        if self.selected:
            v[np.fromiter(self.selected, int)] = 1.0
        if self._hover_face is not None and 0 <= self._hover_face < len(v):
            v[self._hover_face] = max(v[self._hover_face], 0.5)  # the middle colour (hover)
        pd.cell_data["sel"] = v
        self.p.render()
