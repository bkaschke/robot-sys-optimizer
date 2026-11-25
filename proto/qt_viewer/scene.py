"""The 3D scene of the Qt / VTK prototype (v14 Phase G): robot, tool, part and carrier bodies of
a loaded project as pyvista meshes, re-placed by Pinocchio forward kinematics.

Nothing here is used by the app; it reads the project through ui.session.Session like the app.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pinocchio as pin
import pyvista as pv
import trimesh

ROBOT_COLOR, TOOL_COLOR, PART_COLOR, CARRIER_COLOR = "#c8ccd2", "#e2a33b", "#6f8fb8", "#7a7f87"


def to_pv(mesh: trimesh.Trimesh) -> pv.PolyData:
    faces = np.column_stack([np.full(len(mesh.faces), 3), mesh.faces]).ravel()
    return pv.PolyData(np.asarray(mesh.vertices, float), faces)


def _load(path: str, scale) -> trimesh.Trimesh | None:
    try:
        m = trimesh.load(path, force="mesh")
    except Exception:  # noqa: BLE001 - a prototype: a link without a mesh is just not drawn
        return None
    if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
        return None
    m.apply_transform(np.diag([*np.asarray(scale, float), 1.0]))
    return m


class Scene:
    """Actors of one session in a pyvista plotter; ``set_q`` / ``set_base`` move the robot."""

    def __init__(self, plotter, session):
        self.p, self.s = plotter, session
        r = session.robot
        self.robot = r
        model = r.model
        urdf = str(Path(r.spec.folder) / r.spec.urdf)
        self.gm = pin.buildGeomFromUrdf(model, urdf, pin.GeometryType.VISUAL, None, [str(r.spec.folder)])
        self.gd = pin.GeometryData(self.gm)
        pin.framesForwardKinematics(model, r.data, pin.neutral(model))
        self.T_univ_base = np.asarray(r.data.oMf[r.base_frame_id].homogeneous)
        self.T_world_base = np.asarray(session.T_world_base, float).copy()
        self.q = session.q if session.q is not None else session.robot.home_q()
        self.links: list[tuple[int, object]] = []  # (geometry id, actor)
        for gid, go in enumerate(self.gm.geometryObjects):
            m = _load(getattr(go, "meshPath", ""), go.meshScale)
            if m is not None:
                self.links.append((gid, plotter.add_mesh(to_pv(m), color=ROBOT_COLOR, smooth_shading=True)))
        self.tool_actors = []
        tm = session.tool_model
        if tm is not None:
            T_fh = tm.T_flange_head()
            for hl in tm.links:
                a = plotter.add_mesh(to_pv(hl.mesh), color=TOOL_COLOR, smooth_shading=True)
                self.tool_actors.append((T_fh @ hl.T_head_link, a))
        self.part_mesh = None
        self.part_actor = None
        if session.part is not None:
            self.part_mesh = session.part_mesh()  # part frame
            pd = to_pv(self.part_mesh)
            pd.cell_data["sel"] = np.zeros(pd.n_cells)
            self.part_pd = pd
            self.part_actor = plotter.add_mesh(
                pd,
                scalars="sel",
                cmap=[PART_COLOR, "#f5d90a", "#e5484d"],
                clim=(0, 1),
                show_scalar_bar=False,
                smooth_shading=False,
                pickable=True,
            )
            self.part_actor.user_matrix = np.asarray(session.part.T_world_part, float)
        self.carrier_actors = []
        self._draw_carrier()
        self.place()

    # --- carrier ------------------------------------------------------------------------------

    def _draw_carrier(self, values: dict | None = None) -> None:
        for a in self.carrier_actors:
            self.p.remove_actor(a)
        self.carrier_actors = []
        try:
            c = self.s.carrier()
        except Exception:  # noqa: BLE001
            c = None
        if c is None:
            return
        v = values if values is not None else c.clip(c.values_for_base(self.T_world_base))
        bodies = c.moving_bodies(v) + c.static_bodies()
        for b in bodies:
            a = self.p.add_mesh(to_pv(b.mesh), color=CARRIER_COLOR, opacity=0.9, pickable=False)
            a.user_matrix = np.asarray(b.T, float)
            self.carrier_actors.append(a)

    # --- placing ------------------------------------------------------------------------------

    def place(self) -> None:
        """Re-place the robot and tool for ``self.q`` and ``self.T_world_base``."""
        r = self.robot
        pin.updateGeometryPlacements(r.model, r.data, self.gm, self.gd, np.asarray(self.q, float))
        T_world_univ = self.T_world_base @ np.linalg.inv(self.T_univ_base)
        for gid, a in self.links:
            a.user_matrix = T_world_univ @ np.asarray(self.gd.oMg[gid].homogeneous)
        T_world_flange = self.T_world_base @ r.fk(self.q)
        for T_flange_link, a in self.tool_actors:
            a.user_matrix = T_world_flange @ T_flange_link

    def set_q(self, q) -> None:
        self.q = np.asarray(q, float)
        self.place()

    def set_base(self, T_world_base, carrier_values: dict | None = None) -> None:
        self.T_world_base = np.asarray(T_world_base, float)
        if carrier_values is not None:
            self._draw_carrier(carrier_values)
        self.place()

    def robot_actors(self) -> list:
        return [a for _, a in self.links] + [a for _, a in self.tool_actors]
