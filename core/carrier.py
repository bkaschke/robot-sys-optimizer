"""Carriers built from primitives (plan § Base mode and carriers, M9).

A carrier is a few extra DOFs that place the robot base (station mode: the carrier stops,
then the arm works). See schema.Base for the frame conventions. This module turns a Base
into: the DOF list and bounds, the robot base pose for given DOF values, the primitive
bodies (moving with the carriage, or static like a rail track), their floor footprint, the
travel metric between stations, and a URDF of the chain.

Bodies come from ``Base.bodies`` (boxes, cylinders and meshes placed freely on the carriage
or fixed in the carrier frame). Older projects use ``chassis``/``riser``/``track`` instead;
``body_list`` converts those, and ``migrate`` rewrites a Base into the body-list form.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from shapely.affinity import affine_transform
from shapely.geometry import MultiPoint, Polygon
from shapely.ops import unary_union

from core.schema import Base, Pose, Primitive
from core.transforms import make_T, pose_to_matrix, rpy_to_matrix

REPO = Path(__file__).resolve().parents[1]
UNIT_SCALE = {"m": 1.0, "mm": 1e-3, "in": 0.0254}
MESH_EXTS = (".stl", ".obj", ".ply")
Resolver = Callable[[str], Path]


def default_resolve(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else REPO / p


@functools.lru_cache(maxsize=32)
def _load_mesh(path: str, mtime: float, units: str) -> trimesh.Trimesh:
    m = trimesh.load(path, force="mesh")
    if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
        raise ValueError(f"{Path(path).name} contains no triangles")
    m.apply_scale(UNIT_SCALE[units])
    return m


def primitive_mesh(p: Primitive, resolve: Resolver | None = None) -> trimesh.Trimesh:
    """Body mesh in its own frame. Box/cylinder: bottom face on z = 0, centred in x/y.
    Mesh bodies keep the file's origin, scaled by ``units``."""
    if p.shape == "mesh":
        path = (resolve or default_resolve)(p.mesh)
        if path.suffix.lower() not in MESH_EXTS:
            raise ValueError(f"unsupported mesh type {path.suffix}; use {', '.join(MESH_EXTS)}")
        if not path.exists():
            raise FileNotFoundError(f"carrier mesh not found: {p.mesh}")
        return _load_mesh(str(path), path.stat().st_mtime, p.units).copy()
    if p.shape == "box":
        m = trimesh.creation.box(extents=p.size)
        m.apply_translation((0, 0, p.size[2] / 2))
    else:
        m = trimesh.creation.cylinder(radius=p.radius, height=p.height, sections=32)
        m.apply_translation((0, 0, p.height / 2))
    return m


def primitive_height(p: Primitive) -> float:
    return p.size[2] if p.shape == "box" else p.height


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", name) or "body"


def aligned_track_pose(base: Base, part_fp) -> Pose:
    """Rail / gantry frame turned along the part's long axis (the long side of the part
    footprint's minimum-area rectangle) and centred on the part along that axis. The track
    keeps its height, its side of the part and its distance from the part's centre line."""
    rect = part_fp.minimum_rotated_rectangle
    c4 = np.asarray(rect.exterior.coords)[:4]
    edges = np.roll(c4, -1, axis=0) - c4
    u = edges[int(np.argmax(np.linalg.norm(edges, axis=1)))]
    u = u / max(np.linalg.norm(u), 1e-12)
    T = pose_to_matrix(base.pose)
    if u @ T[:2, 0] < 0:  # keep the track's current direction (no 180 deg flip)
        u = -u
    n = np.array([-u[1], u[0]])
    centre = np.asarray(rect.centroid.coords[0])
    lateral = float((T[:2, 3] - centre) @ n)  # keep the side and the distance
    origin = centre + lateral * n
    roll, pitch = base.pose.rpy[0], base.pose.rpy[1]
    return Pose(
        xyz=(float(origin[0]), float(origin[1]), base.pose.xyz[2]),
        rpy=(roll, pitch, float(np.arctan2(u[1], u[0]))),
    )


def body_list(base: Base) -> list[Primitive]:
    """The carrier's bodies with unique names. Legacy chassis/riser/track are converted:
    the riser sits on the chassis top, the track is centred on the rail travel range."""
    if base.bodies:
        from core.carrier_axis import stretched

        out = stretched(base, list(base.bodies))  # v7 round 2: bodies that follow an axis length
    else:
        out = []
        if base.chassis is not None:
            out.append(
                base.chassis.model_copy(update={"name": base.chassis.name or "chassis", "attach": "carriage"})
            )
            if base.riser is not None:
                z = primitive_height(base.chassis)
                upd = {"name": base.riser.name or "riser", "attach": "carriage", "pose": Pose(xyz=(0, 0, z))}
                out.append(base.riser.model_copy(update=upd))
        if base.track is not None and base.carrier == "rail" and base.joints.x is not None:
            lo, hi = base.joints.x
            upd = {
                "name": base.track.name or "track",
                "attach": "fixed",
                "pose": Pose(xyz=((lo + hi) / 2, 0, 0)),
            }
            out.append(base.track.model_copy(update=upd))
    seen: set[str] = set()
    named = []
    for k, b in enumerate(out):
        n = safe_name(b.name or f"{b.shape}{k + 1}")
        while n in seen:
            n = f"{n}_{k + 1}"
        seen.add(n)
        named.append(b.model_copy(update={"name": n}))
    return named


def migrate(base: Base) -> Base:
    """Same carrier in body-list form (chassis/riser/track moved into ``bodies``)."""
    d = base.model_dump()
    d.update(bodies=[b.model_dump() for b in body_list(base)], chassis=None, riser=None, track=None)
    return Base.model_validate(d)


def body_top(p: Primitive, resolve: Resolver | None = None) -> np.ndarray:
    """Centre of the top of a body's bounding box, in its parent (carriage) frame: where a
    robot mounted 'on top of' the body sits."""
    m = primitive_mesh(p, resolve)
    T = pose_to_matrix(p.pose)
    w = m.vertices @ T[:3, :3].T + T[:3, 3]
    lo, hi = w.min(axis=0), w.max(axis=0)
    return np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2]])


@dataclass
class Body:
    name: str
    mesh: trimesh.Trimesh  # in its own frame
    T: np.ndarray  # world pose of that frame
    coll: trimesh.Trimesh | None = None  # its collision mesh, when it has its own

    @property
    def collision(self) -> trimesh.Trimesh:
        return self.mesh if self.coll is None else self.coll


def lift_levels(lo: float, hi: float, step: float = 0.25) -> np.ndarray:
    """Lift heights the planner seeds stops at: every ``step``, 2 to 6 levels, ends included."""
    if hi <= lo:
        return np.array([lo])
    n = int(np.clip(round((hi - lo) / step) + 1, 2, 6))
    return np.linspace(lo, hi, n)


class AxisFollow:
    """fn(T_world_base) -> T_base_body for a body on a gantry's X axis (a class, not a
    closure, so collision scenes can be rebuilt in worker processes: v8 T2)."""

    def __init__(self, T_mount: np.ndarray, T_frame: np.ndarray, T_axis_body: np.ndarray):
        self.M_inv, self.F_inv = np.linalg.inv(T_mount), np.linalg.inv(T_frame)
        self.T_frame, self.T_ab = T_frame, T_axis_body

    def __call__(self, T_world_base: np.ndarray) -> np.ndarray:
        x = float((self.F_inv @ T_world_base @ self.M_inv)[0, 3])
        T_axis = self.T_frame @ make_T(p=(x, 0, 0))
        return np.linalg.inv(T_world_base) @ T_axis @ self.T_ab


class Carrier:
    def __init__(
        self, base: Base, T_world_base_static: np.ndarray | None = None, resolve: Resolver | None = None
    ):
        self.base = base
        self.resolve = resolve
        self.specs = body_list(base)
        if base.carrier != "gantry" or base.mode != "movable":  # one axis: the bridge is the carriage
            self.specs = [
                p.model_copy(update={"attach": "carriage"}) if p.attach == "x_axis" else p for p in self.specs
            ]
        self._meshes: dict[int, trimesh.Trimesh] = {}
        self.kind = base.carrier if base.mode == "movable" else "static"
        self.T_static = np.eye(4) if T_world_base_static is None else np.asarray(T_world_base_static, float)
        self.T_frame = pose_to_matrix(base.pose)
        self.T_mount = pose_to_matrix(base.T_mount)
        j = base.joints
        names = {"static": [], "rail": ["s"], "gantry": ["x", "y"], "mobile": ["x", "y", "yaw"]}[self.kind]
        if self.kind != "static" and j.lift is not None:
            names = [*names, "lift"]
        self.dofs = names
        rng = {
            "s": j.x,
            "x": j.x,
            "y": j.y,
            "lift": j.lift,
            "yaw": tuple(np.radians(j.yaw_deg)) if j.yaw_deg is not None else (-np.pi, np.pi),
        }
        self.bounds = np.array([rng[n] for n in names], float).reshape(-1, 2)

    # --- kinematics ------------------------------------------------------------------------

    def clip(self, v: dict) -> dict:
        return {
            n: float(np.clip(v.get(n, lo), lo, hi))
            for n, (lo, hi) in zip(self.dofs, self.bounds, strict=True)
        }

    def T_world_carriage(self, v: dict) -> np.ndarray:
        if self.kind == "rail":
            return self.T_frame @ make_T(p=(v["s"], 0, 0))
        if self.kind == "gantry":
            return self.T_frame @ make_T(p=(v["x"], v["y"], 0))
        if self.kind == "mobile":
            return make_T(rpy_to_matrix((0, 0, v["yaw"])), (v["x"], v["y"], 0))
        return self.T_static @ np.linalg.inv(self.T_mount)

    def T_world_axis(self, v: dict) -> np.ndarray:
        """Frame of the bodies on the X axis (a gantry bridge: moves in x, not in y)."""
        if self.kind == "gantry":
            return self.T_frame @ make_T(p=(v["x"], 0, 0))
        return self.T_world_carriage(v)

    def T_world_base(self, v: dict) -> np.ndarray:
        if self.kind == "static":
            return self.T_static
        return self.T_world_carriage(v) @ make_T(p=(0, 0, v.get("lift", 0.0))) @ self.T_mount

    def values_for_base(self, T_world_base: np.ndarray) -> dict:
        """Best-effort inverse (GUI): DOF values whose base pose is closest to T_world_base."""
        if self.kind == "static":
            return {}
        T_c = T_world_base @ np.linalg.inv(self.T_mount)
        if self.kind == "mobile":
            v = {"x": T_c[0, 3], "y": T_c[1, 3], "yaw": float(np.arctan2(T_c[1, 0], T_c[0, 0]))}
        else:
            local = np.linalg.inv(self.T_frame) @ T_c
            v = {"s": local[0, 3]} if self.kind == "rail" else {"x": local[0, 3], "y": local[1, 3]}
        return self.clip(v)

    # --- bodies ------------------------------------------------------------------------------

    def mesh(self, k: int) -> trimesh.Trimesh:
        if k not in self._meshes:
            self._meshes[k] = primitive_mesh(self.specs[k], self.resolve)
        return self._meshes[k]

    def collision_mesh(self, k: int) -> trimesh.Trimesh | None:
        """Body k's own collision mesh (``Primitive.collision_mesh``), or None."""
        p = self.specs[k]
        if not p.collision_mesh:
            return None
        key = ("collision", k)
        if key not in self._meshes:
            try:
                self._meshes[key] = primitive_mesh(
                    Primitive(shape="mesh", mesh=p.collision_mesh), self.resolve
                )
            except (OSError, ValueError) as err:  # missing / broken: the visual mesh is checked
                self._meshes[key] = None
                self._meshes[("collision error", k)] = str(err)
        if self._meshes[key] is None:  # v14 #8: said every time it is used, not only the first
            from core.geom_warnings import warn

            why = self._meshes.get(("collision error", k), "")
            warn(
                f"carrier body {p.name}: collision mesh could not be read ({why}): its visual mesh is checked"
            )
        return self._meshes[key]

    def _bodies(self, attach: str, T_parent: np.ndarray) -> list[Body]:
        return [
            Body(p.name, self.mesh(k), T_parent @ pose_to_matrix(p.pose), self.collision_mesh(k))
            for k, p in enumerate(self.specs)
            if p.attach == attach
        ]

    def moving_bodies(self, v: dict) -> list[Body]:
        """Bodies on the X axis (bridge), the carriage and the lift stage (world poses for DOF
        values v)."""
        if self.kind == "static":
            return []
        Tc = self.T_world_carriage(v)
        return (
            self._bodies("x_axis", self.T_world_axis(v))
            + self._bodies("carriage", Tc)
            + self._bodies("lift", Tc @ make_T(p=(0, 0, v.get("lift", 0.0))))
        )

    def axis_follow(self, T_axis_body: np.ndarray):
        """fn(T_world_base) -> T_base_body for a body on the X axis (core.collision re-places
        it per base pose: the bridge stays put in y while the carriage moves along it)."""
        return AxisFollow(self.T_mount, self.T_frame, T_axis_body)

    def local_footprint(self) -> Polygon | None:
        """Carriage-frame outline of the carriage and lift-stage bodies (the lift moves along
        the carriage z axis, so the outline does not depend on it)."""
        I4 = np.eye(4)
        return self._local("fp", lambda: self._hulls(self._bodies("carriage", I4) + self._bodies("lift", I4)))

    def static_bodies(self) -> list[Body]:
        """Bodies fixed in the carrier frame (rail track, gantry beams, ...)."""
        if self.kind == "static":
            return []
        return self._bodies("fixed", self.T_frame)

    @staticmethod
    def _hulls(bodies: list[Body]) -> Polygon | None:
        polys = []
        for body in bodies:
            w = body.mesh.vertices @ body.T[:3, :3].T + body.T[:3, 3]
            polys.append(MultiPoint(w[:, :2]).convex_hull)
        return unary_union(polys) if polys else None

    def _local(self, key: str, make):
        """Cached geometry computed in the carriage frame (the bodies are rigid in it)."""
        cache = self.__dict__.setdefault("_local_cache", {})
        if key not in cache:
            cache[key] = make()
        return cache[key]

    def _moved(self, poly: Polygon | None, T: np.ndarray) -> Polygon | None:
        """Carriage-frame polygon -> world xy, for a carriage pose that only turns about z."""
        if poly is None:
            return None
        return affine_transform(poly, [T[0, 0], T[0, 1], T[1, 0], T[1, 1], T[0, 3], T[1, 3]])

    def footprint(self, v: dict) -> Polygon | None:
        """Floor footprint (union of each body's convex hull) at DOF values v. The carriage
        outline is computed once in the carriage frame and moved, which keeps the planner's
        standoff filter (thousands of candidates) and the GUI jog cheap."""
        if self.kind == "static":
            return None
        Tc = self.T_world_carriage(v)
        if abs(Tc[2, 2] - 1.0) > 1e-9:  # tilted carriage: project the bodies directly
            moving = self._hulls(self.moving_bodies(v))
        else:
            moving = self._moved(self.local_footprint(), Tc)
        static = self._local("fp_static", lambda: self._hulls(self.static_bodies()))
        axis = None
        if any(p.attach == "x_axis" for p in self.specs):
            Ta = self.T_world_axis(v)
            if abs(Ta[2, 2] - 1.0) > 1e-9:
                axis = self._hulls(self._bodies("x_axis", Ta))
            else:
                axis = self._moved(
                    self._local("fp_axis", lambda: self._hulls(self._bodies("x_axis", np.eye(4)))), Ta
                )
        polys = [p for p in (moving, axis, static) if p is not None]
        if not polys:
            return None
        return polys[0] if len(polys) == 1 else unary_union(polys)

    # --- planning helpers ----------------------------------------------------------------------

    def travel(self, a: dict, b: dict) -> float:
        """Carrier travel between two stops; the lift moves at the same time as the other
        axes (the longer of the two counts)."""
        d = 0.0
        if self.kind == "rail":
            d = abs(a["s"] - b["s"])
        elif self.kind == "gantry":
            d = max(abs(a["x"] - b["x"]), abs(a["y"] - b["y"]))  # both axes move at once
        elif self.kind == "mobile":
            d = float(np.hypot(a["x"] - b["x"], a["y"] - b["y"]))  # straight line (v1)
        if "lift" in a and "lift" in b:
            d = max(d, abs(a["lift"] - b["lift"]))
        return d

    def samples(
        self, step: float, yaw_steps: int = 4, lift_step: float = 0.25, anchor: dict | None = None
    ) -> list[dict]:
        """Grid of DOF values: ``step`` along the travel axes, ``yaw_steps`` headings, lift
        heights every ``lift_step`` (2 to 6 levels, ends included). ``anchor`` (v12 #20): DOF ->
        offset; that axis's values are offset + k * step (inside the travel) instead of starting at
        its low end, so frames placed on one world lattice share their stops."""
        if self.kind == "static":
            return [{}]
        axes = []
        for n, (lo, hi) in zip(self.dofs, self.bounds, strict=True):
            if n == "yaw":
                full = hi - lo >= 2 * np.pi - 1e-6
                k = yaw_steps if hi > lo else 1
                axes.append(np.linspace(lo, hi, k, endpoint=not full) if k > 1 else np.array([lo]))
            elif n == "lift":
                axes.append(lift_levels(lo, hi, lift_step))
            elif anchor is not None and n in anchor and hi > lo:
                first = anchor[n] + np.ceil((lo - anchor[n]) / step - 1e-9) * step
                vals = np.arange(first, hi + 1e-9, step)
                axes.append(vals if len(vals) else np.array([lo]))
            else:
                axes.append(np.arange(lo, hi + 1e-9, step) if hi > lo else np.array([lo]))
        grid = np.meshgrid(*axes, indexing="ij")
        return [
            dict(zip(self.dofs, map(float, vals), strict=True))
            for vals in zip(*(g.ravel() for g in grid), strict=True)
        ]

    def footprint_moving(self, v: dict) -> Polygon:
        """Support polygon: convex hull of the carriage bodies that reach the floor (lowest
        within 20 mm of the lowest carriage point), e.g. the chassis or the wheels."""

        def support(bodies: list[Body]) -> Polygon:
            world = [b.mesh.vertices @ b.T[:3, :3].T + b.T[:3, 3] for b in bodies]
            if not world:
                raise ValueError("carrier has no carriage bodies")
            z0 = min(w[:, 2].min() for w in world)
            pts = np.vstack([w for w in world if w[:, 2].min() <= z0 + 0.02])
            return MultiPoint(pts[:, :2]).convex_hull

        Tc = self.T_world_carriage(v)
        if abs(Tc[2, 2] - 1.0) > 1e-9:
            return support(self.moving_bodies(v))
        return self._moved(self._local("support", lambda: support(self._bodies("carriage", np.eye(4)))), Tc)

    # --- URDF ---------------------------------------------------------------------------------

    def urdf(self) -> str:
        """Carrier chain world -> DOF joints -> carriage -> mount (core.carrier_urdf)."""
        from core.carrier_urdf import carrier_urdf

        return carrier_urdf(self)
