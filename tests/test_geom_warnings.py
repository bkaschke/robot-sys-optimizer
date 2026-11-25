"""v14 #8: a collision mesh that cannot be read is reported, not replaced silently."""

import trimesh

from core import geom_warnings
from core.collision_config import CollisionConfig, part_low


def test_broken_part_collision_mesh_is_reported(tmp_path):
    geom_warnings.drain()
    bad = tmp_path / "part_low.stl"
    bad.write_bytes(b"not a mesh")
    box = trimesh.creation.box((0.2, 0.2, 0.2))
    m = part_low(box, CollisionConfig(part_low=str(bad)))
    assert len(m.faces) > 0  # still falls back to the simplified visual mesh
    ws = geom_warnings.drain()
    assert len(ws) == 1 and "part_low.stl" in ws[0] and "simplified part mesh" in ws[0]
    part_low(box, CollisionConfig(part_low=str(bad)))
    part_low(box, CollisionConfig(part_low=str(bad)))
    assert len(geom_warnings.drain()) == 1  # once per job, not once per scene
    assert geom_warnings.drain() == []


def test_broken_carrier_collision_mesh_is_reported_each_job(tmp_path):
    from core.carrier import Carrier
    from core.schema import Primitive

    geom_warnings.drain()
    body = Primitive(
        name="column", shape="box", size=(0.2, 0.2, 1.0), collision_mesh=str(tmp_path / "gone.stl")
    )
    c = Carrier.__new__(Carrier)  # only the body list and the mesh cache are needed here
    c.specs, c.resolve, c._meshes = [body], None, {}
    assert c.collision_mesh(0) is None
    assert any("column" in w for w in geom_warnings.drain())
    assert c.collision_mesh(0) is None  # cached, still reported for the next job
    assert any("column" in w for w in geom_warnings.drain())
