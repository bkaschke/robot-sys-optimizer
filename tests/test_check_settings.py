"""v14 #5: one joint margin / clearance (Optimize -> Check) for every exact check: the check
itself, the station planner, its check workers and the tool optimizer (they used the defaults,
so a 20 mm clearance set by the user was ignored by the planners)."""

import numpy as np
import pytest
import viser

from core.robot import Robot
from core.schema import Weights
from opt.parallel import CheckerSpec
from opt.tool_eval import _Evaluator
from opt.tool_geometry import GeometrySettings
from tests.helpers import free_port
from ui.plan_job import build_checker
from ui.stations import part_footprint, world_targets


@pytest.fixture(scope="module")
def app():
    from app import build_app

    server = viser.ViserServer(host="127.0.0.1", port=free_port(), verbose=False)
    st = build_app(server)
    assert st["project"].load_example("rail_long_part")
    st["optimize"].clearance.value = 25.0
    st["optimize"].joint_margin.value = 8.0
    yield st
    server.stop()


def _margins(checker) -> set:
    sc = checker.scene
    return {round(sc.gd.collisionRequests[k].security_margin, 6) for k in sc.pairs.robot_part}


def test_planners_use_the_check_panel(app):
    check = app["optimize"].check_settings()
    assert app["stations"].check_settings().clearance == pytest.approx(0.025)
    assert app["tool_opt"].check_settings() == check
    s = app["session"]
    robot = Robot(s.robot.spec)
    c = build_checker(s, robot, s.sites(), 1, lambda *a: None, lambda *a: None, check)
    assert c.settings.joint_margin_deg == 8.0 and _margins(c) == {0.025}
    default = build_checker(s, robot, s.sites(), 1, lambda *a: None, lambda *a: None)
    assert _margins(default) == {0.01}  # unchanged without settings
    spec = CheckerSpec(
        robot.spec, s.tool_model, s.part_mesh(), s.T_world_base, s.part.T_world_part, check=check
    )
    w = spec.build()  # what a check worker builds
    assert w.settings.clearance == pytest.approx(0.025) and _margins(w) == {0.025}


def test_tool_optimizer_uses_the_check_panel(app):
    s = app["session"]
    st = GeometrySettings()
    st.check = app["optimize"].check_settings()
    ev = _Evaluator(
        Robot(s.robot.spec),
        s.tool,
        s.resolve(s.tool.urdf) if s.tool.urdf else None,
        s.part_mesh(),
        s.part.T_world_part.copy(),
        s.T_world_base.copy(),
        world_targets(s),
        part_footprint(s),
        Weights(),
        3,
        st,
        sites=s.sites(),
    )
    c = ev.checker(s.tool.extension.nominal)
    assert c.settings.joint_margin_deg == 8.0 and _margins(c) == {0.025}
    assert np.allclose(c.lo, c.robot.lower + np.radians(8.0))
