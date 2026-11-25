"""v14 #11: the tool optimizer scores a plan at fixed stops with the station planner's J
(carrier travel, standoff and station areas included: on rails, gantries and mobile bases the two
costs used to differ, and opt.tool_alternate compared them with each other)."""

import pytest
import viser

from core.robot import Robot
from opt.tool_eval import _Evaluator
from opt.tool_geometry import GeometrySettings
from tests.helpers import free_port
from ui.staleness import STEP_COMPONENTS, confirm_step
from ui.stations import part_footprint, world_targets


@pytest.fixture(scope="module")
def app():
    from app import build_app

    server = viser.ViserServer(host="127.0.0.1", port=free_port(), verbose=False)
    st = build_app(server)
    assert st["project"].load_example("rail_long_part")
    yield st
    server.stop()


def test_tool_cost_at_the_planners_stops_is_the_planners_cost(app):
    s, stations = app["session"], app["stations"]
    for step in STEP_COMPONENTS:
        confirm_step(s, step)
    stations.start(block=True, quick=True)
    sol = min((r for r in s.results if len(r.stations) > 1), key=lambda r: r.cost)
    st = GeometrySettings()
    st.planner.zoning, st.planner.areas = False, False  # what the quick plan used
    ev = _Evaluator(
        Robot(s.robot.spec),
        s.tool,
        s.resolve(s.tool.urdf) if s.tool.urdf else None,
        s.part_mesh(),
        s.part.T_world_part.copy(),
        s.T_world_base.copy(),
        world_targets(s),
        part_footprint(s),
        stations.costs.commit(),
        3,
        st,
        sites=s.sites(),
    )
    ev.max_manip = s.max_manip
    cost, new, _res = ev.cost_at_stations(s.tool.extension.nominal, sol)
    assert new.breakdown["travel"] == pytest.approx(sol.breakdown["travel"]) and sol.breakdown["travel"] > 0
    assert new.breakdown["standoff"] == pytest.approx(sol.breakdown["standoff"])
    assert cost == pytest.approx(sol.cost, rel=1e-6)
