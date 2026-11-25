"""v14 #22: the tool optimizer's shape evaluations run their exact checks in the check processes
(GeometrySettings.workers) with the same results as the serial ones. Measured: 702 -> 403 ms
(mobile_amr), 1545 -> 764 ms (gantry_overhead) per evaluation with 3 workers."""

import pytest
import viser

from core.robot import Robot
from opt.parallel import shutdown_all
from opt.tool_eval import _Evaluator
from opt.tool_geometry import GeometrySettings
from tests.helpers import confirm_all, free_port
from ui.stations import part_footprint, world_targets


@pytest.mark.slow
def test_pooled_shape_evaluations_equal_serial_ones():
    from app import build_app

    server = viser.ViserServer(host="127.0.0.1", port=free_port(), verbose=False)
    try:
        app = build_app(server)
        assert app["project"].load_example("mobile_amr")
        s, st_panel = app["session"], app["stations"]
        confirm_all(st_panel)
        st_panel.start(block=True, quick=True)
        sol = min(s.results, key=lambda r: r.cost)
        out = []
        for workers in (1, 2):
            st = GeometrySettings()
            st.workers = workers
            ev = _Evaluator(
                Robot(s.robot.spec),
                s.tool,
                s.resolve(s.tool.urdf) if s.tool.urdf else None,
                s.part_mesh(),
                s.part.T_world_part.copy(),
                s.T_world_base.copy(),
                world_targets(s),
                part_footprint(s),
                st_panel.costs.commit(),
                3,
                st,
                sites=s.sites(),
            )
            ev.max_manip = s.max_manip
            v = s.tool.extension.nominal.model_copy(update={"z": float(s.tool.extension.nominal.z) + 0.002})
            cost, new, res = ev.cost_at_stations(v, sol)
            out.append((round(cost, 9), new.assignment, sorted(new.unreached)))
        assert out[0] == out[1]
    finally:
        shutdown_all()
        server.stop()
