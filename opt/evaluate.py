"""One cost of a verified plan (v14 #11).

The station planner (``opt.placement`` ``finish``) and the tool optimizer at fixed stops
(``opt.tool_eval._Evaluator.cost_at_stations``) each computed J with their own copy of the same
steps; the tool optimizer's left out the carrier travel, the standoff penalty and the station
areas, so on rails, gantries and mobile bases its J was not the planner's J, and the two were
compared with each other (``opt.tool_alternate``). Both now call ``plan_cost``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PlanCost:
    cost: float
    breakdown: dict
    unreached: list[int]
    T_stations: list  # world pose of each stop
    cycle_s: float
    assignment: dict = field(default_factory=dict)
    results: dict = field(default_factory=dict)
    split: list = field(default_factory=list)  # stops split into areas (opt.areas)


def areas_for(checker, t, stations, sites, assignment, results, st, hint=None, say=None, f: float = 0.0):
    """Each stop's points one connected area (``st.areas``, more than one stop)."""
    if not (st.areas and len(stations) > 1):
        return assignment, results, []
    from opt.areas import make_areas

    if say is not None:
        say(f"station areas k={len(stations)}", f)
    return make_areas(checker, t, stations, sites, assignment, results, hint=hint)


def plan_cost(
    checker,
    t,
    stations: list[dict],
    sites,
    assignment: dict,
    results: dict,
    zones: list,
    weights,
    st,
    tool_length: float,
    L_ref: float,
    max_manip: float,
) -> PlanCost:
    """J of a verified plan (``results`` from the exact checker, ``zones`` from zoning or [])."""
    from opt.cost import cost_breakdown, cycle_estimate, wrap_excess
    from opt.station_checks import path_travel
    from opt.zoning import arm_motion, config_changes, stop_sequences, zone_counts

    unreached = sorted(pid for pid, r in results.items() if r.status == "unreachable")
    groups, flips = zone_counts(zones)
    seqs = stop_sequences(checker, t, assignment, results, zones)
    if not zones:  # v6: unzoned plans pay for their configuration changes too
        groups = config_changes(seqs)
    Tst = [sites.T(v) for v in stations]
    penalty = float(np.mean([sites.accept(v)[1] for v in stations])) if stations else 0.0
    cyc = cycle_estimate(seqs, results, stations, sites, checker.robot, st.cycle, st.speed_zones, t)["total"]
    cost, breakdown = cost_breakdown(
        list(results.values()),
        len(unreached),
        np.array([T[:2, 3] for T in Tst]).reshape(-1, 2),
        weights,
        tool_length,
        L_ref,
        max_manip,
        travel=path_travel(stations, sites),
        standoff_penalty=penalty,
        groups=groups,
        wrist_flips=flips,
        motion=arm_motion(seqs, results),
        cycle_s=cyc,
        wrap=wrap_excess(seqs, results, st.wrap_limit_deg),
    )
    return PlanCost(cost, breakdown, unreached, Tst, cyc, assignment, results)
