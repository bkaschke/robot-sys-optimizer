# Robot Cell Optimizer: Funding Request

Dec 1, 2026 · @Ben

We have built working software that designs a robot cell in minutes instead of weeks: it decides where the robot stands, how long its tool must be, and which robot fits, then proves every point is reachable without collision. We are asking for funding to pilot it on live projects and harden it for team-wide use.

## The problem

Every robot cell starts with three questions: where does the robot stand, what tool does it carry, and can it reach every point on the part? Today an engineer answers them by trial and error in a simulator: place the robot, check reach, move it, change the tool, check again.

- **It is slow.** A layout study for a sanding, scanning or grinding cell takes days to weeks of senior engineering time, and starts over when the part, robot or tool changes.
- **It finds a workable answer, not the best one.** Nobody tries hundreds of base positions, tool lengths and robot models by hand, so we over-buy robots, add rail length or stations, and build longer, heavier tools than needed.
- **Problems surface late.** Reach gaps, collisions and joint flips often appear at commissioning, when changes cost the most.
- **Quotes are guesses.** Sales and application engineers commit to cell size, robot model and cycle time before anyone has proven they work.

## What it does

The engineer supplies the part, the points to work and the equipment options; the software searches tool shape, robot positions and every point together, and returns ranked, verified options.

```mermaid
flowchart LR
    IN["<b>You provide</b><br/>Part CAD and target points<br/>Robots to consider<br/>Rough tool design<br/>Rail, gantry or mobile base<br/>Keep-out zones and limits"]
    subgraph OPT["The optimizer searches"]
        direction TB
        L1["<b>1 Tool geometry</b><br/>shortest tool that fits"]
        L2["<b>2 Robot positions</b><br/>fewest stops, no collisions"]
        L3["<b>3 Every target point</b><br/>reach, clearance, joint flips"]
        L1 --> L2 --> L3
    end
    OUT["<b>You get</b><br/>Ranked layouts with cost<br/>Tool length and CAD (STEP)<br/>Cycle time per option<br/>Robot program drafts<br/>PDF customer report"]
    IN --> OPT --> OUT
```

Each layer checks the one inside it, so every option it returns has already been proven point by point, not estimated.

## Why not buy an off-the-shelf tool

Commercial simulators check a layout an engineer has already chosen. The optimizer searches for the layout, the tool and the robot together, then hands the result to those simulators for final checks. It complements them rather than replacing them.

| | Off-the-shelf simulation and offline programming (RobotStudio, ROBOGUIDE, RoboDK, Process Simulate, Visual Components) | Robot Cell Optimizer |
| --- | --- | --- |
| Core job | Verify and program a layout you propose | Search thousands of layouts and pick the best by cost |
| Robot brands | Vendor tools cover one brand; multi-brand suites are licensed per seat | UR, FANUC CRX, ABB GoFa and PoWa built in, any robot model can be added; compares robots side by side |
| End-of-arm tool | A fixed CAD input | Designs the tool: shortest length, bend and mounting that reach every point; exports CAD (STEP) |
| Rails, gantries, mobile bases | You model them and place each stop | Places the rail or gantry frame and plans every stop automatically |
| Joint flips and reconfigurations | Found while programming | Minimized during planning |
| Fixture and positioning error | Checked by hand, if at all | Built-in tolerance check and a planning mode that stays robust to it |
| Many part variants | One study at a time | Batch runs a folder of parts and writes a report per part |
| Cost and control | Per-seat licences; vendor sets the roadmap | Owned in-house; no seat fees; we set the roadmap |

Some enterprise suites offer reach-based placement aids. None we know of optimizes tool geometry, stations and robot choice together; we will confirm that in vendor demos during the pilot. We keep a simulator seat for controller-accurate validation: the optimizer exports URScript, FANUC TP and ABB RAPID programs to check there.

## Key features

The software runs in a web browser on a normal engineering PC, including an offline copy for PCs without internet.

| Feature | What it does | Main users |
| --- | --- | --- |
| Station planner | Finds the fewest robot positions (stations) that reach every target point, with no collisions | Robotics engineers, application engineers |
| Base placement map | Heat map of where on the floor the robot can stand and reach the whole part | Application engineers |
| Rail and gantry placement | Places a 7th-axis rail, floor gantry or overhead gantry around the part, then plans its stops | Robotics engineers |
| Mobile robots and lifts | Plans stops for a mobile base, keeps it a safe distance from the part and routes it around keep-out zones | Robotics engineers, industrial engineers |
| Tool designer | Finds the shortest, simplest end-of-arm tool that still reaches everything; snaps to standard tube sizes and bend angles; exports STEP and an ISO flange plate | Mechanical and tooling designers |
| Compare setups | Plans the same job with several robots, tools and axis types and ranks them on stations, cycle time and cost | Application engineers, engineering managers |
| Cycle time estimate | Times every move, carrier drive and settle; reorders points to cut arm motion | Industrial engineers, application engineers |
| Path planning and playback | Builds sanding, scanning or grinding paths (zigzag, spiral, contour and more) and plays them back in 3D | Robot programmers |
| Joint-flip control | Groups points so the arm does not switch configuration mid-pass | Robot programmers |
| Tolerance and edge checks | Tests whether the plan survives fixture and positioning error, and checks the gaps between points and stations | Robotics engineers, quality |
| Safety envelope | Draws each stop's reach envelope and suggests a fence outline (a layout aid, not a risk assessment) | Safety engineers |
| Batch runs | Plans a folder of part variants overnight, one report per part | Application engineers, industrial engineers |
| Exports | Robot program drafts (UR, FANUC, ABB), user frames, point CSV, tool URDF and STEP, PDF customer report | Robot programmers, sales, customers |

## Who saves time, and where

The biggest savings go to application engineers at the quote stage and robotics engineers at layout, where studies now take days. The hours below are our estimates; the pilot will measure them.

| Role | Task today | With the optimizer | Estimated time per project |
| --- | --- | --- | --- |
| Application / sales engineers | Hand-built feasibility study to quote robot model, cell size and cycle time | Run Compare setups and print the customer report | 2–5 days → under 1 day |
| Robotics / automation engineers | Iterate base positions, rail length and stations in a simulator | Station planner and rail or gantry placement propose and verify the layout | 1–3 weeks → 2–3 days |
| Mechanical / tooling designers | Design the end-of-arm tool, then learn at reach checks it is too short or collides | Tool designer gives length, bend and mounting before CAD starts | 2–4 redesign loops → 0–1 |
| Industrial engineers | Estimate cycle time from rules of thumb; compare cell options on paper | Cycle time per plan; ranked comparison of robots and axis types; batch runs for part families | Days → hours |
| Robot programmers / integrators | Find reach gaps and joint flips while programming or on site | Flip-free paths, user frames and program drafts to load into the vendor simulator | Fewer on-site fixes (to measure) |
| Safety engineers | Draw reach envelopes and fence lines by hand | Envelope and suggested fence per stop as a starting point | Hours → minutes |
| Engineering managers | Approve layouts with little evidence that they are best | Side-by-side options with cost, cycle time and risk | Faster, better-founded decisions |

The largest gain may not be hours: it is fewer robots, shorter rails, lighter tools and fewer late changes on cells we build.

## Proof so far

The software works today: it was built in about three weeks (Nov 4–24, 2026) over 14 iterations and is covered by more than 600 automated tests. The results below were measured on its example cells, not yet on a production project.

| Result | Measured |
| --- | --- |
| Full station plan, robot on a 6 m rail | About 8 seconds |
| Full station plan, mobile robot | About 13 seconds |
| Cycle time from smarter point order, rail cell | 128 s → 83 s (−35%), arm reconfigurations 4 → 0 |
| Cycle time from smarter point order, overhead gantry | 467 s → 339 s (−27%) |
| Robust plan with the part up to ±350 mm / 4° off | Every point reached in 47% of samples, vs 37% for a standard plan |
| Robots supported | UR10e, UR20, UR30; FANUC CRX-10/20/30; ABB GoFa 10/12, PoWa 30; any robot model can be added |

## The ask

We request **[$ amount]** for a 90-day pilot and hardening phase. The software already exists, so the money buys proof on real work, not development from scratch.

| Use | What it covers | Share |
| --- | --- | --- |
| Pilot on live projects | Engineer time to run 2–3 current or recent cells through the optimizer and compare with how they were designed | [ ]% |
| Validation | Check exported programs in the vendor simulators and on one real robot; test on our own part CAD | [ ]% |
| Hardening and rollout | Installation for IT, a second developer for continuity, training for the first users | [ ]% |
| Licences and review | Review of robot model licences; one simulator seat for final checks if we lack one | [ ]% |

**90-day plan**

1. Weeks 1–2: pick the pilot cells; record the hours and outcomes of their original design.
2. Weeks 3–8: run them through the optimizer; check results in the vendor simulator and on one robot.
3. Weeks 9–12: train first users; report measured savings and a go / no-go for team-wide use.

**Success criteria:** layout study time cut by at least half; plans equal or better than the original on robots, stations, tool length and cycle time; no reach or collision surprises on pilot cells.

## Risks and open questions

| Risk | Mitigation |
| --- | --- |
| Not yet proven on production parts and controllers | The pilot exists to prove it; vendor simulators stay the final check |
| One developer today | Funding a second developer; the code is documented and fully tested |
| Robot model licences (UR terms; ABB models from a third-party source) | Licence review in the pilot; use vendor-supplied models where needed |
| Very large customer CAD may be slow in the browser view | Mesh simplification is built in; a desktop viewer prototype is ready if needed |

Open questions for leadership: the funding amount, which 2–3 projects to pilot, and who sponsors the go / no-go review.
