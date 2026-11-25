"""Measurements of the Qt / VTK prototype (v14 task 26): what can be timed without a person.
Written to proto/qt_viewer/measurements.json and printed; the window then closes.

- shown: process start -> robot + part drawn (s);
- orbit: frames per second while the camera turns (each frame rendered);
- playback: frames per second stepping through the first plan with joint solutions;
- pick: one face pick + region grow (ms) at the centre of the part;
- box select on a dense mesh (~80k faces, a sphere standing in for a real part) (ms);
- memory: resident set size of the process (MB).
"""

from __future__ import annotations

import ctypes
import json
import time
from ctypes import wintypes
from pathlib import Path

OUT = Path(__file__).with_name("measurements.json")


def rss_mb() -> float:
    """Working set of this process (Windows; 0 elsewhere)."""
    try:

        class PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        k32.GetCurrentProcess.restype = wintypes.HANDLE  # a 64-bit pseudo handle, not an int
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return 0.0
        return pmc.WorkingSetSize / 2**20
    except Exception:  # noqa: BLE001
        return 0.0


def _fps(render, n: int) -> float:
    t0 = time.perf_counter()
    for i in range(n):
        render(i)
    return n / (time.perf_counter() - t0)


def run_measurements(w, t_shown: float, app) -> dict:
    import pyvista as pv

    p = w.plotter
    out = {"shown_s": round(t_shown, 2), "memory_mb": round(rss_mb())}
    cam = p.camera

    def orbit(_i):
        cam.Azimuth(3)
        p.render()

    out["orbit_fps"] = round(_fps(orbit, 120), 1)
    # playback: plan first when the project has no joint solutions
    if not any(w.s.result_points.values()):
        w.plan()
        while w._thread is not None and w._thread.isRunning():
            app.processEvents()
            time.sleep(0.05)
        app.processEvents()
        out["plan_s"] = round(time.perf_counter() - w._t_plan, 1)
    n = w.playback.load(w.s.results[0]) if w.s.results else 0
    if n:
        k = min(n, 200)
        out["playback_fps"] = round(_fps(lambda i: w.playback.show(i % n), k), 1)
    # pick at the part's centre on screen
    if w.scene.part_actor is not None:
        c = w.scene.part_actor.GetCenter()
        p.renderer.SetWorldPoint(*c, 1.0)
        p.renderer.WorldToDisplay()
        x, y, _ = p.renderer.GetDisplayPoint()
        t0 = time.perf_counter()
        f = w.picker.face_at(int(x), int(y))
        if f is not None:
            from core.mesh_select import grow_region

            grow_region(w.scene.part_mesh, f, 15.0)
        out["pick_ms"] = round(1000 * (time.perf_counter() - t0), 1)
        out["pick_hit"] = f is not None
    # box select on ~80k faces
    sphere = pv.Icosphere(radius=0.5, nsub=6)  # 81920 faces
    a = p.add_mesh(sphere, color="white")
    p.reset_camera()
    p.render()
    from vtk import vtkHardwareSelector

    t0 = time.perf_counter()
    sel = vtkHardwareSelector()
    sel.SetRenderer(p.renderer)
    W, H = p.window_size
    sel.SetArea(W // 4, H // 4, 3 * W // 4, 3 * H // 4)
    sel.SetFieldAssociation(1)  # cells
    res = sel.Select()
    picked = sum(res.GetNode(i).GetSelectionList().GetNumberOfTuples() for i in range(res.GetNumberOfNodes()))
    out["box_select_ms_81920_faces"] = round(1000 * (time.perf_counter() - t0), 1)
    out["box_select_faces_picked"] = int(picked)
    p.remove_actor(a)
    out["memory_mb_end"] = round(rss_mb())
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("MEASURE", json.dumps(out), flush=True)
    w.close()
    return out
