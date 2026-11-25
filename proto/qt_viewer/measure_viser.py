"""The Viser app's side of the v14 task 26 comparison, measured the same way where possible.

    rso\\python.exe proto\\qt_viewer\\measure_viser.py rail_long_part [--browser]

- shown_s: process start -> app built and the example loaded on the server;
- browser_scene_s: headless Edge opened on the page -> the 3D canvas has drawn the scene
  (meshes received; viser sends them over its websocket);
- orbit_fps: requestAnimationFrame rate while the camera is dragged (headless Edge may render
  in software, so this is a floor, not what a visible window gets: compare by eye too);
- memory_mb: the Python server process (the browser's own memory comes on top).
Saved to proto/qt_viewer/measurements_viser.json (one entry per example).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

T_START = time.perf_counter()
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("RSO_WORKSPACE", tempfile.mkdtemp())

OUT = Path(__file__).with_name("measurements_viser.json")
FPS_JS = """
new Promise(done => {
  let n = 0; const t0 = performance.now();
  function f() { n++; if (performance.now() - t0 < 3000) requestAnimationFrame(f); else done(n / 3); }
  requestAnimationFrame(f);
})
"""


def main(name: str) -> dict:
    import viser

    from app import build_app
    from proto.qt_viewer.measure import rss_mb
    from tests.e2e import cdp
    from tests.helpers import free_port

    port = free_port()
    server = viser.ViserServer(host="127.0.0.1", port=port, verbose=False)
    app = build_app(server)
    assert app["project"].load_example(name)
    out = {"example": name, "shown_s": round(time.perf_counter() - T_START, 2), "memory_mb": round(rss_mb())}
    if "--browser" in sys.argv and cdp.available():  # opt-in: headless Edge hung on 2026-11-24
        t0 = time.perf_counter()
        with cdp.Browser(f"http://127.0.0.1:{port}/", port=free_port()) as b:
            b.wait_for("document.querySelector('canvas') !== null", timeout=60)
            t_end = time.time() + 60
            while not server.get_clients() and time.time() < t_end:
                time.sleep(0.1)
            time.sleep(2.0)  # meshes streamed after connect
            out["browser_scene_s"] = round(time.perf_counter() - t0, 1)
            b.drag((700, 450), (900, 450))  # orbit once: the scene is drawn and the camera moved
            out["frame_rate_headless"] = round(float(b.eval(FPS_JS)), 1)
    else:
        out["browser"] = "not measured (--browser for headless Edge; or time it by eye in a window)"
    out["memory_mb_end"] = round(rss_mb())
    server.stop()
    data = json.loads(OUT.read_text(encoding="utf-8")) if OUT.is_file() else {}
    data[name] = out
    OUT.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print("MEASURE", json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(names[0] if names else "rail_long_part")
