"""RoboSky cell on Isaac Lab X-Trainer Task 1: the robot as a screen plus a keyboard.

Runs inside the leisaac / Isaac Lab Python environment (see scripts/run_xtrainer_cell.sh,
which also pins one GPU and lowers the priority on shared machines):

    python backend/xtrainer_cell_server.py --headless --enable_cameras --device cuda:0 --port 8780

Then point the screen agent at it (same machine, no browser needed):

    node scripts/screen_agent.js --cell http://127.0.0.1:8780 --policy oracle
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="RoboSky X-Trainer cell server")
parser.add_argument("--host", default="127.0.0.1", help="bind address (unauthenticated: keep it local, use an SSH tunnel)")
parser.add_argument("--port", type=int, default=8780)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--orient", choices=["hold", "free"], default="hold", help="wrist orientation while moving")
parser.add_argument("--trace", default="", help="append cell events to this JSONL file")
parser.add_argument("--record_dir", default="", help="save every rendered frame here (for scripts/make_video.py)")
parser.add_argument("--arm_gain", type=float, default=4.0, help="arm joint stiffness multiplier for key control")
parser.add_argument("--grip_stiffness", type=float, default=2000.0)
parser.add_argument("--parts_mode", choices=["cubes", "nova", "hi"], default="cubes",
                    help="cubes: one white + one black cube; nova: the six bowl parts; hi: spell HI with 10 cubes")
parser.add_argument("--hi_free", action="store_true", help="hi scene without the target squares: the agent lays out the word itself")
parser.add_argument("--hi_word", choices=["Hi", "HI"], default="Hi", help="Hi: i = 2 cubes + a ball as its dot; HI: all cubes")
parser.add_argument("--goal", default="", help="tower3 (or towerN): stack N cubes; spell: spell Hi with no marks and no layout hints")
parser.add_argument("--hide_progress", action="store_true",
                    help="no progress chips and no 'Task done' on the screen: the agent judges completion itself (--self-judge)")
parser.add_argument("--cam_scale", type=float, default=1.0, help="camera resolution multiplier (2 = 1280x960; for recordings)")
parser.add_argument("--screen_scale", type=float, default=1.0, help="draw the cell screen this much larger (1.5 = 1920x1080)")
parser.add_argument("--jpeg_quality", type=int, default=82, help="JPEG quality of the screen frames (and recordings)")
parser.add_argument("--bridge", action="store_true",
                    help="serve the robot over RBP/1 (/rbp/*) instead of a cell; run the cell anywhere with "
                         "scripts/run_cell.py --bridge http://HOST:PORT")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(vars(args)).app

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))

from robosky.cell.bridge import BridgeServer, serve_bridge  # noqa: E402
from robosky.cell.server import CellRuntime, serve  # noqa: E402
from robosky.cell.xtrainer_isaac import XTrainerIsaacBackend  # noqa: E402


def main() -> None:
    backend = XTrainerIsaacBackend(device=args.device, seed=args.seed, orient=args.orient,
                                   arm_gain=args.arm_gain, grip_stiffness=args.grip_stiffness,
                                   parts_mode=args.parts_mode, hi_free=args.hi_free, hi_word=args.hi_word,
                                   cam_scale=args.cam_scale, goal=args.goal)
    if args.bridge:  # the robot only (RBP/1); screen, keys and safety run in a cell elsewhere
        rt = BridgeServer(backend, jpeg_quality=args.jpeg_quality)
        httpd = serve_bridge(rt, args.host, args.port)
        host, port = httpd.server_address[:2]
        print(f"[robosky-bridge] xtrainer task1 (RBP/1) on http://{host}:{port}/rbp/info", flush=True)
    else:
        rt = CellRuntime(backend, trace_path=args.trace or None, record_dir=args.record_dir or None,
                         screen_scale=args.screen_scale, jpeg_quality=args.jpeg_quality,
                         show_progress=not args.hide_progress)
        httpd = serve(rt, args.host, args.port)
        host, port = httpd.server_address[:2]
        print(f"[robosky-cell] xtrainer task1 on http://{host}:{port}  (agent screen: /agent, viewer: /view)", flush=True)
    print(f"[robosky-cell] key directions: {backend.key_dirs}  table_z={backend.table_z:.3f}  carry_z={backend.carry_z:.3f}", flush=True)
    for n in backend.parts:
        hs = backend.half_size.get(n)
        size = "x".join(f"{2 * h * 100:.1f}" for h in hs) if hs else "?"
        print(f"[robosky-cell] part {n}: centre {[round(float(v), 3) for v in backend._center(n)]} size {size} cm", flush=True)
    try:
        rt.run_forever(should_stop=lambda: not app.is_running())
    except KeyboardInterrupt:
        pass
    finally:
        httpd.shutdown()
        backend.close()
        app.close()


if __name__ == "__main__":
    main()
