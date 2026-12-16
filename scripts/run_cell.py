#!/usr/bin/env python3
"""Run the zero-GPU RoboSky cell (Task 1 sorting stand-in) and serve its screen + keyboard.

    python3 scripts/run_cell.py --port 8780 --seed 0
    # agent screen: http://127.0.0.1:8780/agent    viewer: http://127.0.0.1:8780/view

Any robot that speaks the RoboSky Bridge Protocol (docs/PROTOCOL.md) instead of the sim:

    python3 scripts/run_cell.py --bridge http://127.0.0.1:8790

For the Isaac Lab X-Trainer cell use backend/xtrainer_cell_server.py instead (or run it with
--bridge and point this script at it).
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

from robosky.cell import CellRuntime, RemoteBackend, SortingSim, serve  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1", help="bind address (the server is unauthenticated)")
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trace", default="", help="append cell events to this JSONL file")
    ap.add_argument("--bridge", default="", help="drive the robot behind this RBP/1 bridge URL instead of the sim")
    ap.add_argument("--record_dir", default="", help="save every rendered frame here (for scripts/make_video.py)")
    args = ap.parse_args()

    backend = RemoteBackend(args.bridge) if args.bridge else SortingSim(seed=args.seed)
    rt = CellRuntime(backend, trace_path=args.trace or None, record_dir=args.record_dir or None)
    httpd = serve(rt, args.host, args.port)
    host, port = httpd.server_address[:2]
    what = f"bridge {args.bridge} ({backend.name})" if args.bridge else "sorting_sim"
    print(f"[robosky-cell] {what} on http://{host}:{port}  (agent screen: /agent, viewer: /view)", flush=True)
    try:
        rt.run_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.shutdown()
        time.sleep(0.1)


if __name__ == "__main__":
    main()
