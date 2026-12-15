#!/usr/bin/env python3
"""Run the zero-GPU RoboSky cell (Task 1 sorting stand-in) and serve its screen + keyboard.

    python3 scripts/run_cell.py --port 8780 --seed 0
    # agent screen: http://127.0.0.1:8780/agent    viewer: http://127.0.0.1:8780/view

For the Isaac Lab X-Trainer cell use backend/xtrainer_cell_server.py instead.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

from robosky.cell import CellRuntime, SortingSim, serve  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1", help="bind address (the server is unauthenticated)")
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trace", default="", help="append cell events to this JSONL file")
    args = ap.parse_args()

    rt = CellRuntime(SortingSim(seed=args.seed), trace_path=args.trace or None)
    httpd = serve(rt, args.host, args.port)
    host, port = httpd.server_address[:2]
    print(f"[robosky-cell] sorting_sim on http://{host}:{port}  (agent screen: /agent, viewer: /view)", flush=True)
    try:
        rt.run_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.shutdown()
        time.sleep(0.1)


if __name__ == "__main__":
    main()
