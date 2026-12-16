#!/usr/bin/env python3
"""Serve the zero-GPU sorting sim as an RBP/1 robot bridge (the reference implementation).

    python3 scripts/run_bridge.py --port 8790 --seed 0                   # the robot
    python3 scripts/run_cell.py --bridge http://127.0.0.1:8790 --port 8780   # the cell, anywhere
    python3 scripts/check_bridge.py http://127.0.0.1:8790                # conformance check

The bridge and the cell may run on different machines (tunnel the bridge port over SSH; it is
unauthenticated). docs/PROTOCOL.md describes the endpoints for writing a bridge for another robot.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

from robosky.cell import BridgeServer, SortingSim, serve_bridge  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1", help="bind address (unauthenticated: keep it local)")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    br = BridgeServer(SortingSim(seed=args.seed))
    httpd = serve_bridge(br, args.host, args.port)
    host, port = httpd.server_address[:2]
    print(f"[robosky-bridge] sorting_sim (RBP/1) on http://{host}:{port}/rbp/info", flush=True)
    try:
        br.run_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.shutdown()
        time.sleep(0.1)


if __name__ == "__main__":
    main()
