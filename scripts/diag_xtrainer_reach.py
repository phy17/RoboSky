"""Map where each X-Trainer arm can put its fingertips down on the table (no HTTP, no agent).

For a grid of table points, each arm travels there at 8 cm, descends to grasp height and back
up, the same way a goto + f*N pick does; the report keeps the IK error of both and the point's
goto (panel) coordinates, plus the gripper's closing axis and open finger gap.

    ENTRY=scripts/diag_xtrainer_reach.py EXTRA="--out /path/reach.json" bash scripts/run_xtrainer_cell.sh 3
"""
import argparse
import json
import math
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="reach.json")
parser.add_argument("--step", type=float, default=0.05)
parser.add_argument("--ymin", type=float, default=-0.40)
parser.add_argument("--ymax", type=float, default=-0.05)
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
app = AppLauncher(vars(args)).app

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
import torch  # noqa: E402

from robosky.cell.xtrainer_isaac import XTrainerIsaacBackend  # noqa: E402

be = XTrainerIsaacBackend(device=args.device, seed=0, parts_mode="cubes")
zero = torch.zeros(1, 6, device=be.dev)
for k, n in enumerate(be.parts):  # cubes out of the way
    pose = torch.tensor([[-0.6 - 0.15 * k, -0.6, 0.3, 1.0, 0.0, 0.0, 0.0]], device=be.dev)
    pose[:, :3] += be.origin
    be.env.scene[n].write_root_pose_to_sim(pose)
    be.env.scene[n].write_root_velocity_to_sim(zero)
be._quiet_step(10)


def move(arm, goal):
    start = be.target[arm].clone()
    n = max(1, math.ceil(float(torch.linalg.norm(goal - start)) / 0.03))
    err = 0.0
    for k in range(1, n + 1):
        err = be._ik_to(arm, start + (goal - start) * (k / n))
        if err > 0.012:
            be.target[arm] = be._tip(arm).clone()
            return err
    be.target[arm] = goal.clone()
    return err


tips = {a: [round(float(v), 4) for v in be._tip(a)] for a in ("left", "right")}
gap = {a: round(float(torch.linalg.norm(be._finger_tip_w(a, "f1") - be._finger_tip_w(a, "f2"))), 4) for a in ("left", "right")}
report = {"table_z": be.table_z, "grasp_z": be.grasp_z, "carry_z": be.carry_z, "key_dirs": be.key_dirs,
          "home_tip": tips, "open_gap_m": gap,
          "closing_axis": {a: [round(float(v), 3) for v in be._closing_axis(a)] for a in ("left", "right")},
          "bases": {a: (be.robot.data.body_link_pos_w[0, be.ids[a]["base"]] - be.origin).tolist() for a in ("left", "right")},
          "boxes": {c: be._box_center(c).tolist() for c in ("blue", "red")}, "points": []}
print("[reach]", json.dumps({k: v for k, v in report.items() if k != "points"}), flush=True)

s = args.step
xs = [round(0.10 + s * i, 3) for i in range(int((1.05 - 0.10) / s) + 1)]
ys = [round(args.ymin + s * j, 3) for j in range(int(round((args.ymax - args.ymin) / s)) + 1)]
for arm, (x0, x1) in (("left", (0.10, 0.75)), ("right", (0.35, 1.00))):
    be.apply("HOME", arm)
    for j, y in enumerate(ys):
        row = [x for x in xs if x0 - 1e-6 <= x <= x1 + 1e-6]
        if j % 2:
            row = row[::-1]
        for x in row:
            hi = torch.tensor([x, y, be.table_z + 0.08], device=be.dev)
            e_hi = move(arm, hi)
            e_lo = None
            if e_hi <= 0.012:
                e_lo = move(arm, torch.tensor([x, y, be.grasp_z], device=be.dev))
                move(arm, hi)
            else:
                be.apply("HOME", arm)
            pt = {"arm": arm, "x": x, "y": y, "err_hi_cm": round(e_hi * 100, 2),
                  "err_lo_cm": None if e_lo is None else round(e_lo * 100, 2), "panel": be.panel_xy([x, y])}
            report["points"].append(pt)
        ok = sorted(p["x"] for p in report["points"] if p["arm"] == arm and p["y"] == y and p["err_lo_cm"] is not None and p["err_lo_cm"] <= 1.2)
        print(f"[reach] {arm} y={y:+.2f}: {len(ok)} reachable, x = {ok}", flush=True)
with open(args.out, "w") as f:
    json.dump(report, f, indent=1)
print(f"[reach] wrote {args.out}", flush=True)
be.close()
app.close()
