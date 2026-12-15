"""Diagnose the X-Trainer key-to-motion layer inside Isaac Lab (no HTTP, no agent).

1. Jacobian check: nudge each arm joint and compare the measured fingertip motion with the
   PhysX Jacobian column we use (catches index / frame mistakes).
2. Key moves: run the six move keys on each arm in each orientation mode and report the
   final error, iterations and command lag.

    bash scripts/run_xtrainer_cell.sh ... is NOT needed; run directly in the Isaac env:
    python scripts/diag_xtrainer_ik.py --headless --enable_cameras --device cuda:0
"""
import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(vars(args)).app

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
import torch  # noqa: E402

from robosky.cell.xtrainer_isaac import XTrainerIsaacBackend  # noqa: E402

be = XTrainerIsaacBackend(device=args.device, seed=0)
report = {"key_dirs": be.key_dirs, "table_z": be.table_z, "floor_z": be.floor_z, "carry_z": be.carry_z}

# 1) Jacobian vs finite motion, left arm, from home
jac_rows = []
for arm in ("left", "right"):
    i = be.ids[arm]
    for j_local, j in enumerate(i["arm"]):
        be.reset(0)
        p0 = be._tip(arm).clone()
        q0 = be.robot.data.joint_pos[0, j].item()
        jac = be.robot.root_physx_view.get_jacobians()[0]
        Jcol = 0.5 * (jac[i["f1"] - be.jac_off, :3, j] + jac[i["f2"] - be.jac_off, :3, j])
        be.q_cmd[j] += 0.05
        be._quiet_step(60)
        dq = be.robot.data.joint_pos[0, j].item() - q0
        dp = be._tip(arm) - p0
        pred = Jcol * dq
        cos = float(torch.dot(dp, pred) / (torch.linalg.norm(dp) * torch.linalg.norm(pred) + 1e-9))
        jac_rows.append({"arm": arm, "joint": j_local + 1, "dq": round(dq, 4), "dp_mm": [round(float(v) * 1000, 2) for v in dp],
                         "pred_mm": [round(float(v) * 1000, 2) for v in pred], "cos": round(cos, 3)})
report["jacobian_check"] = jac_rows

# 2) key moves in both orientation modes
moves = []
for orient in ("hold", "free"):
    be.orient = orient
    for arm in ("left", "right"):
        be.reset(0)
        for tok in ("MV_DOWN", "MV_DOWN", "MV_BACK", "MV_FWD", "MV_LEFT", "MV_RIGHT", "MV_UP"):
            be.debug = []
            start = be._tip(arm).clone()
            res = be.apply(tok, arm)
            end = be._tip(arm)
            d = be.debug
            moves.append({
                "orient": orient, "arm": arm, "tok": tok, "ok": res["ok"], "msg": res["msg"],
                "moved_mm": [round(float(v) * 1000, 1) for v in (end - start)],
                "iters": len(d), "err_first": round(d[0]["err_p"] * 1000, 1) if d else None,
                "err_last": round(d[-1]["err_p"] * 1000, 1) if d else None,
                "err_r_last": round(d[-1]["err_r"], 3) if d else None,
                "lag_max": round(max(x["lag"] for x in d), 3) if d else None,
            })
            be.debug = None
report["moves"] = moves
txt = json.dumps(report, indent=1)
print("DIAG_REPORT_BEGIN\n" + txt + "\nDIAG_REPORT_END", flush=True)
if args.out:
    out = args.out if os.path.isabs(args.out) else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), args.out)
    with open(out, "w") as f:
        f.write(txt)
os._exit(0)  # Isaac Sim can hang on shutdown; we are done
