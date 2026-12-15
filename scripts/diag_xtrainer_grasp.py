"""Measure the X-Trainer gripper and Task 1 part geometry that grasping depends on.

Reports: finger and part bounding-box sizes (USD), finger-link spacing open / closed, the
gripper approach and closing axes at home, and how low the open gripper can go over an
empty stretch of table before the fingers touch it.

    ENTRY=scripts/diag_xtrainer_grasp.py EXTRA="--out logs/diag_grasp.json" bash scripts/run_xtrainer_cell.sh <gpu>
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

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
import omni.usd  # noqa: E402
import torch  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

from robosky.cell.xtrainer_isaac import XTrainerIsaacBackend  # noqa: E402

be = XTrainerIsaacBackend(device=args.device, seed=0)
rep = {"table_z": be.table_z, "floor_z": be.floor_z}
stage = omni.usd.get_context().get_stage()
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"], useExtentsHint=False)


def bbox(path):
    prim = stage.GetPrimAtPath(path)
    if not prim.IsValid():
        return None
    r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    mn, mx = r.GetMin(), r.GetMax()
    return {"min": [round(v, 4) for v in mn], "max": [round(v, 4) for v in mx], "size": [round(mx[i] - mn[i], 4) for i in range(3)]}


def xform_pos(path):
    prim = stage.GetPrimAtPath(path)
    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    t = m.ExtractTranslation()
    return [round(t[0], 4), round(t[1], 4), round(t[2], 4)]


links = list(be.robot.root_physx_view.link_paths[0])
fingers = {}
for name in ("J1_6", "J1_7", "J1_8"):
    path = next((p for p in links if p.endswith("/" + name)), None)
    fingers[name] = {"path": path, "bbox": bbox(path) if path else None, "origin_usd": xform_pos(path) if path else None}
rep["left_hand_usd"] = fingers
parts = {}
for n in be.parts:
    path = be.env.scene[n].root_physx_view.prim_paths[0]
    parts[n] = {"bbox": bbox(path), "center_now": [round(float(v), 4) for v in be._center(n)]}
rep["parts_usd"] = parts

# finger spacing and axes at home
ids = be.ids["left"]
P = be.robot.data.body_link_pos_w[0]
rep["finger_gap_open_m"] = round(float(torch.linalg.norm(P[ids["f1"]] - P[ids["f2"]])), 4)
tip, wrist = be._tip("left"), be.robot.data.body_link_pos_w[0, ids["wrist"]] - be.origin
ax = (tip - wrist) / torch.linalg.norm(tip - wrist)
cl = (P[ids["f2"]] - P[ids["f1"]]) / torch.linalg.norm(P[ids["f2"]] - P[ids["f1"]])
rep["approach_axis_home"] = [round(float(v), 3) for v in ax]
rep["closing_axis_home"] = [round(float(v), 3) for v in cl]
be._set_grip("left", True, steps=60)
P = be.robot.data.body_link_pos_w[0]
q = be.robot.data.joint_pos[0]
rep["finger_gap_closed_empty_m"] = round(float(torch.linalg.norm(P[ids["f1"]] - P[ids["f2"]])), 4)
rep["finger_q_closed_empty"] = [round(float(q[ids["grip"][0]]), 4), round(float(q[ids["grip"][1]]), 4)]
be._set_grip("left", False, steps=60)

# lowest reachable height over empty table near the left home position
centers = torch.stack([be._center(n) for n in be.parts])[:, :2]
best = None
for dx in (0.0, 0.06, -0.06, 0.12):
    for dy in (-0.14, -0.20, -0.08, 0.0):
        xy = be.home_tip["left"][:2] + torch.tensor([dx, dy], device=be.dev)
        clear = float(torch.linalg.norm(centers - xy, dim=1).min())
        if best is None or clear > best[1]:
            best = (xy, clear)
xy, clear = best
rep["lowering_spot"] = {"xy": [round(float(v), 4) for v in xy], "clearance_to_parts_m": round(clear, 3)}
be.target["left"] = torch.cat([xy, be.target["left"][2:3]])
be._ik_to("left", be.target["left"])
trace = []
be.floor_z = be.table_z - 0.10  # disable the software floor for this test
for _ in range(20):
    res = be.apply("MV_DOWN", "left")
    trace.append({"ok": res["ok"], "tip_z_above_table_cm": round((float(be._tip("left")[2]) - be.table_z) * 100, 2), "msg": res["msg"][:50]})
    if not res["ok"]:
        break
rep["lowering"] = trace
txt = json.dumps(rep, indent=1)
print("DIAG_REPORT_BEGIN\n" + txt + "\nDIAG_REPORT_END", flush=True)
if args.out:
    out = args.out if os.path.isabs(args.out) else os.path.join(REPO, args.out)
    with open(out, "w") as f:
        f.write(txt)
os._exit(0)
