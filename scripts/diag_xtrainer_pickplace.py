"""Rim-grasp pick-and-place check for X-Trainer Task 1 inside Isaac Lab (no HTTP, no agent).

For every part: choose an arm that reaches it, pinch the bowl's rim, lift to carry height,
carry to the part's box when that arm reaches it, release, and check the box. Saves the
cell screen at each stage (logs/rim/<part>_<stage>.jpg) and times single key moves.

    DEVICE=cpu ENTRY=scripts/diag_xtrainer_pickplace.py EXTRA="--out logs/pickplace.json" bash scripts/run_xtrainer_cell.sh <gpu>
"""
import argparse
import json
import os
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="")
parser.add_argument("--img_dir", default="logs/rim")
parser.add_argument("--grip_stiffness", type=float, default=2000.0)
parser.add_argument("--parts_mode", choices=["cubes", "nova"], default="cubes", help="cubes: one white + one black cube; nova: the six bowl parts")
parser.add_argument("--arm_gain", type=float, default=4.0)
parser.add_argument("--parts", default="", help="comma-separated part names (default: all)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(vars(args)).app

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
import torch  # noqa: E402

from robosky.cell.screen import compose_screen, encode_jpeg  # noqa: E402
from robosky.cell.xtrainer_isaac import XTrainerIsaacBackend  # noqa: E402

IMG = args.img_dir if os.path.isabs(args.img_dir) else os.path.join(REPO, args.img_dir)
os.makedirs(IMG, exist_ok=True)
t_boot = time.time()
be = XTrainerIsaacBackend(device=args.device, seed=0, arm_gain=args.arm_gain, grip_stiffness=args.grip_stiffness, parts_mode=args.parts_mode)
print(f"BOOT {time.time() - t_boot:.1f}s device={be.dev}", flush=True)
T = lambda *v: torch.tensor(v, device=be.dev, dtype=torch.float32)  # noqa: E731


def snap(tag, arm):
    be._dirty = True
    obs = be.observe()
    im = compose_screen(obs, task=be.task, active_arm=arm, step=0, last_result={"ok": True, "text": tag}, keys_legend="")
    with open(os.path.join(IMG, f"{tag}.jpg"), "wb") as f:
        f.write(encode_jpeg(im))


def goto(arm, xyz, tries=6):
    tgt = T(*xyz)
    err = 1.0
    for _ in range(tries):
        err = be._ik_to(arm, tgt)
        if err < 0.006:
            break
    be.target[arm] = be._tip(arm).clone()
    return round(err * 100, 2)


# key timing: four single 2 cm keys on the left arm, as an agent would press them
be.reset(0)
key_ms = []
for tok in ("MV_DOWN", "MV_BACK", "MV_FWD", "MV_UP"):
    t0 = time.perf_counter()
    be.apply(tok, "left")
    key_ms.append(round((time.perf_counter() - t0) * 1000))
t0 = time.perf_counter()
be.observe()
render_ms = round((time.perf_counter() - t0) * 1000)
parked_z = [round(float(be._center(n)[2]), 3) for n in be.novas] if be.parts_mode == "cubes" else []
print("TIMING", json.dumps({"key_ms": key_ms, "render_ms": render_ms, "parked_nova_z": parked_z, "cubes": {n: [round(float(v), 3) for v in be._center(n)] for n in be.parts}}), flush=True)


def trial(n):
    be.reset(0)
    box = "blue" if be.kind[n] == "clean" else "red"
    order = sorted(("left", "right"), key=lambda a: 0 if a == ("right" if box == "blue" else "left") else 1)
    r = {"part": n, "kind": be.kind[n], "box": box}
    t0 = time.time()
    for arm in order:
        be.reset(0)
        xy, z = be._rim_grasp(arm, n)
        err = goto(arm, (xy[0], xy[1], be.carry_z), tries=2)
        if err < 1.5:
            break
    r.update(arm=arm, grasp_xy=xy, grasp_z_cm=round((z - be.table_z) * 100, 1), above_err=err)
    r["descend_err"] = goto(arm, (xy[0], xy[1], z), tries=3)
    r["tip_z_cm"] = round((float(be._tip(arm)[2]) - be.table_z) * 100, 1)
    snap(f"{n}_1_lowered", arm)
    res = be.apply("GRASP", arm)
    r["grasp_msg"] = res["msg"]
    q = be.robot.data.joint_pos[0]
    g = be.ids[arm]["grip"]
    r["finger_q"] = [round(float(q[g[0]]), 4), round(float(q[g[1]]), 4)]
    r["surface_dist_cm"] = round(be._part_dist(arm, n) * 100, 1)
    snap(f"{n}_2_grasped", arm)
    z0 = float(be._center(n)[2])
    goto(arm, (xy[0], xy[1], be.carry_z))
    be._quiet_step(30)
    r["lifted_cm"] = round((float(be._center(n)[2]) - z0) * 100, 1)
    r["held_after_lift"] = r["lifted_cm"] > 8.0
    snap(f"{n}_3_lifted", arm)
    b = be._box_center(box)
    r["box_err"] = goto(arm, (float(b[0]), float(b[1]), be.carry_z), tries=3)
    be._quiet_step(30)
    r["held_over_box"] = float(be._center(n)[2]) > be.table_z + 0.08
    be.apply("RELEASE", arm)
    be._quiet_step(60)
    r["in_box"] = be._in_box(n)
    r["success"] = r["in_box"] == box
    snap(f"{n}_4_released", arm)
    r["secs"] = round(time.time() - t0, 1)
    print("TRIAL", json.dumps(r), flush=True)
    return r


parts = args.parts.split(",") if args.parts else be.parts
rep = {"device": str(be.dev), "timing": {"key_ms": key_ms, "render_ms": render_ms}, "trials": [trial(n) for n in parts]}
txt = json.dumps(rep, indent=1)
print("DIAG_REPORT_BEGIN\n" + txt + "\nDIAG_REPORT_END", flush=True)
if args.out:
    out = args.out if os.path.isabs(args.out) else os.path.join(REPO, args.out)
    with open(out, "w") as f:
        f.write(txt)
os._exit(0)
