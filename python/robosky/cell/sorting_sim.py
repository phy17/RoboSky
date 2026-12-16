"""Zero-GPU stand-in for X-Trainer Task 1: sort clean and dirty parts into two boxes.

A dual-arm tabletop rendered with Pillow, so the whole screen-agent loop (screen -> model ->
keys -> robot) runs on a laptop or in CI without Isaac Sim. It mirrors the structure of
the Isaac Lab ``task1`` scene, not its exact geometry:

* six parts on a 2 x 3 grid in front of the robot: three clean ones and three dirty ones
  (same shape, the dirty ones carry dark stains), randomly assigned to grid cells;
* a BLUE box for clean parts on the left and a RED box for dirty parts on the right;
* two arms (LEFT, RIGHT) with a reach envelope around their bases, a table floor and a
  simple arm-arm proximity guard;
* a grasp only catches a part when the open gripper is low enough and centred over it;
  an empty grasp reopens the gripper, like Show-Harness' GUMI simulator.

World frame (metres): +x = image right, +y = away from the robot (image up), z = height of
the fingertips above the table. The top camera is orthographic, so the image directions of
the keys are exact here; the Isaac backend calibrates them from the real camera instead.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw

from .keys import POINTER_RANGE, STEP_M, YAW_STEP_DEG

TOP_W, TOP_H = 640, 480
M_PER_PX = 0.002
X0, Y_TOP = -0.64, 0.82          # world coords of the top-left pixel
TABLE = (-0.62, 0.00, 0.62, 0.80)  # x0, y0, x1, y1
Z_MIN, Z_MAX = 0.02, 0.30          # fingertip height limits above the table
GRASP_Z = 0.05                     # fingertips must be at or below this height to grasp
GRASP_R = 0.03                     # and within this xy distance of the part centre
REACH = (0.10, 0.66)               # min / max xy distance from the arm base
ARM_GUARD_M = 0.08                 # grippers may not come closer than this (both low)
BASES = {"left": np.array([-0.22, -0.02]), "right": np.array([0.22, -0.02])}
HOME = {"left": np.array([-0.20, 0.12, 0.20]), "right": np.array([0.20, 0.12, 0.20])}
BOXES = {  # name -> (centre xy, half size xy)
    "blue": (np.array([-0.44, 0.34]), np.array([0.10, 0.14])),
    "red": (np.array([0.44, 0.34]), np.array([0.10, 0.14])),
}
GRID_X = (-0.16, 0.0, 0.16)
GRID_Y = (0.28, 0.44)
PART_HALF = (0.026, 0.016)         # half length / half width of a part
ARM_COLORS = {"left": (64, 156, 255), "right": (255, 140, 60)}
LOW_TRAVEL_Z = 0.08                # below this height a goto may only make a short correction
LOW_TRAVEL_MAX_M = 0.06            # (a long move this low would sweep parts off the table)


def world_to_px(x: float, y: float, scale: float = 1.0) -> tuple[float, float]:
    return ((x - X0) / M_PER_PX * scale, (Y_TOP - y) / M_PER_PX * scale)


def world_to_panel(x: float, y: float) -> list[int]:
    """Table point -> goto coordinates (0..1000 across the TOP camera image)."""
    u, v = world_to_px(x, y)
    return [round(u / TOP_W * POINTER_RANGE), round(v / TOP_H * POINTER_RANGE)]


def panel_to_world(px: float, py: float) -> np.ndarray:
    """goto coordinates -> table point (the top camera is orthographic here)."""
    u, v = px / POINTER_RANGE * TOP_W, py / POINTER_RANGE * TOP_H
    return np.array([X0 + u * M_PER_PX, Y_TOP - v * M_PER_PX])


@dataclass
class Part:
    pid: int
    kind: str                      # "clean" or "dirty"
    xy: np.ndarray
    yaw: float
    stains: list = field(default_factory=list)   # (dx, dy, r) in part frame, metres
    held_by: str | None = None
    in_box: str | None = None


@dataclass
class Arm:
    name: str
    ee: np.ndarray                 # x, y, z (fingertips)
    yaw: float = 0.0
    closed: bool = False
    holding: int | None = None


class SortingSim:
    """Task 1 stand-in. ``apply(token, arm)`` executes one action unit and reports."""

    name = "sorting_sim"
    task = ("Sort the parts: put every CLEAN part into the BLUE box and every DIRTY (stained) part into the RED box. "
            "Every part has one small round GREY HOLE near one end - that hole is not a stain; "
            "dirty parts carry BROWN blotches.")

    def __init__(self, seed: int | None = 0):
        self.seed = seed
        self.reset(seed)

    # -- episode ---------------------------------------------------------------
    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = seed
        rng = random.Random(self.seed)
        cells = [(x, y) for y in GRID_Y for x in GRID_X]
        rng.shuffle(cells)
        kinds = ["clean"] * 3 + ["dirty"] * 3
        rng.shuffle(kinds)
        self.parts: list[Part] = []
        for pid, ((cx, cy), kind) in enumerate(zip(cells, kinds)):
            xy = np.array([cx + rng.uniform(-0.025, 0.025), cy + rng.uniform(-0.02, 0.02)])
            stains = []
            if kind == "dirty":
                for _ in range(rng.randint(3, 5)):
                    stains.append((rng.uniform(-0.018, 0.018), rng.uniform(-0.009, 0.009), rng.uniform(0.004, 0.008)))
            self.parts.append(Part(pid, kind, xy, rng.uniform(-0.6, 0.6), stains))
        self.arms = {n: Arm(n, HOME[n].copy()) for n in ("left", "right")}

    # -- actions -------------------------------------------------------------
    def apply(self, token: str, arm_name: str) -> dict:
        arm = self.arms[arm_name]
        if token == "HOME":
            for a in self.arms.values():
                a.ee = HOME[a.name].copy()
                a.yaw = 0.0
                self._carry(a)
            return {"ok": True, "msg": "both arms homed"}
        if token in ("ROTATE_CW", "ROTATE_CCW"):
            arm.yaw += math.radians(YAW_STEP_DEG) * (-1 if token == "ROTATE_CW" else 1)
            return {"ok": True, "msg": f"{arm_name} gripper rotated"}
        if token == "GRASP":
            return self._grasp(arm)
        if token == "RELEASE":
            return self._release(arm)
        dirs = {
            "MV_FWD": (0, STEP_M, 0), "MV_BACK": (0, -STEP_M, 0),
            "MV_LEFT": (-STEP_M, 0, 0), "MV_RIGHT": (STEP_M, 0, 0),
            "MV_UP": (0, 0, STEP_M), "MV_DOWN": (0, 0, -STEP_M),
        }
        if token not in dirs:
            return {"ok": False, "msg": f"unsupported token {token}"}
        target = arm.ee + np.array(dirs[token])
        # at the table / at the top a further f / r is a harmless no-op, not a refusal, so
        # "f*10 g" works from any height instead of stopping the batch before the grasp
        if target[2] < Z_MIN - 1e-9:
            return {"ok": True, "msg": f"{arm_name} gripper at the table ({arm.ee[2] * 100:.0f} cm)"}
        if target[2] > Z_MAX + 1e-9:
            return {"ok": True, "msg": f"{arm_name} gripper at its highest point ({arm.ee[2] * 100:.0f} cm)"}
        why = self._blocked(arm_name, target)
        if why:
            return {"ok": False, "msg": why}
        arm.ee = target
        self._carry(arm)
        return {"ok": True, "msg": f"{arm_name} gripper at height {arm.ee[2] * 100:.0f} cm"}

    def _blocked(self, arm_name: str, target: np.ndarray) -> str | None:
        r = float(np.linalg.norm(target[:2] - BASES[arm_name]))
        if not (REACH[0] <= r <= REACH[1]):
            return f"blocked: out of reach for the {arm_name.upper()} arm"
        other = self.arms["right" if arm_name == "left" else "left"]
        if float(np.linalg.norm(target[:2] - other.ee[:2])) < ARM_GUARD_M and min(target[2], other.ee[2]) < 0.18:
            return "blocked: too close to the other arm"
        return None

    def goto(self, arm_name: str, px: float, py: float) -> dict:
        """Pointer move: put the gripper's dot on goto point (px, py), keeping its height.

        The path is checked every centimetre (reach, other arm), so a goto is refused exactly
        where the equivalent run of w/a/s/d keys would have been.
        """
        arm = self.arms[arm_name]
        goal = np.array([*panel_to_world(px, py), arm.ee[2]])
        dist = float(np.linalg.norm(goal[:2] - arm.ee[:2]))
        if dist > LOW_TRAVEL_MAX_M and arm.ee[2] < LOW_TRAVEL_Z - 1e-9:
            return {"ok": False, "msg": f"blocked: gripper is low ({arm.ee[2] * 100:.0f} cm); raise it (r) before a "
                                        f"{dist * 100:.0f} cm goto, or it would sweep the table"}
        n = max(1, math.ceil(dist / 0.01))
        start = arm.ee.copy()
        for k in range(1, n + 1):
            why = self._blocked(arm_name, start + (goal - start) * (k / n))
            if why:
                return {"ok": False, "msg": f"{why} (goto stopped before moving)"}
        arm.ee = goal
        self._carry(arm)
        return {"ok": True, "msg": f"{arm_name} gripper moved {dist * 100:.0f} cm, height {arm.ee[2] * 100:.0f} cm"}

    def _carry(self, arm: Arm) -> None:
        if arm.holding is not None:
            self.parts[arm.holding].xy = arm.ee[:2].copy()

    def _grasp(self, arm: Arm) -> dict:
        if arm.closed:
            return {"ok": True, "msg": "gripper already closed"}
        if arm.ee[2] <= GRASP_Z + 1e-9:
            best, best_d = None, GRASP_R
            for p in self.parts:
                if p.held_by is None:
                    d = float(np.linalg.norm(p.xy - arm.ee[:2]))
                    if d <= best_d:
                        best, best_d = p, d
            if best is not None:
                arm.closed, arm.holding = True, best.pid
                best.held_by, best.in_box = arm.name, None
                best.xy = arm.ee[:2].copy()
                return {"ok": True, "msg": "grasped a part"}
        # "halt": the rest of the batch (lift, carry, release) assumed this grasp worked
        return {"ok": True, "halt": True, "msg": "grasp caught nothing; gripper reopened"}

    def _release(self, arm: Arm) -> dict:
        if not arm.closed:
            return {"ok": True, "msg": "gripper already open"}
        arm.closed = False
        if arm.holding is None:
            return {"ok": True, "msg": "gripper opened"}
        p = self.parts[arm.holding]
        arm.holding, p.held_by = None, None
        p.in_box = None
        for name, (c, half) in BOXES.items():
            if np.all(np.abs(p.xy - c) <= half):
                p.in_box = name
        where = f"into the {p.in_box.upper()} box" if p.in_box else "onto the table"
        return {"ok": True, "msg": f"released the part {where}"}

    # -- observation -----------------------------------------------------------
    def progress(self) -> dict:
        blue = sum(1 for p in self.parts if p.in_box == "blue")
        red = sum(1 for p in self.parts if p.in_box == "red")
        ok = all((p.in_box == "blue") if p.kind == "clean" else (p.in_box == "red") for p in self.parts)
        return {"in_blue_box": blue, "in_red_box": red, "total": len(self.parts), "success": ok}

    def arm_status(self) -> dict:
        return {
            n: {
                "ee": [round(float(v), 4) for v in a.ee],
                "z_cm": round(float(a.ee[2]) * 100, 1),
                "gripper": "CLOSED" if a.closed else "OPEN",
                "holding": a.holding is not None,
            }
            for n, a in self.arms.items()
        }

    def privileged(self) -> dict:
        """Ground truth for the scripted oracle and for logging; never shown to the agent."""
        return {
            "step_m": STEP_M,
            "grasp_z": GRASP_Z,
            "floor_z": Z_MIN,
            "carry_z": 0.12,
            "low_travel_z": LOW_TRAVEL_Z,
            "key_world_dirs": {"w": [0, 1], "s": [0, -1], "a": [-1, 0], "d": [1, 0]},
            "bases": {n: b.tolist() for n, b in BASES.items()},
            "boxes": {n: {"center": c.tolist(), "half": h.tolist(), "panel": world_to_panel(*c)} for n, (c, h) in BOXES.items()},
            "target_box": {"clean": "blue", "dirty": "red"},
            "parts": [
                {"id": p.pid, "kind": p.kind, "xy": [round(float(v), 4) for v in p.xy], "z": 0.0,
                 "panel": world_to_panel(*p.xy), "held_by": p.held_by, "in_box": p.in_box}
                for p in self.parts
            ],
        }

    def height_cm(self, arm_name: str) -> float:
        """Fingertip height above the table, without drawing the screen."""
        return float(self.arms[arm_name].ee[2]) * 100

    def observe(self) -> dict:
        scene_hi = self._draw_scene(scale=3, with_arms=False)
        top = self._draw_scene(scale=1, with_arms=True)
        wrist = {n: self._wrist_view(scene_hi, a) for n, a in self.arms.items()}
        markers = []
        for n, a in self.arms.items():
            u, v = world_to_px(a.ee[0], a.ee[1])
            markers.append({"arm": n, "uv": [u, v], "z_cm": float(a.ee[2]) * 100, "closed": a.closed})
        return {
            "top": np.asarray(top), "wrist": {n: np.asarray(w) for n, w in wrist.items()},
            "markers": markers, "arms": self.arm_status(), "progress": self.progress(),
        }

    # -- rendering -------------------------------------------------------------
    def _draw_scene(self, scale: int, with_arms: bool) -> Image.Image:
        W, H = TOP_W * scale, TOP_H * scale
        im = Image.new("RGB", (W, H), (46, 48, 54))
        d = ImageDraw.Draw(im)
        P = lambda x, y: world_to_px(x, y, scale)  # noqa: E731
        x0, y0 = P(TABLE[0], TABLE[3])
        x1, y1 = P(TABLE[2], TABLE[1])
        d.rectangle([x0, y0, x1, y1], fill=(196, 184, 160))
        # robot body at the bottom edge
        bx0, by0 = P(-0.34, 0.0)
        bx1, by1 = P(0.34, -0.14)
        d.rectangle([bx0, by0, bx1, by1], fill=(70, 74, 84), outline=(30, 30, 34), width=2 * scale)
        for name, (c, half) in BOXES.items():
            fill = (52, 98, 200) if name == "blue" else (196, 58, 52)
            inner = (78, 128, 226) if name == "blue" else (222, 96, 88)
            ax0, ay0 = P(c[0] - half[0] - 0.012, c[1] + half[1] + 0.012)
            ax1, ay1 = P(c[0] + half[0] + 0.012, c[1] - half[1] - 0.012)
            d.rectangle([ax0, ay0, ax1, ay1], fill=fill)
            ix0, iy0 = P(c[0] - half[0], c[1] + half[1])
            ix1, iy1 = P(c[0] + half[0], c[1] - half[1])
            d.rectangle([ix0, iy0, ix1, iy1], fill=inner)
        held = [p for p in self.parts if p.held_by]
        for p in [p for p in self.parts if not p.held_by] + held:
            self._draw_part(d, p, scale, lifted=bool(p.held_by))
        if with_arms:
            for n, a in self.arms.items():
                self._draw_arm(d, n, a, scale)
        return im

    def _draw_part(self, d: ImageDraw.ImageDraw, p: Part, scale: int, lifted: bool) -> None:
        c, s = math.cos(p.yaw), math.sin(p.yaw)
        grow = 1.15 if lifted else 1.0

        def pt(dx, dy):
            return world_to_px(p.xy[0] + (c * dx - s * dy) * grow, p.xy[1] + (s * dx + c * dy) * grow, scale)

        hl, hw = PART_HALF
        if lifted:  # shadow
            sx, sy = world_to_px(p.xy[0] + 0.006, p.xy[1] - 0.008, scale)
            r = hl * 0.9 / M_PER_PX * scale
            d.ellipse([sx - r, sy - r * 0.6, sx + r, sy + r * 0.6], fill=(120, 110, 96))
        body = [pt(-hl, -hw), pt(hl, -hw), pt(hl, hw), pt(-hl, hw)]
        base_col = (214, 218, 224) if p.kind == "clean" else (168, 160, 146)
        d.polygon(body, fill=base_col, outline=(90, 94, 102))
        hx, hy = pt(hl * 0.55, 0)
        hr = 0.005 / M_PER_PX * scale
        d.ellipse([hx - hr, hy - hr, hx + hr, hy + hr], fill=(110, 112, 118))
        for sdx, sdy, sr in p.stains:
            cx, cy = pt(sdx, sdy)
            rr = sr / M_PER_PX * scale * grow
            d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=(84, 58, 34))

    def _draw_arm(self, d: ImageDraw.ImageDraw, n: str, a: Arm, scale: int) -> None:
        col = ARM_COLORS[n]
        bx, by = world_to_px(BASES[n][0], BASES[n][1], scale)
        ex, ey = world_to_px(a.ee[0], a.ee[1], scale)
        mx, my = (bx + ex) / 2 + (-18 if n == "left" else 18) * scale, (by + ey) / 2 + 6 * scale
        w = int(9 * scale)
        d.line([(bx, by), (mx, my), (ex, ey)], fill=(56, 60, 70), width=w + 4 * scale, joint="curve")
        d.line([(bx, by), (mx, my), (ex, ey)], fill=col, width=w, joint="curve")
        r = 10 * scale
        d.ellipse([bx - r, by - r, bx + r, by + r], fill=(40, 42, 48), outline=col, width=2 * scale)
        # gripper fingers, oriented by yaw, spread by open/closed
        c, s = math.cos(a.yaw), math.sin(a.yaw)
        gap = (0.012 if a.closed else 0.028) / M_PER_PX * scale
        for side in (-1, 1):
            ox, oy = c * gap * side, -s * gap * side
            L = 0.014 / M_PER_PX * scale
            d.line([(ex + ox - s * L, ey + oy - c * L), (ex + ox + s * L, ey + oy + c * L)], fill=(30, 30, 34), width=int(4 * scale))

    def _wrist_view(self, scene_hi: Image.Image, a: Arm, out: int = 360) -> Image.Image:
        half_m = 0.035 + 0.45 * float(a.ee[2])
        cx, cy = world_to_px(a.ee[0], a.ee[1], 3)
        hp = half_m / M_PER_PX * 3
        crop = scene_hi.crop((int(cx - hp), int(cy - hp), int(cx + hp), int(cy + hp))).resize((out, out), Image.BILINEAR)
        if a.holding is not None:
            # redraw the held part at the centre, large, as a wrist camera would see it
            dd = ImageDraw.Draw(crop)
            k = out / (2 * half_m)
            p = self.parts[a.holding]
            c, s = math.cos(p.yaw), math.sin(p.yaw)
            hl, hw = PART_HALF[0] * 1.3, PART_HALF[1] * 1.3
            pts = [(out / 2 + (c * dx - s * dy) * k, out / 2 - (s * dx + c * dy) * k) for dx, dy in ((-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw))]
            dd.polygon(pts, fill=(214, 218, 224) if p.kind == "clean" else (168, 160, 146), outline=(90, 94, 102))
            for sdx, sdy, sr in p.stains:
                px, py = out / 2 + (c * sdx - s * sdy) * 1.3 * k, out / 2 - (s * sdx + c * sdy) * 1.3 * k
                rr = sr * 1.3 * k
                dd.ellipse([px - rr, py - rr, px + rr, py + rr], fill=(84, 58, 34))
        d = ImageDraw.Draw(crop)
        k = out / (2 * half_m)
        gap = (0.012 if a.closed else 0.028) * k
        L = 0.016 * k
        c, s = math.cos(a.yaw), math.sin(a.yaw)
        for side in (-1, 1):
            ox, oy = c * gap * side, -s * gap * side
            d.line([(out / 2 + ox - s * L, out / 2 + oy - c * L), (out / 2 + ox + s * L, out / 2 + oy + c * L)], fill=(24, 24, 28), width=max(3, int(0.006 * k)))
        return crop
