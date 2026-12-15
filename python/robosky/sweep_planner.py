"""Non-Teleporting Directed Contact Sweep Waypoint Planner.

Plans collision-aware approach, sweep, and retract waypoints pushing an out-of-support
tabletop object from `xy_obj` back toward `region_mid` (workspace support center),
automatically selecting:
  - Left or right arm based on reachability envelope [0.20, 0.66] m
  - Wide U-scoop (open tabletop) vs narrow paddle (between KLT containers)
  - Collision-free behind-object start waypoint with tangential fallback near obstacles.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np


@dataclass
class SweepPlan:
    arm: str
    grip_close: float
    xy_start: np.ndarray
    xy_mid: np.ndarray
    xy_end: np.ndarray
    z_high: float
    z_push: float
    tag: str


def plan_contact_sweep(
    xy_obj: np.ndarray,
    region_mid: np.ndarray,
    table_z: float,
    left_base_xy: np.ndarray,
    right_base_xy: np.ndarray,
    obstacle_check_fn=None,
    fingertip_z_offset: float = 0.049,
) -> SweepPlan | None:
    xy0 = np.asarray(xy_obj, dtype=np.float64)
    mid = np.asarray(region_mid, dtype=np.float64)
    v = mid - xy0
    dist = float(np.linalg.norm(v))
    if dist < 0.025:
        return None
    u = v / dist

    p_l, p_r = np.asarray(left_base_xy, dtype=np.float64), np.asarray(right_base_xy, dtype=np.float64)
    dl, dr = float(np.linalg.norm(xy0 - p_l)), float(np.linalg.norm(xy0 - p_r))
    l_ok, r_ok = 0.20 <= dl <= 0.66, 0.20 <= dr <= 0.66
    if l_ok and not r_ok:
        arm, base_xy = "left", p_l
    elif r_ok and not l_ok:
        arm, base_xy = "right", p_r
    else:
        arm, base_xy = ("left", p_l) if dl <= dr else ("right", p_r)

    near_boxes = bool(xy0[1] > -0.05)
    grip_c = 0.036 if near_boxes else 0.010
    margin = 0.026 if near_boxes else 0.040
    in_obs = (lambda pt, m: bool(obstacle_check_fn(pt, m))) if obstacle_check_fn else (lambda pt, m: False)

    xy_start, best_score = None, -1e9
    for bd in (0.075, 0.060, 0.048):
        for deg in (0, 20, -20, 40, -40, 60, -60, 80, -80):
            th = math.atan2(-u[1], -u[0]) + math.radians(deg)
            cand = xy0 + bd * np.array([math.cos(th), math.sin(th)])
            d_base = float(np.linalg.norm(cand - base_xy))
            if in_obs(cand, margin) or d_base < 0.14 or d_base > 0.67:
                continue
            align = float(np.dot((xy0 - cand) / bd, u))
            if align < 0.20:
                continue
            score = align - 0.002 * abs(deg) + (0.05 if bd >= 0.065 else 0.0)
            if score > best_score:
                best_score, xy_start = score, cand
        if xy_start is not None and best_score > 0.85:
            break

    tag = "direct"
    if xy_start is None:
        tag = "tangential"
        r_vec = xy0 - base_xy
        r_hat = r_vec / max(float(np.linalg.norm(r_vec)), 1e-4)
        t1 = np.array([-r_hat[1], r_hat[0]])
        t_in = t1 if np.dot(t1, u) >= np.dot(-t1, u) else -t1
        xy_start = xy0 - 0.055 * t_in + 0.045 * r_hat

    u_push = (xy0 - xy_start) / max(float(np.linalg.norm(xy0 - xy_start)), 1e-4)
    xy_mid = xy0 + 0.08 * (u if in_obs(xy0 + 0.08 * u_push, 0.025) else u_push)
    v2 = mid - xy_mid
    d2 = float(np.linalg.norm(v2))
    xy_end = xy_mid + min(d2 + 0.05, 0.36) * (v2 / d2) if d2 > 0.02 else mid.copy()
    if float(np.linalg.norm(xy_end - base_xy)) > 0.64:
        xy_end = base_xy + 0.63 * ((xy_end - base_xy) / float(np.linalg.norm(xy_end - base_xy)))
    if in_obs(xy_end, 0.04):
        xy_end = mid.copy()

    return SweepPlan(
        arm=arm,
        grip_close=grip_c,
        xy_start=xy_start,
        xy_mid=xy_mid,
        xy_end=xy_end,
        z_high=float(table_z) + 0.21,
        z_push=float(table_z) + fingertip_z_offset,
        tag=tag,
    )
