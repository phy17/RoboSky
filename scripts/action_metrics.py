#!/usr/bin/env python3
"""Action efficiency from agent traces: how long the robot's EFFECTIVE motions take, apart from retries.

Every turn of a trace (runs/<run>/trace.jsonl) is flattened into robot units - a plain key is one unit,
an action (pick_place, move, ...) contributes the units it ran - each with its wall time, simulated time and
fingertip path (cell timing, Isaac backends keep the last two; see motion_stats()). The units are then cut
into parts handled:

  reach + grasp   from the first unit after the previous part up to a grasp that holds
  carry + place   from that grasp up to the release
  wasted          attempts that failed: a grasp that caught nothing, a part that slipped (the whole attempt
                  up to the slip), refused or interrupted units
  overhead        arm selection and HOME

Simulated time is what a real robot with this controller would need; wall time on a shared server
measures the computer. Model time (the replies) is reported apart.

  python3 scripts/action_metrics.py --group skills='runs/isaac_ab2_t1_all_seed*' --group keys='runs/isaac_ab2_t1_keys_seed*'
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

from robosky.cell.keys import KEY_TABLE, KeyParseError, goto_target, parse_key_sequence  # noqa: E402

OVERHEAD = ("SELECT_LEFT", "SELECT_RIGHT", "HOME")


def units_of_turn(row: dict) -> list[dict]:
    """The robot units a turn ran, in order: {name, wall, sim, path, flag}."""
    t = row.get("cell_timing") or {}
    ms = t.get("keys_ms") or []
    try:
        keys = parse_key_sequence(row.get("keys") or "")[: len(ms)]
    except KeyParseError:
        return []
    status = t.get("status")
    if not status:  # older traces: only the turn's result line says how its last key ended
        res = row.get("result") or ""
        last = "refused" if "REFUSED" in res else "halt" if any(w in res for w in ("slipped", "caught", "stopped at")) else "ok"
        status = ["ok"] * (len(keys) - 1) + [last] if keys else []
    sim, path, sub = t.get("sim_ms"), t.get("path_cm"), t.get("units")
    out = []
    for i, k in enumerate(keys):
        if sub and i < len(sub) and sub[i] is not None:
            for name, wall, s_ms, p_cm, flag in sub[i]:
                out.append({"name": name, "wall": wall, "sim": s_ms, "path": p_cm, "flag": flag})
            if not sub[i] and status[i] != "ok":  # refused before any unit ran
                out.append({"name": k.split("(")[0].upper(), "wall": ms[i], "sim": 0.0, "path": 0.0, "flag": status[i]})
            continue
        name = "GOTO" if goto_target(k) is not None else KEY_TABLE[k][0] if k in KEY_TABLE else k
        out.append({"name": name, "wall": ms[i], "sim": sim[i] if sim else None, "path": path[i] if path else None,
                    "flag": status[i] if i < len(status) else "ok"})
    return out


def _sum(us: list[dict], key: str) -> float | None:
    vals = [u[key] for u in us]
    return None if any(v is None for v in vals) else sum(vals)


def episode(run_dir: str) -> dict:
    rows = [json.loads(line) for line in open(os.path.join(run_dir, "trace.jsonl")) if line.strip()]
    turns = [r for r in rows if "cell_timing" in r]
    units = [u for r in turns for u in units_of_turn(r)]
    parts, wasted, overhead, cur, reach, holding = [], [], [], [], None, False
    for u in units:
        if u["name"] in OVERHEAD:
            overhead.append(u)
            continue
        if u["flag"] in ("refused", "interrupted"):
            wasted.append(u)
            continue
        cur.append(u)
        if u["name"] == "GRASP":
            if u["flag"] == "halt":  # caught nothing / only an edge
                wasted += cur
                cur = []
            else:
                reach, cur, holding = cur, [], True
        elif holding and u["flag"] == "halt":  # the part slipped out: the whole attempt was wasted
            wasted += (reach or []) + cur
            reach, cur, holding = None, [], False
        elif u["name"] == "RELEASE" and holding:
            parts.append({"reach_grasp": reach, "carry_place": cur})
            reach, cur, holding = None, [], False
    summary = {}
    try:
        summary = json.load(open(os.path.join(run_dir, "summary.json")))
    except (OSError, ValueError):
        pass
    out = {"run": os.path.basename(run_dir), "status": summary.get("status"), "replies": len(turns),
           "model_s": round(sum(r.get("model_ms", 0) for r in turns) / 1000, 1), "parts": [],
           "wasted": {k: _sum(wasted, k) for k in ("sim", "wall", "path")} | {"units": len(wasted)},
           "overhead": {k: _sum(overhead, k) for k in ("sim", "wall", "path")}}
    for p in parts:
        row = {}
        for phase in ("reach_grasp", "carry_place"):
            for k in ("sim", "wall", "path"):
                row[f"{phase}_{k}"] = _sum(p[phase], k)
        out["parts"].append(row)
    return out


def _med(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), 2) if xs else None


def report(groups: dict[str, list[str]]) -> dict:
    table = {}
    for name, dirs in groups.items():
        eps = [episode(d) for d in dirs]
        parts = [p for e in eps for p in e["parts"]]
        sim_ok = parts and all(p["reach_grasp_sim"] is not None for p in parts)
        unit = "sim" if sim_ok else "wall"
        g = lambda key: _med([p[key] for p in parts])  # noqa: E731
        table[name] = {
            "episodes": len(eps), "success": sum(e["status"] == "success" for e in eps),
            "time_basis": "simulated" if sim_ok else "wall (no simulated time in these traces)",
            "parts_effective": len(parts),
            "per_part_reach_grasp_s": round(g(f"reach_grasp_{unit}") / 1000, 2) if parts else None,
            "per_part_carry_place_s": round(g(f"carry_place_{unit}") / 1000, 2) if parts else None,
            "per_part_total_s": round(_med([(p[f"reach_grasp_{unit}"] or 0) + (p[f"carry_place_{unit}"] or 0) for p in parts]) / 1000, 2) if parts else None,
            "per_part_path_cm": _med([(p["reach_grasp_path"] or 0) + (p["carry_place_path"] or 0) for p in parts]) if sim_ok else None,
            "wasted_s_per_episode": round(st.mean([(e["wasted"][unit] or 0) for e in eps]) / 1000, 2),
            "wasted_units_per_episode": round(st.mean([e["wasted"]["units"] for e in eps]), 1),
            "replies_per_episode": round(st.mean([e["replies"] for e in eps]), 1),
            "model_s_per_episode": round(st.mean([e["model_s"] for e in eps]), 1),
            "episodes_detail": eps,
        }
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--group", action="append", required=True, help="name=GLOB of run directories")
    ap.add_argument("--json", default="", help="also write the full table here")
    args = ap.parse_args()
    groups = {}
    for g in args.group:
        name, pat = g.split("=", 1)
        groups[name] = sorted(d for d in glob.glob(pat) if os.path.isfile(os.path.join(d, "trace.jsonl")))
    table = report(groups)
    cols = ("success", "parts_effective", "per_part_reach_grasp_s", "per_part_carry_place_s", "per_part_total_s",
            "per_part_path_cm", "wasted_s_per_episode", "replies_per_episode", "model_s_per_episode")
    print("group".ljust(10) + "".join(c.replace("per_part_", "part ").replace("_per_episode", "/ep")[:16].rjust(17) for c in cols))
    for name, row in table.items():
        print(name.ljust(10) + "".join(str(row[c]).rjust(17) for c in cols) + f"   [{row['time_basis']}]")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(table, f, indent=2)


if __name__ == "__main__":
    main()
