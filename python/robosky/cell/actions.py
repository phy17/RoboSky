"""Actions beyond single keys: parameterised motions, views and skills.

The catalog lives in ``actions.json`` (shared with src/cell-keys.js). An action is written as a
call in a key batch, e.g. ``"1 pick(412,233) place(130,452)"`` or ``"move(0,3,-4) rotate(0,30)"``,
and the model chooses freely between them and the plain keys.

How an action runs on a robot:
* the robot implements it itself when it lists the action's ``native`` unit (RBP/1 ``units``;
  ``act`` then carries ``args``), e.g. a LIBERO bridge doing ``MOVE`` or ``ROTATE`` with its own
  controller;
* otherwise the cell BUILDS it from the basic key units every robot has (``MV_*``, ``ROTATE_*``,
  ``GRASP``, ``RELEASE``, the pointer): ``move`` becomes 2 cm steps, ``pick`` becomes
  goto + lower until the table + grasp + lift, and so on. A built action stops at the first
  surprise (a refused unit, a missed grasp) and says where, like a key batch does;
* ``native_only`` actions (turn, wipe, push_to, handover) are offered only by robots that
  implement them, and ``look`` / ``zoom`` only change what the cell shows.
"""
from __future__ import annotations

import json
import math
import os
import re

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "actions.json"), encoding="utf-8") as _f:
    CATALOG = json.load(_f)
ACTIONS: dict[str, dict] = {a["name"]: a for a in CATALOG["actions"]}
BASIC_UNITS = ("MV_FWD", "MV_BACK", "MV_LEFT", "MV_RIGHT", "MV_UP", "MV_DOWN",
               "ROTATE_CCW", "ROTATE_CW", "GRASP", "RELEASE", "HOME")
STEP_CM, YAW_STEP = 2.0, 15.0
TRAVEL_CM = 8.0       # below this a long goto may be refused (it would sweep the table): built skills rise first
MAX_DESCENT = 25      # lowering stops at the table (a refusal) or after this many 2 cm steps

_CALL = re.compile(r"^\s*([A-Za-z_]+)\s*\((.*)\)\s*$", re.S)
_NUM = re.compile(r"^-?\d+(?:\.\d+)?$")
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,31}$")


def fmt_num(v: float, integer: bool) -> str:
    """Canonical number text, identical to src/cell-keys.js (round half up, at most 1 decimal)."""
    if integer:
        return str(math.floor(v + 0.5))
    r = math.floor(v * 10 + 0.5) / 10
    s = f"{r:.1f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def parse_call(item: str) -> str:
    """Validate one call item against the catalog and return its canonical form."""
    from .keys import KeyParseError
    m = _CALL.match(item)
    if not m:
        raise KeyParseError(f"cannot parse {item.strip()!r}; write an action as name(arg,arg,...)")
    name = m.group(1).lower()
    name = "goto" if name == "click" else name
    spec = ACTIONS.get(name)
    if spec is None:
        raise KeyParseError(f"unknown action {m.group(1)!r}; actions: {', '.join(ACTIONS)}")
    raw = [a.strip() for a in m.group(2).replace(";", ",").split(",")] if m.group(2).strip() else []
    if len(raw) == 1 and " " in raw[0]:  # goto(412 233)
        raw = raw[0].split()
    params = spec["params"]
    need = sum(1 for p in params if not p.get("optional"))
    if not need <= len(raw) <= len(params):
        want = ",".join(p["name"] + ("?" if p.get("optional") else "") for p in params)
        raise KeyParseError(f"{item.strip()!r}: {name} takes ({want})")
    out = []
    for p, a in zip(params, raw):
        if p.get("type") == "name":
            if not _NAME.match(a):
                raise KeyParseError(f"{item.strip()!r}: {p['name']} must be a name like wrist")
            out.append(a.lower())
            continue
        if not _NUM.match(a):
            raise KeyParseError(f"{item.strip()!r}: {p['name']} must be a number")
        v = float(a)
        if not p["min"] <= v <= p["max"]:
            raise KeyParseError(f"{item.strip()!r}: {p['name']} must be in {p['min']}..{p['max']}")
        out.append(fmt_num(v, bool(p.get("int"))))
    return f"{name}({','.join(out)})"


def call_args(canonical: str) -> tuple[str, dict]:
    """``"move(0,3,-4)"`` -> ``("move", {"dx": 0.0, "dy": 3.0, "dz": -4.0})`` (canonical input only)."""
    m = _CALL.match(canonical)
    name = m.group(1)
    raw = [a for a in m.group(2).split(",") if a != ""]
    args = {}
    for p, a in zip(ACTIONS[name]["params"], raw):
        args[p["name"]] = a if p.get("type") == "name" else (int(a) if p.get("int") else float(a))
    return name, args


def syntax(spec: dict) -> str:
    req = [p["name"] for p in spec["params"] if not p.get("optional")]
    opt = [p["name"] for p in spec["params"] if p.get("optional")]
    inner = ",".join(req) + "".join(f"[,{o}]" for o in opt)
    return f"{spec['name']}({inner})"


# -- which actions a robot gets -----------------------------------------------------------
def available(units: set, pointer: bool, n_arms: int, cameras=()) -> dict[str, str]:
    """name -> "native" | "built" for every action this robot can run."""
    basic_moves = {"MV_UP", "MV_DOWN", "MV_FWD", "MV_BACK", "MV_LEFT", "MV_RIGHT"} <= units
    grip = {"GRASP", "RELEASE"} <= units
    out: dict[str, str] = {}
    for name, spec in ACTIONS.items():
        native = spec.get("native")
        if spec.get("two_arms") and n_arms < 2:
            continue
        if name == "goto":
            if pointer:
                out[name] = "native"
            continue
        if native and native in units:
            out[name] = "native"
            continue
        if spec.get("native_only"):
            continue
        built = {
            "move": basic_moves, "push": "MV_DOWN" in units, "pull": "MV_UP" in units,
            "rotate": {"ROTATE_CCW", "ROTATE_CW"} <= units, "grip": grip,
            "look": bool(cameras), "zoom": pointer,
            "pick": pointer and basic_moves and grip, "place": pointer and basic_moves and grip,
            "pick_place": pointer and basic_moves and grip, "stack": pointer and basic_moves and grip,
            "press": pointer and basic_moves and grip, "pull_open": pointer and basic_moves and grip,
            "insert": pointer and "MV_DOWN" in units,
            "pour": pointer and "ROTATE" in units,  # tilting needs the robot's own ROTATE
        }.get(name, False)
        if built:
            out[name] = "built"
    return out


def menu(units: set, pointer: bool, n_arms: int, cameras: list[str]) -> list[dict]:
    """The action list a cell serves at /api/keys (the agent's prompt is built from it)."""
    rows = []
    for name, how in available(units, pointer, n_arms, cameras).items():
        spec = ACTIONS[name]
        desc = spec["description"]
        if name == "rotate" and how == "built":
            desc += " (this robot: yaw only, in 15 degree steps)"
        if name == "look":
            desc += f"; cameras: wrist, {', '.join(cameras)}"
        if how == "built" and name in ("move", "push", "pull"):
            desc += " (this robot: in 2 cm steps)"
        if how == "built" and name == "grip":
            desc += " (this robot: 0 closes, anything else opens fully)"
        rows.append({"name": name, "syntax": syntax(spec), "level": spec["level"], "how": how, "description": desc})
    return rows


# -- running an action on a CellRuntime -----------------------------------------------------
class _Stop(Exception):
    def __init__(self, res: dict, where: str):
        super().__init__(where)
        self.res, self.where = res, where


class _Run:
    """Runs units for one action on the cell's runtime thread and keeps count."""

    def __init__(self, rt, label: str):
        self.rt, self.label, self.units = rt, label, 0

    def unit(self, unit: str, args: dict | None = None, may_refuse: bool = False, halt_ok: bool = False) -> dict:
        """One unit. A refusal stops the action (unless ``may_refuse``: lowering until the table
        refuses), and so does a surprise (``halt``: nothing caught, a held part slipped), because
        the rest of the action was planned assuming it went well."""
        res = self.rt._unit(unit, args, note=self.label)
        if res.get("ok"):
            self.units += 1
            if res.get("halt") and not halt_ok:
                raise _Stop(res, unit)
            return res
        if may_refuse and not res.get("interrupt"):
            log = getattr(self.rt, "_unit_log", None)
            if log:  # an expected stop (lowering until the table / contact), not a wasted action
                log[-1][4] = "stop"
            return res
        raise _Stop(res, unit)

    def z(self) -> float:
        """Fingertip height (cm) of the active arm; a backend's own height_cm() avoids a render."""
        fast = getattr(self.rt.backend, "height_cm", None)
        if callable(fast):
            return float(fast(self.rt.active_arm))
        a = (self.rt.backend.observe().get("arms") or {}).get(self.rt.active_arm) or {}
        return float(a.get("z_cm", 0.0) or 0.0)

    def steps(self, unit: str, n: int, may_refuse: bool = False) -> int:
        done = 0
        for _ in range(max(0, n)):
            res = self.unit(unit, may_refuse=may_refuse)
            if not res.get("ok"):
                break
            done += 1
        return done

    def native(self, unit: str) -> bool:
        return unit in self.rt.units


def _move(run: _Run, dx: float, dy: float, dz: float) -> str:
    if run.native("MOVE"):
        return run.unit("MOVE", {"dx": dx, "dy": dy, "dz": dz}).get("msg", "")
    n = lambda v: int(math.floor(abs(v) / STEP_CM + 0.5))  # noqa: E731
    if dz > 0:
        run.steps("MV_UP", n(dz))
    run.steps("MV_RIGHT" if dx > 0 else "MV_LEFT", n(dx))
    run.steps("MV_FWD" if dy > 0 else "MV_BACK", n(dy))
    if dz < 0:
        run.steps("MV_DOWN", n(dz), may_refuse=True)  # the table stops it
    return f"moved ({dx:g},{dy:g},{dz:g}) cm in 2 cm steps"


def _up(run: _Run, cm: float) -> None:
    """Raise by cm: one MOVE when the robot has it, else 2 cm MV_UP steps."""
    if cm <= 0.5:
        return
    if run.native("MOVE"):
        run.unit("MOVE", {"dx": 0.0, "dy": 0.0, "dz": cm})
    else:
        run.steps("MV_UP", int(math.floor(cm / STEP_CM + 0.5)))


def _rise_to_travel(run: _Run) -> None:
    z = run.z()
    if z < TRAVEL_CM:
        _up(run, TRAVEL_CM + 2 - z)


def _goto(run: _Run, x: int, y: int, h: float | None = None) -> None:
    run.unit("GOTO", {"x": x, "y": y})
    if h is not None:
        dz = h - run.z()
        if abs(dz) >= 1.0:
            _move(run, 0.0, 0.0, dz)


def _lower(run: _Run, to_h: float | None = None) -> float:
    """Lower until the table (the robot stops there) or to to_h cm; returns the cm actually lowered."""
    z0 = run.z()
    if run.native("MOVE"):
        goal = -5.0 if to_h is None else to_h  # below the table: the robot's own floor clamp stops it
        if z0 - goal > 0.5:
            run.unit("MOVE", {"dx": 0.0, "dy": 0.0, "dz": goal - z0}, may_refuse=True)
        return max(0.0, z0 - run.z())
    if to_h is None:
        n = run.steps("MV_DOWN", min(MAX_DESCENT, int(math.ceil(z0 / STEP_CM)) + 1), may_refuse=True)
    else:
        n = run.steps("MV_DOWN", min(MAX_DESCENT, max(0, int(math.floor((z0 - to_h) / STEP_CM + 0.5)))), may_refuse=True)
    return max(0.0, z0 - run.z()) if callable(getattr(run.rt.backend, "height_cm", None)) else n * STEP_CM


def _grasp(run: _Run, where: str) -> dict:
    try:
        return run.unit("GRASP")
    except _Stop as s:
        raise _Stop(s.res, f"GRASP {where}".strip()) from None


def _pick(run: _Run, x: int, y: int) -> str:
    _rise_to_travel(run)
    _goto(run, x, y)
    z_top = run.z()
    _lower(run)
    # fingertip height above the part's bottom (the part stands on the table): place(.., h) needs it
    run.rt.held_offset[run.rt.active_arm] = run.z()
    g = _grasp(run, f"at ({x},{y})")
    _up(run, z_top - run.z())  # back to the travel height it came down from
    return f"picked at ({x},{y}): {g.get('msg', 'holding')}, lifted to {run.z():.0f} cm"


def _place(run: _Run, x: int, y: int, h: float | None = None) -> str:
    """h = height (cm) of the surface the held part goes on: 0 = the table, 4.5 = on a 4.5 cm cube; a larger h
    releases it higher (faster into a bin). Without h: lower until the robot stops (the table or contact)."""
    _rise_to_travel(run)
    _goto(run, x, y)
    z_top = run.z()
    if h is None:
        _lower(run)
    else:
        off = run.rt.held_offset.get(run.rt.active_arm, 2.0)
        _lower(run, h + off + 0.5)  # the part's bottom 0.5 cm above the surface; contact stops it earlier
    r = run.unit("RELEASE")
    _up(run, z_top - run.z())  # back up (a robot's release may already have backed off part of the way)
    return f"placed at ({x},{y}): {r.get('msg', 'released')}"


def _build(run: _Run, name: str, a: dict) -> str:
    if name == "goto":
        _goto(run, a["x"], a["y"], a.get("h"))
        return f"at ({a['x']},{a['y']})" + (f", {a['h']:g} cm high" if "h" in a else "")
    if name == "move":
        return _move(run, a["dx"], a["dy"], a["dz"])
    if name == "rotate":
        if a.get("pitch") or a.get("roll"):
            raise _Stop({"ok": False, "msg": "this robot can only turn its gripper about the vertical (yaw)"}, "ROTATE")
        k = int(math.floor(abs(a["yaw"]) / YAW_STEP + 0.5))
        run.steps("ROTATE_CCW" if a["yaw"] > 0 else "ROTATE_CW", k)
        return f"turned {k * YAW_STEP:g} degrees"
    if name in ("push", "pull"):
        k = int(math.floor(a["d"] / STEP_CM + 0.5))
        done = run.steps("MV_DOWN" if name == "push" else "MV_UP", k, may_refuse=True)
        return f"{name}ed {done * STEP_CM:g} cm" + (" (stopped early)" if done < k else "")
    if name == "grip":
        if a["w"] <= 0:
            return _grasp(run, "").get("msg", "closed")
        return run.unit("RELEASE").get("msg", "opened")
    if name == "pick":
        return _pick(run, a["x"], a["y"])
    if name == "place":
        return _place(run, a["x"], a["y"], a.get("h"))
    if name == "pick_place":
        return _pick(run, a["x1"], a["y1"]) + "; " + _place(run, a["x2"], a["y2"], a.get("h"))
    if name == "stack":
        return _pick(run, a["x1"], a["y1"]) + "; " + _place(run, a["x2"], a["y2"], a["h"])
    if name == "press":
        _rise_to_travel(run)
        _goto(run, a["x"], a["y"])
        run.unit("GRASP", halt_ok=True)  # a fist; catching nothing is expected here
        down = _lower(run)
        _up(run, down)
        run.unit("RELEASE")
        return f"pressed at ({a['x']},{a['y']}) ({down:.0f} cm down and back)"
    if name == "pull_open":
        _rise_to_travel(run)
        _goto(run, a["x"], a["y"], a["h"])
        _grasp(run, "on the handle")
        _move(run, a["dx"], a["dy"], 0.0)
        run.unit("RELEASE")
        return f"pulled the handle by ({a['dx']:g},{a['dy']:g}) cm and let go"
    if name == "pour":
        _goto(run, a["x"], a["y"])
        run.unit("ROTATE", {"yaw": 0.0, "pitch": 0.0, "roll": a["deg"]})
        if run.native("WAIT"):
            run.unit("WAIT", {"s": 1.0})
        run.unit("ROTATE", {"yaw": 0.0, "pitch": 0.0, "roll": -a["deg"]})
        return f"poured at ({a['x']},{a['y']}) and turned back upright"
    if name == "insert":
        _goto(run, a["x"], a["y"])
        if run.native("MOVE_TOOL"):
            run.unit("MOVE_TOOL", {"d": a["d"]})
        else:
            run.steps("MV_DOWN", int(math.floor(a["d"] / STEP_CM + 0.5)), may_refuse=True)
        return f"inserted at ({a['x']},{a['y']})"
    raise _Stop({"ok": False, "msg": f"{name} is not available on this robot"}, name)


def execute(rt, canonical: str) -> dict:
    """Run one canonical action on the cell runtime ``rt`` (its runtime thread). Returns a RESULT."""
    name, a = call_args(canonical)
    how = rt.available_actions.get(name)
    if how is None:
        return {"ok": False, "msg": f"{name} is not available on this robot"}
    if name == "look":
        cam = a["camera"]
        if cam != "wrist" and cam not in rt.cameras:
            return {"ok": False, "msg": f"no camera named {cam}; cameras: {', '.join(['wrist'] + rt.cameras)}"}
        rt.view = ("wrist",) if cam == "wrist" else ("camera", cam)
        return {"ok": True, "msg": f"showing the {cam} camera"}
    if name == "zoom":
        rt.view = ("zoom", a["x"], a["y"])
        return {"ok": True, "msg": f"3x close-up around ({a['x']},{a['y']}) on the right"}
    run = _Run(rt, canonical)
    try:
        if how == "native" and name != "goto":
            spec = ACTIONS[name]
            args = dict(a)
            if name in ("push", "pull"):
                args = {"d": a["d"] if name == "push" else -a["d"]}
            res = run.unit(spec["native"], args)
            return {"ok": True, "msg": res.get("msg", ""), **({"halt": True} if res.get("halt") else {}), "units": run.units}
        return {"ok": True, "msg": _build(run, name, a), "units": run.units}
    except _Stop as s:
        res = dict(s.res)
        msg = f"stopped at {s.where} after {run.units} step(s): {res.get('msg', '')}"
        out = {"ok": bool(res.get("ok")), "msg": msg, "units": run.units}
        if res.get("ok"):  # a surprise, not a refusal: the batch stops here like after a missed grasp
            out["halt"] = True
        if res.get("interrupt"):
            out["interrupt"] = res["interrupt"]
        return out
