"""Key protocol of the RoboSky cell: one key press = one semantic action unit.

The agent operates the robot the way a person plays a game: it looks at the cell's
screen and presses keys. Every key maps to one discrete action unit in the style of
Show-Harness (showlab/Show-Harness, Apache-2.0): incremental end-effector moves, explicit
idempotent gripper tokens and arm selection for the dual-arm X-Trainer.

Directions are defined in the TOP camera image shown on the cell screen:
``w`` = image up, ``s`` = image down, ``a`` = image left, ``d`` = image right,
``r`` = up (away from the table), ``f`` = down (toward the table).

Besides the keys there is one pointer action, the cell's "mouse": ``goto(x,y)`` moves the
active gripper (at its current height) so that its table dot lands on point (x, y) of the
TOP camera, with x and y in 0..1000 read from the rulers drawn on that image. One goto
replaces a whole run of w/a/s/d presses, which is what makes a full pick or place fit in
one model reply. A goto counts as one key in a batch.

Beyond the keys, a batch may hold ACTIONS written as calls: parameterised motions
(``move(0,3,-4)``, ``rotate(0,30)``, ``goto(x,y,h)``, ``push(5)``, ``grip(4)``), view changes
(``look(front)``, ``zoom(x,y)``) and skills (``pick(x,y)``, ``place(x,y)``, ``stack``, ``press``,
``pull_open``, ``pour``, ``insert``, ``turn``, ``wipe``, ``push_to``, ``handover``). Their catalog is
actions.json (see actions.py); each counts as one key, and the model mixes them freely with keys.

This table is the single source of truth: the cell server serves it at ``/api/keys``
and the screen agent (src/cell-keys.js) mirrors it; a test keeps them in sync.
"""
from __future__ import annotations

import math
import re

STEP_M = 0.02          # one move key = 2 cm
YAW_STEP_DEG = 15.0    # one rotate key = 15 degrees
# keys per agent turn. Opensky used 8. A whole pick ("2 goto(x,y) f*10 g r*9") or pick + place
# fits in 32 (with an arm switch and a hover over the next part), so one model call can finish a part; the cell stops a batch early on a surprise
# (a refused key, a missed grasp, E-STOP or a human taking over), so long batches stay safe.
MAX_KEYS_PER_BATCH = 32
MAX_REPEAT = 10        # "w*10" (20 cm) at most
POINTER_RANGE = 1000   # goto coordinates run 0..1000 across the TOP camera image

# key -> (token, short description shown to models and humans)
KEY_TABLE: dict[str, tuple[str, str]] = {
    "1": ("SELECT_LEFT", "make the LEFT arm the active arm"),
    "2": ("SELECT_RIGHT", "make the RIGHT arm the active arm"),
    "w": ("MV_FWD", "move the active gripper 2 cm toward the TOP of the top-camera image"),
    "s": ("MV_BACK", "move the active gripper 2 cm toward the BOTTOM of the top-camera image"),
    "a": ("MV_LEFT", "move the active gripper 2 cm toward the LEFT of the top-camera image"),
    "d": ("MV_RIGHT", "move the active gripper 2 cm toward the RIGHT of the top-camera image"),
    "r": ("MV_UP", "raise the active gripper 2 cm"),
    "f": ("MV_DOWN", "lower the active gripper 2 cm (it stops at the table)"),
    "q": ("ROTATE_CCW", "rotate the active gripper 15 degrees counter-clockwise"),
    "e": ("ROTATE_CW", "rotate the active gripper 15 degrees clockwise"),
    "g": ("GRASP", "close the active gripper (no-op if already closed)"),
    "o": ("RELEASE", "open the active gripper (no-op if already open)"),
    "h": ("HOME", "move BOTH arms back to their home pose"),
}

TOKEN_TO_KEY = {tok: key for key, (tok, _desc) in KEY_TABLE.items()}
MOVE_TOKENS = ("MV_FWD", "MV_BACK", "MV_LEFT", "MV_RIGHT", "MV_UP", "MV_DOWN")
ARM_TOKENS = ("SELECT_LEFT", "SELECT_RIGHT")

_ITEM = re.compile(r"^([A-Za-z0-9_]+)(?:\*(\d+))?$")
# one batch item: a call "goto(412, 233)" / "pick(412,233)" (any name(...)), or a plain item "w*3"
_TOKENS = re.compile(r"(?i)\b[a-z_]+\s*\([^)]*\)|[^\s,]+")
_POINTER = re.compile(r"(?i)^(?:goto|click)\s*\(\s*(-?\d+(?:\.\d+)?)\s*[,\s]\s*(-?\d+(?:\.\d+)?)\s*\)$")
_CANON_GOTO = re.compile(r"^goto\((\d+),(\d+)\)$")

POINTER_HELP = (
    "goto(x,y)  move the active gripper, at its current height, so that its DOT lands on point (x,y) "
    "of the TOP camera; x and y run 0..1000 and are read from the rulers on that image"
)


class KeyParseError(ValueError):
    """Raised for a key sequence the cell refuses; the message is shown to the agent."""


def goto_target(key: str) -> tuple[int, int] | None:
    """``(x, y)`` of a canonical ``goto(x,y)`` item, or None for an ordinary key."""
    m = _CANON_GOTO.match(key)
    return (int(m.group(1)), int(m.group(2))) if m else None


def _call_item(item: str) -> str:
    """A two-number goto keeps its original parser and messages; every other call goes to the
    action catalog."""
    if _POINTER.match(item.strip()):
        return _pointer_item(item)
    from .actions import parse_call
    return parse_call(item)


def _pointer_item(item: str) -> str:
    m = _POINTER.match(item.strip())
    if not m:
        raise KeyParseError(f"cannot parse {item!r}; write a pointer move as 'goto(x,y)' with x, y in 0..{POINTER_RANGE}")
    x, y = float(m.group(1)), float(m.group(2))
    if not (0 <= x <= POINTER_RANGE and 0 <= y <= POINTER_RANGE):
        raise KeyParseError(f"{item.strip()!r} is off the TOP camera; x and y must be in 0..{POINTER_RANGE}")
    return f"goto({math.floor(x + 0.5)},{math.floor(y + 0.5)})"  # = JS Math.round, so both sides agree


def key_for(item: str) -> str:
    """Map one key (``w``) or token name (``MV_FWD``) to its key; raise on anything else."""
    raw = item.strip()
    low = raw.lower()
    if low in KEY_TABLE:
        return low
    up = raw.upper()
    if up in TOKEN_TO_KEY:
        return TOKEN_TO_KEY[up]
    raise KeyParseError(f"unknown key {raw!r}; allowed keys: {' '.join(KEY_TABLE)}")


def parse_key_sequence(seq, max_keys: int = MAX_KEYS_PER_BATCH, max_repeat: int = MAX_REPEAT) -> list[str]:
    """Parse ``"1 w*3 a f f g"`` (or a list of items) into a validated list of keys.

    Accepts single keys, token names, ``item*N`` repeats and pointer moves ``goto(x,y)``
    (returned in the canonical form ``"goto(412,233)"``). Commas are separators too, except
    inside a goto. The whole batch is refused if any item is invalid or the expanded batch
    is too long, so a malformed model reply never moves the robot part-way.
    """
    if seq is None:
        return []
    if isinstance(seq, str):
        items = _TOKENS.findall(seq)
    elif isinstance(seq, (list, tuple)):
        items = []
        for it in seq:
            if not isinstance(it, str):
                raise KeyParseError(f"key items must be strings, got {type(it).__name__}")
            items.extend(_TOKENS.findall(it))
    else:
        raise KeyParseError("keys must be a string like 'w*3 a g' or a list of keys")
    keys: list[str] = []
    for item in items:
        if "(" in item or ")" in item:
            keys.append(_call_item(item))
            continue
        m = _ITEM.match(item)
        if not m:
            raise KeyParseError(f"cannot parse {item!r}; use forms like 'w', 'w*3' or 'MV_FWD'")
        n = int(m.group(2) or 1)
        if n < 1 or n > max_repeat:
            raise KeyParseError(f"repeat count in {item!r} must be 1..{max_repeat}")
        keys.extend([key_for(m.group(1))] * n)
    if len(keys) > max_keys:
        raise KeyParseError(f"batch has {len(keys)} keys; at most {max_keys} per turn")
    return keys


def key_table_json() -> list[dict]:
    """The table as JSON rows, served at /api/keys and embedded in agent prompts."""
    return [{"key": k, "token": tok, "description": desc} for k, (tok, desc) in KEY_TABLE.items()]


def compress_keys(keys: list[str]) -> str:
    """``["w", "w", "w", "goto(1,2)", "g"]`` -> ``"w*3 goto(1,2) g"`` (for logs and result lines)."""
    out: list[str] = []
    i = 0
    while i < len(keys):
        j = i + 1
        if "(" not in keys[i]:  # calls (goto, pick, ...) are never folded into "goto(..)*n"
            while j < len(keys) and keys[j] == keys[i]:
                j += 1
        n = j - i
        out.append(keys[i] if n == 1 else f"{keys[i]}*{n}")
        i = j
    return " ".join(out)
