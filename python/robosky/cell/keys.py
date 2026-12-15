"""Key protocol of the RoboSky cell: one key press = one semantic action unit.

The agent operates the robot the way a person plays a game: it looks at the cell's
screen and presses keys. Every key maps to one discrete action unit in the style of
Show-Harness (showlab/Show-Harness, Apache-2.0): incremental end-effector moves, explicit
idempotent gripper tokens and arm selection for the dual-arm X-Trainer.

Directions are defined in the TOP camera image shown on the cell screen:
``w`` = image up, ``s`` = image down, ``a`` = image left, ``d`` = image right,
``r`` = up (away from the table), ``f`` = down (toward the table).

This table is the single source of truth: the cell server serves it at ``/api/keys``
and the screen agent (src/cell-keys.js) mirrors it; a test keeps them in sync.
"""
from __future__ import annotations

import re

STEP_M = 0.02          # one move key = 2 cm
YAW_STEP_DEG = 15.0    # one rotate key = 15 degrees
MAX_KEYS_PER_BATCH = 12  # keys per agent turn (Opensky used 8; longer batches mean fewer model calls)
MAX_REPEAT = 10        # "w*10" (20 cm) at most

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


class KeyParseError(ValueError):
    """Raised for a key sequence the cell refuses; the message is shown to the agent."""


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

    Accepts single keys, token names and ``item*N`` repeats. Commas are separators too.
    The whole batch is refused if any item is invalid or the expanded batch is too long,
    so a malformed model reply never moves the robot part-way.
    """
    if seq is None:
        return []
    if isinstance(seq, str):
        items = [t for t in re.split(r"[\s,]+", seq.strip()) if t]
    elif isinstance(seq, (list, tuple)):
        items = []
        for it in seq:
            if not isinstance(it, str):
                raise KeyParseError(f"key items must be strings, got {type(it).__name__}")
            items.extend(t for t in re.split(r"[\s,]+", it.strip()) if t)
    else:
        raise KeyParseError("keys must be a string like 'w*3 a g' or a list of keys")
    keys: list[str] = []
    for item in items:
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
