"""RoboSky cell: a robot exposed as a screen plus a keyboard, for screen-watching agents.

The backend is either the zero-GPU ``SortingSim`` (Task 1 stand-in) or the Isaac Lab
X-Trainer adapter in ``xtrainer_isaac`` (imported only inside an Isaac Sim process).
"""
from .keys import KEY_TABLE, KeyParseError, parse_key_sequence
from .server import CellRuntime, serve
from .sorting_sim import SortingSim

__all__ = ["KEY_TABLE", "KeyParseError", "parse_key_sequence", "CellRuntime", "serve", "SortingSim"]
