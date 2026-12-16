"""RoboSky cell server: the robot's screen and keyboard, over HTTP.

* ``CellRuntime`` owns the backend (sorting sim, Isaac Lab X-Trainer, or any robot behind an
  RBP/1 bridge, see bridge.py). All backend calls
  run on ONE thread - the thread that calls ``run_forever()`` - because Isaac Sim must be
  driven from the thread that created it. HTTP handlers only enqueue commands and wait.
* ``serve()`` exposes the screen and the keyboard:

    GET  /agent            the agent's own screen: the frame + keyboard capture
    GET  /view             viewer for humans (read-only; ?control=1 enables takeover keys)
    GET  /api/screen.jpg   the current frame (1280 x 720 JPEG)
    GET  /api/version      {"version": n}  (cheap poll)
    GET  /api/state        status + privileged ground truth (for the oracle and logs)
    GET  /api/keys         the key table + this robot's action menu (actions.json)
    GET  /api/log?since=n  event log (keys, results, agent narration)
    POST /api/key          {"key": "w", "source": "agent"}   (also {"key": "goto(412,233)"})
    POST /api/step         {"keys": "2 goto(412,233) f*10 g r*9", "source": "agent",   (or "2 pick(412,233) place(130,452)")
                            "frame": {"w": 960, "q": 70}}   (optional: the new frame, base64,
                                                             in the reply - saves a round trip)
    POST /api/reset        {"seed": 3}
    POST /api/estop | /api/resume
    POST /api/say          {"text": "...", "source": "agent"}  (narration for viewers)
    POST /api/perturb      {"part": "auto", "dx": 0, "dy": 10, "yaw": 30}  (a disturbance for recovery demos:
                            push one part; only for backends with push_part, e.g. Isaac X-Trainer)

Safety: an E-stop refuses every motion key until /api/resume. A key from a human viewer
gives the human control for ``human_override_s`` seconds; agent keys are refused meanwhile
(Opensky's "the user reached for the mouse" rule). Both take effect BETWEEN the keys of a
batch that is already running, not only at the next batch. A batch also stops after a key
whose result is a surprise (a refusal, or a grasp that caught nothing), because the keys
after it were planned assuming it worked. The server binds to 127.0.0.1 by default; reach it
through an SSH tunnel, since it is unauthenticated.
"""
from __future__ import annotations

import base64
import io
import json
import os
import queue
import threading
import time
import traceback
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from PIL import Image

from . import actions as _actions
from .keys import KEY_TABLE, POINTER_HELP, POINTER_RANGE, KeyParseError, compress_keys, goto_target, key_table_json, parse_key_sequence
from .pages import AGENT_PAGE, VIEW_PAGE
from .screen import compose_screen, encode_jpeg

LEGEND = "1/2 select L/R arm   w a s d move   r/f up/down   q/e rotate   g grasp   o open   h home"
POINTER_LEGEND = LEGEND + "   goto(x,y) / click: move the dot there"


class CellRuntime:
    def __init__(self, backend, task: str | None = None, human_override_s: float = 3.0,
                 jpeg_quality: int = 82, trace_path: str | None = None, record_dir: str | None = None,
                 screen_scale: float = 1.0, show_progress: bool = True):
        self.backend = backend
        self.screen_scale = screen_scale  # 1.5 = draw the screen at 1920 x 1080 (sharper recordings)
        self.show_progress = show_progress  # False: the screen shows no progress and no "Task done" (self-judged runs)
        self.task = task or getattr(backend, "task", "")
        self.human_override_s = human_override_s
        self.jpeg_quality = jpeg_quality
        # one or two arms; keys 1 / 2 select arm_names[0] / [1] (a bridge may name them freely)
        self.arm_names = tuple(getattr(backend, "arm_names", ("left", "right")))[:2] or ("left",)
        self.active_arm = self.arm_names[0]
        self.step = 0
        self.version = 0
        self.estopped = False
        self.human_until = 0.0
        self.last_result = {"ok": True, "text": "ready - press keys to act"}
        self.episode_started = time.time()
        self.pointer = callable(getattr(backend, "goto", None))
        self.legend = POINTER_LEGEND if self.pointer else LEGEND
        if len(self.arm_names) == 1:  # one-arm robot: no arm selection, HOME moves that arm
            self.legend = self.legend.replace("1/2 select L/R arm   ", "").replace("move BOTH arms", "move the arm")
        # actions beyond the keys (actions.py): the robot's own units, or built here from the keys
        self.units = set(getattr(backend, "units", None) or _actions.BASIC_UNITS)
        self.cameras = [c for c in getattr(backend, "camera_names", ()) if c != "wrist"]
        self.available_actions = _actions.available(self.units, self.pointer, len(self.arm_names), self.cameras)
        self.action_menu = _actions.menu(self.units, self.pointer, len(self.arm_names), self.cameras)
        if "pick" in self.available_actions:  # keep the legend on one line: name the main actions only
            self.legend = self.legend.replace("   goto(x,y) / click: move the dot there", "") + \
                "   goto(x,y) pick(x,y) place(x,y) move(..) rotate(..) ..."
        self.view = ("wrist",)  # what the right panel shows: the wrist camera, ("camera", name), ("zoom", x, y)
        self._batch_human = False
        self._unit_log: list | None = None  # the units run inside the current action, for per-unit metrics
        self.held_offset: dict = {}  # per arm: fingertip height above the bottom of the part it picked (actions.py)
        # set from the HTTP thread the moment E-STOP is pressed, checked between the keys of
        # a running batch (the runtime thread is busy with that batch, so a queued command
        # alone would only take effect after it)
        self._abort = threading.Event()
        self._q: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._frame = b""
        self._state: dict = {}
        self._events: deque = deque(maxlen=400)
        self._event_id = 0
        self._trace = open(trace_path, "a", encoding="utf-8") if trace_path else None
        self.record_dir = record_dir
        self._rec_index = None
        if record_dir:  # every rendered frame + its time, for scripts/make_video.py
            os.makedirs(record_dir, exist_ok=True)
            self._rec_index = open(os.path.join(record_dir, "frames.jsonl"), "a", encoding="utf-8")
            if hasattr(backend, "frame_hook"):  # also a frame at every waypoint of a long move: smooth videos
                backend.frame_hook = self._render
        self._render()

    # -- thread plumbing -------------------------------------------------------
    def call(self, fn, *args, timeout: float = 120.0):
        """Run ``fn(*args)`` on the runtime thread and return its result."""
        box: dict = {}
        done = threading.Event()
        self._q.put((fn, args, box, done))
        if not done.wait(timeout):
            raise TimeoutError("cell runtime did not answer in time")
        if "error" in box:
            raise box["error"]
        return box["result"]

    def run_forever(self, should_stop=lambda: False, idle_hook=None) -> None:
        while not should_stop():
            try:
                fn, args, box, done = self._q.get(timeout=0.05)
            except queue.Empty:
                if idle_hook:
                    idle_hook()
                continue
            try:
                box["result"] = fn(*args)
            except Exception as e:  # report to the caller, keep serving
                traceback.print_exc()
                box["error"] = e
            finally:
                done.set()

    def start_thread(self) -> threading.Thread:
        """Convenience for backends that do not need the main thread (the sorting sim)."""
        stop = threading.Event()
        t = threading.Thread(target=self.run_forever, args=(stop.is_set,), daemon=True)
        t.stop_event = stop  # type: ignore[attr-defined]
        t.start()
        return t

    # -- events / snapshots ------------------------------------------------------
    def _log(self, source: str, kind: str, text: str, **extra) -> None:
        with self._lock:
            self._event_id += 1
            ev = {"id": self._event_id, "t": round(time.time(), 3), "source": source, "kind": kind, "text": text, **extra}
            self._events.append(ev)
        if self._trace:
            self._trace.write(json.dumps(ev, ensure_ascii=False) + "\n")
            self._trace.flush()

    def events_since(self, since: int) -> list[dict]:
        with self._lock:
            return [e for e in self._events if e["id"] > since]

    def _render(self) -> None:
        obs = self.backend.observe()
        prog = obs.get("progress", {})
        banner = "TASK DONE" if prog.get("success") and self.show_progress else ("E-STOP" if self.estopped else "")
        im = compose_screen(obs, task=self.task, active_arm=self.active_arm, step=self.step,
                            last_result=self.last_result, keys_legend=self.legend, banner=banner,
                            rulers=self.pointer, scale=self.screen_scale, view=self.view, show_progress=self.show_progress)
        frame = encode_jpeg(im, self.jpeg_quality)
        state = {
            "version": self.version + 1,
            "task": self.task,
            "howto": getattr(self.backend, "howto", ""),
            "howto_examples": getattr(self.backend, "howto_examples", []),
            "backend": getattr(self.backend, "name", type(self.backend).__name__),
            "step": self.step,
            "active_arm": self.active_arm,
            "view": list(self.view),
            "arms": obs.get("arms", {}),
            "progress": prog,
            "success": bool(prog.get("success")),
            "estopped": self.estopped,
            "human_control": time.time() < self.human_until,
            "last_result": self.last_result,
            "elapsed_s": round(time.time() - self.episode_started, 2),
        }
        with self._lock:
            self.version += 1
            self._frame = frame
            self._state = state
        if self._rec_index:
            name = f"frame_{self.version:06d}.jpg"
            with open(os.path.join(self.record_dir, name), "wb") as f:
                f.write(frame)
            self._rec_index.write(json.dumps({"file": name, "t": round(time.time(), 3), "step": self.step,
                                              "result": self.last_result.get("text", "")}) + "\n")
            self._rec_index.flush()

    def frame(self) -> tuple[bytes, int]:
        with self._lock:
            return self._frame, self.version

    def frame_scaled(self, width: int, quality: int) -> tuple[bytes, int]:
        """The current frame resized for a model (smaller image = fewer tokens, faster transfer)."""
        frame, ver = self.frame()
        if width >= 1280 and quality >= self.jpeg_quality:
            return frame, ver
        key = (ver, width, quality)
        with self._lock:
            cached = getattr(self, "_scaled", None)
        if cached and cached[0] == key:
            return cached[1], ver
        im = Image.open(io.BytesIO(frame))
        if width < im.width:
            im = im.resize((width, round(im.height * width / im.width)), Image.BILINEAR)
        out = encode_jpeg(im, quality)
        with self._lock:
            self._scaled = (key, out)
        return out, ver

    def state(self, privileged: bool = True) -> dict:
        with self._lock:
            st = dict(self._state)
        if privileged and hasattr(self.backend, "privileged"):
            st["privileged"] = self.call(self.backend.privileged)
        return st

    # -- commands (run on the runtime thread) -------------------------------------
    def _interrupted(self, is_human: bool) -> str | None:
        if self.estopped or self._abort.is_set():
            return "estop"
        if not is_human and time.time() < self.human_until:
            return "human_control"
        return None

    def _unit(self, unit: str, args: dict | None = None, note: str = "") -> dict:
        """One robot unit inside an action (actions.py): the same E-STOP / takeover checks as
        between the keys of a batch, and a recorded frame per unit."""
        if (why := self._interrupted(self._batch_human)):
            return {"ok": False, "interrupt": why,
                    "msg": "E-STOP pressed" if why == "estop" else "a human operator took control"}
        t0, m0 = time.perf_counter(), self._motion()
        res = self._unit_raw(unit, args)
        if self._unit_log is not None:  # [unit, wall ms, simulated ms, fingertip path cm, ok | halt | refused]
            m1 = self._motion()
            flag = "refused" if not res.get("ok") else ("halt" if res.get("halt") else "ok")
            self._unit_log.append([unit, round((time.perf_counter() - t0) * 1000, 1),
                                   round((m1[0] - m0[0]) * 1000, 1) if m0 else None,
                                   round(m1[1] - m0[1], 1) if m0 else None, flag])
        if self.record_dir and res.get("ok"):
            self.last_result = {"ok": True, "text": f"{note}: {unit} -> {res.get('msg', '')}"}
            self._render()
        return res

    def _motion(self):
        """(simulated seconds, total fingertip path cm) from a backend that keeps them, else None."""
        fn = getattr(self.backend, "motion_stats", None)
        if not callable(fn):
            return None
        m = fn()
        return float(m.get("sim_s", 0.0)), float(sum((m.get("path_cm") or {}).values()))

    def _unit_raw(self, unit: str, args: dict | None) -> dict:
        if unit == "GOTO":
            if not self.pointer:
                return {"ok": False, "msg": "this cell has no pointer"}
            res = self.backend.goto(self.active_arm, args["x"], args["y"])
        elif unit not in self.units:
            return {"ok": False, "msg": f"{unit} is not supported by this robot"}
        elif args:  # a unit with arguments (MOVE, ROTATE, PICK, ...): only robots that list it get it
            res = self.backend.apply(unit, self.active_arm, args)
        else:
            res = self.backend.apply(unit, self.active_arm)
        return res

    def _apply_key(self, k: str) -> tuple[str, dict]:
        if self.view[0] == "zoom" and not k.startswith(("zoom(", "look(")):
            self.view = ("wrist",)  # a close-up shows one moment: the wrist camera returns at the next move
        if "(" in k and goto_target(k) is None:  # an action call: pick(..), move(..), goto(x,y,h), ...
            return k, _actions.execute(self, k)
        target = goto_target(k)
        if target is not None:
            label = f"GOTO({target[0]},{target[1]})"
            if not self.pointer:
                return label, {"ok": False, "msg": "this cell has no pointer; use w/a/s/d"}
            return label, self.backend.goto(self.active_arm, *target)
        token = KEY_TABLE[k][0]
        if token in ("SELECT_LEFT", "SELECT_RIGHT"):
            i = 0 if token == "SELECT_LEFT" else 1
            if i >= len(self.arm_names):
                return token, {"ok": False, "msg": f"this robot has one arm ({self.arm_names[0]})"}
            self.active_arm = self.arm_names[i]
            return token, {"ok": True, "msg": f"{self.active_arm.upper()} arm active"}
        return token, self.backend.apply(token, self.active_arm)

    def _do_keys(self, keys: list[str], source: str) -> dict:
        is_human = source.startswith("human")
        refused = self._interrupted(is_human)
        if refused:
            why = "E-STOP is active (resume first)" if refused == "estop" else "a human operator has control right now"
            self.last_result = {"ok": False, "text": f"REFUSED: {why}"}
            self._render()
            return {"ok": False, "executed": [], "refused": refused}
        if is_human:
            self.human_until = time.time() + self.human_override_s
        self._batch_human = is_human
        executed, msgs, ok, key_ms, stopped, halted = [], [], True, [], None, False
        status, sim_ms, path_cm, units = [], [], [], []  # per key: ok | halt | refused | interrupted, robot metrics
        for i, k in enumerate(keys):
            if i and (refused := self._interrupted(is_human)):  # E-STOP / takeover mid-batch
                ok, stopped = False, refused
                msgs.append("STOPPED: " + ("E-STOP pressed" if refused == "estop" else "a human operator took control"))
                break
            t_key = time.perf_counter()
            m0 = self._motion()
            self._unit_log = [] if "(" in k and goto_target(k) is None else None
            token, res = self._apply_key(k)
            key_ms.append(round((time.perf_counter() - t_key) * 1000, 1))
            if m0:
                m1 = self._motion()
                sim_ms.append(round((m1[0] - m0[0]) * 1000, 1))
                path_cm.append(round(m1[1] - m0[1], 1))
            units.append(self._unit_log)
            self._unit_log = None
            status.append("interrupted" if res.get("interrupt") else "refused" if not res.get("ok")
                          else "halt" if res.get("halt") else "ok")
            if res.get("interrupt"):  # E-STOP / takeover inside an action
                ok, stopped = False, res["interrupt"]
                if res.get("units"):
                    executed.append(token)
                    self.step += res["units"]
                msgs.append("STOPPED: " + res.get("msg", ""))
                break
            if res.get("ok"):
                executed.append(token)
                self.step += max(1, int(res.get("units", 1)))
                msgs.append(res.get("msg", ""))
                halted = bool(res.get("halt"))
                if halted and i < len(keys) - 1:
                    stopped = "surprise"
                    msgs[-1] += f" (batch stopped: {len(keys) - 1 - i} later key(s) not pressed)"
                if self.record_dir and i < len(keys) - 1:
                    self.last_result = {"ok": True, "text": f"{token} -> {res.get('msg', '')}"}
                    self._render()
                if stopped:
                    break
            else:
                ok = False
                msgs.append(f"REFUSED {token}: {res.get('msg', '')}")
                break
        tail = msgs[-1] if msgs else ""
        text = f"{len(executed)} key(s) {compress_keys(executed)}" + (f" -> {tail}" if tail else "")
        self.last_result = {"ok": ok, "text": text}
        t_render = time.perf_counter()
        self._render()
        timing = {"keys_ms": key_ms, "render_ms": round((time.perf_counter() - t_render) * 1000, 1), "status": status}
        if sim_ms:  # the robot's own time and travel per key (simulated s, fingertip cm), see motion_stats()
            timing["sim_ms"], timing["path_cm"] = sim_ms, path_cm
        if any(u is not None for u in units):  # per action: [unit, wall ms, sim ms, path cm, flag] of its units
            timing["units"] = units
        self._log(source, "keys", text, keys=keys, executed=executed, ok=ok, step=self.step, timing=timing)
        out = {"ok": ok, "executed": executed, "messages": msgs, "result_line": text, "timing": timing}
        if stopped:
            out["stopped"] = stopped
        if halted:  # the last key run was a surprise; a client sending one key at a time stops here
            out["halt"] = True
        return out

    def _do_perturb(self, part, dx: float, dy: float, yaw: float, source: str) -> dict:
        fn = getattr(self.backend, "push_part", None)
        if not callable(fn):
            return {"ok": False, "msg": "this robot cannot be disturbed from the cell"}
        gen = fn(part, dx, dy, yaw)
        while True:
            try:
                next(gen)
            except StopIteration as e:
                res = dict(e.value or {"ok": False, "msg": "no result"})
                break
            if self.record_dir:  # the push shows in the recording as it happens
                self._render()
        self._render()
        self._log(source, "perturb", res.get("msg", ""), part=res.get("part"), dx=dx, dy=dy, yaw=yaw, ok=bool(res.get("ok")))
        return res

    def _do_reset(self, seed) -> dict:
        self.backend.reset(seed)
        self.active_arm, self.step, self.estopped = self.arm_names[0], 0, False
        self.view = ("wrist",)
        self.human_until = 0.0
        self.episode_started = time.time()
        self.last_result = {"ok": True, "text": f"episode reset (seed {seed})"}
        self._render()
        self._log("system", "reset", f"reset seed={seed}", seed=seed)
        return {"ok": True}

    def _do_estop(self, on: bool, source: str) -> dict:
        self.estopped = on
        if not on:
            self._abort.clear()
        if on and hasattr(self.backend, "hold"):
            self.backend.hold()
        self.last_result = {"ok": not on, "text": "E-STOP pressed - motion refused" if on else "resumed"}
        self._render()
        self._log(source, "estop" if on else "resume", self.last_result["text"])
        return {"ok": True, "estopped": on}

    # -- public API (any thread) ----------------------------------------------------
    def press(self, keys, source: str = "agent", frame: dict | None = None) -> dict:
        """Run a key batch. ``frame={"w": 960, "q": 70}`` adds the resulting screen (base64 JPEG)
        to the reply, so an agent needs no separate capture before its next turn."""
        parsed = parse_key_sequence(keys)
        if not parsed:
            raise KeyParseError("no keys given")
        if str(source).startswith("human"):
            # the operator reached for the keyboard: a running agent batch stops at its next key
            self.human_until = max(self.human_until, time.time() + self.human_override_s)
        # a batch of skills on a slow robot (or while recording at 1080p) can run for minutes: wait for it, since
        # replying early would tell the agent "failed" while the robot is still moving
        res = self.call(self._do_keys, parsed, source, timeout=900.0)
        with self._lock:
            st = self._state
            res["version"] = self.version
        res["step"] = st.get("step", self.step)
        res["success"] = bool(st.get("success"))
        res["progress"] = st.get("progress", {})
        if frame:
            jpg, ver = self.frame_scaled(max(320, min(int(frame.get("w", 960)), 1280)), max(30, min(int(frame.get("q", 70)), 95)))
            res["frame"] = {"mime": "image/jpeg", "base64": base64.b64encode(jpg).decode("ascii"), "version": ver}
        return res

    def reset(self, seed=None) -> dict:
        return self.call(self._do_reset, seed)

    def estop(self, on: bool = True, source: str = "human") -> dict:
        if on:
            self._abort.set()  # immediately, even while a batch is running
        return self.call(self._do_estop, on, source)

    def perturb(self, part="auto", dx: float = 0.0, dy: float = 10.0, yaw: float = 30.0, source: str = "human") -> dict:
        """A disturbance (recovery demos): push one part; the agent is not told, it has to notice."""
        return self.call(self._do_perturb, part, float(dx), float(dy), float(yaw), source)

    def say(self, text: str, source: str = "agent") -> None:
        self._log(source, "say", str(text)[:500])


def _handler(rt: CellRuntime):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # noqa: A003
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload, code: int = 200) -> None:
            self._send(code, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0:
                return {}
            try:
                return json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            except json.JSONDecodeError:
                return {}

        def do_GET(self):  # noqa: N802
            u = urlparse(self.path)
            q = parse_qs(u.query)
            try:
                if u.path in ("/", "/view"):
                    self._send(200, VIEW_PAGE.encode("utf-8"), "text/html; charset=utf-8")
                elif u.path == "/agent":
                    self._send(200, AGENT_PAGE.encode("utf-8"), "text/html; charset=utf-8")
                elif u.path == "/api/screen.jpg":
                    w = int(q.get("w", ["1280"])[0] or 1280)
                    jq = int(q.get("q", [str(rt.jpeg_quality)])[0] or rt.jpeg_quality)
                    frame, ver = rt.frame_scaled(max(320, min(w, 1280)), max(30, min(jq, 95)))
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(frame)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Cell-Version", str(ver))
                    self.end_headers()
                    self.wfile.write(frame)
                elif u.path == "/api/version":
                    self._json({"version": rt.frame()[1], "step": rt.step})
                elif u.path == "/api/state":
                    self._json(rt.state(privileged=q.get("privileged", ["1"])[0] != "0"))
                elif u.path == "/api/keys":
                    self._json({"keys": key_table_json(), "legend": rt.legend,
                                "pointer": {"syntax": "goto(x,y)", "range": POINTER_RANGE, "help": POINTER_HELP} if rt.pointer else None,
                                "actions": rt.action_menu, "arms": list(rt.arm_names)})
                elif u.path == "/api/log":
                    self._json({"events": rt.events_since(int(q.get("since", ["0"])[0] or 0))})
                else:
                    self._json({"error": "not found"}, 404)
            except Exception as e:  # pragma: no cover - defensive
                self._json({"error": str(e)}, 500)

        def do_POST(self):  # noqa: N802
            u = urlparse(self.path)
            body = self._body()
            src = str(body.get("source") or "agent")[:40]
            try:
                if u.path == "/api/key":
                    self._json(rt.press([str(body.get("key", ""))], src))
                elif u.path == "/api/step":
                    frame = body.get("frame")
                    self._json(rt.press(body.get("keys", ""), src, frame=frame if isinstance(frame, dict) else None))
                elif u.path == "/api/reset":
                    self._json(rt.reset(body.get("seed")))
                elif u.path == "/api/estop":
                    self._json(rt.estop(True, src))
                elif u.path == "/api/resume":
                    self._json(rt.estop(False, src))
                elif u.path == "/api/say":
                    rt.say(body.get("text", ""), src)
                    self._json({"ok": True})
                elif u.path == "/api/perturb":
                    self._json(rt.perturb(body.get("part", "auto"), body.get("dx", 0.0), body.get("dy", 10.0),
                                          body.get("yaw", 30.0), src))
                else:
                    self._json({"error": "not found"}, 404)
            except KeyParseError as e:
                self._json({"ok": False, "error": str(e)}, 400)
            except TimeoutError as e:
                self._json({"ok": False, "error": str(e)}, 504)
            except Exception as e:  # pragma: no cover - defensive
                self._json({"ok": False, "error": str(e)}, 500)

    return Handler


def serve(rt: CellRuntime, host: str = "127.0.0.1", port: int = 8780) -> ThreadingHTTPServer:
    """Start the HTTP server on a daemon thread and return it (``.server_address`` has the port)."""
    httpd = ThreadingHTTPServer((host, port), _handler(rt))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd
