"""RoboSky cell server: the robot's screen and keyboard, over HTTP.

* ``CellRuntime`` owns the backend (sorting sim or Isaac Lab X-Trainer). All backend calls
  run on ONE thread - the thread that calls ``run_forever()`` - because Isaac Sim must be
  driven from the thread that created it. HTTP handlers only enqueue commands and wait.
* ``serve()`` exposes the screen and the keyboard:

    GET  /agent            the agent's own screen: the frame + keyboard capture
    GET  /view             viewer for humans (read-only; ?control=1 enables takeover keys)
    GET  /api/screen.jpg   the current frame (1280 x 720 JPEG)
    GET  /api/version      {"version": n}  (cheap poll)
    GET  /api/state        status + privileged ground truth (for the oracle and logs)
    GET  /api/keys         the key table
    GET  /api/log?since=n  event log (keys, results, agent narration)
    POST /api/key          {"key": "w", "source": "agent"}
    POST /api/step         {"keys": "w*3 a g", "source": "agent"}
    POST /api/reset        {"seed": 3}
    POST /api/estop | /api/resume
    POST /api/say          {"text": "...", "source": "agent"}  (narration for viewers)

Safety: an E-stop refuses every motion key until /api/resume. A key from a human viewer
gives the human control for ``human_override_s`` seconds; agent keys are refused meanwhile
(Opensky's "the user reached for the mouse" rule). The server binds to 127.0.0.1 by default;
reach it through an SSH tunnel, since it is unauthenticated.
"""
from __future__ import annotations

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

from .keys import KEY_TABLE, KeyParseError, key_table_json, parse_key_sequence
from .pages import AGENT_PAGE, VIEW_PAGE
from .screen import compose_screen, encode_jpeg

LEGEND = "1/2 select L/R arm   w a s d move   r/f up/down   q/e rotate   g grasp   o open   h home"


class CellRuntime:
    def __init__(self, backend, task: str | None = None, human_override_s: float = 3.0,
                 jpeg_quality: int = 82, trace_path: str | None = None, record_dir: str | None = None):
        self.backend = backend
        self.task = task or getattr(backend, "task", "")
        self.human_override_s = human_override_s
        self.jpeg_quality = jpeg_quality
        self.active_arm = "left"
        self.step = 0
        self.version = 0
        self.estopped = False
        self.human_until = 0.0
        self.last_result = {"ok": True, "text": "ready - press keys to act"}
        self.episode_started = time.time()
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
        banner = "TASK DONE" if prog.get("success") else ("E-STOP" if self.estopped else "")
        im = compose_screen(obs, task=self.task, active_arm=self.active_arm, step=self.step,
                            last_result=self.last_result, keys_legend=LEGEND, banner=banner)
        frame = encode_jpeg(im, self.jpeg_quality)
        state = {
            "version": self.version + 1,
            "task": self.task,
            "backend": getattr(self.backend, "name", type(self.backend).__name__),
            "step": self.step,
            "active_arm": self.active_arm,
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
    def _do_keys(self, keys: list[str], source: str) -> dict:
        now = time.time()
        is_human = source.startswith("human")
        if self.estopped:
            self.last_result = {"ok": False, "text": "REFUSED: E-STOP is active (resume first)"}
            self._render()
            return {"ok": False, "executed": [], "refused": "estop"}
        if not is_human and now < self.human_until:
            self.last_result = {"ok": False, "text": "REFUSED: a human operator has control right now"}
            self._render()
            return {"ok": False, "executed": [], "refused": "human_control"}
        if is_human:
            self.human_until = now + self.human_override_s
        executed, msgs, ok, key_ms = [], [], True, []
        for k in keys:
            token = KEY_TABLE[k][0]
            t_key = time.perf_counter()
            if token == "SELECT_LEFT":
                self.active_arm, res = "left", {"ok": True, "msg": "LEFT arm active"}
            elif token == "SELECT_RIGHT":
                self.active_arm, res = "right", {"ok": True, "msg": "RIGHT arm active"}
            else:
                res = self.backend.apply(token, self.active_arm)
            key_ms.append(round((time.perf_counter() - t_key) * 1000, 1))
            if res.get("ok"):
                executed.append(token)
                self.step += 1
                msgs.append(res.get("msg", ""))
                if self.record_dir and k is not keys[-1]:
                    self.last_result = {"ok": True, "text": f"{token} -> {res.get('msg', '')}"}
                    self._render()
            else:
                ok = False
                msgs.append(f"REFUSED {token}: {res.get('msg', '')}")
                break
        tail = msgs[-1] if msgs else ""
        text = f"{len(executed)} key(s) {' '.join(executed)}" + (f" -> {tail}" if tail else "")
        self.last_result = {"ok": ok, "text": text}
        t_render = time.perf_counter()
        self._render()
        timing = {"keys_ms": key_ms, "render_ms": round((time.perf_counter() - t_render) * 1000, 1)}
        self._log(source, "keys", text, keys=keys, executed=executed, ok=ok, step=self.step, timing=timing)
        return {"ok": ok, "executed": executed, "messages": msgs, "result_line": text, "timing": timing}

    def _do_reset(self, seed) -> dict:
        self.backend.reset(seed)
        self.active_arm, self.step, self.estopped = "left", 0, False
        self.human_until = 0.0
        self.episode_started = time.time()
        self.last_result = {"ok": True, "text": f"episode reset (seed {seed})"}
        self._render()
        self._log("system", "reset", f"reset seed={seed}", seed=seed)
        return {"ok": True}

    def _do_estop(self, on: bool, source: str) -> dict:
        self.estopped = on
        if on and hasattr(self.backend, "hold"):
            self.backend.hold()
        self.last_result = {"ok": not on, "text": "E-STOP pressed - motion refused" if on else "resumed"}
        self._render()
        self._log(source, "estop" if on else "resume", self.last_result["text"])
        return {"ok": True, "estopped": on}

    # -- public API (any thread) ----------------------------------------------------
    def press(self, keys, source: str = "agent") -> dict:
        parsed = parse_key_sequence(keys)
        if not parsed:
            raise KeyParseError("no keys given")
        res = self.call(self._do_keys, parsed, source)
        res["version"] = self.version
        res["step"] = self.step
        return res

    def reset(self, seed=None) -> dict:
        return self.call(self._do_reset, seed)

    def estop(self, on: bool = True, source: str = "human") -> dict:
        return self.call(self._do_estop, on, source)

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
                    self._json({"keys": key_table_json(), "legend": LEGEND})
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
                    self._json(rt.press(body.get("keys", ""), src))
                elif u.path == "/api/reset":
                    self._json(rt.reset(body.get("seed")))
                elif u.path == "/api/estop":
                    self._json(rt.estop(True, src))
                elif u.path == "/api/resume":
                    self._json(rt.estop(False, src))
                elif u.path == "/api/say":
                    rt.say(body.get("text", ""), src)
                    self._json({"ok": True})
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
