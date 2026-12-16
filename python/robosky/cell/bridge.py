"""RoboSky Bridge Protocol (RBP/1): plug any robot or simulator into a RoboSky cell over HTTP.

A cell (screen, keyboard, pointer, E-stop, human takeover, recording) drives its robot through a
small backend interface: observe / act / goto / reset / hold. Inside one Python process that
interface is a plain object (``SortingSim``, ``XTrainerIsaacBackend``). RBP/1 puts the same
interface on the wire as JSON over HTTP, so a robot in any language, process or machine - a
ROS 2 node, a MuJoCo / SAPIEN / Isaac script, a vendor SDK on a real arm - joins by serving
these endpoints. Agents, the cell and its safety rules stay exactly the same.

    GET  /rbp/info        {"protocol": "robosky-bridge/1", "name", "arms", "pointer", "units",
                           "task", "howto", "howto_examples", "privileged"}
    GET  /rbp/observe     {"top": IMAGE, "wrist": {arm: IMAGE}, "markers": [...], "arms": {...},
                           "progress": {...}, "targets": [...]}           IMAGE = {"jpeg": base64}
    POST /rbp/act         {"unit": "MV_FWD", "arm": "left"}     -> RESULT
    POST /rbp/goto        {"arm": "left", "x": 412, "y": 233}   -> RESULT  (only when "pointer")
    POST /rbp/reset       {"seed": 3}                           -> {"ok": true}
    POST /rbp/hold        {}                                    -> {"ok": true}  (E-STOP: stop now)
    GET  /rbp/privileged  ground truth for scripted oracles and scoring (optional; never shown
                          to agents)

    RESULT = {"ok": bool, "msg": str, "halt": bool (optional: a surprise, stop the batch)}

docs/PROTOCOL.md specifies every field and has a skeleton for a new robot; scripts/check_bridge.py
tests a bridge against it; scripts/run_bridge.py serves the sorting sim as the reference bridge.

Server side: ``BridgeServer(backend)`` + ``serve_bridge()`` expose any Python backend.
Client side: ``RemoteBackend(url)`` is a backend whose robot lives behind a bridge URL; hand it
to ``CellRuntime`` like any other backend (``scripts/run_cell.py --bridge URL``).
"""
from __future__ import annotations

import base64
import io
import json
import queue
import threading
import time
import traceback
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

PROTOCOL = "robosky-bridge/1"
# action units a bridge may implement (the cell's keys map onto them; see keys.py)
UNITS = ("MV_FWD", "MV_BACK", "MV_LEFT", "MV_RIGHT", "MV_UP", "MV_DOWN",
         "ROTATE_CCW", "ROTATE_CW", "GRASP", "RELEASE", "HOME")
REQUIRED_UNITS = ("MV_FWD", "MV_BACK", "MV_LEFT", "MV_RIGHT", "MV_UP", "MV_DOWN", "GRASP", "RELEASE")
# optional units that take arguments ({"unit": "MOVE", "arm": "arm", "args": {"dx": 0, "dy": 3, "dz": -4}});
# a robot that lists one does that action itself, otherwise the cell builds it from the basic units
# (see actions.json for each unit's arguments)
PARAM_UNITS = ("MOVE", "ROTATE", "MOVE_TOOL", "GRIP", "WAIT", "PICK", "PLACE", "PRESS", "PULL_OPEN",
               "POUR", "INSERT", "TURN", "WIPE", "PUSH_TO", "HANDOVER")


# -- images on the wire ------------------------------------------------------------------
def encode_image(img, quality: int = 90) -> dict:
    """HxWx3 uint8 array or PIL image -> {"jpeg": base64, "w": W, "h": H}."""
    im = img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img, dtype=np.uint8))
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=int(quality))
    return {"jpeg": base64.b64encode(buf.getvalue()).decode("ascii"), "w": im.width, "h": im.height}


def decode_image(d) -> np.ndarray:
    """{"jpeg": base64} (or {"png": base64}) -> HxWx3 uint8 array."""
    raw = d.get("jpeg") or d.get("png")
    if not raw:
        raise ValueError("image needs a 'jpeg' or 'png' field (base64)")
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB"))


def _plain(x):
    """numpy scalars / arrays -> JSON types (backends return numpy freely)."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def _result(res) -> dict:
    res = dict(res or {})
    out = {"ok": bool(res.get("ok")), "msg": str(res.get("msg", ""))}
    if res.get("halt"):
        out["halt"] = True
    return out


# -- server: expose a Python backend --------------------------------------------------
class BridgeServer:
    """Serves one backend over RBP/1. Backend calls run on ONE thread, the one that calls
    ``run_forever()`` (Isaac Sim must be driven from the thread that created it); use
    ``start_thread()`` for backends that do not care (the sorting sim, MuJoCo)."""

    def __init__(self, backend, jpeg_quality: int = 90):
        self.backend = backend
        self.jpeg_quality = jpeg_quality
        self._q: queue.Queue = queue.Queue()
        self.arm_names = list(getattr(backend, "arm_names", ("left", "right")))

    def call(self, fn, *args, timeout: float = 300.0):
        box: dict = {}
        done = threading.Event()
        self._q.put((fn, args, box, done))
        if not done.wait(timeout):
            raise TimeoutError("bridge backend did not answer in time")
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
        stop = threading.Event()
        t = threading.Thread(target=self.run_forever, args=(stop.is_set,), daemon=True)
        t.stop_event = stop  # type: ignore[attr-defined]
        t.start()
        return t

    # endpoint bodies -------------------------------------------------------------------
    def info(self) -> dict:
        b = self.backend
        return {
            "protocol": PROTOCOL,
            "name": getattr(b, "name", type(b).__name__),
            "arms": self.arm_names,
            "pointer": callable(getattr(b, "goto", None)),
            "units": list(getattr(b, "units", UNITS)),
            "cameras": [c for c in getattr(b, "camera_names", ()) if c != "wrist"],
            "task": getattr(b, "task", ""),
            "howto": getattr(b, "howto", ""),
            "howto_examples": _plain(getattr(b, "howto_examples", [])),
            "privileged": callable(getattr(b, "privileged", None)),
        }

    def observe(self, quality: int | None = None) -> dict:
        obs = self.call(self.backend.observe)
        q = quality or self.jpeg_quality
        out = {k: _plain(v) for k, v in obs.items() if k not in ("top", "wrist", "cameras")}
        out["top"] = encode_image(obs["top"], q)
        out["wrist"] = {a: encode_image(im, q) for a, im in (obs.get("wrist") or {}).items() if im is not None}
        if obs.get("cameras"):
            out["cameras"] = {c: encode_image(im, q) for c, im in obs["cameras"].items() if im is not None}
        out["t"] = round(time.time(), 3)
        return out

    def act(self, unit: str, arm: str, args: dict | None = None) -> dict:
        if arm not in self.arm_names:
            return {"ok": False, "msg": f"no arm named {arm!r} (arms: {', '.join(self.arm_names)})"}
        if args:
            if unit not in getattr(self.backend, "units", ()):
                return {"ok": False, "msg": f"{unit} is not supported by this robot"}
            return _result(self.call(self.backend.apply, unit, arm, dict(args)))
        return _result(self.call(self.backend.apply, unit, arm))

    def goto(self, arm: str, x: float, y: float) -> dict:
        if not callable(getattr(self.backend, "goto", None)):
            return {"ok": False, "msg": "this robot has no pointer (goto)"}
        if arm not in self.arm_names:
            return {"ok": False, "msg": f"no arm named {arm!r}"}
        return _result(self.call(self.backend.goto, arm, x, y))

    def reset(self, seed) -> dict:
        self.call(self.backend.reset, seed)
        return {"ok": True}

    def hold(self) -> dict:
        if callable(getattr(self.backend, "hold", None)):
            self.call(self.backend.hold)
        return {"ok": True}

    def privileged(self) -> dict:
        return _plain(self.call(self.backend.privileged))


def _bridge_handler(br: BridgeServer):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # noqa: A003
            pass

        def _json(self, payload, code: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            try:
                return json.loads(self.rfile.read(n).decode("utf-8") or "{}") if n > 0 else {}
            except json.JSONDecodeError:
                return {}

        def do_GET(self):  # noqa: N802
            u = urlparse(self.path)
            q = parse_qs(u.query)
            try:
                if u.path == "/rbp/info":
                    self._json(br.info())
                elif u.path == "/rbp/observe":
                    quality = int(q.get("q", ["0"])[0] or 0) or None
                    self._json(br.observe(quality))
                elif u.path == "/rbp/privileged" and br.info()["privileged"]:
                    self._json(br.privileged())
                else:
                    self._json({"error": "not found"}, 404)
            except TimeoutError as e:
                self._json({"error": str(e)}, 504)
            except Exception as e:
                self._json({"error": f"{type(e).__name__}: {e}"}, 500)

        def do_POST(self):  # noqa: N802
            u = urlparse(self.path)
            b = self._body()
            try:
                if u.path == "/rbp/act":
                    args = b.get("args")
                    if args is not None and not isinstance(args, dict):
                        raise ValueError("args must be an object")
                    self._json(br.act(str(b.get("unit", "")), str(b.get("arm", br.arm_names[0])), args))
                elif u.path == "/rbp/goto":
                    self._json(br.goto(str(b.get("arm", br.arm_names[0])), float(b["x"]), float(b["y"])))
                elif u.path == "/rbp/reset":
                    self._json(br.reset(b.get("seed")))
                elif u.path == "/rbp/hold":
                    self._json(br.hold())
                else:
                    self._json({"error": "not found"}, 404)
            except (KeyError, ValueError, TypeError) as e:
                self._json({"ok": False, "msg": f"bad request: {e}"}, 400)
            except TimeoutError as e:
                self._json({"ok": False, "msg": str(e)}, 504)
            except Exception as e:
                self._json({"ok": False, "msg": f"{type(e).__name__}: {e}"}, 500)

    return Handler


def serve_bridge(br: BridgeServer, host: str = "127.0.0.1", port: int = 8790) -> ThreadingHTTPServer:
    """Start the bridge's HTTP server on a daemon thread (``.server_address`` has the port)."""
    httpd = ThreadingHTTPServer((host, port), _bridge_handler(br))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


# -- client: a cell backend whose robot is behind a bridge ------------------------------
class BridgeError(RuntimeError):
    pass


class RemoteBackend:
    """A cell backend that forwards every call to an RBP/1 bridge.

    Exposes the same duck-typed interface as the in-process backends, so ``CellRuntime``
    cannot tell the difference: ``observe() apply(unit, arm) reset(seed)`` always, ``goto``
    when the bridge has a pointer, ``privileged`` when it shares ground truth, ``hold``."""

    def __init__(self, url: str, timeout: float = 300.0):
        self.url = url.rstrip("/")
        self.timeout = timeout
        info = self._get("/rbp/info")
        proto = str(info.get("protocol", ""))
        if proto.split("/")[0] != PROTOCOL.split("/")[0]:
            raise BridgeError(f"{self.url} does not speak {PROTOCOL} (protocol: {proto or 'missing'})")
        if proto != PROTOCOL:
            print(f"[robosky-bridge] warning: bridge speaks {proto}, this cell {PROTOCOL}", flush=True)
        self.info = info
        self.name = f"{info.get('name', 'remote')} (bridge)"
        self.task = info.get("task", "")
        self.howto = info.get("howto", "")
        self.howto_examples = info.get("howto_examples", [])
        self.arm_names = tuple(info.get("arms") or ("left", "right"))[:2]
        self.units = tuple(info.get("units") or UNITS)
        self.camera_names = tuple(info.get("cameras") or ())
        if info.get("pointer"):
            self.goto = self._goto
        if info.get("privileged"):
            self.privileged = self._privileged
        self.last_ms = 0.0  # round trip of the last call, for diagnostics

    # transport ---------------------------------------------------------------------------
    def _req(self, path: str, body: dict | None = None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.url + path, data=data, method="GET" if body is None else "POST",
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                out = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            try:
                out = json.loads(e.read().decode("utf-8"))
            except Exception:
                raise BridgeError(f"{path}: HTTP {e.code}") from e
            if "ok" not in out:
                raise BridgeError(f"{path}: HTTP {e.code} {out.get('error', '')}") from e
        except urllib.error.URLError as e:
            raise BridgeError(f"cannot reach the bridge at {self.url}: {e.reason}") from e
        self.last_ms = (time.perf_counter() - t0) * 1000
        return out

    def _get(self, path: str):
        return self._req(path)

    def _post(self, path: str, body: dict):
        return self._req(path, body)

    # backend interface -------------------------------------------------------------------
    def observe(self) -> dict:
        obs = self._get("/rbp/observe")
        obs["top"] = decode_image(obs["top"])
        obs["wrist"] = {a: decode_image(im) for a, im in (obs.get("wrist") or {}).items()}
        if obs.get("cameras"):
            obs["cameras"] = {c: decode_image(im) for c, im in obs["cameras"].items()}
        return obs

    def apply(self, unit: str, arm: str, args: dict | None = None) -> dict:
        if unit not in self.units:
            return {"ok": False, "msg": f"{unit} is not supported by this robot"}
        body = {"unit": unit, "arm": arm}
        if args:
            body["args"] = args
        return _result(self._post("/rbp/act", body))

    def _goto(self, arm: str, x: float, y: float) -> dict:
        return _result(self._post("/rbp/goto", {"arm": arm, "x": x, "y": y}))

    def reset(self, seed=None) -> None:
        res = self._post("/rbp/reset", {"seed": seed})
        if not res.get("ok", True):
            raise BridgeError(f"reset failed: {res.get('msg', '')}")

    def hold(self) -> None:
        self._post("/rbp/hold", {})

    def _privileged(self) -> dict:
        return self._get("/rbp/privileged")
