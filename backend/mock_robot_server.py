#!/usr/bin/env python3
"""Zero-GPU Local Mock Robot Backend for RoboSky.

Simulates a tabletop manipulation cell with all 4 cells of the 2x2 unified retry framework:
  - scenario='in_support_changed'  : Object in support, state changed -> direct VLA retry succeeds
  - scenario='in_support_sticky'   : ICRA local-sticky failure (disp=8 mm) -> fails without nudge, succeeds after nudge
  - scenario='support_escape'      : X-Trainer OOD support escape (disp=195 mm) -> sweep restores in-support -> Re-Probe OK -> VLA succeeds
  - scenario='deadzone_trap'       : Hardware base dead-zone -> sweep fails to restore -> Re-Probe flags still-OOD -> safe abort

Exposes the exact HTTP JSON-RPC contract used by the Isaac Lab X-Trainer & real-arm backends:
  GET  /frame
  POST /execute
  POST /reset
  POST /estop
"""
import argparse
import base64
import hashlib
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer


SCENARIOS = {
    "in_support_changed": dict(
        part_uv=[520, 480], disp_mm=55.0, d_vlm=0.018, m1=0.92, reachable=True, sweep_restores=True, sticky=False
    ),
    "in_support_sticky": dict(
        part_uv=[490, 510], disp_mm=8.0, d_vlm=0.015, m1=0.88, reachable=True, sweep_restores=True, sticky=True
    ),
    "support_escape": dict(
        part_uv=[810, 740], disp_mm=195.0, d_vlm=0.078, m1=0.09, reachable=True, sweep_restores=True, sticky=False
    ),
    "deadzone_trap": dict(
        part_uv=[140, 860], disp_mm=290.0, d_vlm=0.092, m1=0.04, reachable=True, sweep_restores=False, sticky=False
    ),
}


class MockRobotEnv:
    def __init__(self, scenario="support_escape"):
        self.reset(scenario)

    def reset(self, scenario="support_escape"):
        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario: {scenario}")
        cfg = SCENARIOS[scenario]
        self.scenario = scenario
        self.part_uv = list(cfg["part_uv"])
        self.disp_mm = cfg["disp_mm"]
        self.d_vlm = cfg["d_vlm"]
        self.m1 = cfg["m1"]
        self.reachable = cfg["reachable"]
        self.sweep_restores = cfg["sweep_restores"]
        self.sticky = cfg["sticky"]
        self.post_sweep = False
        self.estopped = False
        self.step_count = 0

    def render_svg_data_url(self):
        # Lightweight synthetic top-view tabletop SVG frame for zero-dependency inspection
        px, py = self.part_uv
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="320" height="240" viewBox="0 0 1000 1000">'
            '<rect width="1000" height="1000" fill="#1e242b"/>'
            '<rect x="320" y="320" width="360" height="360" fill="none" stroke="#34d399" stroke-dasharray="14,10" stroke-width="6"/>'
            f'<circle cx="{px}" cy="{py}" r="36" fill="#f59e0b"/>'
            f'<text x="30" y="60" fill="#e5e7eb" font-size="36">{self.scenario} | d_vlm={self.d_vlm:.3f} m1={self.m1:.2f}</text>'
            "</svg>"
        )
        raw = svg.encode("utf-8")
        h = hashlib.sha256(raw).hexdigest()[:16]
        return "data:image/svg+xml;base64," + base64.b64encode(raw).decode("ascii"), h

    def state_dict(self):
        return {
            "scenario": self.scenario,
            "part_uv": self.part_uv,
            "disp_mm": self.disp_mm,
            "d_vlm": self.d_vlm,
            "m1": self.m1,
            "post_sweep": self.post_sweep,
            "estopped": self.estopped,
            "step_count": self.step_count,
        }

    def execute(self, step):
        self.step_count += 1
        a = step["action"]
        if a == "home":
            return {"ok": True, "status": "ok", "message": "Arms returned to home pose."}
        if a == "highlight":
            return {"ok": True, "status": "ok", "message": f"Highlighted ({step['x']}, {step['y']})."}
        if a == "wait":
            time.sleep(min(step.get("ms", 100), 500) / 1000.0)
            return {"ok": True, "status": "ok", "message": "Waited."}
        if a == "abort":
            return {"ok": True, "status": "aborted", "message": step.get("reason", "Escalated to human operator.")}
        if a == "probe_support":
            return {
                "ok": True,
                "status": "probed",
                "metrics": {"d_vlm": self.d_vlm, "m1": self.m1},
                "context": {
                    "displacement_mm": self.disp_mm,
                    "reachable": self.reachable,
                    "post_sweep": self.post_sweep,
                },
                "part_uv": self.part_uv,
            }
        if a == "nudge":
            self.sticky = False
            self.disp_mm = max(self.disp_mm, 40.0)
            self.part_uv = [min(920, max(80, self.part_uv[0] + 25)), self.part_uv[1]]
            return {"ok": True, "status": "ok", "message": "Applied local perturbation.", "part_uv": self.part_uv}
        if a == "sweep":
            self.post_sweep = True
            if self.sweep_restores:
                self.part_uv = [int(step["tx"]), int(step["ty"])]
                self.d_vlm = 0.019
                self.m1 = 0.94
                self.disp_mm = 190.0
                return {"ok": True, "status": "ok", "message": "Contact sweep restored part to workspace center.", "part_uv": self.part_uv}
            # Dead-zone trap: sweep could not pull part back into support
            self.d_vlm = 0.088
            self.m1 = 0.06
            return {"ok": True, "status": "ok", "message": "Contact sweep finished; part trapped in base dead-zone.", "part_uv": self.part_uv}
        if a == "vla_act":
            in_support = (self.d_vlm <= 0.0372) and (0.354 <= self.m1 <= 2.471)
            if in_support and not self.sticky:
                return {"ok": True, "status": "task_success", "message": f"Frozen VLA succeeded for '{step.get('prompt', '')}'."}
            return {"ok": True, "status": "failed", "message": "Frozen VLA attempt failed (OOD or local-sticky state)."}
        if a == "move_ee":
            return {"ok": True, "status": "ok", "message": f"Moved EE to ({step['x']}, {step['y']})."}
        return {"ok": False, "status": "error", "message": f"Unknown action: {a}"}


def make_handler(env: MockRobotEnv):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send(self, code, payload):
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/frame":
                url, h = env.render_svg_data_url()
                self._send(200, {"frame_data_url": url, "frame_hash": h, "timestamp_ms": int(time.time() * 1000), "state": env.state_dict()})
            elif self.path == "/health":
                self._send(200, {"ok": True, "scenario": env.scenario})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8")) if ln else {}
            if self.path == "/execute":
                self._send(200, env.execute(body["step"]))
            elif self.path == "/reset":
                env.reset(body.get("scenario", "support_escape"))
                self._send(200, {"ok": True, "state": env.state_dict()})
            elif self.path == "/estop":
                env.estopped = True
                self._send(200, {"ok": True, "estopped": True, "reason": body.get("reason", "")})
            else:
                self._send(404, {"error": "not found"})

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--scenario", default="support_escape", choices=list(SCENARIOS.keys()))
    args = ap.parse_args()
    env = MockRobotEnv(args.scenario)
    srv = HTTPServer((args.host, args.port), make_handler(env))
    print(f"[robosky-mock] Listening on http://{args.host}:{args.port} (scenario={args.scenario})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
