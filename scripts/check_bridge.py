#!/usr/bin/env python3
"""Check that a robot bridge speaks the RoboSky Bridge Protocol (RBP/1, docs/PROTOCOL.md).

    python3 scripts/check_bridge.py http://127.0.0.1:8790

Resets the robot, reads an observation, presses every required action unit on the first arm,
tries the pointer (if the bridge has one), E-STOP hold, and malformed requests. Prints one line
per check (PASS / WARN / FAIL) and the round-trip time of each call; exits 1 if anything FAILs.
The robot moves: run it on a simulator or with the workspace clear.
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

from robosky.cell.bridge import PARAM_UNITS, PROTOCOL, REQUIRED_UNITS, UNITS, decode_image  # noqa: E402


class Checker:
    def __init__(self, url: str, timeout: float = 120.0):
        self.url, self.timeout = url.rstrip("/"), timeout
        self.rows: list[tuple[str, str, str]] = []
        self.ms: list[float] = []

    def req(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        r = urllib.request.Request(self.url + path, data=data, method="GET" if body is None else "POST",
                                   headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(r, timeout=self.timeout) as resp:
                code, raw = resp.status, resp.read()
        except urllib.error.HTTPError as e:
            code, raw = e.code, e.read()
        self.ms.append((time.perf_counter() - t0) * 1000)
        try:
            return code, json.loads(raw.decode() or "{}")
        except json.JSONDecodeError:
            return code, {"_raw": raw[:200]}

    def add(self, level, name, detail=""):
        self.rows.append((level, name, detail))
        print(f"{level:<5} {name}" + (f"  - {detail}" if detail else ""), flush=True)

    def result_ok(self, name, code, res, expect_ok=None):
        if code != 200 or not isinstance(res.get("ok"), bool) or not isinstance(res.get("msg", ""), str):
            self.add("FAIL", name, f"HTTP {code}, want 200 and {{ok: bool, msg: str}}, got {str(res)[:120]}")
            return False
        if expect_ok is not None and res["ok"] != expect_ok:
            self.add("FAIL", name, f"ok={res['ok']} (want {expect_ok}): {res.get('msg', '')}")
            return False
        self.add("PASS", name, f"ok={res['ok']} {res.get('msg', '')}"[:110])
        return True

    def run(self) -> int:
        code, info = self.req("/rbp/info")
        if code != 200 or info.get("protocol") != PROTOCOL:
            self.add("FAIL", "GET /rbp/info", f"want protocol {PROTOCOL!r}, got HTTP {code} {str(info)[:120]}")
            return self.summary()
        arms = info.get("arms")
        if not (isinstance(arms, list) and 1 <= len(arms) <= 2 and all(isinstance(a, str) and a for a in arms)):
            self.add("FAIL", "info.arms", f"want 1 or 2 arm names, got {arms!r}")
            return self.summary()
        units = info.get("units") or list(UNITS)
        missing = [u for u in REQUIRED_UNITS if u not in units]
        self.add("FAIL" if missing else "PASS", "info", f"{info.get('name')!r}, arms {arms}, pointer {bool(info.get('pointer'))}"
                 + (f", MISSING units {missing}" if missing else f", {len(units)} units"))
        for k in ("task", "pointer", "privileged"):
            if k not in info:
                self.add("WARN", f"info.{k}", "missing (defaults apply)")
        unknown = [u for u in units if u not in UNITS and u not in PARAM_UNITS]
        if unknown:
            self.add("WARN", "info.units", f"unknown unit names {unknown} (the cell never sends them)")
        native = [u for u in units if u in PARAM_UNITS]
        if native:  # not pressed here: they may move the robot a lot (PICK, POUR, ...); the cell sends their args
            self.add("PASS", "units with arguments", f"the robot does these itself: {', '.join(native)}")
        cameras = info.get("cameras") or []
        arm = arms[0]

        code, res = self.req("/rbp/reset", {"seed": 0})
        self.add("PASS" if code == 200 and res.get("ok") else "FAIL", "POST /rbp/reset", str(res)[:100])

        obs0 = self.observe(arms, "GET /rbp/observe")
        if cameras:
            got = set(((obs0 or {}).get("cameras") or {}))
            self.add("PASS" if set(cameras) <= got else "FAIL", "extra cameras",
                     f"info.cameras {cameras}, observe.cameras {sorted(got)}")
        for unit in [u for u in REQUIRED_UNITS if u in units] + [u for u in ("HOME", "ROTATE_CCW", "ROTATE_CW") if u in units]:
            code, res = self.req("/rbp/act", {"unit": unit, "arm": arm})
            self.result_ok(f"act {unit}", code, res)
            if unit == "MV_UP" and obs0:  # moves should show on the screen
                obs1 = self.observe(arms, None)
                m0 = {m.get("arm"): m for m in obs0.get("markers", [])}.get(arm)
                m1 = {m.get("arm"): m for m in (obs1 or {}).get("markers", [])}.get(arm)
                if m0 and m1 and m0.get("z_cm") == m1.get("z_cm"):
                    self.add("WARN", "MV_UP visible", "marker z_cm did not change after MV_UP")
        code, res = self.req("/rbp/act", {"unit": "NOT_A_UNIT", "arm": arm})
        self.result_ok("act unknown unit is refused", code, res, expect_ok=False)
        code, res = self.req("/rbp/act", {"unit": "MV_UP", "arm": "no_such_arm"})
        self.result_ok("act on unknown arm is refused", code, res, expect_ok=False)
        unlisted = next((u for u in PARAM_UNITS if u not in units), None)
        if unlisted:
            code, res = self.req("/rbp/act", {"unit": unlisted, "arm": arm, "args": {"x": 500, "y": 500}})
            self.result_ok(f"act {unlisted} (not listed) is refused", code, res, expect_ok=False)

        if info.get("pointer"):
            code, res = self.req("/rbp/goto", {"arm": arm, "x": 500, "y": 600})
            if self.result_ok("goto(500,600)", code, res):
                obs = self.observe(arms, None)
                m = {m.get("arm"): m for m in (obs or {}).get("markers", [])}.get(arm)
                if obs and m and res.get("ok"):
                    h, w = obs["top"].shape[:2]
                    p = m.get("ground_uv") or m.get("uv")
                    err = ((p[0] / w * 1000 - 500) ** 2 + (p[1] / h * 1000 - 600) ** 2) ** 0.5
                    self.add("PASS" if err < 60 else "WARN", "goto lands on the point", f"marker at {err:.0f} units from (500,600)")
        code, res = self.req("/rbp/hold", {})
        self.add("PASS" if code == 200 and res.get("ok") else "FAIL", "POST /rbp/hold (E-STOP)", str(res)[:80])
        if info.get("privileged"):
            code, res = self.req("/rbp/privileged")
            self.add("PASS" if code == 200 and isinstance(res, dict) else "FAIL", "GET /rbp/privileged", f"keys {list(res)[:8]}")
        code, res = self.req("/rbp/reset", {"seed": 1})
        self.add("PASS" if code == 200 and res.get("ok") else "FAIL", "reset again", "")
        return self.summary()

    def observe(self, arms, name):
        code, obs = self.req("/rbp/observe")
        problems, warns = [], []
        if code != 200:
            problems.append(f"HTTP {code}")
        else:
            try:
                obs["top"] = decode_image(obs["top"])
            except Exception as e:
                problems.append(f"top image: {e}")
            warns += [f"no wrist image for {a!r}" for a in arms if a not in (obs.get("wrist") or {})]
            if not isinstance(obs.get("progress", {}).get("success"), bool):
                problems.append("progress.success must be a bool")
            if not all(isinstance(m, dict) and m.get("arm") in arms and len(m.get("uv", [])) == 2 for m in obs.get("markers", [])):
                problems.append("markers need {arm, uv: [u, v]} for known arms")
            if set(obs.get("arms", {})) - set(arms):
                problems.append(f"arms has unknown names {sorted(set(obs['arms']) - set(arms))}")
        if name:
            level = "FAIL" if problems else ("WARN" if warns else "PASS")
            size = "x".join(str(v) for v in obs["top"].shape[1::-1]) if code == 200 and hasattr(obs.get("top"), "shape") else "?"
            self.add(level, name, "; ".join(problems + warns) or f"top {size}, {len(obs.get('markers', []))} marker(s)")
        return obs if code == 200 and hasattr(obs.get("top"), "shape") else None

    def summary(self) -> int:
        fails = sum(r[0] == "FAIL" for r in self.rows)
        warns = sum(r[0] == "WARN" for r in self.rows)
        ms = sorted(self.ms)
        med = ms[len(ms) // 2] if ms else 0
        print(f"\n{'FAILED' if fails else 'PASSED'}: {len(self.rows) - fails - warns} pass, {warns} warn, {fails} fail; "
              f"{len(ms)} calls, median {med:.1f} ms, max {ms[-1] if ms else 0:.1f} ms", flush=True)
        return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url")
    ap.add_argument("--timeout", type=float, default=120.0)
    args = ap.parse_args()
    sys.exit(Checker(args.url, args.timeout).run())


if __name__ == "__main__":
    main()
