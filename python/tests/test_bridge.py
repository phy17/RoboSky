"""Tests for the RoboSky Bridge Protocol (RBP/1): a cell driving robots it only reaches over HTTP."""
import io
import json
import os
import sys
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np  # noqa: E402

from robosky.cell import CellRuntime, SortingSim  # noqa: E402
from robosky.cell.bridge import PROTOCOL, BridgeError, BridgeServer, RemoteBackend, serve_bridge  # noqa: E402


class OneArmRobot:
    """A minimal one-arm backend for the tests (not a demo): flat images, a gripper that never catches."""
    arm_names = ("arm",)
    task = "test robot"
    MOVES = ("MV_FWD", "MV_BACK", "MV_LEFT", "MV_RIGHT", "MV_UP", "MV_DOWN")

    def __init__(self):
        self.reset(0)

    def reset(self, seed):
        self.z, self.closed = 0.10, False

    def observe(self):
        img = np.full((480, 640, 3), 128, np.uint8)
        return {"top": img, "wrist": {"arm": img},
                "markers": [{"arm": "arm", "uv": [320.0, 240.0], "z_cm": self.z * 100, "closed": self.closed}],
                "arms": {"arm": {"gripper": "CLOSED" if self.closed else "OPEN", "holding": False, "z_cm": self.z * 100}},
                "progress": {"success": False, "chips": [["Cubes in bowl", "0 / 1"]]}}

    def apply(self, unit, arm):
        if unit in self.MOVES:
            self.z += {"MV_UP": 0.02, "MV_DOWN": -0.02}.get(unit, 0.0)
            return {"ok": True, "msg": f"gripper at {self.z * 100:.0f} cm"}
        if unit in ("GRASP", "RELEASE"):
            self.closed = unit == "GRASP"
            return {"ok": True, "msg": "closed on nothing", "halt": True} if self.closed else {"ok": True, "msg": "opened"}
        if unit == "HOME":
            return {"ok": True, "msg": "home"}
        return {"ok": False, "msg": f"{unit} is not supported"}

    def goto(self, arm, x, y):
        return {"ok": True, "msg": "moved"}


class SimOverBridgeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.br = BridgeServer(SortingSim(seed=5))
        cls.thread = cls.br.start_thread()
        cls.httpd = serve_bridge(cls.br, "127.0.0.1", 0)
        cls.url = "http://127.0.0.1:%d" % cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.thread.stop_event.set()

    def test_remote_backend_mirrors_the_sim(self):
        rb = RemoteBackend(self.url)
        self.assertEqual(rb.arm_names, ("left", "right"))
        self.assertTrue(callable(getattr(rb, "goto", None)))
        self.assertTrue(callable(getattr(rb, "privileged", None)))
        obs = rb.observe()
        self.assertEqual(obs["top"].ndim, 3)
        self.assertEqual(set(obs["wrist"]), {"left", "right"})
        self.assertIn("success", obs["progress"])

    def test_cell_runs_keys_through_the_bridge(self):
        rt = CellRuntime(RemoteBackend(self.url))
        t = rt.start_thread()
        try:
            rt.reset(5)
            out = rt.press("1 goto(500,500) f*3 2 r", "agent")
            self.assertTrue(out["ok"], out)
            self.assertEqual(out["executed"][:2], ["SELECT_LEFT", "GOTO(500,500)"])
            st = rt.state()
            self.assertEqual(st["active_arm"], "right")
            self.assertIn("boxes", st["privileged"])
            self.assertIn("(bridge)", st["backend"])
        finally:
            t.stop_event.set()

    def test_unknown_unit_and_arm_are_refused_not_errors(self):
        rb = RemoteBackend(self.url)
        self.assertFalse(rb.apply("MV_UP", "middle")["ok"])
        rb.units = rb.units + ("WAVE",)  # pretend the cell allowed it: the bridge still answers with a RESULT
        self.assertFalse(rb.apply("WAVE", "left")["ok"])


class OneArmBridgeTest(unittest.TestCase):
    def setUp(self):
        self.br = BridgeServer(OneArmRobot())
        self.thread = self.br.start_thread()
        self.httpd = serve_bridge(self.br, "127.0.0.1", 0)
        self.url = "http://127.0.0.1:%d" % self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.thread.stop_event.set()

    def test_conformance_check_passes(self):
        from check_bridge import Checker
        with redirect_stdout(io.StringIO()) as out:
            code = Checker(self.url).run()
        self.assertEqual(code, 0, out.getvalue())
        self.assertIn("PASSED", out.getvalue())

    def test_cell_with_one_arm(self):
        rt = CellRuntime(RemoteBackend(self.url))
        t = rt.start_thread()
        try:
            self.assertEqual(rt.arm_names, ("arm",))
            self.assertNotIn("1/2 select", rt.legend)
            out = rt.press("2", "agent")
            self.assertFalse(out["ok"])
            self.assertIn("one arm", out["messages"][0])
            out = rt.press("1 h", "agent")  # key 1 selects the only arm
            self.assertTrue(out["ok"], out)
            self.assertEqual(rt.state()["active_arm"], "arm")
            self.assertGreater(len(rt.frame()[0]), 5_000)  # the screen renders a one-arm layout
        finally:
            t.stop_event.set()

    def test_missed_grasp_halts_the_batch(self):
        rt = CellRuntime(RemoteBackend(self.url))
        t = rt.start_thread()
        try:
            out = rt.press("goto(500,500) f*3 g r*3", "agent")
            self.assertEqual(out.get("stopped"), "surprise")
            self.assertEqual(out["executed"][-1], "GRASP")
        finally:
            t.stop_event.set()


class ProtocolMismatchTest(unittest.TestCase):
    def test_other_protocol_is_refused(self):
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                body = json.dumps({"protocol": "something-else/1"}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            with self.assertRaises(BridgeError):
                RemoteBackend("http://127.0.0.1:%d" % httpd.server_address[1])
        finally:
            httpd.shutdown()
        self.assertEqual(PROTOCOL, "robosky-bridge/1")


if __name__ == "__main__":
    unittest.main()
