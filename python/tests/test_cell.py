"""Tests for the RoboSky cell: key protocol, Task 1 sorting sim, runtime and HTTP server."""
import base64
import json
import os
import sys
import threading
import time
import unittest
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np  # noqa: E402

from robosky.cell import CellRuntime, KeyParseError, SortingSim, parse_key_sequence, serve  # noqa: E402
from robosky.cell import sorting_sim as S  # noqa: E402
from robosky.cell.keys import compress_keys, goto_target  # noqa: E402


class KeyProtocolTest(unittest.TestCase):
    def test_parse_forms(self):
        self.assertEqual(parse_key_sequence("1 w*3 a"), ["1", "w", "w", "w", "a"])
        self.assertEqual(parse_key_sequence(["MV_FWD", "grasp", "O"]), ["w", "g", "o"])
        self.assertEqual(parse_key_sequence("w,a, d"), ["w", "a", "d"])
        self.assertEqual(parse_key_sequence(""), [])

    def test_rejects_whole_batch(self):
        for bad in ("w x", "w*0", "w*11", "w*10 a*10 d*10 s*3", "w+", 42):
            with self.assertRaises(KeyParseError, msg=bad):
                parse_key_sequence(bad)

    def test_pointer_items(self):
        self.assertEqual(parse_key_sequence("2 goto(412, 233) f*2 g"), ["2", "goto(412,233)", "f", "f", "g"])
        self.assertEqual(parse_key_sequence("CLICK(0.4 999.5),w"), ["goto(0,1000)", "w"])
        self.assertEqual(parse_key_sequence(["goto(5,5) w"]), ["goto(5,5)", "w"])
        self.assertEqual(goto_target("goto(4,5)"), (4, 5))
        self.assertIsNone(goto_target("w"))
        for bad in ("goto(412,233", "goto(1001,3)", "goto(-1,5)", "goto(1,2)*3", "goto(a,b)"):
            with self.assertRaises(KeyParseError, msg=bad):
                parse_key_sequence(bad)

    def test_compress_keys_keeps_gotos_apart(self):
        self.assertEqual(compress_keys(["w", "w", "goto(1,2)", "goto(1,2)", "MV_UP", "MV_UP", "g"]), "w*2 goto(1,2) goto(1,2) MV_UP*2 g")


class SortingSimTest(unittest.TestCase):
    def setUp(self):
        self.sim = SortingSim(seed=1)

    def _put_over(self, arm, xy, z):
        self.sim.arms[arm].ee = np.array([xy[0], xy[1], z])

    def test_grasp_needs_low_and_centred(self):
        p = self.sim.parts[0]
        arm = "left" if p.xy[0] < 0 else "right"
        self._put_over(arm, p.xy + [0.0, 0.0], 0.12)
        self.assertIn("nothing", self.sim.apply("GRASP", arm)["msg"])
        self.assertFalse(self.sim.arms[arm].closed)
        self._put_over(arm, p.xy + [0.05, 0.0], 0.04)
        self.assertIn("nothing", self.sim.apply("GRASP", arm)["msg"])
        self._put_over(arm, p.xy + [0.01, 0.0], 0.04)
        self.assertEqual(self.sim.apply("GRASP", arm)["msg"], "grasped a part")
        self.assertTrue(self.sim.arm_status()[arm]["holding"])

    def test_sort_all_parts_succeeds(self):
        for p in self.sim.parts:
            box = "blue" if p.kind == "clean" else "red"
            arm = "left" if box == "blue" else "right"
            self._put_over(arm, p.xy, 0.04)
            self.assertEqual(self.sim.apply("GRASP", arm)["msg"], "grasped a part")
            self._put_over(arm, S.BOXES[box][0], 0.12)
            self.sim._carry(self.sim.arms[arm])
            self.assertIn(box.upper(), self.sim.apply("RELEASE", arm)["msg"])
        self.assertTrue(self.sim.progress()["success"])

    def test_motion_limits(self):
        self._put_over("left", [-0.2, 0.2], S.Z_MIN)
        res = self.sim.apply("MV_DOWN", "left")  # at the table: a harmless no-op, the batch goes on
        self.assertTrue(res["ok"])
        self.assertIn("table", res["msg"])
        self.assertAlmostEqual(self.sim.arms["left"].ee[2], S.Z_MIN)
        self._put_over("left", [-0.2, S.BASES["left"][1] + S.REACH[1] - 0.005], 0.2)
        self.assertFalse(self.sim.apply("MV_FWD", "left")["ok"])
        self._put_over("left", [0.0, 0.3], 0.05)
        self._put_over("right", [0.07, 0.3], 0.05)
        self.assertIn("other arm", self.sim.apply("MV_RIGHT", "left")["msg"])

    def test_goto_puts_the_dot_on_the_point(self):
        p = self.sim.parts[0]
        arm = "left" if p.xy[0] < 0 else "right"
        px, py = S.world_to_panel(*p.xy)
        res = self.sim.goto(arm, px, py)
        self.assertTrue(res["ok"], res)
        self.assertLess(float(np.linalg.norm(self.sim.arms[arm].ee[:2] - p.xy)), 0.002)  # 1 goto unit = 1.3 mm
        self.assertAlmostEqual(self.sim.arms[arm].ee[2], S.HOME[arm][2])  # height kept

    def test_goto_guards(self):
        self._put_over("left", [-0.2, 0.3], 0.04)  # low: only short corrections
        far = S.world_to_panel(-0.2, 0.5)
        self.assertIn("raise it", self.sim.goto("left", *far)["msg"])
        near = S.world_to_panel(-0.17, 0.31)
        self.assertTrue(self.sim.goto("left", *near)["ok"])
        self._put_over("left", [-0.2, 0.3], 0.2)
        before = self.sim.arms["left"].ee.copy()
        res = self.sim.goto("left", *S.world_to_panel(0.55, 0.75))  # beyond the left arm's reach
        self.assertFalse(res["ok"])
        self.assertTrue(np.allclose(self.sim.arms["left"].ee, before))  # refused before moving

    def test_missed_grasp_halts(self):
        self._put_over("left", [-0.5, 0.1], S.Z_MIN)  # nothing under the gripper
        res = self.sim.apply("GRASP", "left")
        self.assertTrue(res["ok"])
        self.assertTrue(res.get("halt"))

    def test_observation_shapes(self):
        obs = self.sim.observe()
        self.assertEqual(obs["top"].shape, (S.TOP_H, S.TOP_W, 3))
        self.assertEqual(set(obs["wrist"]), {"left", "right"})
        self.assertEqual(len(obs["markers"]), 2)


class RecordingTest(unittest.TestCase):
    def test_records_one_frame_per_key(self):
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            rt = CellRuntime(SortingSim(seed=0), record_dir=d)
            t = rt.start_thread()
            try:
                rt.press("w a r", "agent")
            finally:
                t.stop_event.set()
            rows = [json.loads(x) for x in open(os.path.join(d, "frames.jsonl"))]
            self.assertEqual(len(rows), 4)  # initial frame + one per key
            self.assertTrue(all(os.path.exists(os.path.join(d, r["file"])) for r in rows))
            self.assertEqual([r["step"] for r in rows], [0, 1, 2, 3])


class RuntimeServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rt = CellRuntime(SortingSim(seed=2), human_override_s=0.5)
        cls.thread = cls.rt.start_thread()
        cls.httpd = serve(cls.rt, "127.0.0.1", 0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.thread.stop_event.set()

    def _get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=10) as r:
            return r.read(), r.headers

    def _post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            return json.loads(e.read())

    def setUp(self):
        self._post("/api/reset", {"seed": 2})

    def test_screen_is_jpeg_and_pages_load(self):
        body, headers = self._get("/api/screen.jpg")
        self.assertEqual(body[:3], b"\xff\xd8\xff")
        self.assertTrue(int(headers["X-Cell-Version"]) > 0)
        for page in ("/agent", "/view"):
            html, _ = self._get(page)
            self.assertIn(b"/api/screen.jpg", html)

    def test_step_updates_state_and_version(self):
        v0 = json.loads(self._get("/api/version")[0])["version"]
        res = self._post("/api/step", {"keys": "2 w*2 r", "source": "agent"})
        self.assertTrue(res["ok"])
        self.assertEqual(res["executed"], ["SELECT_RIGHT", "MV_FWD", "MV_FWD", "MV_UP"])
        st = json.loads(self._get("/api/state")[0])
        self.assertEqual(st["active_arm"], "right")
        self.assertEqual(st["step"], 4)
        self.assertGreater(st["version"], v0)
        self.assertIn("privileged", st)
        self.assertNotIn("privileged", json.loads(self._get("/api/state?privileged=0")[0]))

    def test_bad_keys_are_rejected_without_motion(self):
        res = self._post("/api/step", {"keys": "w z", "source": "agent"})
        self.assertFalse(res["ok"])
        self.assertEqual(json.loads(self._get("/api/state")[0])["step"], 0)

    def test_estop_and_human_override(self):
        self._post("/api/estop", {"source": "human-viewer"})
        self.assertEqual(self._post("/api/key", {"key": "w", "source": "agent"})["refused"], "estop")
        self._post("/api/resume", {"source": "human-viewer"})
        self.assertTrue(self._post("/api/key", {"key": "w", "source": "human-viewer"})["ok"])
        self.assertEqual(self._post("/api/key", {"key": "w", "source": "agent"})["refused"], "human_control")

    def test_pointer_batch_pick_and_place_in_one_step(self):
        keys = json.loads(self._get("/api/keys")[0])
        self.assertEqual(keys["pointer"]["range"], 1000)
        st = json.loads(self._get("/api/state")[0])
        P = st["privileged"]
        part = next(p for p in P["parts"] if p["kind"] == "dirty")
        box = P["boxes"]["red"]["panel"]
        batch = f"2 goto({part['panel'][0]},{part['panel'][1]}) f*10 g r*5 goto({box[0]},{box[1]}) o"
        res = self._post("/api/step", {"keys": batch, "source": "agent", "frame": {"w": 640, "q": 60}})
        self.assertTrue(res["ok"], res)
        self.assertIn("RED box", res["result_line"])
        self.assertEqual(res["progress"]["in_red_box"], 1)
        self.assertFalse(res["success"])
        jpg = base64.b64decode(res["frame"]["base64"])
        self.assertEqual(jpg[:3], b"\xff\xd8\xff")

    def test_missed_grasp_stops_the_batch(self):
        px, py = S.world_to_panel(-0.35, 0.15)  # empty table, within the left arm's reach
        res = self._post("/api/step", {"keys": f"1 goto({px},{py}) f*10 g r*5", "source": "agent"})
        self.assertTrue(res["ok"])
        self.assertEqual(res["stopped"], "surprise")
        self.assertEqual(res["executed"][-1], "GRASP")
        self.assertIn("5 later key(s) not pressed", res["result_line"])

    def test_log_records_keys_and_narration(self):
        self._post("/api/step", {"keys": "r", "source": "agent"})
        self._post("/api/say", {"text": "lifting", "source": "agent"})
        evs = json.loads(self._get("/api/log?since=0")[0])["events"]
        kinds = [e["kind"] for e in evs]
        self.assertIn("keys", kinds)
        self.assertIn("say", kinds)


class _SlowBackend(SortingSim):
    """The sorting sim with 40 ms per key, so a batch is still running when we interrupt it."""

    def apply(self, token, arm):
        time.sleep(0.04)
        return super().apply(token, arm)


class PreemptionTest(unittest.TestCase):
    """E-STOP and a human key take effect between the keys of a running batch."""

    def setUp(self):
        self.rt = CellRuntime(_SlowBackend(seed=0), human_override_s=0.5)
        self.thread = self.rt.start_thread()

    def tearDown(self):
        self.thread.stop_event.set()

    def _run_batch(self, out):
        out["res"] = self.rt.press("w a s d " * 5, "agent")  # 20 keys, about 0.8 s

    def test_estop_stops_a_running_batch(self):
        out = {}
        t = threading.Thread(target=self._run_batch, args=(out,))
        t.start()
        time.sleep(0.2)
        self.rt.estop(True, "human-viewer")
        t.join(5)
        res = out["res"]
        self.assertFalse(res["ok"])
        self.assertEqual(res["stopped"], "estop")
        self.assertLess(len(res["executed"]), 12)
        self.assertEqual(self.rt.press("w", "agent")["refused"], "estop")
        self.rt.estop(False, "human-viewer")
        self.assertTrue(self.rt.press("w", "agent")["ok"])

    def test_human_key_stops_a_running_agent_batch(self):
        out = {}
        t = threading.Thread(target=self._run_batch, args=(out,))
        t.start()
        time.sleep(0.2)
        human = self.rt.press("r", "human-viewer")
        t.join(5)
        self.assertEqual(out["res"]["stopped"], "human_control")
        self.assertLess(len(out["res"]["executed"]), 12)
        self.assertTrue(human["ok"])


if __name__ == "__main__":
    unittest.main()
