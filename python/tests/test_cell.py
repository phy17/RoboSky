"""Tests for the RoboSky cell: key protocol, Task 1 sorting sim, runtime and HTTP server."""
import json
import os
import sys
import unittest
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np  # noqa: E402

from robosky.cell import CellRuntime, KeyParseError, SortingSim, parse_key_sequence, serve  # noqa: E402
from robosky.cell import sorting_sim as S  # noqa: E402


class KeyProtocolTest(unittest.TestCase):
    def test_parse_forms(self):
        self.assertEqual(parse_key_sequence("1 w*3 a"), ["1", "w", "w", "w", "a"])
        self.assertEqual(parse_key_sequence(["MV_FWD", "grasp", "O"]), ["w", "g", "o"])
        self.assertEqual(parse_key_sequence("w,a, d"), ["w", "a", "d"])
        self.assertEqual(parse_key_sequence(""), [])

    def test_rejects_whole_batch(self):
        for bad in ("w x", "w*0", "w*11", "w*5 a*5 d*5", "w+", 42):
            with self.assertRaises(KeyParseError, msg=bad):
                parse_key_sequence(bad)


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
        self.assertFalse(self.sim.apply("MV_DOWN", "left")["ok"])
        self._put_over("left", [-0.2, S.BASES["left"][1] + S.REACH[1] - 0.005], 0.2)
        self.assertFalse(self.sim.apply("MV_FWD", "left")["ok"])
        self._put_over("left", [0.0, 0.3], 0.05)
        self._put_over("right", [0.07, 0.3], 0.05)
        self.assertIn("other arm", self.sim.apply("MV_RIGHT", "left")["msg"])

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

    def test_log_records_keys_and_narration(self):
        self._post("/api/step", {"keys": "r", "source": "agent"})
        self._post("/api/say", {"text": "lifting", "source": "agent"})
        evs = json.loads(self._get("/api/log?since=0")[0])["events"]
        kinds = [e["kind"] for e in evs]
        self.assertIn("keys", kinds)
        self.assertIn("say", kinds)


if __name__ == "__main__":
    unittest.main()
