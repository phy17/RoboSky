"""Tests for actions beyond single keys (actions.json / actions.py): motions, views and skills."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "python"))

import numpy as np  # noqa: E402

from robosky.cell import CellRuntime, SortingSim  # noqa: E402
from robosky.cell.actions import ACTIONS, available  # noqa: E402
from robosky.cell.bridge import BridgeServer, RemoteBackend, serve_bridge  # noqa: E402
from robosky.cell.keys import KeyParseError, compress_keys, parse_key_sequence  # noqa: E402


def _cell(seed=5, backend=None):
    rt = CellRuntime(backend or SortingSim(seed=seed))
    t = rt.start_thread()
    rt.reset(seed)
    return rt, t


class ParseTest(unittest.TestCase):
    def test_calls_are_canonical_and_count_as_one_key(self):
        keys = parse_key_sequence("1 goto(412, 233) f*3 PICK(412,233) move(0,3.25,-4) rotate(-30) look(Front) g")
        self.assertEqual(keys, ["1", "goto(412,233)", "f", "f", "f", "pick(412,233)", "move(0,3.3,-4)",
                                "rotate(-30)", "look(front)", "g"])
        self.assertEqual(compress_keys(parse_key_sequence("pick(1,2) pick(1,2) w w")), "pick(1,2) pick(1,2) w*2")
        self.assertEqual(parse_key_sequence("goto(10,20,12.5)"), ["goto(10,20,12.5)"])
        self.assertEqual(parse_key_sequence("click(3 4)"), ["goto(3,4)"])

    def test_bad_calls_are_refused_with_a_reason(self):
        for bad, why in [("pick(1)", "takes (x,y)"), ("fly(1,2)", "unknown action"), ("move(0,0,99)", "-40..40"),
                         ("goto(1200,3)", "off the TOP camera"), ("look(..)", "a name"), ("pick(a,b)", "a number")]:
            with self.assertRaises(KeyParseError) as cm:
                parse_key_sequence(bad)
            self.assertIn(why, str(cm.exception), bad)

    def test_catalog_is_well_formed(self):
        for name, spec in ACTIONS.items():
            self.assertIn(spec["level"], ("motion", "view", "skill"), name)
            self.assertTrue(spec["description"], name)
            for p in spec["params"]:
                self.assertTrue(p.get("type") == "name" or p["min"] < p["max"], (name, p))


class MenuTest(unittest.TestCase):
    BASIC = {"MV_FWD", "MV_BACK", "MV_LEFT", "MV_RIGHT", "MV_UP", "MV_DOWN", "ROTATE_CCW", "ROTATE_CW", "GRASP", "RELEASE"}

    def test_skills_need_a_pointer_and_native_only_needs_the_robot(self):
        no_pointer = available(self.BASIC, pointer=False, n_arms=1)
        self.assertIn("move", no_pointer)
        self.assertNotIn("pick", no_pointer)
        self.assertNotIn("turn", no_pointer)
        full = available(self.BASIC | {"TURN", "ROTATE", "WAIT"}, pointer=True, n_arms=1, cameras=("front",))
        self.assertEqual(full["turn"], "native")
        self.assertEqual(full["rotate"], "native")
        self.assertEqual(full["pick"], "built")
        self.assertIn("pour", full)          # tilting is possible once the robot has its own ROTATE
        self.assertIn("look", full)
        self.assertNotIn("handover", full)   # one arm

    def test_sim_menu_is_served(self):
        rt, t = _cell()
        try:
            names = [a["name"] for a in rt.action_menu]
            self.assertTrue({"pick", "place", "move", "rotate", "zoom"} <= set(names))
            self.assertNotIn("look", names)  # the sim has no extra camera
            self.assertIn("yaw only", next(a for a in rt.action_menu if a["name"] == "rotate")["description"])
        finally:
            t.stop_event.set()


class SimSkillsTest(unittest.TestCase):
    def test_pick_place_sorts_every_part_in_one_call_each(self):
        rt, t = _cell(5)
        try:
            P = rt.state()["privileged"]
            replies = 0
            for p in P["parts"]:
                bx, by = P["boxes"][P["target_box"][p["kind"]]]["panel"]
                arm = "1" if bx < 500 else "2"
                out = rt.press(f"h {arm} pick_place({p['panel'][0]},{p['panel'][1]},{bx},{by})", "agent")
                replies += 1
                self.assertTrue(out["ok"], out)
                self.assertNotIn("stopped", out)
            st = rt.state()
            self.assertTrue(st["success"], st["progress"])
            self.assertEqual(replies, len(P["parts"]))
            self.assertGreater(st["step"], 10 * replies)  # each skill counts its unit steps
        finally:
            t.stop_event.set()

    def test_missed_grasp_inside_pick_stops_the_batch(self):
        rt, t = _cell(5)
        try:
            out = rt.press("2 pick(560,690) w", "agent")  # empty table in front of the right arm
            self.assertTrue(out["ok"], out)
            self.assertEqual(out.get("stopped"), "surprise")
            self.assertEqual(out["executed"][-1], "pick(560,690)")
            self.assertIn("stopped at GRASP", out["messages"][-1])
        finally:
            t.stop_event.set()

    def test_unavailable_and_unsupported_are_refused(self):
        rt, t = _cell(5)
        try:
            out = rt.press("turn(500,500,90) w", "agent")
            self.assertFalse(out["ok"])
            self.assertIn("not available on this robot", out["messages"][-1])
            out = rt.press("rotate(0,30)", "agent")
            self.assertFalse(out["ok"])
            self.assertIn("yaw", out["messages"][-1])
            out = rt.press("rotate(30) move(4,0,2)", "agent")
            self.assertTrue(out["ok"], out)
        finally:
            t.stop_event.set()

    def test_estop_inside_an_action(self):
        sim = SortingSim(seed=5)
        rt, t = _cell(5, sim)
        calls = {"n": 0}
        orig = sim.apply

        def apply(unit, arm):
            calls["n"] += 1
            if calls["n"] == 3:
                rt._abort.set()  # the operator hits E-STOP while the skill runs
            return orig(unit, arm)

        sim.apply = apply
        try:
            P = rt.state()["privileged"]
            p = P["parts"][0]
            out = rt.press(f"2 pick({p['panel'][0]},{p['panel'][1]}) w", "agent")
            self.assertFalse(out["ok"])
            self.assertEqual(out.get("stopped"), "estop")
            self.assertLessEqual(calls["n"], 4)
        finally:
            rt._abort.clear()
            t.stop_event.set()

    def test_zoom_view_renders_and_clears_at_the_next_move(self):
        rt, t = _cell(5)
        try:
            out = rt.press("zoom(400,500)", "agent")
            self.assertTrue(out["ok"])
            self.assertEqual(rt.state()["view"], ["zoom", 400, 500])
            self.assertGreater(len(rt.frame()[0]), 5_000)
            rt.press("w", "agent")
            self.assertEqual(rt.state()["view"], ["wrist"])
        finally:
            t.stop_event.set()


class NativeRobot:
    """A one-arm robot that does MOVE, ROTATE (with pitch) and PICK itself and has a side camera."""
    arm_names = ("arm",)
    camera_names = ("side",)
    units = ("MV_FWD", "MV_BACK", "MV_LEFT", "MV_RIGHT", "MV_UP", "MV_DOWN", "GRASP", "RELEASE", "HOME",
             "MOVE", "ROTATE", "PICK", "TURN")
    task = "test robot"

    def __init__(self):
        self.calls = []

    def reset(self, seed):
        self.calls = []

    def observe(self):
        img = np.full((240, 320, 3), 90, np.uint8)
        return {"top": img, "wrist": {"arm": img}, "cameras": {"side": np.full((240, 320, 3), 200, np.uint8)},
                "markers": [], "arms": {"arm": {"gripper": "OPEN", "holding": False, "z_cm": 10.0}},
                "progress": {"success": False}}

    def apply(self, unit, arm, args=None):
        if unit not in self.units:
            return {"ok": False, "msg": f"unsupported unit {unit}"}
        self.calls.append((unit, args))
        if unit == "PICK":
            return {"ok": True, "msg": "nothing there", "halt": True}
        return {"ok": True, "msg": f"{unit.lower()} done"}

    def goto(self, arm, x, y):
        self.calls.append(("GOTO", {"x": x, "y": y}))
        return {"ok": True, "msg": "moved"}


class MoveRobot:
    """In-process one-arm robot with MOVE (clamped at the table) and a cheap height readout, like Isaac."""
    arm_names = ("arm",)
    units = ("MV_FWD", "MV_BACK", "MV_LEFT", "MV_RIGHT", "MV_UP", "MV_DOWN", "GRASP", "RELEASE", "MOVE")
    task = "test robot"

    def __init__(self):
        self.reset(0)

    def reset(self, seed):
        self.z, self.calls, self.sim, self.path, self.release_z = 20.0, [], 0.0, 0.0, None

    def height_cm(self, arm):
        return self.z

    def motion_stats(self):
        return {"sim_s": self.sim, "path_cm": {"arm": self.path}}

    def push_part(self, part="auto", dx=0.0, dy=10.0, yaw=30.0):
        for _ in range(3):
            yield part
        return {"ok": True, "part": "cube", "msg": f"pushed cube by ({dx:g},{dy:g}) cm"}

    def observe(self):
        img = np.full((240, 320, 3), 90, np.uint8)
        return {"top": img, "wrist": {"arm": img}, "markers": [],
                "arms": {"arm": {"gripper": "OPEN", "holding": False, "z_cm": self.z}}, "progress": {"success": False}}

    def apply(self, unit, arm, args=None):
        self.calls.append(unit)
        if unit == "RELEASE":
            self.release_z = self.z
        if unit == "MOVE":
            z = min(40.0, max(1.0, self.z + args["dz"]))
            self.sim += abs(z - self.z) / 10  # 10 cm/s
            self.path += abs(z - self.z)
            self.z = z
        elif unit in ("MV_UP", "MV_DOWN"):
            self.z = min(40.0, max(1.0, self.z + (2 if unit == "MV_UP" else -2)))
        return {"ok": True, "msg": "ok"}

    def goto(self, arm, x, y):
        self.calls.append("GOTO")
        return {"ok": True, "msg": "moved"}


class NativeMoveInSkillsTest(unittest.TestCase):
    def test_skills_lower_and_lift_in_one_move(self):
        robot = MoveRobot()
        rt, t = _cell(0, robot)
        try:
            self.assertEqual(rt.available_actions["move"], "native")
            out = rt.press("pick_place(100,100,800,800)", "agent")
            self.assertTrue(out["ok"], out)
            self.assertEqual(robot.calls, ["GOTO", "MOVE", "GRASP", "MOVE", "GOTO", "MOVE", "RELEASE", "MOVE"])
            self.assertEqual(robot.z, 20.0)  # back at the height it travelled at
            robot.calls.clear()
            robot.z = 3.0
            rt.press("pick(500,500)", "agent")  # starts low: rises to travel height first
            self.assertEqual(robot.calls[:2], ["MOVE", "GOTO"])
        finally:
            t.stop_event.set()

    def test_place_height_is_the_surface_it_goes_on(self):
        robot = MoveRobot()
        rt, t = _cell(0, robot)
        try:
            rt.press("pick(100,100) place(800,800,4.5)", "agent")
            # grasped with the fingertips at 1 cm (the part's bottom on the table): released 0.5 cm above a 4.5 cm top
            self.assertAlmostEqual(robot.release_z, 1.0 + 4.5 + 0.5)
            rt.press("pick_place(100,100,800,800,10)", "agent")
            self.assertAlmostEqual(robot.release_z, 11.5)
        finally:
            t.stop_event.set()

    def test_metrics_per_key_and_per_unit_feed_the_analysis(self):
        import json
        import tempfile
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        from action_metrics import episode
        robot = MoveRobot()
        rt, t = _cell(0, robot)
        try:
            out = rt.press("pick_place(100,100,800,800) move(0,0,-5)", "agent")
            tm = out["timing"]
            self.assertEqual(tm["status"], ["ok", "ok"])
            self.assertEqual(len(tm["sim_ms"]), 2)
            self.assertEqual([u[0] for u in tm["units"][0]][:3], ["GOTO", "MOVE", "GRASP"])
            self.assertEqual(len(tm["units"][0][1]), 5)  # [unit, wall ms, sim ms, path cm, flag]
            self.assertEqual(tm["units"][1], [["MOVE", tm["units"][1][0][1], 500.0, 5.0, "ok"]])
            with tempfile.TemporaryDirectory() as d:
                with open(os.path.join(d, "trace.jsonl"), "w") as f:
                    f.write(json.dumps({"turn": 1, "keys": "pick_place(100,100,800,800) move(0,0,-5)", "model_ms": 1500,
                                        "cell_timing": tm, "result": out["result_line"]}) + "\n")
                ep = episode(d)
            self.assertEqual(len(ep["parts"]), 1)
            p = ep["parts"][0]
            self.assertAlmostEqual(p["reach_grasp_sim"], 1900.0)  # down 19 cm at 10 cm/s
            self.assertAlmostEqual(p["carry_place_sim"], 1900.0 + 1900.0)  # up 19, down 19 (to the floor)
            self.assertEqual(ep["model_s"], 1.5)
        finally:
            t.stop_event.set()

    def test_perturb(self):
        rt, t = _cell(0, MoveRobot())
        try:
            res = rt.perturb("auto", 0, 10, 30)
            self.assertTrue(res["ok"], res)
            self.assertEqual(rt.events_since(0)[-1]["kind"], "perturb")
        finally:
            t.stop_event.set()
        rt, t = _cell(5)
        try:
            self.assertFalse(rt.perturb()["ok"])  # the 2D sim cannot be disturbed
        finally:
            t.stop_event.set()


class HiddenProgressTest(unittest.TestCase):
    def test_screen_without_progress_or_verdict(self):
        rt = CellRuntime(SortingSim(seed=5), show_progress=False)
        t = rt.start_thread()
        try:
            P = rt.state()["privileged"]
            for p in P["parts"]:
                bx, by = P["boxes"][P["target_box"][p["kind"]]]["panel"]
                rt.press(f"h {'1' if bx < 500 else '2'} pick_place({p['panel'][0]},{p['panel'][1]},{bx},{by})", "agent")
            self.assertTrue(rt.state()["success"])  # the cell still knows (for evaluation) ...
            shown = CellRuntime(SortingSim(seed=5))
            self.assertNotEqual(len(rt.frame()[0]), 0)
            self.assertNotEqual(rt.frame()[0], shown.frame()[0])  # ... but draws no progress and no verdict
        finally:
            t.stop_event.set()


class SketchTest(unittest.TestCase):
    def test_goal_sketch_is_drawn_in_the_panel(self):
        from robosky.cell.screen import compose_screen
        obs = SortingSim(seed=1).observe()
        kw = dict(task="t", active_arm="left", step=0, last_result={"text": "", "ok": True}, keys_legend="", rulers=True,
                  show_progress=False)
        plain = compose_screen(obs, **kw)
        drawn = compose_screen({**obs, "sketch": ["X.X..O", "XXX..X", "X.X..X"]}, **kw)
        box = (806, 520, 1270, 630)  # below the arm chips, above the key legend
        self.assertNotEqual(plain.crop(box).tobytes(), drawn.crop(box).tobytes())
        self.assertEqual(plain.crop((0, 36, 800, 636)).tobytes(), drawn.crop((0, 36, 800, 636)).tobytes())  # camera untouched


class NativeOverBridgeTest(unittest.TestCase):
    def setUp(self):
        self.robot = NativeRobot()
        self.br = BridgeServer(self.robot)
        self.thread = self.br.start_thread()
        self.httpd = serve_bridge(self.br, "127.0.0.1", 0)
        self.url = "http://127.0.0.1:%d" % self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.thread.stop_event.set()

    def test_native_units_carry_their_arguments(self):
        rt = CellRuntime(RemoteBackend(self.url))
        t = rt.start_thread()
        try:
            how = rt.available_actions
            self.assertEqual((how["move"], how["rotate"], how["pick"], how["turn"], how["look"]),
                             ("native", "native", "native", "native", "built"))
            self.assertNotIn("yaw only", next(a for a in rt.action_menu if a["name"] == "rotate")["description"])
            out = rt.press("move(0,3,-4) rotate(10,30,-5) turn(500,400,90) place(100,200)", "agent")
            self.assertTrue(out["ok"], out)
            sent = [c for c in self.robot.calls if c[0] != "GOTO"]
            self.assertEqual(sent[0], ("MOVE", {"dx": 0.0, "dy": 3.0, "dz": -4.0}))
            self.assertEqual(sent[1], ("ROTATE", {"yaw": 10.0, "pitch": 30.0, "roll": -5.0}))
            self.assertEqual(sent[2], ("TURN", {"x": 500, "y": 400, "deg": 90.0}))
            self.assertIn(("GOTO", {"x": 100.0, "y": 200.0}), self.robot.calls)  # place is built: goto + lower + open
            out = rt.press("pick(10,10) w", "agent")
            self.assertEqual(out.get("stopped"), "surprise")  # the robot's own PICK reported a miss
            out = rt.press("look(side)", "agent")
            self.assertTrue(out["ok"], out)
            self.assertEqual(rt.state()["view"], ["camera", "side"])
            out = rt.press("look(front)", "agent")
            self.assertFalse(out["ok"])
        finally:
            t.stop_event.set()

    def test_conformance_check_passes(self):
        import io
        from contextlib import redirect_stdout
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        from check_bridge import Checker
        with redirect_stdout(io.StringIO()) as out:
            code = Checker(self.url).run()
        self.assertEqual(code, 0, out.getvalue())
        self.assertIn("the robot does these itself: MOVE, ROTATE, PICK, TURN", out.getvalue())

    def test_bridge_refuses_arguments_for_units_it_does_not_list(self):
        rb = RemoteBackend(self.url)
        self.assertFalse(rb.apply("POUR", "arm", {"x": 1, "y": 2, "deg": 90})["ok"])
        self.assertFalse(self.br.act("POUR", "arm", {"deg": 90})["ok"])


if __name__ == "__main__":
    unittest.main()
