"""Isaac Lab X-Trainer backend for the RoboSky cell (Task 1: sort good / dirty parts).

Import this module only inside a running Isaac Sim app (after ``AppLauncher``); the
launcher is ``backend/xtrainer_cell_server.py``.

Each key is grounded into motion of the dual-arm X-Trainer:

* MV_* keys move the active arm's fingertip midpoint by 2 cm with damped-least-squares IK
  on the PhysX Jacobian (the same controller our retry experiments used for contact
  sweeps), while the wrist keeps its home orientation (``orient="hold"``) or is left free
  (``orient="free"``, position-only IK with a null-space pull to the home posture).
* GRASP / RELEASE command the two finger joints; a grasp that closes on nothing reopens.
* Directions are calibrated from the real top camera: ``w`` is whichever world axis moves
  the gripper toward the top of the TOP image, and so on.

The scene, success test and box geometry come from the ``task1`` env of leisaac
(X-Trainer), with the policy's own prompt: good parts -> blue box (KLT_good),
dirty parts -> red box (KLT_bad).
"""
from __future__ import annotations

import math
import random

import gymnasium as gym
import numpy as np
import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import axis_angle_from_quat, matrix_from_quat, quat_apply, quat_conjugate, quat_from_euler_xyz, quat_mul
from isaaclab_tasks.utils import parse_env_cfg

import leisaac  # noqa: F401  (registers the tasks)
import leisaac.tasks  # noqa: F401
from leisaac.tasks.task1.mdp.observations import object_in_container

from .keys import POINTER_RANGE, STEP_M, YAW_STEP_DEG

LOW_TRAVEL_M = 0.08      # fingertips below this height above the table: goto only for short corrections
LOW_TRAVEL_MAX_M = 0.06  # (a long move that low would sweep parts off the table)
GOTO_WAYPOINT_M = 0.03   # a goto is driven as IK waypoints this far apart (a key is 2 cm)
WAYPOINT_TOL_M = 0.015   # intermediate waypoints only need to be roughly on the path; the last one is exact
DOT_HEIGHT_M = 0.012     # the screen dot (and the goto plane) sits this far above the table

TASK_TEXT = "Put the good (clean) parts into the BLUE box and the dirty parts into the RED box."
BOX_OF = {"blue": "KLT_good", "red": "KLT_bad"}

# "hi" scene: spell "Hi" on the table, read from the TOP camera: 'X' = a cube, 'O' = the ball that
# is the dot of the i (a white circle marks its spot, a little higher than the H's top row).
# The gripper opens along world y (image up/down, 10 cm wide), so rows sit further apart than
# columns: the opening fingers of a part being set down must not push its neighbours.
HI_PATTERN = ("X.X..O", "XXX..X", "X.X..X")
HI_PATTERN_CAPS = ("X.X..X", "XXX..X", "X.X..X")  # --hi_word HI: all cubes, I = 3 cubes (6 cm columns)
HI_LEFT_COLS = 2  # columns 0-1 (the H's left leg and bar) are the left arm's, the rest the right arm's
HI_COL_M, HI_ROW_M = 0.07, 0.075
HI_DOT_LIFT_M = 0.015  # the i's dot sits this much further up than its row, apart from the stem
HI_CENTER = (0.55, -0.20)  # arms reach the table only for y <= -0.10, within ~0.62 m of their base
HI_COLOR = (1.0, 0.42, 0.05)
HI_BALL_DAMPING = 8.0  # angular / linear damping of the ball (1/s): a rubber ball on a mat, not a marble
# where the loose parts start (env frame, metres): 4 on the left arm's side, 6 on the right arm's,
# as many as each arm has spots to fill (the H's right leg and the i are the right arm's; the ball
# starts on one of the right-hand spots)
HI_SOURCES = ((0.20, -0.13), (0.20, -0.25), (0.20, -0.37), (0.30, -0.37),
              (0.86, -0.12), (0.86, -0.24), (0.86, -0.36), (0.77, -0.37), (0.95, -0.20), (0.95, -0.32))
HI_RIGHT_SOURCES = 4  # HI_SOURCES[4:] are the right arm's
HI_TASK = "Spell Hi on the table: orange cubes on the white squares, the ball on the white circle (TOP camera)."
HI_TASK_CAPS = "Spell HI on the table: put one orange cube on each white square of the TOP camera."
HI_TASK_FREE = ("Spell the word Hi on the table with the 9 orange cubes and the ball, readable on the TOP camera "
                "(H = 3 columns of 3 cubes with only the middle row in the centre column; i = 2 stacked cubes "
                "with the ball as its dot above them).")
HI_CELL_TOL_M = 0.022   # a part within this distance of a spot's centre fills it
SPELL_TASK = 'Spell the word "Hi" like the SKETCH with the orange cubes and the ball, so that it reads Hi on the TOP camera.'
SPELL_HOWTO = """- The SKETCH (right panel, below the arm chips) shows what the word should look like: each square is one
  cube, the round dot is the ball. It shows only the shape: where the word goes on the table and how big it is
  are up to you, but keep its proportions: the H's three columns equally spaced (its bar exactly halfway between
  its legs), all rows equally spaced, the i's bottom level with the H's. Plan all 10 points before you start, so
  that each one is a point an arm can reach. Nothing on the table or on the screen tells you whether the word is
  right: judge it yourself on the TOP camera.
- One reply can move one part: "goto(cx,cy) f*10 g r*4 goto(sx,sy) f*10 o" = travel to the centre of a loose part,
  lower, grasp, lift 8 cm, travel to where it should go, lower until it touches the table, release. The release
  opens the fingers gently and backs the gripper up to 8 cm. The skills (pick, place, ...) do the same.
- The open gripper is about 10 cm wide: a part closer than about 7 cm (centre to centre) to the spot you lower onto
  gets pushed. That is about 50 units left-right or 65 units up-down on the rulers.
- Where each arm can set a part down on the table (measured on this robot; further toward the middle is
  "could not reach"): the LEFT arm up to x = 500 for y <= 660, up to x = 460 at y = 760, up to x = 420 at y = 860;
  the RIGHT arm from x = 500 for y <= 660, from x = 540 at y = 760, from x = 580 at y = 860. Press h (both arms
  home) before switching arms, so the arms never meet.
- With both arms home, the arms hide the table above about y = 600 on the rulers, and their dots and rings sit
  at about (372,639) and (628,639), covering what lies under them: a part there may look missing when it is not.
- Never set a part down touching another one: two parts that touch cannot be grasped again (the fingers land on
  the neighbour and close on nothing).
- A part a few cm off or turned is fine, as long as the letters keep the sketch's shape. Do not straighten parts
  that are roughly right, since every extra grasp next to the word can knock a part.
- A missed grasp stops the batch ("grasp caught nothing"): compare the dot with the part, correct the point, retry.
- When you think the word is finished, press h so the arms do not hide it, check it on the TOP camera, fix what is
  wrong, and only then reply done."""
SPELL_EXAMPLES = (
    ("Left arm: move the loose cube at (231,612) to (395,575).", "1 goto(231,612) f*10 g r*4 goto(395,575) f*10 o"),
    ("Switching to the right arm: both arms home first.", "h 2 goto(861,640) f*10 g r*4 goto(652,650) f*10 o"),
    ("Grasp missed: the dot is about 2 cm right of the cube centre.", "goto(244,612) g r*4 goto(470,575) f*10 o"),
)
TOWER_TASK = ("Build a tower of {n} orange cubes: stack {n} cubes one on top of another, anywhere on the table "
              "(TOP camera). The ball is not needed.")
TOWER_HOWTO = """- Choose the base: a cube near the middle of the table that stays where it is (or put one there first).
- Put each next cube on top of the tower, over its centre. Every cube is 4.5 cm tall, so the top of the tower is
  4.5 cm above the table with one cube, 9 cm with two, 13.5 cm with three.
- After every cube, check the tower on the TOP camera and the WRIST camera: a cube that is off-centre makes the
  next one fall. The chip "Tower height" counts the cubes standing on each other.
- Each arm reaches only its own half of the table: use the arm on the side where the cube and the tower are
  (1 = left, 2 = right), and press h (both arms home) before switching arms."""
TOWER_EXAMPLES = (
    ("The base cube is at (520,700). Take a cube from the left and set it on the base.", "1 goto(274,650) f*10 g r*9 goto(520,700) f*2 o"),
    ("Two cubes stand; the third goes on top with the right arm.", "h 2 goto(727,635) f*10 g r*9 goto(520,700) o"),
)
HI_HOWTO = """- The TOP CAMERA shows where every part goes: each WHITE SQUARE needs one orange cube, the WHITE CIRCLE (the
  dot of the i, above the i's two squares) needs the BALL. They are target marks on the table, not grippers; a
  filled one turns GREEN and the chip "Hi spots filled" counts them. Never move a part that already sits on its
  spot. A part set down hides its mark: remember where the marks were.
- One reply moves one part: "goto(cx,cy) f*10 g r*4 goto(sx,sy) f*10 o" = travel to the CENTRE of a loose part,
  lower, grasp, lift 8 cm, travel to the CENTRE of its empty spot, lower until it touches the table, release.
  The release opens the fingers gently and backs the gripper up to 8 cm, ready for the next goto.
- Read both centres off the rulers; a spot is only about 40 units wide, so point at the small cross in its middle.
  The H's three columns are only about 50 units apart: check which column a spot is in before you point.
- Split the work: the LEFT arm (1) builds the H's left leg and its middle bar with the 4 cubes on the left
  side; the RIGHT arm (2) builds the H's right leg and the i (2 cubes and the ball) with the 6 parts on the
  right side. Each arm only reaches its own side. Press h (both arms home) before switching arms, so the arms
  never meet over the letters.
- A missed grasp stops the batch ("grasp caught nothing"): compare the dot with the part, correct the point, retry."""
HI_HOWTO_FREE = HI_HOWTO.replace(
    """- The TOP CAMERA shows where every part goes: each WHITE SQUARE needs one orange cube, the WHITE CIRCLE (the
  dot of the i, above the i's two squares) needs the BALL. They are target marks on the table, not grippers; a
  filled one turns GREEN and the chip "Hi spots filled" counts them. Never move a part that already sits on its
  spot. A part set down hides its mark: remember where the marks were.""",
    """- Plan the letters first: H and i side by side in the middle of the table, cubes about 50 units apart
  left-right and 65 units apart up-down on the rulers, the ball above the i's stem. The chip "Hi spots filled"
  counts parts that fit a Hi.""").replace(
    "travel to the CENTRE of its empty spot", "travel to the spot for the next part of the letter")
HI_EXAMPLES = (
    ("Left arm: loose cube at (231,612) onto the empty square at (395,575).", "1 goto(231,612) f*10 g r*4 goto(395,575) f*10 o"),
    ("The H's left leg and bar are done; right arm next, so both arms home first.", "h 2 goto(861,640) f*10 g r*4 goto(652,650) f*10 o"),
    ("Right arm: the ball at (744,742) onto the white circle at (620,632), the dot of the i.", "goto(744,742) f*10 g r*4 goto(620,632) f*10 o"),
    ("Grasp missed: the dot is about 2 cm right of the cube centre.", "goto(244,612) g r*4 goto(470,575) f*10 o"),
)

def _never_done(env):
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def _u8(t) -> np.ndarray:
    a = t[0].detach().cpu().numpy()
    if a.dtype != np.uint8:
        a = (a * 255.0 if float(a.max()) <= 1.0 else a).clip(0, 255).astype(np.uint8)
    return a[..., :3]


class XTrainerIsaacBackend:
    name = "xtrainer_isaac_task1"
    task = TASK_TEXT
    # the key units + MOVE(dx, dy, dz): one straight IK motion (actions.py uses it for move(..) and to
    # lower / lift inside skills instead of 2 cm key steps)
    units = ("MV_FWD", "MV_BACK", "MV_LEFT", "MV_RIGHT", "MV_UP", "MV_DOWN", "ROTATE_CCW", "ROTATE_CW",
             "GRASP", "RELEASE", "HOME", "MOVE")

    def __init__(self, device: str = "cuda:0", seed: int = 0, orient: str = "hold",
                 tol_m: float = 0.004, max_iters: int = 12, arm_gain: float = 4.0, grip_stiffness: float = 2000.0,
                 parts_mode: str = "cubes", cube_size: float = 0.045, hi_free: bool = False, hi_word: str = "Hi",
                 cam_scale: float = 1.0, goal: str = ""):
        self.orient = orient
        self.tol_m = tol_m
        self.max_iters = max_iters
        self.debug = None  # set to a list to record IK iterations
        cfg = parse_env_cfg("task1", device=device, num_envs=1)
        if cam_scale != 1.0:  # sharper camera images for recordings (rendering only; physics unchanged)
            for cam in ("top", "left_wrist", "right_wrist"):
                c = getattr(cfg.scene, cam, None)
                if c is not None:
                    c.width, c.height = int(round(c.width * cam_scale)), int(round(c.height * cam_scale))
        cfg.use_teleop_device("xtrainerleader")  # absolute joint-position actions (16)
        # Key-driven control tuning (this cell only; scene and parts untouched): stiffer arm
        # joints so each 2 cm key settles in fewer physics steps, and a firmer gripper (up to
        # its 50 N effort limit) so a grasped part does not slip out while lifting.
        acts = cfg.scene.robot.actuators
        for name in ("xtrainer_shoulder", "xtrainer_forearm"):
            acts[name].stiffness = float(acts[name].stiffness) * arm_gain
            acts[name].damping = float(acts[name].damping) * (arm_gain ** 0.5)
        acts["xtrainer_gripper"].stiffness = grip_stiffness
        acts["xtrainer_gripper"].damping = grip_stiffness * 0.05
        cfg.seed = seed
        if hasattr(cfg, "enable_visualization"):
            cfg.enable_visualization = False
        P = dict(cfg.terminations.success.params)
        self.good = [c.name for c in P["good_objects_cfg"]]
        self.bad = [c.name for c in P["bad_objects_cfg"]]
        self.offsets = dict(P.get("object_offsets", {}))
        self.xr, self.yr, self.zr = P["x_range"], P["y_range"], P["z_range"]
        cfg.terminations.success.func = _never_done
        cfg.terminations.success.params = {}
        cfg.terminations.time_out = None
        cfg.episode_length_s = 1.0e6
        cfg.recorders = None
        self.parts_mode = parts_mode
        self.cube_size = cube_size
        self.goal = goal  # "tower3": in the hi scene without squares, stack 3 cubes (progress = tower height)
        self.tower_n = int(goal[5:] or 3) if goal.startswith("tower") else 0
        self.hi_free = hi_free or bool(self.tower_n) or goal == "spell"
        self.hi_cells = []
        self.frame_hook = None  # set by a recording cell: called at every waypoint of a long move (smooth videos)
        self.sim_s = 0.0  # simulated seconds and fingertip path per arm, for action-efficiency metrics
        self.path_m = {"left": 0.0, "right": 0.0}
        self._last_tips = None  # "hi" scene: (col, row, x, y, shape) of every spot of the word
        self.hi_word = hi_word
        if parts_mode == "hi":
            pattern, col_m = (HI_PATTERN_CAPS, 0.06) if hi_word == "HI" else (HI_PATTERN, HI_COL_M)
            ncol, nrow = len(pattern[0]), len(pattern)
            for r, line in enumerate(pattern):
                for c, ch in enumerate(line):
                    if ch in "XO":
                        lift = HI_DOT_LIFT_M if ch == "O" else 0.0
                        self.hi_cells.append((c, r, HI_CENTER[0] + (c - (ncol - 1) / 2) * col_m,
                                              HI_CENTER[1] + ((nrow - 1) / 2 - r) * HI_ROW_M + lift,
                                              "ball" if ch == "O" else "cube"))
        if parts_mode in ("cubes", "hi"):
            # Easy-to-grasp stand-ins for the bowl-shaped Nova parts: a WHITE (clean) and a BLACK
            # (dirty) 4.5 cm cube. Same robot, table, boxes, cameras and box-membership test.
            # "hi": one orange cube per square of the word instead.
            import isaaclab.sim as sim_utils
            from isaaclab.assets import RigidObjectCfg

            if parts_mode == "hi":
                n_cubes = sum(1 for cell in self.hi_cells if cell[4] == "cube")
                spawn = [(f"cube_{k:02d}", HI_COLOR, 0.1 * k) for k in range(n_cubes)]
                spawn += [("ball", HI_COLOR, 0.1 * (n_cubes + k)) for k in range(len(self.hi_cells) - n_cubes)][:1]
            else:
                spawn = [("cube_white", (0.93, 0.93, 0.93), 0.70), ("cube_black", (0.04, 0.04, 0.04), 0.40)]
            for name, color, x in spawn:
                common = dict(
                    mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.6),
                    physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.2, dynamic_friction=1.0),
                )
                if name == "ball":  # damped so a nudge does not roll it off the table
                    shape = sim_utils.SphereCfg(radius=cube_size / 2, rigid_props=sim_utils.RigidBodyPropertiesCfg(
                        angular_damping=HI_BALL_DAMPING, linear_damping=HI_BALL_DAMPING / 4), **common)
                else:
                    shape = sim_utils.CuboidCfg(size=(cube_size, cube_size, cube_size),
                                                rigid_props=sim_utils.RigidBodyPropertiesCfg(), **common)
                setattr(cfg.scene, name, RigidObjectCfg(
                    prim_path="{ENV_REGEX_NS}/" + name, spawn=shape,
                    init_state=RigidObjectCfg.InitialStateCfg(pos=(x, -0.6, 0.3)),
                ))
        self.env = gym.make("task1", cfg=cfg).unwrapped
        self.dev = self.env.device
        self.robot = self.env.scene["robot"]
        self.origin = self.env.scene.env_origins[0]
        J, B = list(self.robot.joint_names), list(self.robot.body_names)
        self.ids = {}
        for arm, k in (("left", 1), ("right", 2)):
            self.ids[arm] = {
                "arm": [J.index(f"J{k}_{i}") for i in range(1, 7)],
                "grip": [J.index(f"J{k}_7"), J.index(f"J{k}_8")],
                "f1": B.index(f"J{k}_7"), "f2": B.index(f"J{k}_8"),
                "wrist": B.index(f"J{k}_6"), "base": B.index(f"J{k}_1"),
            }
        self.act_idx = self.ids["left"]["arm"] + self.ids["left"]["grip"] + self.ids["right"]["arm"] + self.ids["right"]["grip"]
        self.jac_off = 1 if self.robot.is_fixed_base else 0
        lim = self.robot.data.soft_joint_pos_limits[0]
        self.q_lo, self.q_hi = lim[:, 0] + 0.02, lim[:, 1] - 0.02
        self.novas = self.good + self.bad  # the task's own six bowl-shaped parts
        if parts_mode == "cubes":
            self.good, self.bad = ["cube_white"], ["cube_black"]
            self.task = "Put the WHITE (clean) cube into the BLUE box and the BLACK (dirty) cube into the RED box."
        elif parts_mode == "hi":
            self.good, self.bad = [name for name, _, _ in spawn], []
            self.task = HI_TASK_FREE if hi_free else (HI_TASK_CAPS if hi_word == "HI" else HI_TASK)
            self.howto = HI_HOWTO_FREE if hi_free else HI_HOWTO
            self.howto_examples = [list(e) for e in HI_EXAMPLES]
            if goal == "spell":  # no marks and no layout hints: the agent designs the word and judges it itself
                self.task = SPELL_TASK
                self.howto = SPELL_HOWTO
                self.howto_examples = [list(e) for e in SPELL_EXAMPLES]
            if self.tower_n:
                self.task = TOWER_TASK.format(n=self.tower_n)
                self.howto = TOWER_HOWTO
                self.howto_examples = [list(e) for e in TOWER_EXAMPLES]
        self.parts = self.good + self.bad
        self.kind = {n: "clean" for n in self.good} | {n: "dirty" for n in self.bad}
        if parts_mode in ("cubes", "hi"):
            h = cube_size / 2
            self.local_center = {n: torch.zeros(3, device=self.dev) for n in self.parts}
            self.half_size = {n: [h, h, h] for n in self.parts}
            self.local_points = {n: self._sphere_points(h) if n == "ball" else self._cube_points(h) for n in self.parts}
        else:
            self.local_center, self.half_size, self.local_points = self._part_geometry()
        self._last_obs = None
        self._dirty = True
        self.reset(seed)

    # -- low-level stepping --------------------------------------------------------
    def _action(self) -> torch.Tensor:
        return self.q_cmd[self.act_idx][None, :]

    def _quiet_step(self, n: int = 1) -> None:
        env = self.env
        for _ in range(n):
            env.action_manager.process_action(self._action())
            for _ in range(env.cfg.decimation):
                env._sim_step_counter += 1
                env.action_manager.apply_action()
                env.scene.write_data_to_sim()
                env.sim.step(render=False)
                env.scene.update(dt=env.physics_dt)
                self.sim_s += env.physics_dt
            self._track_path()

    def _track_path(self) -> None:
        if not getattr(self, "finger_tip_local", None):  # before the first reset: no fingertips yet
            return
        tips = {a: self._tip(a) for a in ("left", "right")}
        if self._last_tips is not None:
            for a in tips:
                self.path_m[a] += float(torch.linalg.norm(tips[a] - self._last_tips[a]))
        self._last_tips = tips

    def _waypoint_frame(self, k: int, n: int) -> None:
        """A frame for the recording at an intermediate waypoint (the cell records the last one itself)."""
        if self.frame_hook is not None and k < n:
            self._dirty = True
            self.frame_hook()

    def motion_stats(self) -> dict:
        """Simulated seconds so far and each fingertip's path length: the robot's own time and travel
        (wall-clock time on a shared server measures the computer, not the robot)."""
        return {"sim_s": self.sim_s, "path_cm": {a: v * 100 for a, v in self.path_m.items()}}

    def _render(self) -> None:
        for _ in range(2):  # cameras run at 30 Hz, an env step is 1/60 s
            self._last_obs = self.env.step(self._action())[0]

    # -- geometry ------------------------------------------------------------------
    def _finger_tips_local(self) -> dict:
        """For each finger link, the centre of the bottom face of its bounding box, in the link frame.

        The finger links' origins sit on an edge of the finger, centimetres away from the pad
        (measured: 2.4 cm sideways, about 8 cm up), so the fingertips come from the finger's
        bounding box, oriented by the current (home) pose to tell which face is the bottom.
        """
        tips = {}
        try:
            import itertools

            import omni.usd
            from pxr import Usd, UsdGeom

            stage = omni.usd.get_context().get_stage()
            bbc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"], useExtentsHint=False)
            links = list(self.robot.root_physx_view.link_paths[0])
            for arm in ("left", "right"):
                for key in ("f1", "f2"):
                    b = self.ids[arm][key]
                    name = self.robot.body_names[b]
                    path = next(p for p in links if p.endswith("/" + name))
                    rng = bbc.ComputeUntransformedBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
                    lo, hi = rng.GetMin(), rng.GetMax()
                    corners = torch.tensor([[(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[k][2]] for i, j, k in itertools.product((0, 1), repeat=3)],
                                           device=self.dev, dtype=torch.float32)
                    q = self.robot.data.body_link_quat_w[0, b][None].expand(8, 4)
                    W = quat_apply(q, corners) + self.robot.data.body_link_pos_w[0, b]
                    low = corners[torch.argsort(W[:, 2])[:4]]  # the four lowest corners = the pad's bottom face
                    tips[(arm, key)] = low.mean(0)
                    print(f"[robosky-cell] {arm} {name}: fingertip offset in link frame {[round(float(v), 4) for v in tips[(arm, key)]]}", flush=True)
        except Exception as e:
            print(f"[robosky-cell] finger geometry from USD failed ({e}); using link origins", flush=True)
        return tips

    def _finger_tip_w(self, arm: str, key: str) -> torch.Tensor:
        """World position of one finger's pad tip."""
        b = self.ids[arm][key]
        p = self.robot.data.body_link_pos_w[0, b]
        loc = self.finger_tip_local.get((arm, key))
        if loc is None:
            return p
        return p + quat_apply(self.robot.data.body_link_quat_w[0, b][None], loc[None])[0]

    def _tip(self, arm: str) -> torch.Tensor:
        """Fingertip midpoint in the env frame: the point every key moves and every height refers to."""
        return 0.5 * (self._finger_tip_w(arm, "f1") + self._finger_tip_w(arm, "f2")) - self.origin

    def _part_geometry(self, max_points: int = 2000):
        """Per part, from the USD meshes, in the part's body frame: centre, half sizes and a
        point cloud of the mesh vertices.

        The parts are bowls: grasping pinches the rim, so the grasp point comes from the mesh,
        not from the task's ``object_offsets`` (those serve its box-membership test).
        """
        centers, halves, points = {}, {}, {}
        try:
            import omni.usd
            from pxr import Usd, UsdGeom

            stage = omni.usd.get_context().get_stage()
            xc = UsdGeom.XformCache(Usd.TimeCode.Default())
            bbc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"], useExtentsHint=False)
            rng = np.random.default_rng(0)
            for n in self.parts:
                body = stage.GetPrimAtPath(self.env.scene[n].root_physx_view.prim_paths[0])
                box = bbc.ComputeUntransformedBound(body).ComputeAlignedRange()  # validated: matches the task's centres
                blo, bhi = np.array(box.GetMin()), np.array(box.GetMax())
                centers[n] = torch.tensor((blo + bhi) / 2, device=self.dev, dtype=torch.float32)
                halves[n] = ((bhi - blo) / 2).tolist()
                body_w = xc.GetLocalToWorldTransform(body).RemoveScaleShear()  # physics pose: rotation + translation
                inv_body = np.array(body_w.GetInverse())
                chunks = []
                for prim in Usd.PrimRange(body):
                    if not prim.IsA(UsdGeom.Mesh):
                        continue
                    pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
                    if not pts:
                        continue
                    m = np.array(xc.GetLocalToWorldTransform(prim)) @ inv_body  # USD uses row vectors
                    a = np.hstack([np.asarray(pts, dtype=np.float64), np.ones((len(pts), 1))]) @ m
                    chunks.append(a[:, :3])
                if not chunks:
                    continue
                P = np.concatenate(chunks)
                inside = np.all((P >= blo - 0.005) & (P <= bhi + 0.005), axis=1)  # drop stray meshes
                P = P[inside]
                if len(P) < 50:
                    print(f"[robosky-cell] {n}: only {len(P)} mesh points inside its bounds; rim grasp falls back to the centre", flush=True)
                    continue
                if len(P) > max_points:
                    P = P[rng.choice(len(P), max_points, replace=False)]
                points[n] = torch.tensor(P, device=self.dev, dtype=torch.float32)
                print(f"[robosky-cell] {n}: {len(P)} mesh points ({int((~inside).sum())} stray dropped)", flush=True)
        except Exception as e:  # fall back to the task offsets
            print(f"[robosky-cell] part geometry from USD failed ({e}); using task offsets", flush=True)
        return centers, halves, points

    def _cube_points(self, h: float, n: int = 7) -> torch.Tensor:
        """Points on the six faces of a cube of half size h (body frame)."""
        g = torch.linspace(-h, h, n)
        a, b = torch.meshgrid(g, g, indexing="ij")
        faces = []
        for axis in range(3):
            o = [k for k in range(3) if k != axis]
            for sgn in (-h, h):
                f = torch.zeros(n * n, 3)
                f[:, axis] = sgn
                f[:, o[0]], f[:, o[1]] = a.flatten(), b.flatten()
                faces.append(f)
        return torch.cat(faces).to(self.dev)

    def _sphere_points(self, r: float, n: int = 300) -> torch.Tensor:
        """Points on a sphere of radius r (body frame), Fibonacci spiral."""
        k = torch.arange(n, dtype=torch.float32) + 0.5
        phi = torch.acos(1 - 2 * k / n)
        th = math.pi * (1 + 5 ** 0.5) * k
        return (r * torch.stack([torch.cos(th) * torch.sin(phi), torch.sin(th) * torch.sin(phi), torch.cos(phi)], 1)).to(self.dev)

    def _shape(self, name: str) -> str:
        return "ball" if name == "ball" else "cube"

    def _park(self, names, x0: float, y: float, dx: float) -> None:
        """Move scene objects out of the cameras' view, floating with gravity off (re-done at every reset)."""
        zero = torch.zeros(1, 6, device=self.dev)
        for k, n in enumerate(names):
            obj = self.env.scene[n]
            try:
                view = obj.root_physx_view
                view.set_disable_gravities(torch.ones(view.count, dtype=torch.uint8), torch.arange(view.count, dtype=torch.int32))
            except Exception as e:  # without it they fall away; they are re-parked at every reset
                if k == 0:
                    print(f"[robosky-cell] could not disable gravity on parked objects ({e})", flush=True)
            pose = torch.tensor([[x0 - dx * k, y, 0.3, 1.0, 0.0, 0.0, 0.0]], device=self.dev)
            pose[:, :3] += self.origin
            obj.write_root_pose_to_sim(pose)
            obj.write_root_velocity_to_sim(zero)

    def _layout_hi(self, seed) -> None:
        """"hi" scene: the loose cubes at their start spots (shuffled, jittered), Novas and boxes parked."""
        rng = random.Random(0 if seed is None else int(seed))
        spots = list(HI_SOURCES[: len(self.parts)])
        names = [n for n in self.parts if n != "ball"]
        if "ball" in self.parts:  # the ball is the right arm's (the i): one of the right-hand spots
            spots.append(spots.pop(rng.randrange(HI_RIGHT_SOURCES, len(spots))))
            names.append("ball")
        else:  # all cubes, all alike
            rng.shuffle(spots)
        z = self.table_z + self.cube_size / 2 + 0.002
        zero = torch.zeros(1, 6, device=self.dev)
        for name, (x, y) in zip(names, spots):
            x, y = x + rng.uniform(-0.008, 0.008), y + rng.uniform(-0.008, 0.008)
            pose = torch.tensor([[x, y, z, 1.0, 0.0, 0.0, 0.0]], device=self.dev)
            pose[:, :3] += self.origin
            self.env.scene[name].write_root_pose_to_sim(pose)
            self.env.scene[name].write_root_velocity_to_sim(zero)
        self._park(self.novas, -0.6, -0.9, 0.15)
        self._park(list(BOX_OF.values()), -1.4, -1.6, 0.7)
        self._quiet_step(40)

    def _hi_cells_status(self) -> tuple[list, dict]:
        """Which spots of the word hold a resting part of their shape: (filled flag per spot, part -> spot).

        With ``hi_free`` the word may sit anywhere and at any spacing, so the squares are first
        fitted to the cubes (translation from every cube/square pair, a few spacings).
        """
        rest = self._resting_parts()
        base = [(x, y) for _, _, x, y, _ in self.hi_cells]
        want = [shape for *_, shape in self.hi_cells]
        scales = (0.8, 0.9, 1.0, 1.1, 1.25, 1.4) if self.hi_free and rest else None
        filled, on, _ = self._fit_cells(base, want, rest, scales)
        return filled, on

    def _resting_parts(self) -> dict:
        """Parts lying on the table (not held, not stacked): name -> (x, y)."""
        held = {n for a in ("left", "right") if self.holding[a] for n in [self._nearest_part(a)[0]] if n}
        rest = {}
        for n in self.parts:
            c = self._center(n)
            if n not in held and float(c[2]) < self.table_z + self.cube_size + 0.01:
                rest[n] = (float(c[0]), float(c[1]))
        return rest

    def _fit_cells(self, base, want, rest, scales):
        """Best fit of a pattern of spots to the resting parts: (filled per spot, part -> spot, fitted spots).

        scales=None: the spots stay where they are; else the pattern may move anywhere and scale by these factors
        (one translation tried per part/spot pair).
        """
        cx = sum(x for x, _ in base) / len(base)
        cy = sum(y for _, y in base) / len(base)
        fits = [(0.0, 0.0, 1.0)]
        if scales:
            fits = []
            for sc in scales:
                scaled = [(cx + (x - cx) * sc, cy + (y - cy) * sc) for x, y in base]
                for (qx, qy) in rest.values():
                    for (bx, by) in scaled:
                        fits.append((qx - bx, qy - by, sc))
        best, best_key = ([False] * len(base), {}, list(base)), (0, 0.0)
        for tx, ty, sc in fits:
            cells = [(cx + (x - cx) * sc + tx, cy + (y - cy) * sc + ty) for x, y in base]
            tol = HI_CELL_TOL_M * max(1.0, sc)
            used, filled, on, resid = set(), [], {}, 0.0
            for k, (x, y) in enumerate(cells):
                hit, hd = None, tol
                for n, (qx, qy) in rest.items():
                    dd = math.hypot(qx - x, qy - y)
                    if n not in used and self._shape(n) == want[k] and dd <= hd:
                        hit, hd = n, dd
                filled.append(hit is not None)
                if hit:
                    used.add(hit)
                    on[hit] = k
                    resid += hd
            key = (sum(filled), -resid)  # more spots filled; among equals the closest fit (the true size)
            if key > best_key:
                best, best_key = (filled, on, cells), key
        return best

    SPELL_SCALES = (0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6, 1.8, 2.0, 2.2)

    def _spell_status(self) -> dict:
        """Self-judged "spell Hi" (logged, never shown to the agent): each letter fitted on its own, anywhere and at
        0.8x-2.2x the sketch's size; the word reads Hi when both letters are complete, the i stands to the right of
        the H, their bottoms are level (within half a row) and their sizes match (within 1.6x)."""
        rest = self._resting_parts()
        letters = {}
        for name, cols in (("H", (0, 1, 2)), ("i", (5,))):
            idx = [k for k, (c, *_rest) in enumerate(self.hi_cells) if c in cols]
            base = [(self.hi_cells[k][2], self.hi_cells[k][3]) for k in idx]
            want = [self.hi_cells[k][4] for k in idx]
            pool = {n: q for n, q in rest.items() if n not in letters.get("H", {}).get("on", {})}
            filled, on, cells = self._fit_cells(base, want, pool, self.SPELL_SCALES)
            sc = math.hypot(cells[0][0] - cells[-1][0], cells[0][1] - cells[-1][1]) / max(
                1e-9, math.hypot(base[0][0] - base[-1][0], base[0][1] - base[-1][1]))
            rows = [self.hi_cells[k][1] for k in idx]
            bottom = [cells[j][1] for j, r in enumerate(rows) if r == max(rows)]
            letters[name] = {"n": sum(filled), "of": len(idx), "on": on, "scale": sc,
                             "x": max(x for x, _ in cells) if name == "H" else min(x for x, _ in cells),
                             "bottom_y": sum(bottom) / len(bottom)}
        H, i = letters["H"], letters["i"]
        complete = H["n"] == H["of"] and i["n"] == i["of"]
        arranged = (i["x"] > H["x"] + 0.3 * HI_COL_M * H["scale"]
                    and abs(i["bottom_y"] - H["bottom_y"]) <= 0.5 * HI_ROW_M * max(H["scale"], i["scale"])
                    and max(H["scale"], i["scale"]) <= 1.6 * min(H["scale"], i["scale"]))
        return {"H": f"{H['n']} / {H['of']}", "i": f"{i['n']} / {i['of']}", "arranged": bool(complete and arranged),
                "scale": [round(H["scale"], 2), round(i["scale"], 2)],
                "success": bool(complete and arranged and not any(self.holding.values()))}

    def _layout_cubes(self, seed) -> None:
        """Put the cubes on the table and park the six Nova parts out of view.

        First, easy layout: the black cube on the left half (the left arm reaches it and the red
        box), the white cube on the right half (right arm, blue box), so no hand-over is needed.
        """
        rng = random.Random(0 if seed is None else int(seed))
        z = self.table_z + self.cube_size / 2 + 0.002
        regions = {"cube_black": ((0.30, 0.50), (-0.28, -0.08)), "cube_white": ((0.62, 0.85), (-0.28, -0.08))}
        zero = torch.zeros(1, 6, device=self.dev)
        for name, ((x0, x1), (y0, y1)) in regions.items():
            x, y, yaw = rng.uniform(x0, x1), rng.uniform(y0, y1), 0.0  # square to the fingers
            pose = torch.tensor([[x, y, z, math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]], device=self.dev)
            pose[:, :3] += self.origin
            self.env.scene[name].write_root_pose_to_sim(pose)
            self.env.scene[name].write_root_velocity_to_sim(zero)
        self._park(self.novas, -0.6, -0.9, 0.15)  # out of the cameras' view, floating with gravity off
        self._quiet_step(40)

    def _part_points(self, name: str) -> torch.Tensor | None:
        """The part's mesh points in the env frame (current pose), or None."""
        P = self.local_points.get(name)
        if P is None:
            return None
        a = self.env.scene[name]
        q = a.data.root_quat_w[0][None].expand(len(P), 4)
        return quat_apply(q, P) + a.data.root_pos_w[0] - self.origin

    def _part_dist(self, arm: str, name: str) -> float:
        """Distance from the fingertip midpoint to the part's surface (mesh points)."""
        P = self._part_points(name)
        tip = self._tip(arm)
        if P is None:
            return float(torch.linalg.norm(self._center(name) - tip))
        return float(torch.linalg.norm(P - tip, dim=1).min())

    def _closing_axis(self, arm: str) -> torch.Tensor:
        i = self.ids[arm]
        p = self.robot.data.body_link_pos_w[0]
        ax = (p[i["f2"]] - p[i["f1"]]).clone()
        ax[2] = 0.0
        return ax / torch.linalg.norm(ax).clamp(min=1e-6)

    def _rim_grasp(self, arm: str, name: str) -> tuple[list, float]:
        """Where to put the fingertips to pinch the bowl's rim with this arm.

        Takes the rim (mesh points within 1.2 cm of the part's top), keeps the rim points on the
        line through the bowl centre along the gripper's closing axis, and picks the wall on the
        side facing the arm. The fingertips go 1.5 cm below the rim top: one finger inside the
        bowl, one outside, the wall between them.
        """
        if self.parts_mode in ("cubes", "hi"):  # cubes: straight down over the centre, fingertips 1.5 cm up
            c = self._center(name)
            return [round(float(c[0]), 4), round(float(c[1]), 4)], round(self.grasp_z, 4)
        P = self._part_points(name)
        if P is None:
            c = self._center(name)
            return [float(c[0]), float(c[1])], max(float(c[2]), self.grasp_z)
        top = float(P[:, 2].max())
        rim = P[P[:, 2] > top - 0.012]
        ctr = 0.5 * (P[:, :2].min(0).values + P[:, :2].max(0).values)
        ax = self._closing_axis(arm)[:2]
        d = rim[:, :2] - ctr
        along = d @ ax
        perp = torch.linalg.norm(d - along[:, None] * ax[None], dim=1)
        side = 1.0 if float((self._tip(arm)[:2] - ctr) @ ax) >= 0 else -1.0
        mask = (perp < 0.012) & (along * side > 0.01)
        if not bool(mask.any()):
            mask = along * side > 0
        if not bool(mask.any()):
            mask = torch.ones_like(along, dtype=torch.bool)
        k = int(torch.argmax(torch.where(mask, along * side, torch.full_like(along, -1e9))))
        wall = rim[k, :2] - side * 0.003 * ax  # a hair inward: the wall's mid-thickness
        z = max(top - 0.015, self.floor_z)
        return [round(float(wall[0]), 4), round(float(wall[1]), 4)], round(z, 4)

    def _center(self, name: str) -> torch.Tensor:
        a = self.env.scene[name]
        if name in self.local_center:
            off = self.local_center[name]
        else:
            off = torch.tensor(self.offsets.get(name, (0.0, 0.0, 0.0)), device=self.dev, dtype=torch.float32)
        return a.data.root_pos_w[0] + quat_apply(a.data.root_quat_w[0][None], off[None])[0] - self.origin

    def _box_center(self, color: str) -> torch.Tensor:
        return self.env.scene[BOX_OF[color]].data.root_pos_w[0] - self.origin

    def _in_box(self, name: str) -> str | None:
        for color, box in BOX_OF.items():
            inside = object_in_container(
                env=self.env, object_cfg=SceneEntityCfg(name), container_cfg=SceneEntityCfg(box),
                x_range=self.xr, y_range=self.yr, z_range=self.zr,
                object_offset=self.offsets.get(name, (0.0, 0.0, 0.0)), verbose=False,
            )
            if bool(inside[0]):
                return color
        return None

    def _project(self, pts_env: torch.Tensor) -> np.ndarray:
        """Project env-frame points into TOP camera pixels (u, v); NaN behind the camera."""
        cam = self.env.scene["top"].data
        K = cam.intrinsic_matrices[0]
        R = matrix_from_quat(cam.quat_w_ros[0])          # camera -> world, ROS axes
        pc = (pts_env + self.origin - cam.pos_w[0]) @ R    # world -> camera: R^T (p - t)
        z = pc[:, 2:3]
        uv = (pc[:, :2] / z.clamp(min=1e-6)) * torch.stack([K[0, 0], K[1, 1]]) + torch.stack([K[0, 2], K[1, 2]])
        out = uv.detach().cpu().numpy()
        out[(z[:, 0] <= 0).cpu().numpy()] = np.nan
        return out

    def _unproject(self, u: float, v: float, z_env: float) -> torch.Tensor | None:
        """TOP camera pixel (u, v) -> the env-frame point at height ``z_env`` seen there (inverse of _project)."""
        cam = self.env.scene["top"].data
        K = cam.intrinsic_matrices[0]
        R = matrix_from_quat(cam.quat_w_ros[0])          # camera -> world, ROS axes
        d_c = torch.tensor([(u - float(K[0, 2])) / float(K[0, 0]), (v - float(K[1, 2])) / float(K[1, 1]), 1.0], device=self.dev)
        d_w = R @ d_c
        t = cam.pos_w[0] - self.origin                    # camera centre, env frame
        if abs(float(d_w[2])) < 1e-6:
            return None
        s = (z_env - float(t[2])) / float(d_w[2])
        return None if s <= 0 else t + s * d_w

    def _top_hw(self) -> tuple[int, int]:
        if self._last_obs is None:
            self._render()
        return _u8(self._last_obs["policy"]["top"]).shape[:2]

    def panel_xy(self, p_env) -> list[int] | None:
        """Env-frame table point -> goto coordinates (0..1000 across the TOP image), at dot height."""
        q = torch.as_tensor([float(p_env[0]), float(p_env[1]), self.table_z + DOT_HEIGHT_M], device=self.dev, dtype=torch.float32)
        uv = self._project(q[None])[0]
        if np.isnan(uv).any():
            return None
        th, tw = self._top_hw()
        return [round(float(uv[0]) / tw * POINTER_RANGE), round(float(uv[1]) / th * POINTER_RANGE)]

    def _check_slip(self, arm: str) -> dict | None:
        """After a move with the gripper closed: a part that was held and is now gone slipped out.

        That is a surprise for the rest of the batch (it would carry nothing to the box and
        "release" it), so the batch stops, and the gripper reopens for the next attempt.
        """
        if not self.closed[arm]:
            return None
        was = self.holding[arm]
        part, d = self._nearest_part(arm)
        self.holding[arm] = part is not None and d < self.HOLD_DIST + 0.01
        if was and not self.holding[arm]:
            self._set_grip(arm, False)
            self.closed[arm] = False
            return {"ok": True, "halt": True, "msg": "the part slipped out of the gripper while moving; gripper reopened"}
        return None

    def goto(self, arm: str, px: float, py: float) -> dict:
        """Pointer move: put the arm's screen dot on goto point (px, py), keeping the fingertip height.

        The clicked pixel is unprojected onto the plane of the dot (DOT_HEIGHT_M above the
        table), and the fingertips are driven there through IK waypoints GOTO_WAYPOINT_M apart
        with the same settled damped-least-squares controller the move keys use; the first
        waypoint that cannot be reached stops the move where the arm is.
        """
        th, tw = self._top_hw()
        p = self._unproject(px / POINTER_RANGE * tw, py / POINTER_RANGE * th, self.table_z + DOT_HEIGHT_M)
        if p is None:
            return {"ok": False, "msg": "that point is not on the table"}
        start = self.target[arm].clone()
        goal = start.clone()
        goal[0], goal[1] = p[0], p[1]
        dist = float(torch.linalg.norm(goal[:2] - start[:2]))
        if dist > 0.70:
            return {"ok": False, "msg": f"blocked: that point is {dist * 100:.0f} cm away, beyond the arm's reach"}
        height = float(start[2]) - self.table_z
        if dist > LOW_TRAVEL_MAX_M and height < LOW_TRAVEL_M:
            return {"ok": False, "msg": f"blocked: gripper is low ({height * 100:.0f} cm); raise it (r) before a "
                                        f"{dist * 100:.0f} cm goto, or it would sweep the table"}
        n = max(1, math.ceil(dist / GOTO_WAYPOINT_M))
        for k in range(1, n + 1):
            wp = start + (goal - start) * (k / n)
            err = self._ik_to(arm, wp, tol=None if k == n else WAYPOINT_TOL_M)
            self._waypoint_frame(k, n)
            if err > (0.012 if k == n else 2 * WAYPOINT_TOL_M):
                self.target[arm] = self._tip(arm).clone()
                self._dirty = True
                moved = float(torch.linalg.norm(self.target[arm][:2] - start[:2]))
                return {"ok": False, "msg": f"blocked: could not reach the point (stopped after {moved * 100:.0f} of {dist * 100:.0f} cm)"}
        self.target[arm] = goal
        self._dirty = True
        slip = self._check_slip(arm)
        if slip:
            return slip
        return {"ok": True, "msg": f"{arm} gripper moved {dist * 100:.0f} cm, height {height * 100:.0f} cm"}

    def _calibrate_keys(self) -> None:
        """Pick, for each of w/s/a/d, the world axis that moves the gripper that way in the TOP image."""
        p = self._tip("left")
        pts = torch.stack([p, p + torch.tensor([0.05, 0, 0], device=self.dev), p + torch.tensor([0, 0.05, 0], device=self.dev)])
        uv = self._project(pts)
        dx, dy = uv[1] - uv[0], uv[2] - uv[0]
        axes = {(1, 0): dx, (-1, 0): -dx, (0, 1): dy, (0, -1): -dy}
        want = {"w": (0, -1), "s": (0, 1), "a": (-1, 0), "d": (1, 0)}  # image directions
        self.key_dirs = {}
        for k, img_dir in want.items():
            best = max(axes, key=lambda ax: (axes[ax][0] * img_dir[0] + axes[ax][1] * img_dir[1]) / (np.linalg.norm(axes[ax]) + 1e-9))
            self.key_dirs[k] = [float(best[0]), float(best[1])]

    def _estimate_heights(self) -> None:
        # the Nova parts rest on the table; one thrown off it (or under it) at reset is ignored
        zs = [float(self._center(n)[2]) for n in self.novas]
        zs = [z for z in zs if 0.02 < z < 0.40]
        if zs:
            self.table_z = min(zs) - 0.010
        elif not hasattr(self, "table_z"):
            self.table_z = 0.109
        self.floor_z = self.table_z + 0.008   # fingertips stop 8 mm above the table
        self.grasp_z = self.table_z + (0.015 if self.parts_mode in ("cubes", "hi") else 0.018)
        box_z = max(float(self._box_center(c)[2]) for c in BOX_OF)
        self.carry_z = max(self.table_z + 0.16, box_z + 0.14)

    # -- episode -------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            torch.manual_seed(int(seed))
            np.random.seed(int(seed))
        self.env.reset(seed=int(seed) if seed is not None else None)
        jp = self.robot.data.default_joint_pos.clone()
        self.robot.write_joint_state_to_sim(jp, torch.zeros_like(jp))
        self.q_cmd = jp[0].clone()
        self._quiet_step(60)
        if not getattr(self, "finger_tip_local", None):
            self.finger_tip_local = {}
            self.finger_tip_local = self._finger_tips_local()
        self.home_quat = {a: self.robot.data.body_link_quat_w[0, self.ids[a]["wrist"]].clone() for a in ("left", "right")}
        self.home_tip = {a: self._tip(a).clone() for a in ("left", "right")}
        self.yaw = {"left": 0.0, "right": 0.0}
        self.target = {a: self.home_tip[a].clone() for a in ("left", "right")}
        self.closed = {"left": False, "right": False}
        self.holding = {"left": False, "right": False}
        self._estimate_heights()
        if self.parts_mode == "cubes":
            self._layout_cubes(seed)
        elif self.parts_mode == "hi":
            self._layout_hi(seed)
        self._render()
        self._calibrate_keys()

    def push_part(self, part: str = "auto", dx: float = 0.0, dy: float = 10.0, yaw: float = 30.0, steps: int = 12):
        """Generator: shove one part dx cm toward the image right and dy cm toward the image top (turning it by yaw),
        in ``steps`` small moves (the caller may render after each), then let physics settle. A disturbance for
        recovery demos; never a part an arm is holding. Returns a RESULT."""
        name = part
        if part in (None, "", "auto"):
            if self.tower_n:
                h, col = self._tower_height()
                name = col[-1] if h >= 2 else None
            elif self.parts_mode == "hi" and not self.hi_free:
                _, on = self._hi_cells_status()
                placed = [n for n in on if on[n] is not None and n != "ball"]
                name = placed[len(placed) // 2] if placed else None
            else:
                name = self.parts[0]
        if name not in self.parts:
            return {"ok": False, "msg": f"no part to push ({part})"}
        held = [a for a in ("left", "right") if self.holding[a] and self._nearest_part(a)[0] == name]
        if held:
            return {"ok": False, "msg": f"{name} is held by the {held[0]} arm"}
        obj = self.env.scene[name]
        p0 = obj.data.root_pos_w[0].clone()
        q0 = obj.data.root_quat_w[0].clone()
        (rx, ry), (ux, uy) = self.key_dirs["d"], self.key_dirs["w"]
        d = torch.tensor([dx * rx + dy * ux, dx * ry + dy * uy, 0.0], device=self.dev) / 100
        zero = torch.zeros(1, 6, device=self.dev)
        for k in range(1, steps + 1):
            a = k / steps
            half = math.radians(yaw) * a / 2
            qz = torch.tensor([math.cos(half), 0.0, 0.0, math.sin(half)], device=self.dev)
            pose = torch.cat([p0 + d * a, quat_mul(qz[None], q0[None])[0]])[None]
            obj.write_root_pose_to_sim(pose)
            obj.write_root_velocity_to_sim(zero)
            self._quiet_step(2)
            self._dirty = True
            yield name
        self._quiet_step(45)  # let it fall / settle
        self._dirty = True
        end = obj.data.root_pos_w[0] - self.origin
        return {"ok": True, "part": name, "msg": f"pushed {name} by ({dx:g},{dy:g}) cm; it came to rest at "
                f"{self.panel_xy([float(end[0]), float(end[1])])}"}

    def hold(self) -> None:
        """E-stop: freeze both arms where they are."""
        q = self.robot.data.joint_pos[0]
        for a in ("left", "right"):
            self.q_cmd[self.ids[a]["arm"]] = q[self.ids[a]["arm"]]
        self._quiet_step(5)

    # -- control ---------------------------------------------------------------------
    def _target_quat(self, arm: str) -> torch.Tensor:
        yaw = torch.tensor([self.yaw[arm]], device=self.dev)
        zero = torch.zeros(1, device=self.dev)
        qz = quat_from_euler_xyz(zero, zero, yaw)[0]
        return quat_mul(qz[None], self.home_quat[arm][None])[0]

    def _settle(self, aj: list, max_steps: int = 20, vel_tol: float = 0.05) -> int:
        """Step until the arm has caught up with its command (the PD actuators are soft)."""
        for k in range(1, max_steps + 1):
            self._quiet_step(1)
            if k >= 3 and float(self.robot.data.joint_vel[0, aj].abs().max()) < vel_tol:
                return k
        return max_steps

    def _ik_to(self, arm: str, p_target: torch.Tensor, tol: float | None = None, stall_stop: bool = False) -> float:
        """Newton steps of damped least squares, each evaluated on the SETTLED arm.

        Integrating IK on the measured state while the arm still lags its command makes it
        overshoot (measured in scripts/diag_xtrainer_ik.py: 4-5 cm for a 2 cm key), so every
        update waits for the arm to settle before the error is measured again.
        """
        i = self.ids[arm]
        aj = i["arm"]
        q_pref = self.robot.data.default_joint_pos[0, aj]
        q_target = self._target_quat(arm)
        err_p = float("inf")
        tol_m = self.tol_m if tol is None else tol
        errs = []
        for it in range(self.max_iters):
            self._settle(aj)
            jac = self.robot.root_physx_view.get_jacobians()[0]
            Jw = jac[i["wrist"] - self.jac_off, 3:6, aj]
            Jp = torch.zeros(3, len(aj), device=self.dev)
            for key in ("f1", "f2"):
                b = i[key]
                r = self._finger_tip_w(arm, key) - self.robot.data.body_link_pos_w[0, b]
                rx = torch.tensor([[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]], device=self.dev)
                Jp += 0.5 * (jac[b - self.jac_off, :3, aj] - rx @ jac[b - self.jac_off, 3:6, aj])
            e_p = p_target - self._tip(arm)
            err_p = float(torch.linalg.norm(e_p))
            if self.orient == "hold":
                q_cur = self.robot.data.body_link_quat_w[0, i["wrist"]]
                e_r = axis_angle_from_quat(quat_mul(q_target[None], quat_conjugate(q_cur)[None]))[0]
                err_r = float(torch.linalg.norm(e_r))
            else:
                e_r, err_r = None, 0.0
            if self.debug is not None:
                lag = float(torch.linalg.norm(self.q_cmd[aj] - self.robot.data.joint_pos[0, aj]))
                self.debug.append({"it": it, "err_p": err_p, "err_r": err_r, "lag": lag})
            if err_p < tol_m and err_r < 0.05:
                break
            errs.append(err_p)
            # the fingertips stopped getting closer: under a held part's load the soft arm settles a few mm short
            # (close enough, within the 1.2 cm a move is judged by), or, lowering, it presses on a surface
            if len(errs) >= 3 and errs[-3] - errs[-1] < 0.001 and (stall_stop or err_p < 0.012):
                break
            e_p = e_p * min(1.0, 0.03 / max(err_p, 1e-9))
            if self.orient == "hold":
                Jr = Jw
                w = 0.35
                Jm = torch.cat([Jp, w * Jr], 0)
                e = torch.cat([e_p, w * e_r * min(1.0, 0.4 / max(err_r, 1e-9))])
                lam = 0.05
                dq = Jm.T @ torch.linalg.solve(Jm @ Jm.T + lam ** 2 * torch.eye(6, device=self.dev), e)
            else:
                lam = 0.06
                Jpinv = Jp.T @ torch.linalg.solve(Jp @ Jp.T + lam ** 2 * torch.eye(3, device=self.dev), torch.eye(3, device=self.dev))
                q_cur_a = self.robot.data.joint_pos[0, aj]
                dq = Jpinv @ e_p + 0.03 * ((torch.eye(6, device=self.dev) - Jpinv @ Jp) @ (q_pref - q_cur_a))
            dq = dq.clamp(-0.15, 0.15)
            self.q_cmd[aj] = torch.maximum(torch.minimum(self.q_cmd[aj] + dq, self.q_hi[aj]), self.q_lo[aj])
        self._settle(aj)
        return float(torch.linalg.norm(p_target - self._tip(arm)))

    def _set_grip(self, arm: str, close: bool, steps: int = 45) -> None:
        g = self.ids[arm]["grip"]
        c = 0.04 if close else 0.0
        self.q_cmd[g[0]], self.q_cmd[g[1]] = -c, c
        self._quiet_step(steps)

    def _nearest_part(self, arm: str) -> tuple[str | None, float]:
        """The part whose surface is closest to the fingertips, and that distance."""
        best, bd = None, float("inf")
        for n in self.parts:
            d = self._part_dist(arm, n)
            if d < bd:
                best, bd = n, d
        return best, bd

    HOLD_DIST = 0.03  # a held part's surface stays within 3 cm of the fingertip midpoint

    def height_cm(self, arm: str) -> float:
        """Fingertip height above the table, without rendering (actions.py reads it inside skills)."""
        return (float(self._tip(arm)[2]) - self.table_z) * 100

    def _move(self, arm: str, a: dict) -> dict:
        """MOVE: dx cm toward the image right, dy toward the image top, dz up, as one straight IK motion
        through the same waypoints as goto. Clamped at the table (like f) and at the top (like r); a long
        sideways move that ends or starts below the low-travel height is refused, like a low goto."""
        dx, dy, dz = (float(a.get(k, 0.0) or 0.0) / 100 for k in ("dx", "dy", "dz"))
        start = self.target[arm].clone()
        goal = start.clone()
        (rx, ry), (ux, uy) = self.key_dirs["d"], self.key_dirs["w"]
        goal[0] += dx * rx + dy * ux
        goal[1] += dx * ry + dy * uy
        goal[2] += dz
        floor = self.grasp_z + 0.003 if self.holding[arm] else self.floor_z
        note = ""
        if float(goal[2]) < floor:
            goal[2], note = floor, " (stopped at the table)"
        if float(goal[2]) > self.table_z + 0.40:
            goal[2], note = self.table_z + 0.40, " (at its highest point)"
        side = float(torch.linalg.norm(goal[:2] - start[:2]))
        low = min(float(start[2]), float(goal[2])) - self.table_z
        if side > LOW_TRAVEL_MAX_M and low < LOW_TRAVEL_M:
            return {"ok": False, "msg": f"blocked: a {side * 100:.0f} cm sideways move this low ({low * 100:.0f} cm) "
                                        f"would sweep the table; raise first"}
        dist = float(torch.linalg.norm(goal - start))
        if dist > 1e-4:
            n = max(1, math.ceil(dist / GOTO_WAYPOINT_M))
            for k in range(1, n + 1):
                down = float(goal[2]) < float(start[2]) - 1e-4
                wp = start + (goal - start) * (k / n)
                err = self._ik_to(arm, wp, tol=None if k == n else WAYPOINT_TOL_M, stall_stop=down)
                self._waypoint_frame(k, n)
                if err <= (0.012 if k == n else 2 * WAYPOINT_TOL_M):
                    continue
                if down and float(self._tip(arm)[2]) > float(wp[2]) + 0.005:
                    # lowering met something (a box floor, a tower): stop there, it is not an error
                    self.target[arm] = self._tip(arm).clone()
                    self._dirty = True
                    slip = self._check_slip(arm)
                    if slip:
                        return slip
                    return {"ok": True, "msg": f"{arm} gripper stopped on contact at height {self.height_cm(arm):.0f} cm", "contact": True}
                self.target[arm] = self._tip(arm).clone()
                self._dirty = True
                moved = float(torch.linalg.norm(self.target[arm] - start))
                return {"ok": False, "msg": f"blocked: could not reach (stopped after {moved * 100:.0f} of {dist * 100:.0f} cm)"}
            self.target[arm] = goal
            self._dirty = True
            slip = self._check_slip(arm)
            if slip:
                return slip
        return {"ok": True, "msg": f"{arm} gripper moved {dist * 100:.0f} cm, height {self.height_cm(arm):.0f} cm{note}"}

    def apply(self, token: str, arm: str, args: dict | None = None) -> dict:
        if token == "MOVE":
            return self._move(arm, args or {})
        if token == "HOME":
            q0 = self.q_cmd.clone()
            qh = self.robot.data.default_joint_pos[0]
            for k in range(1, 41):
                a = k / 40
                for side in ("left", "right"):
                    aj = self.ids[side]["arm"]
                    self.q_cmd[aj] = (1 - a) * q0[aj] + a * qh[aj]
                self._quiet_step(1)
            self._quiet_step(10)
            for side in ("left", "right"):
                self.yaw[side] = 0.0
                self.target[side] = self._tip(side).clone()
            self._dirty = True
            return {"ok": True, "msg": "both arms homed"}
        if token in ("ROTATE_CW", "ROTATE_CCW"):
            if self.orient != "hold":
                return {"ok": False, "msg": "rotation needs orient=hold"}
            self.yaw[arm] += math.radians(YAW_STEP_DEG) * (-1 if token == "ROTATE_CW" else 1)
            self._ik_to(arm, self.target[arm])
            self._dirty = True
            return {"ok": True, "msg": f"{arm} gripper rotated"}
        if token == "GRASP":
            if self.closed[arm]:
                return {"ok": True, "msg": "gripper already closed"}
            self._set_grip(arm, True)
            g = self.ids[arm]["grip"]
            q = self.robot.data.joint_pos[0]
            fully = abs(float(q[g[0]])) > 0.036 and abs(float(q[g[1]])) > 0.036
            part, d = self._nearest_part(arm)
            edge_only = False
            if part is not None and self.parts_mode in ("cubes", "hi"):
                # like a contact sensor: a cube pinched off-centre (only an edge or corner) slips out
                # on lifting, so report it and reopen instead of claiming a grasp
                ax = self._closing_axis(arm)[:2]
                dxy = (self._center(part) - self._tip(arm))[:2]
                # a ball pinched off its centre line squeezes out sideways: stricter than a cube
                edge_only = float(torch.linalg.norm(dxy - (dxy @ ax) * ax)) > (0.010 if part == "ball" else 0.015)
            # "halt": the rest of the batch (lift, carry, release) assumed this grasp worked
            if edge_only and not fully:
                self._set_grip(arm, False)
                self._dirty = True
                return {"ok": True, "halt": True, "msg": "grasp caught only an edge (part not between the fingers); gripper reopened"}
            if fully or part is None or d > self.HOLD_DIST:
                self._set_grip(arm, False)
                self._dirty = True
                return {"ok": True, "halt": True, "msg": "grasp caught nothing; gripper reopened"}
            self.closed[arm], self.holding[arm] = True, True
            self._dirty = True
            return {"ok": True, "msg": "grasped a part"}
        if token == "RELEASE":
            if not self.closed[arm]:
                return {"ok": True, "msg": "gripper already open"}
            if self.parts_mode == "hi" and self.holding[arm]:
                # set the cube down without shoving its neighbours: open the fingers just off the
                # cube, back up to travel height, then open fully (10 cm across; rows are 7.5 cm apart)
                g = self.ids[arm]["grip"]
                a = max(0.0, abs(float(self.robot.data.joint_pos[0, g[0]])) - 0.008)
                self.q_cmd[g[0]], self.q_cmd[g[1]] = -a, a
                self._quiet_step(40)
                up = self.target[arm].clone()
                # travel height (the next goto may go anywhere), or 3 cm up when releasing on a tall stack
                up[2] = max(float(up[2]) + 0.03, self.table_z + LOW_TRAVEL_M + 0.005)
                self._ik_to(arm, up)
                self.target[arm] = up
                self._set_grip(arm, False, steps=40)
                self.closed[arm], self.holding[arm] = False, False
                self._dirty = True
                return {"ok": True, "msg": f"cube set down; gripper opened and backed up to {(float(up[2]) - self.table_z) * 100:.0f} cm"}
            self._set_grip(arm, False, steps=80)
            self.closed[arm], self.holding[arm] = False, False
            self._dirty = True
            return {"ok": True, "msg": "gripper opened"}
        dirs = {"MV_FWD": "w", "MV_BACK": "s", "MV_LEFT": "a", "MV_RIGHT": "d"}
        delta = torch.zeros(3, device=self.dev)
        if token in dirs:
            dx, dy = self.key_dirs[dirs[token]]
            delta[0], delta[1] = dx * STEP_M, dy * STEP_M
        elif token == "MV_UP":
            delta[2] = STEP_M
        elif token == "MV_DOWN":
            delta[2] = -STEP_M
        else:
            return {"ok": False, "msg": f"unsupported token {token}"}
        tgt = self.target[arm] + delta
        # at the table / at the top a further f / r is a harmless no-op, not a refusal, so
        # "f*10 g" works from any height instead of stopping the batch before the grasp.
        # Holding a part, the floor is where the part touches the table (not pressed into it).
        floor = self.grasp_z + 0.003 if self.holding[arm] else self.floor_z
        if float(tgt[2]) < floor - 1e-6:
            if float(self._tip(arm)[2]) <= floor + 0.012:
                return {"ok": True, "msg": f"{arm} gripper at the table"}
            tgt[2] = floor
        if float(tgt[2]) > self.table_z + 0.40:
            return {"ok": True, "msg": f"{arm} gripper at its highest point"}
        err = self._ik_to(arm, tgt)
        if err > 0.012:
            self.target[arm] = self._tip(arm).clone()
            self._dirty = True
            return {"ok": False, "msg": f"blocked: could not reach (off by {err * 100:.1f} cm)"}
        self.target[arm] = tgt
        self._dirty = True
        slip = self._check_slip(arm)
        if slip:
            return slip
        return {"ok": True, "msg": f"{arm} gripper at height {(float(self._tip(arm)[2]) - self.table_z) * 100:.0f} cm"}

    # -- observation -------------------------------------------------------------------
    def _tower_height(self) -> tuple[int, list]:
        """Cubes standing on each other: the tallest column of cubes on contiguous levels from the table.
        Returns (height, the column's cube names from the bottom)."""
        s = self.cube_size
        pos = {n: self.env.scene[n].data.root_pos_w[0] - self.origin for n in self.parts if n != "ball"}
        level = {}
        for n, p in pos.items():
            lv = (float(p[2]) - self.table_z - s / 2) / s
            if abs(lv - round(lv)) < 0.3:
                level[n] = round(lv)
        best = []
        for base in [n for n, lv in level.items() if lv == 0]:
            col = [base]
            while True:
                nxt = [n for n, lv in level.items() if lv == len(col)
                       and float(torch.linalg.norm(pos[n][:2] - pos[col[-1]][:2])) < 0.6 * s]
                if not nxt:
                    break
                col.append(nxt[0])
            if len(col) > len(best):
                best = col
        return len(best), best

    def progress(self) -> dict:
        if self.tower_n:
            h, _ = self._tower_height()
            ok = h >= self.tower_n and not any(self.holding.values())
            return {"tower": h, "tower_goal": self.tower_n, "total": len(self.parts), "success": ok,
                    "chips": [["Tower height", f"{h} / {self.tower_n} cubes"]]}
        if self.goal == "spell":
            st = self._spell_status()
            return {**st, "total": len(self.parts), "chips": [["Letter H", st["H"]], ["Letter i", st["i"]]]}
        if self.parts_mode == "hi":
            filled, _ = self._hi_cells_status()
            k = sum(filled)
            return {"cells_filled": k, "cells_total": len(filled), "total": len(self.parts), "success": k == len(filled)}
        where = {n: self._in_box(n) for n in self.parts}
        ok = all(where[n] == "blue" for n in self.good) and all(where[n] == "red" for n in self.bad)
        return {
            "in_blue_box": sum(1 for v in where.values() if v == "blue"),
            "in_red_box": sum(1 for v in where.values() if v == "red"),
            "total": len(self.parts), "success": ok,
        }

    def arm_status(self) -> dict:
        out = {}
        for a in ("left", "right"):
            t = self._tip(a)
            out[a] = {
                "ee": [round(float(v), 4) for v in t],
                "z_cm": round((float(t[2]) - self.table_z) * 100, 1),
                "gripper": "CLOSED" if self.closed[a] else "OPEN",
                "holding": bool(self.holding[a]),
            }
        return out

    def observe(self) -> dict:
        if self._dirty or self._last_obs is None:  # render once per key batch, not per key
            self._render()
            self._dirty = False
        pol = self._last_obs["policy"]
        tips = torch.stack([self._tip("left"), self._tip("right")])
        ground = tips.clone()
        ground[:, 2] = self.table_z + DOT_HEIGHT_M  # the table point straight below the fingertips
        uv = self._project(torch.cat([tips, ground]))
        arms = self.arm_status()

        def _pt(p):
            return [None, None] if np.isnan(p).any() else [float(p[0]), float(p[1])]

        markers = [
            {"arm": a, "uv": _pt(uv[k]), "ground_uv": _pt(uv[k + 2]), "z_cm": arms[a]["z_cm"], "closed": self.closed[a]}
            for k, a in enumerate(("left", "right"))
        ]
        out = {
            "top": _u8(pol["top"]),
            "wrist": {"left": _u8(pol["left_wrist"]), "right": _u8(pol["right_wrist"])},
            "markers": markers, "arms": arms, "progress": self.progress(),
        }
        if self.goal == "spell":  # the shape to build, drawn in the right panel (not where or how big)
            out["sketch"] = list(HI_PATTERN)
        if self.parts_mode == "hi" and not self.hi_free:
            filled, _ = self._hi_cells_status()
            h = self.cube_size / 2 + 0.006
            out["targets"] = []
            for k, (_, _, x, y, shape) in enumerate(self.hi_cells):
                if shape == "ball":  # a circle for the dot of the i
                    ring = [[x + h * math.cos(a * math.pi / 12), y + h * math.sin(a * math.pi / 12)] for a in range(24)]
                else:
                    ring = [[x - h, y - h], [x + h, y - h], [x + h, y + h], [x - h, y + h]]
                P = torch.tensor([[cx, cy, self.table_z + 0.002] for cx, cy in ring], device=self.dev)
                out["targets"].append({"poly": self._project(P).tolist(), "filled": bool(filled[k]), "shape": shape})
        return out

    def privileged(self) -> dict:
        bases = {a: (self.robot.data.body_link_pos_w[0, self.ids[a]["base"]] - self.origin)[:2].tolist() for a in ("left", "right")}
        boxes = {c: {"center": self._box_center(c)[:2].tolist(), "half": [float(self.xr[1]), float(self.yr[1])]} for c in BOX_OF}
        held = {}
        for a in ("left", "right"):
            if self.holding[a]:
                part, d = self._nearest_part(a)
                if part is not None and d < self.HOLD_DIST + 0.01:
                    held[part] = a
        parts = []
        for k, n in enumerate(self.parts):
            c = self._center(n)
            grasp = {}
            for a in ("left", "right"):
                xy, z = self._rim_grasp(a, n)
                grasp[a] = {"xy": xy, "z": z, "panel": self.panel_xy(xy)}
            parts.append({
                "id": k, "name": n, "kind": self.kind[n], "xy": [round(float(c[0]), 4), round(float(c[1]), 4)],
                "z": round(float(c[2]), 4), "grasp_z": round(self.grasp_z, 4), "grasp": grasp,
                "panel": self.panel_xy(c), "held_by": held.get(n), "in_box": self._in_box(n),
            })
        for b in boxes.values():
            b["panel"] = self.panel_xy(b["center"])
        box_arm = {}
        for c, b in boxes.items():
            dl = math.dist(bases["left"], b["center"])
            dr = math.dist(bases["right"], b["center"])
            box_arm[c] = "left" if dl <= dr else "right"
        extra = {}
        if self.parts_mode == "hi":
            filled, on = self._hi_cells_status()
            extra["targets"] = [{"id": k, "cell": [c, r], "xy": [round(x, 4), round(y, 4)], "panel": self.panel_xy([x, y]),
                                 "filled": bool(filled[k]), "arm": "left" if c < HI_LEFT_COLS else "right", "shape": shape}
                                for k, (c, r, x, y, shape) in enumerate(self.hi_cells)]
            for p in parts:
                p["on_cell"] = on.get(p["name"])
                p["shape"] = self._shape(p["name"])
        return extra | {
            "step_m": STEP_M, "grasp_z": self.grasp_z, "carry_z": self.carry_z, "table_z": self.table_z,
            "floor_z": self.floor_z, "low_travel_z": self.table_z + LOW_TRAVEL_M,
            "key_world_dirs": self.key_dirs, "bases": bases, "boxes": boxes, "box_arm": box_arm,
            "target_box": {"clean": "blue", "dirty": "red"}, "parts": parts,
            "home_tip": {a: [round(float(v), 4) for v in self.home_tip[a]] for a in ("left", "right")},
        }

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:
            pass
