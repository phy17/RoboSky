# RoboSky Bridge Protocol (RBP/1)

[English](PROTOCOL.md) · [简体中文](PROTOCOL_CN.md)

RBP/1 connects any robot or simulator to a RoboSky cell. A robot that serves six JSON-over-HTTP
endpoints can be operated by every RoboSky agent (GPT, Qwen, Gemini, local VLMs, the scripted
oracle, a human in the browser). The agent, the cell and its safety rules do not change.

```
 agent  --(screen + keys, /api/*)-->  cell  --(RBP/1, /rbp/*)-->  bridge  -->  your simulator / robot
 (any VLM)                            screen, keys, pointer,       move, grasp,
                                      E-STOP, takeover, video      take pictures
```

The **cell** does everything that is the same for every robot:
- it draws the screen and its rulers;
- it parses keys and `goto(x,y)`, and runs a key batch that stops on a surprise;
- it handles E-STOP, human takeover, logs and recording.

The **bridge** only does what is specific to one robot: move by an action unit, open and close
the gripper, and return camera pictures plus a little state.

## Quick start

```bash
python3 scripts/run_bridge.py --port 8790                   # the zero-GPU sorting sim as a bridge (reference)
python3 scripts/check_bridge.py http://127.0.0.1:8790       # conformance check: PASS / WARN / FAIL
python3 scripts/run_cell.py --bridge http://127.0.0.1:8790  # the cell: screen at http://127.0.0.1:8780/view
node scripts/screen_agent.js --cell http://127.0.0.1:8780 --provider openai --model gpt-6.1-terra --fast
```

These robots already have a bridge:

| Robot | How to start its bridge | Arms | Pointer |
| --- | --- | :---: | :---: |
| Zero-GPU sorting sim | `python3 scripts/run_bridge.py` | 2 | yes |
| Isaac Lab X-Trainer (Task 1, Hi scene) | `backend/xtrainer_cell_server.py --bridge ...` (via `scripts/run_xtrainer_cell.sh`, `EXTRA=--bridge`) | 2 | yes |

## Write a bridge for your robot

In Python, implement a backend class and let `BridgeServer` serve it. Any other language can serve the six
endpoints below directly.

```python
from robosky.cell.bridge import BridgeServer, serve_bridge

class MyRobot:
    arm_names = ("arm",)                      # or ("left", "right")
    task = "Put the cube in the bowl (TOP camera)."

    def observe(self):                        # images: HxWx3 uint8 arrays or PIL images
        return {"top": top_camera_rgb(), "wrist": {"arm": wrist_camera_rgb()},
                "markers": [{"arm": "arm", "uv": project_to_top_image(tcp()), "z_cm": tcp_height_cm(), "closed": closed()}],
                "arms": {"arm": {"gripper": "CLOSED" if closed() else "OPEN", "holding": holding(), "z_cm": tcp_height_cm()}},
                "progress": {"success": task_done()}}

    def apply(self, unit, arm):               # MV_FWD ... MV_DOWN: 2 cm in top-image directions; GRASP, RELEASE, HOME
        ...
        return {"ok": True, "msg": "gripper at 12 cm"}

    def goto(self, arm, x, y):                # optional: (x, y) in 0..1000 on the top image -> a table point
        ...
        return {"ok": True, "msg": "moved 18 cm"}

    def reset(self, seed): ...
    def hold(self): ...                       # E-STOP: stop now

br = BridgeServer(MyRobot())
serve_bridge(br, "127.0.0.1", 8790)
br.run_forever()                              # every robot call runs on this thread
```

Then run `python3 scripts/check_bridge.py http://127.0.0.1:8790`. `python/robosky/cell/sorting_sim.py` and
`python/robosky/cell/xtrainer_isaac.py` are two complete backends to read.

## Conventions

- **Arms.** A robot has one or two arms. Each arm has a name, such as `["arm"]` or `["left", "right"]`.
  Key `1` selects the first arm and key `2` the second.
- **Top camera.** There is one main camera that looks down at the workspace, and the screen shows it.
  All move directions are defined in this camera's image, so an agent never needs world axes:

  | Unit | Key | Meaning (the bridge maps it to its own frame) |
  | --- | :---: | --- |
  | `MV_FWD` / `MV_BACK` | `w` / `s` | move the active gripper 2 cm toward the top / bottom of the top-camera image, parallel to the table |
  | `MV_LEFT` / `MV_RIGHT` | `a` / `d` | 2 cm toward the left / right of the top-camera image |
  | `MV_UP` / `MV_DOWN` | `r` / `f` | 2 cm away from / toward the table (refuse below the safe grasp height) |
  | `ROTATE_CCW` / `ROTATE_CW` | `q` / `e` | rotate the gripper 15 degrees about the vertical (optional) |
  | `GRASP` / `RELEASE` | `g` / `o` | close / open the gripper (idempotent) |
  | `HOME` | `h` | move the arm(s) to the home pose (optional) |

  Required units: the six moves, `GRASP` and `RELEASE`. Keep 2 cm and 15 degrees, because the
  agents' prompts say so. A bridge lists the units it supports in `info.units`. The cell refuses
  any other key before it reaches the robot.
- **Pointer (optional, strongly recommended).** `goto(x, y)` moves the active gripper so that the point on the table
  under it lands on point (x, y) of the top-camera image. x and y run 0..1000 across the image, left to right and
  top to bottom, and the gripper keeps its height. This is what lets a model do a whole pick or place
  in one reply. To map a pixel to the table, use the camera intrinsics plus the table height or depth.
- **Calls are synchronous.** `act` and `goto` return after the motion has settled, and the cell renders the
  next frame right after. For a slow robot, settle and return; do not queue the command.
- **Actions beyond the keys.** Agents can also write parameterised motions, view changes and skills
  (`move(dx,dy,dz)`, `rotate(yaw,pitch,roll)`, `pick(x,y)`, `place(x,y)`, `pour(x,y,deg)`, `turn(x,y,deg)` ...),
  and choose freely between them and the keys. A bridge needs nothing extra for most of them: the cell **builds**
  them from the basic units above (a `pick` becomes goto + lower + `GRASP` + lift) and stops at the first surprise.
  A robot that can do an action better itself lists its unit (see [Actions](#actions-with-arguments-optional)).
- **Results.** `act` and `goto` return `{"ok": bool, "msg": str, "halt": bool?}`.
  - `ok: false` refuses the key. Examples: an unreachable target, at the table already, an unknown unit.
    The cell shows `msg` to the agent and stops the batch.
  - `halt: true` marks a surprise while `ok` stays `true`. Examples: the gripper closed on nothing, or a
    held part slipped out. The keys planned after it are not pressed.
  - Write `msg` for the model, for example `"holding the red block"` or `"gripper closed on nothing"`.

## Endpoints

All bodies are JSON (`Content-Type: application/json`). Images are base64 JPEG (or PNG) objects:
`{"jpeg": "<base64>", "w": 640, "h": 480}` (`w`/`h` optional).

### `GET /rbp/info`

```json
{
  "protocol": "robosky-bridge/1",
  "name": "my_robot",
  "arms": ["arm"],
  "pointer": true,
  "units": ["MV_FWD", "MV_BACK", "MV_LEFT", "MV_RIGHT", "MV_UP", "MV_DOWN", "GRASP", "RELEASE", "HOME"],
  "task": "Put the cube in the bowl (TOP camera).",
  "howto": "",
  "howto_examples": [],
  "privileged": false,
  "cameras": ["front"]
}
```

- **`task`**: the default task line on the screen. The cell's own `--task` overrides it.
- **`howto`** and **`howto_examples`**: optional task-specific hints and `[situation, keys]` examples, added to the agent's prompt.
- **`cameras`** (optional): names of extra cameras besides the top and wrist ones. `observe` then returns their images
  under `cameras`, and the agent can show one with `look(name)`.

### `GET /rbp/observe`

```json
{
  "top": {"jpeg": "..."},
  "wrist": {"arm": {"jpeg": "..."}},
  "markers": [{"arm": "arm", "uv": [212.0, 318.5], "ground_uv": [214.0, 330.0], "z_cm": 12.0, "closed": false}],
  "arms": {"arm": {"z_cm": 12.0, "gripper": "OPEN", "holding": false}},
  "progress": {"success": false, "chips": [["Cubes in bowl", "0 / 1"]]},
  "targets": [{"poly": [[100, 100], [140, 100], [140, 140], [100, 140]], "filled": false, "shape": "cube"}]
}
```

| Field | Required | Meaning |
| --- | :---: | --- |
| `top` | yes | the top-camera image (any size; the screen scales it to 800 x 600 and adds rulers) |
| `wrist` | recommended | one image per arm from the wrist camera (shown for the active arm) |
| `markers` | recommended | per arm: `uv` = the gripper in top-image pixels, `ground_uv` = the table point straight below it (the goto dot), `z_cm` = height above the table, `closed` |
| `arms` | yes | per arm: `gripper` (`"OPEN"` / `"CLOSED"`), `holding` (bool), `z_cm`; extra fields are logged |
| `progress` | yes | `success` (bool) ends the episode as solved. Optional `chips`: up to two `[label, value]` readouts drawn on the screen. Other fields are logged |
| `targets` | no | spots to fill, outlined on the top image (`poly` in top-image pixels, `filled`, `shape`) |
| `cameras` | no | `{"front": {"jpeg": ...}}`: one image per name in `info.cameras` |

### `POST /rbp/act`

The body is `{"unit": "MV_FWD", "arm": "arm"}` and the reply is a RESULT. An unknown unit or arm returns `ok: false`, not an HTTP error.
A unit with arguments adds `args`: `{"unit": "MOVE", "arm": "arm", "args": {"dx": 0, "dy": 3, "dz": -4}}`.

### `POST /rbp/goto`

The body is `{"arm": "arm", "x": 412, "y": 233}` and the reply is a RESULT. This endpoint is only called when `info.pointer` is true.

### `POST /rbp/reset`

The body is `{"seed": 3}` and the reply is `{"ok": true}`. It starts a new episode. With the same seed, the episode should start from the same layout.

### `POST /rbp/hold`

The body is `{}` and the reply is `{"ok": true}`. This is the E-STOP: stop all motion now and hold the current pose. The cell then refuses motion keys until a human presses resume.

### `GET /rbp/privileged` (optional)

This returns ground truth (object poses and the like) for scripted oracles, scoring and logs. It is only called
when `info.privileged` is true, and it is never shown to an agent. Its shape is up to the robot; RoboSky's oracles
expect the sorting-sim and X-Trainer shapes.

## Actions with arguments (optional)

The agent's action catalog is [`python/robosky/cell/actions.json`](../python/robosky/cell/actions.json); the cell serves
the menu for the connected robot at `/api/keys` and builds the agent's prompt from it. For each action the cell picks
one of three ways:

| How | When | Example |
| --- | --- | --- |
| **native** | the robot lists the action's unit in `info.units` | a LIBERO bridge does `MOVE` with its own controller, in one motion |
| **built** | otherwise, from the basic units | `move(0,6,0)` = `MV_FWD` x3; `pick(x,y)` = goto + `MV_DOWN` until the table + `GRASP` + `MV_UP` |
| **not offered** | `turn`, `wipe`, `push_to`, `handover` and `wait` need the robot's own unit | the action is left out of the menu |

Units with arguments (positions `x`, `y` are top-image ruler units 0..1000 like `goto`; distances and heights are cm;
angles are degrees; directions are top-image directions like the keys):

| Unit | `args` | Meaning |
| --- | --- | --- |
| `MOVE` | `dx, dy, dz` | move the gripper by (dx right, dy toward the top of the image, dz up) in one motion |
| `ROTATE` | `yaw, pitch, roll` | turn the gripper by these angles (yaw about the vertical, + = counter-clockwise from above) |
| `MOVE_TOOL` | `d` | move along the fingers' direction, d > 0 forward (push, insert), d < 0 back (pull out) |
| `GRIP` | `w` | set the finger opening to w cm (0 = close) |
| `WAIT` | `s` | let s seconds pass without moving (time only passes on the robot's side) |
| `PICK` / `PLACE` | `x, y` (+ `h` for `PLACE`) | the whole pick / place routine |
| `PRESS` | `x, y` | press a button or switch |
| `PULL_OPEN` | `x, y, h, dx, dy` | grasp the handle at (x, y), h cm high, pull it by (dx, dy), let go |
| `POUR` | `x, y, deg` | tilt the held container above (x, y) by deg (roll), then back |
| `INSERT` | `x, y, d` | align above the hole at (x, y) and push in d cm |
| `TURN` | `x, y, deg` | grasp the knob or lid at (x, y) and twist it by deg |
| `WIPE` / `PUSH_TO` | `x1, y1, x2, y2` | wipe along a line / push an object from one point to another |
| `HANDOVER` | none | pass the held object to the other arm |

A native unit answers with a RESULT like any other; `halt: true` (a missed grasp in `PICK`, say) stops the batch.
`scripts/check_bridge.py` lists the native units it found and checks that unlisted ones are refused; it does not
press them, since they can move the robot a lot.

## Errors, threads, security

- **Errors.** Return HTTP 200 with a RESULT for anything the agent did. Use 4xx or 5xx only for malformed requests or a bridge
  that is broken. The cell waits up to 300 s per call.
- **Threads.** The bridge may be called from several HTTP threads. Serialize the calls if your simulator needs one thread:
  `BridgeServer` runs every backend call on the thread that calls `run_forever()`, which Isaac Sim needs.
- **Security.** The protocol is unauthenticated, like the cell. Bind to `127.0.0.1` and reach a remote robot through an SSH
  tunnel (`ssh -L 8790:127.0.0.1:8790 robot-host`). On a real robot, also keep a hardware E-stop; `/rbp/hold`
  is a software stop.

## Versioning

`protocol` is `robosky-bridge/1`. Within version 1, fields are only added, never renamed or removed. Bridges and
cells must ignore fields they do not know. A breaking change will be `robosky-bridge/2`, and the cell refuses a
bridge whose protocol name differs.

## Python helpers

- `robosky.cell.bridge.BridgeServer(backend)` and `serve_bridge()` expose any Python object with
  `observe() / apply(unit, arm) / reset(seed)`, plus optional `goto(arm, x, y) / hold() / privileged()` and an
  `arm_names` attribute. A backend with native units lists them in `units` and takes `apply(unit, arm, args)`;
  `camera_names` lists extra cameras (images in `observe()["cameras"]`). The same interface is used in-process by `SortingSim` and `XTrainerIsaacBackend`.
- `robosky.cell.bridge.RemoteBackend(url)` is the cell side; `scripts/run_cell.py --bridge URL` uses it.
- `scripts/check_bridge.py URL` is the conformance check: it presses every required unit on the first arm,
  tries the pointer, E-STOP and malformed requests, and reports the round-trip time of each call.
