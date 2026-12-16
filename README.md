# RoboSky

**Let a vision-language model operate a robot the way [Opensky](https://github.com/saadkamal/opensky) operates a desktop: by watching a screen and pressing keys.**

[English](README.md) · [简体中文](README_CN.md)

[![CI](https://github.com/phy17/RoboSky/actions/workflows/ci.yml/badge.svg)](https://github.com/phy17/RoboSky/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Node.js >=20](https://img.shields.io/badge/Node.js-%3E%3D20-339933.svg)](package.json)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](python/)

[![gpt-6.1-terra spells "Hi" with two X-Trainer arms in Isaac Lab from a shape sketch, with no marks on the table, and decides by itself when it is done](demo/isaac_spell_Hi_sketch_selfjudged_gpt61terra_preview.webp)](demo/isaac_spell_Hi_sketch_selfjudged_gpt61terra_x4_1080p.mp4)

**`gpt-6.1-terra` spells "Hi" with the two X-Trainer arms in Isaac Lab from a shape sketch only**: no marks on the
table, no progress and no "done" on the screen. The model chose where and how big, handed the cubes its right arm
could not reach to the left arm through the middle of the table, and said "done" by itself after 14 replies
(494 s, shown at 4x); the cell's hidden check agreed. This is 1 of 3 runs with the sketch (table below).
[1080p MP4 (128 s, 11 MB)](demo/isaac_spell_Hi_sketch_selfjudged_gpt61terra_x4_1080p.mp4) · [tower knocked over halfway, rebuilt (47 s, 3 MB)](demo/isaac_tower3_knocked_gpt61terra_x2_1080p.mp4)

OpenAI's Skydive and its open-source counterpart Opensky showed that a general multimodal model can
drive a computer in real time if the loop is short: look at the screen, decide, press, look again.
RoboSky applies that loop to robot arms. The robot is exposed as a **cell**: a rendered screen
(cameras, gripper markers, status) and a keyboard in which **one key is one action unit**
(`w/a/s/d` move 2 cm, `r/f` up/down, `g` grasp, `o` open, `1/2` choose the arm). Any vision-language
model that can read a screenshot and reply with keys can then operate the robot, with no
robot-specific training. The key vocabulary follows [Show-Harness](https://github.com/showlab/Show-Harness)
(semantic action units for VLM agents); the agent loop follows Opensky.

```mermaid
flowchart LR
    subgraph cell["Cell server (Python, on the GPU machine)"]
      SIM["Backend: Isaac Lab X-Trainer Task 1<br/>or zero-GPU sorting sim"] --> SCR["Cell screen 1280x720<br/>top cam + wrist cam + status"]
      KEYS["Keys -> action units<br/>IK, gripper, safety"] --> SIM
    end
    SCR -- "screenshot" --> AG["Screen agent (Node)<br/>Qwen / GPT / Gemini / local VLM"]
    AG -- "keys + goto(x,y), up to 32 per turn" --> KEYS
    SCR -- "mirror" --> VIEW["/view in any browser<br/>watch, take over, E-STOP"]
```

## Live demos (`GPT-6.1 Terra`, zero-shot screen-only control)

A general multimodal model (`gpt-6.1-terra`) receives only the rendered cell screenshot and replies with key batches—no robot fine-tuning, no privileged coordinates.

### Hi from a sketch, no marks: the model decides when it is done (the video at the top)

`--goal spell --hide_progress` on the Hi scene: nothing is drawn on the table, and the screen shows no progress and
no "Task done". The right panel shows a **SKETCH** of the word (each square one cube, the dot the ball): the shape,
not where or how big. The how-to gives facts about the robot: where each arm can set a part down (measured on a
grid of points), what the homed arms hide, that two touching parts cannot be grasped again, and to keep the
sketch's proportions. With `--self-judge` the model's own `done` ends the run. The cell's check (each letter fitted
on its own, anywhere, at 0.8–2.2x the sketch; the i right of the H; bottoms level) is never shown to the model and
only logged, after every turn, for evaluation.

| Run | Added to what the model gets | Result (cell's hidden check) | Replies | Wall time | What happened |
| --- | --- | --- | :---: | :---: | --- |
| 1 | task line, no sketch | said done, **wrong** | 19 | 574 s | a big H, but the i's dot sat on its stem; built where the homed arms hide it |
| 2 | what the homed arms hide | stalled | 10 | 290 s | kept placing cubes where neither arm reaches |
| 3 | sketch, reach of each arm | turn limit (30) | 30 | 788 s | H and i were there after 11 replies; a cube under an arm's dot looked missing, the fix pressed two cubes together and they could not be grasped again |
| 4 | hidden dots, touching parts | said done, **wrong** (H 5/7, i 2/3) | 12 | 311 s | the H's legs too far apart, its bar not in the middle |
| **5** (video) | keep the proportions, plan all 10 points | **said done, right** (H 7/7, i 3/3) | 14 | 494 s | the right arm handed 3 cubes to the left arm through the middle of the table; "done" came right when the check passed |

The how-to grew after every failure, so run 5 is the first run of the final setup, not a success rate.

```bash
EXTRA="--parts_mode hi --goal spell --hide_progress" bash scripts/run_xtrainer_cell.sh <gpu> 8780 0
node scripts/screen_agent.js --cell http://127.0.0.1:8780 --provider openai --model gpt-6.1-terra --fast --self-judge
```

### Tower of 3, knocked over halfway

`--goal tower3` on the same scene: stack 3 of the cubes. When the tower was 2 high, a script pushed its top cube off
(`POST /api/perturb`, 11 cm sideways, turned 35°); the model was not told. It found the cube on the table, picked it
up and finished the tower: 3 replies, one `stack(...)` each, 82.8 s while rendering a 1080p frame at every waypoint
(38.9 s in a first take that rendered fewer frames). Both takes succeeded. Here the screen still shows the
"Tower height" chip, so the model could also read the drop there.
[1080p MP4 at 2x (47 s, 3 MB)](demo/isaac_tower3_knocked_gpt61terra_x2_1080p.mp4)

```bash
EXTRA="--parts_mode hi --goal tower3" bash scripts/run_xtrainer_cell.sh <gpu> 8780 0
# once the tower is 2 high:
curl -X POST -d '{"part": "auto", "dx": 11, "dy": -2, "yaw": 35}' http://127.0.0.1:8780/api/perturb
```

### Hi on marks: two arms spell "Hi"

A scene made for this demo (`--parts_mode hi`): white marks on the table spell "Hi", 9 squares plus a circle for
the dot of the i. Nine orange cubes and one ball lie beside them, each on the side of the arm that can reach its
mark. The model gets the screen, the task line and a short how-to, nothing else.

| Scene | Policy | Result | Turns / keys | Wall time | Note |
| --- | --- | :---: | :---: | :---: | --- |
| "Hi", 9 cubes + ball (the video) | `gpt-6.1-terra --fast`, pointer | **10 / 10** | 13 / 331 | 163.5 s | median model call 2.9 s; the ball took 4 tries (1 missed grasp, 2 slips) |
| "Hi", 9 cubes + ball, first attempt | `gpt-6.1-terra --fast`, pointer | 9 / 10 | 25 (limit) / 527 | 285.1 s | a cube went onto the wrong square of the H and the fix-up bumped a neighbor; since then the columns are 7 cm apart and the marks are see-through with a center cross |
| "HI", 10 cubes | `gpt-6.1-terra --fast`, pointer | **10 / 10** | 12 / 286 | 150.7 s | |
| "Hi", 9 cubes + ball | pointer oracle (privileged state) | **10 / 10** | 10 / 282 | 122.6 s | |
| "HI", 10 cubes | pointer oracle (privileged state) | **10 / 10** | 10 / 282 | 116.4 s | |

About the video: after the model had finished, the two arms were moved aside by hand (two key batches, not part
of the 163.5 s) so the whole word is visible. The 1080p video is the same episode rendered again: physics runs on
the CPU and is deterministic, so `scripts/replay_run.py` replays the recorded key batches on the same seed with
sharper cameras (`--cam_scale 2 --screen_scale 1.5`); all 13 batches gave the same result as in the live run, and
every frame keeps its original time.

```bash
EXTRA="--parts_mode hi" bash scripts/run_xtrainer_cell.sh <gpu> 8780 0    # add --hi_word HI for the 10-cube "HI"
node scripts/screen_agent.js --cell http://127.0.0.1:8780 --provider openai --model gpt-6.1-terra --fast
```

### 0. v0.3 on Isaac Lab X-Trainer: 2 cubes in 2 replies, 26 s (was 82 s)

Left: the v0.2 run below (keys only, 82 s). Right: v0.3, `gpt-6.1-terra --fast` with the `goto` pointer, seed 0,
real time, recorded the same way (the cell renders a frame after every key).

- **Watch**: [side by side, old vs new (85 s, 3.7 MB)](demo/isaac_task1_v3_old_vs_new_side_by_side.mp4) · [v0.3 alone, 1x realtime (28 s, 1.8 MB)](demo/isaac_task1_v3_gpt61terra_seed0_realtime.mp4)

### 1. Isaac Lab X-Trainer, v0.2 (PhysX physics, 2/2 cubes sorted — 15 turns, 84 keys, 0 errors; one run, resumed once, see the note below)

![RoboSky Isaac Lab GPT-6.1 Terra Demo](demo/isaac_task1_cubes_gpt61terra_preview.gif)

- **Watch full HD MP4**: [2x speed (42 s, 2.4 MB)](demo/isaac_task1_cubes_gpt61terra_x2.mp4) · [1x realtime (82 s, 3.3 MB)](demo/isaac_task1_cubes_gpt61terra_realtime.mp4) · [Scripted Oracle baseline (2x)](demo/isaac_task1_cubes_keys_x2.mp4)

### 2. Zero-GPU Sorting Simulator (6/6 parts sorted — 50 turns, 300 keys, 122 s)

![RoboSky Zero-GPU Sim GPT-6.1 Terra Demo](demo/task1_sim_gpt61terra_preview.gif)

- **Watch full HD MP4**: [4x speed (0.9 MB)](demo/task1_sim_gpt61terra_x4.mp4)

### Verified runs

| Environment & task | Policy | Result | Turns / keys | Model latency (median) | Notes |
| --- | --- | :---: | :---: | :---: | --- |
| Isaac Lab X-Trainer (2 cubes, PhysX CPU + GPU render) | `openai:gpt-6.1-terra` | **2 / 2** | 15 / 84 | 2.73 s | 0 missed grasps, 0 refusals, 31.4k prompt tokens (19.5k cached) |
| Isaac Lab X-Trainer (2 cubes, PhysX CPU + GPU render) | `oracle` (privileged state) | **2 / 2** | 29 / 105 | — | 43.2 s wall time; verifies key-to-IK execution chain |
| Zero-GPU Task 1 sorting sim (3 clean + 3 dirty parts) | `openai:gpt-6.1-terra` | **6 / 6** | 50 / 300 | 2.32 s | 122.2 s wall time, 0 parse errors |
| Latency probe (`scripts/bench_realtime.js`) | `gpt-realtime-2.1` vs `gpt-6.1-terra` | — | 5 single-frame trials | 1.4 s vs 2.2 s | Realtime cuts latency ~35% but misses visual alignment (0/4 vs 5/5 correct direction) |

**Note on the Isaac Lab run.** The 2/2 row is one episode in two pieces: the agent ran 9 turns (48 keys, black
cube into the red box), its process then ended without a summary, and a second agent process resumed from that
exact cell state for 6 more turns (36 keys, white cube into the blue box) — traces `isaac_cubes_gpt61terra_v2` and
`isaac_cubes_gpt61terra_v2_cont`. The one uninterrupted Isaac attempt before it (`isaac_cubes_gpt61terra`, older
prompt) used up its 80-turn limit with 1/2 cubes sorted. Both runs used the keys-only action space; the v0.3
pointer results on Isaac are in the next section.

## Fast loop: point, pick and place in one reply (v0.3)

A turn costs one model call (about 2.3 s with `gpt-6.1-terra`), so the fastest way to finish a task is fewer
turns. With 2 cm keys a model needs 8+ turns per part (50 turns for 6 parts above): it travels in steps and checks
the screen after each batch. v0.3 adds the cell's **mouse**:

- **`goto(x,y)`** puts the active gripper's dot on point (x, y) of the top camera, which now carries **rulers and a
  faint grid, 0–1000 on both axes** (the status chips also show each arm's dot in those units). A whole pick is one
  reply, `2 goto(612,548) f*10 g r*9`, and so is pick + place: `... r*9 goto(868,452) o`. Clicking the top camera in
  `/agent` (the `--screen chrome` agent clicks with real CDP mouse events) or in `/view?control=1` does the same.
- **Long batches stay safe**: a batch stops right after a surprise (a refused action, or a grasp that caught
  nothing), and E-STOP or a human key now cut in **between** the keys of a running batch instead of after it.
  `f` at the table and `r` at the top are no-ops, so `f*10 g` works from any height. The batch cap is 32.
- **One round trip per turn**: the step reply carries the new frame and the success flag.
- **`--fast`**: the model replies keys-first and is streamed; the keys are pressed as soon as the `"keys"` string
  is complete, while the model is still writing its narration.

Measured on the zero-GPU sim with the scripted oracle (privileged state, no model; 10 seeds; `scripts/bench_sim.js`).
These numbers are the action space's floor, not a model result:

| Policy (oracle) | Success | Mean turns for 6 parts |
| --- | :---: | :---: |
| keys only, phase by phase | 10 / 10 | 57.1 |
| `goto`, exact pointing | 10 / 10 | **6.0** |
| `goto`, pointing noise σ = 10 units (≈ 1.3 cm) | 10 / 10 | 6.7 |
| `goto`, σ = 20 (≈ 2.6 cm) | 10 / 10 | 10.2 |
| `goto`, σ = 30 (≈ 3.8 cm) | 9 / 10 | 19.3 |
| `goto`, σ = 40 (≈ 5.1 cm) | 5 / 10 | 32 |

**Live, `gpt-6.1-terra`** (zero-GPU sim, screen only, `scripts/bench_sim.js`, 2026-12-15):

| Setup | Seeds | Success | Turns | Wall time | Model call p50 | Turn start → first key p50 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| v0.2: keys only (old task text, `runs/sim_gpt61terra_seed3`) | 3 | 6 / 6 | 50 | 122.2 s | 2.32 s | — |
| v0.3 code, keys only (`--no-pointer`, new task text) | 3 | 6 / 6 | 44 | 122.9 s | 2.66 s | 2.67 s |
| v0.3: pointer + `--fast` | 0–4 | **5 / 5** (all 6/6) | **6** each | **18.5 s** mean (17.8–19.4) | 2.9–3.3 s | 2.4–2.6 s |
| v0.3: pointer + `--fast`, 640 px screenshots | 0–2 | 3 / 3 | 6–8 | 20.4 s mean | 2.7–3.1 s | 2.2–2.3 s |
| v0.3: pointer + `--fast`, `gpt-5.4-mini` | 0–4 | 0 / 5 | 25 (limit) | 37 s | 1.45 s | 1.2 s |

Every successful pointer run sorted one part per reply: hover over a part, read it on the wrist camera, then
`f*10 g r*9 goto(box) o goto(next part)`. Two things it took to get there, both in this release: the sim's task
line now says that the grey hole every part has is not a stain (the first live pointer run, without it, called a
clean part dirty from the small top-camera view and never recovered), and the prompt tells the model to judge a
part from the wrist camera. A smaller model is twice as fast per call but did not finish any episode, and smaller
screenshots save 0.2 s a turn but cost extra turns, so the defaults stay `gpt-6.1-terra` at 960 px. What is left
per turn is the model call itself (about 2.5 s to the first key).

**Live, `gpt-6.1-terra`, Isaac Lab X-Trainer Task 1 with 2 cubes** (PhysX on CPU, camera rendering on one GPU; the
cell runs on the GPU machine, the agent on a laptop through an SSH tunnel; screen only; pointer + `--fast`):

| Seed | Result | Turns | Wall time | Model / robot time | Note |
| :---: | :---: | :---: | :---: | :---: | --- |
| 0 | **2 / 2** | 2 | 18.8 s | 7.2 s / 11.6 s | |
| 1 | **2 / 2** | 4 | 37.7 s | 12.8 s / 23.3 s | |
| 2 | **2 / 2** | 2 | 19.8 s | 5.7 s / 13.2 s | |
| 3 | **2 / 2** | 3 | 36.0 s | 8.6 s / 27.1 s | |
| 4 | 0 / 2 | 15 (limit) | 114.6 s | 42.1 s / 76.3 s | grasps registered, then the cube slipped out while carrying; the agent repeated the same pick 6 times |
| 0, recorded | **2 / 2** | 2 | 26.7 s | 6.9 s / 20.2 s | the video above |
| 4, recorded | **2 / 2** | 2 | 32.0 s | 6.0 s / 25.7 s | rerun after adding the slip stop; no slip happened in this run, so that stop is not yet exercised |

The pointer oracle (privileged state) sorts the 2 cubes in 2 turns, 22.6 s. On Isaac the robot's own motion
(IK settling after every 2 cm step) is now the larger share of a turn. After seed 4, the Isaac cell also stops a
batch when a held part is lost during a move ("the part slipped out of the gripper") and reopens the gripper.

**Not working yet: the six original Nova (bowl-shaped) parts.** With `--parts_mode nova` even the pointer oracle,
which knows every part's pose, sorted 0 / 6 in 16 turns (seed 5): rim grasps came back empty again and again,
parts tipped over, a released part did not land in the box, and some descents near the boxes hit the IK reach limit.
The scene itself is fragile too: in 5 of 7 seeds tried (0, 2, 3, 4, 6) the reset threw a part off the table or under
it, and the cell estimates the table height from the lowest part, which a fallen part corrupts. Both are open.

```bash
echo "OPENAI_API_KEY=..." > .env                     # git-ignored; read by the scripts
node scripts/bench_sim.js --provider openai --model gpt-6.1-terra --seeds 0-4 --fast         # pointer + streaming
node scripts/bench_sim.js --provider openai --model gpt-6.1-terra --seeds 3 --no-pointer     # keys only, for comparison
```

## Status

| Part | State |
| --- | --- |
| Cell server, key protocol, screen, viewer, E-stop and human takeover | working, unit-tested; E-stop / takeover now preempt a running batch |
| Pointer `goto(x,y)` with on-screen rulers, one-reply pick and place, stop on a missed grasp | sim: working; **`gpt-6.1-terra` 5/5 seeds in 6 turns, 18.5 s mean**; also driven through real Chrome clicks; Isaac (2 cubes): **6 / 7 episodes 2/2 in 2–4 turns, 18.8–37.7 s** with `gpt-6.1-terra` (camera unprojection + IK waypoints) |
| `--fast` (keys-first streamed replies, keys pressed before the reply ends) | working with OpenAI; keys start about 0.5 s before the reply ends |
| Actions beyond keys: motions, views, skills (`actions.json`), chosen by the model | Isaac Task 1: **`gpt-6.1-terra` 5/5 seeds in 1 reply** (keys + goto, same session: 3/5, 2 replies), but 23.0 s vs 17.0 s per episode; Hi: 10/10 in 14 replies, 150.8 s |
| Self-judged tasks (`--hide_progress` on the cell, `--self-judge` on the agent; a goal SKETCH on the screen) | Hi from a sketch: the last of 3 runs right and stopped by itself, the 2 before it said done too early or ran out of turns |
| Disturbances (`POST /api/perturb`: push a part, as a person would) | tower of 3, top cube knocked off at height 2: 2/2 rebuilt |
| Action-efficiency metrics (`scripts/action_metrics.py`: simulated time per part, wasted attempts apart) | Isaac Task 1: 22.5 s per part with skills (was 32.2 s), 0 s wasted |
| Zero-GPU Task 1 sorting sim (3 clean + 3 dirty parts, blue and red box, two arms) | working; **6/6** with `gpt-6.1-terra` and 5/5 seeds with oracle |
| Screen agent: HTTP screen (default) and its own Chrome screen via DevTools (no npm deps) | working, tested end to end with oracle and live `gpt-6.1-terra` |
| Model providers: OpenAI, DashScope (Qwen), OpenRouter, Gemini, OpenAI-compatible local server | tested live with OpenAI (`gpt-6.1-terra` & `gpt-realtime-2.1`) and unit-tested with mocks |
| Bridge protocol RBP/1 (`docs/PROTOCOL.md`, `scripts/run_bridge.py`, `scripts/check_bridge.py`) | working with the sorting sim (the oracle through the bridge takes the same 6 turns as in-process); the Isaac X-Trainer bridge mode is not yet run live |
| Isaac Lab X-Trainer cell (`backend/xtrainer_cell_server.py`) | working on 2-cube sort (v0.3: 6/7 live episodes 2/2, CPU physics + single-GPU render); the 6 Nova bowl parts **do not work yet** (oracle 0/6: rim grasps miss, parts tip over; most resets throw a part off the table) |
| Real-time audio/video streaming (`scripts/bench_realtime.js`) | benchmarked on `gpt-realtime-2.1`; full streaming session on roadmap |
| Support-aware retry middleware (`src/stream-session.js`, `python/robosky/probe.py`) | unit-tested here; full X-Trainer & LIBERO evaluations in paper in preparation |

## Quick start (no GPU)

```bash
git clone https://github.com/phy17/RoboSky.git && cd RoboSky
pip install numpy pillow scipy          # Node >= 20 needs no packages

npm run test:py && npm test             # 55 Python + 24 Node tests, includes full oracle runs

python3 scripts/run_cell.py --port 8780 # the cell: http://127.0.0.1:8780/view to watch
```

In a second terminal, let something operate it:

```bash
# scripted oracle (reads privileged state, not pixels) - checks the whole key path
node scripts/screen_agent.js --cell http://127.0.0.1:8780 --policy oracle
node scripts/screen_agent.js --cell http://127.0.0.1:8780 --policy oracle --pointer-oracle   # goto action space

# OpenAI, fast mode (key in the environment or in .env)
node scripts/screen_agent.js --provider openai --model gpt-6.1-terra --fast

# Qwen through Alibaba Cloud Model Studio, looking at the screen
DASHSCOPE_API_KEY=... node scripts/screen_agent.js --provider dashscope --model qwen3-vl-plus

# a local model served by vLLM / Ollama / LM Studio, watching its own headless Chrome screen
node scripts/screen_agent.js --provider local --api-url http://127.0.0.1:8000/v1/chat/completions \
     --model <served-model-name> --screen chrome          # --screen chrome-window to see it
```

Each run writes `runs/<time>_<policy>/trace.jsonl` (per turn: capture, model and press latency,
keys, the model's one-line reasoning, the cell's result) and `summary.json`; `--save-frames` also
keeps every screenshot the model saw.

## Actions: from single keys to whole skills, the model chooses

Besides the keys and `goto`, the model can write **parameterised motions, view changes and skills**, and mix
them freely in one reply. The menu comes from the connected robot, so the model only sees what that robot can do:

| Level | Actions |
| --- | --- |
| keys (fine corrections) | `w a s d r f q e g o h 1 2`, `goto(x,y)` |
| motions | `move(dx,dy,dz)` `rotate(yaw,pitch,roll)` `goto(x,y,h)` `push(d)` `pull(d)` `grip(w)` `wait(s)` |
| views | `look(camera)` `zoom(x,y)` (3x close-up of the top camera, with ruler readings) |
| skills | `pick(x,y)` `place(x,y)` `pick_place` `stack` `press` `pull_open` `pour` `insert` `turn` `wipe` `push_to` `handover` |

- One catalog ([`python/robosky/cell/actions.json`](python/robosky/cell/actions.json)) is shared by the cell
  (Python) and the agent (Node); a test checks that both parse 20 sample batches identically.
- A robot can do an action itself (it lists the unit, e.g. `MOVE` or `PICK`, over the bridge). Otherwise the cell
  **builds** it from the basic keys, e.g. `pick` = goto + lower until the table + grasp + lift. A built skill
  still stops at the first surprise (missed grasp, refused move, E-STOP, human takeover) and says where.
- Actions that need the robot's own controller (`turn`, `wipe`, `push_to`, `handover`, `wait`, and pitch or roll
  in `rotate`) are offered only by robots that implement them.
- `--actions all|motion|keys` sets how much of the menu the model sees (`keys` = the v0.3 prompt, for ablations).

Isaac Lab X-Trainer (PhysX physics), one session, Task 1 (2 cubes) on seeds 0–4, `gpt-6.1-terra --fast`:

| Menu shown to the model | Success | Replies (successful episodes) | Mean wall time (successful) |
| --- | :---: | :---: | :---: |
| keys + `goto` (`--actions keys`) | 3/5 | 2 | 17.0 s |
| everything (`--actions all`) | 5/5 | **1** | 23.0 s |

- With the full menu every episode took **one reply**, e.g. `1 pick_place(457,650,340,430) h 2 pick_place(636,740,600,430)`.
- It is slower per episode: the skill lowers each cube into its box and lifts back, where the key recipe dropped it from
  carrying height. On Isaac the robot, not the model, is the bottleneck (robot 14–27 s vs model about 3.3 s per episode).
- Both failures of the key version are the same two cubes (seeds 1 and 4) slipping out on the lift. A probe showed
  that these grasps are marginal (whether they hold depends on details of the lift motion), so 5/5 vs 3/5 is not
  evidence that skills grasp better.
- Hi scene (9 cubes + a ball): 10/10 in 14 replies, 150.8 s, against 13 replies and 163.5 s with keys earlier the same
  day; the model still placed one part per reply.

**Action efficiency** (`scripts/action_metrics.py`). Wall time on a shared server measures the computer, so the Isaac
backend also counts simulated time and fingertip path, and the agent trace keeps them per unit, also inside skills.
Each part handled is split into reach + grasp (up to a grasp that holds) and carry + place (up to the release);
failed attempts (missed grasps, slips, refused moves) are counted apart as wasted. Task 1, seeds 0–4, simulated
seconds, medians per part:

| | reach + grasp | carry + place | per part | wasted per episode | replies | model time per episode | success |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| skills, before | 6.6 | 24.5 | 32.2 | 10.7 s | 1 | 4.1 s | 5/5 |
| skills, now | 5.2 | 17.9 | **22.5** | **0** | 1 | 3.5 s | 5/5 |
| keys + `goto` | 4.9 | 16.1 | 21.4 | 16.9 s | 5.2 | 14.3 s | 3/5 |

- "Before", `place` lowered the cube into the box until the move was refused (pressing on the box floor). Now a
  lowering stops at contact, and `place(x,y,h)` releases at h cm above a surface, e.g. `place(868,452,10)` drops
  into a bin from 10 cm.
- The IK stops iterating once the arm has stalled within 1.2 cm of its target (lifting while holding: median 1000 → 608 ms).
- Carrying is still the slow part (a loaded `goto` takes about 10 s simulated); a smooth trajectory controller is next.

```bash
python3 scripts/action_metrics.py --group skills='runs/<skills run>_seed*' --group keys='runs/<keys run>_seed*'
```

## Connect any robot: the bridge protocol (RBP/1)

The cell is the same for every robot: screen, rulers, keys, `goto`, batches that stop on a surprise, E-STOP,
human takeover, recording. Only the robot part differs, so it sits behind a small HTTP protocol,
the **RoboSky Bridge Protocol** ([docs/PROTOCOL.md](docs/PROTOCOL.md), [中文](docs/PROTOCOL_CN.md)). A robot
that serves six JSON endpoints can be driven by every agent here, with no change to the agent or the cell:

```
agent --(screen + keys)--> cell --(RBP/1: info, observe, act, goto, reset, hold)--> bridge --> your sim / robot
```

```bash
python3 scripts/run_bridge.py --port 8790                   # the zero-GPU sorting sim as a bridge (reference)
python3 scripts/check_bridge.py http://127.0.0.1:8790       # conformance check (PASS / WARN / FAIL)
python3 scripts/run_cell.py --bridge http://127.0.0.1:8790  # the cell; then run any agent against it
```

- **Bridges so far**: the zero-GPU sorting sim (`scripts/run_bridge.py`) and Isaac Lab X-Trainer
  (`backend/xtrainer_cell_server.py --bridge`). [docs/PROTOCOL.md](docs/PROTOCOL.md) has a skeleton to start a new robot from.
- **Freely named arms**: a bridge can have one or two arms, with any names. Keys `1`/`2` select the
  first/second arm, and a one-arm robot refuses `2`.
- **Its own progress readouts** (`progress.chips`) appear on the screen.
- **No extra turns**: with the bridge in a separate process, the pointer oracle sorts the 6 parts of seed 5 in
  the same 6 turns as in-process (a test). A bridge call takes about 0.5 ms locally.

## The cell

**Screen.** Top camera with a ring per gripper (blue `L`, orange `R`; the label is the fingertip
height). When the camera looks at the table at an angle, a dashed line drops from the ring to a
filled dot: the table point straight below the fingertips, which is what has to sit on a part.
On the right: the active arm's wrist camera and status chips (active arm, steps, gripper
`OPEN/CLOSED + PART`, heights, parts per box, task done). At the bottom: the result of the last keys.

**Keys.** One key, one step, defined in `python/robosky/cell/keys.py` and mirrored in `src/cell-keys.js`:

| key | action | key | action |
| --- | --- | --- | --- |
| `1` / `2` | make the left / right arm active | `r` / `f` | up / down 2 cm |
| `w` `s` `a` `d` | 2 cm toward top / bottom / left / right of the top image | `q` / `e` | rotate 15 degrees |
| `g` | grasp (an empty grasp reopens and stops the batch) | `o` | open |
| `h` | both arms home | `goto(x,y)` | mouse: put the active arm's dot on ruler point (x, y), keeping its height |

`f` at the table and `r` at the top do nothing (they no longer refuse), so `f*10` always ends at the table. A goto
longer than 6 cm is refused while the fingertips are below 8 cm (it would sweep the table). Up to 32 actions per batch.

**HTTP.** `GET /api/screen.jpg`, `POST /api/step {"keys": "2 goto(612,548) f*10 g", "frame": {"w": 960}}` (with
`frame`, the reply carries the new screen as base64 plus `success` and `progress`), `GET /api/state`, `GET /api/keys`
(says whether the cell has the pointer), `POST /api/estop`, `POST /api/perturb {"part": "auto", "dx": 0, "dy": 10, "yaw": 30}`
(push a part as a person would; Isaac backend), `/agent` (the agent's own page), `/view` (watchers;
`?control=1` to take over with keys and clicks). The server binds to 127.0.0.1 and has no authentication: reach a
remote cell through an SSH tunnel.

**Safety.** A batch is validated before any key runs; it stops at the first refused action or missed grasp;
E-STOP refuses every key until Resume and stops a running batch before its next key; a key from a human viewer
gives the human control for 3 s, stops a running agent batch, and the agent's keys are refused meanwhile;
every agent turn carries an epoch token, so a model reply that arrives after an operator stop is dropped.

## The agent loop

Per turn: capture the screen, make **one** model call with the screenshot and a short text history,
validate the keys, press them, read the result. From Opensky: thinking switched off where the
provider allows it, small JSON replies, a fresh screenshot after every batch, cancellation by epoch.
Added for robots: the "screen did not change" and oscillation warnings fed back to the model, a stop
after repeated refusals, and a "done" claim is checked against the cell (with `--self-judge` the model's
"done" ends the run instead, and the cell's check is only logged, after every turn, as `cell_progress`). Added for speed (v0.3): the
pointer and 32-action batches, the frame and success flag in the step reply (no extra capture or state
call), and with `--fast` streamed keys-first replies whose keys are pressed as soon as they are complete
(the trace records `act_ms`, turn start to first key, and `keys_ms`, when the keys were complete).

Where to run it: next to the cell. Measured from our lab Mac to the GPU server, a 150 KB screenshot
costs about 0.36 s and a key batch about 0.12 s per turn, against about 1 to 3 s for the model call.
Run the agent on the GPU machine and only open `/view` remotely.

## Isaac Lab X-Trainer Task 1

`backend/xtrainer_cell_server.py` wraps the leisaac X-Trainer `task1` scene (good parts into the blue
KLT, dirty parts into the red KLT). Move keys run damped-least-squares IK on the PhysX Jacobian of the
fingertip midpoint while holding the wrist orientation; key directions are calibrated from the real top
camera. On a shared machine:

```bash
bash scripts/run_xtrainer_cell.sh <gpu> 8780 <seed>   # refuses to start below 12 GB free on that GPU,
                                                     # single-GPU render and physics, nice 10, pinned cores
node scripts/screen_agent.js --cell http://127.0.0.1:8780 --policy oracle
ssh -L 8780:127.0.0.1:8780 <gpu-host>                # then open http://127.0.0.1:8780/view locally
```

## Repository layout

```text
python/robosky/cell/      keys.py, actions.json + actions.py (motions, views, skills), sorting_sim.py, screen.py, server.py, pages.py, xtrainer_isaac.py, bridge.py (RBP/1)
python/robosky/           probe.py, rgb_perception.py, sweep_planner.py (support-aware retry tools)
src/                      screen-agent.js, cell-screens.js, cell-keys.js, vlm-client.js, oracle-policy.js
                          stream-session.js, safety-guard.js, robot-*.js, support-probe-client.js
backend/                  xtrainer_cell_server.py (Isaac Lab), mock_robot_server.py (2x2 retry mock)
scripts/                  run_cell.py, run_bridge.py, check_bridge.py, screen_agent.js, bench_sim.js, action_metrics.py, run_xtrainer_cell.sh, make_video.py, replay_run.py, bench_realtime.js, diag_xtrainer_*.py, demo_cli.js
docs/                     PROTOCOL.md, PROTOCOL_CN.md (RoboSky Bridge Protocol)
demo/                     recorded Isaac Lab & zero-GPU sorting videos + animated README previews
prompts/                  opensky_cell_operator.md (drive the cell with the Opensky desktop app)
python/tests/, test/      Python and Node tests
```

## Support-aware retry middleware

The earlier part of RoboSky targets frozen VLAs (pi0 / pi0.5) that leave their training support after a
failed grasp. A zero-failure-data probe, calibrated only on normal demonstrations, flags such states:

$$\text{OOD}(o) = \big(d_{\text{VLM}}(o) > q_{95}^{\text{ref}}\big) \lor \big(m_1(o) < q_{05}^{\text{ref}}\big) \lor \big(m_1(o) > q_{95}^{\text{ref}}\big)$$

and a 2x2 rule (inside support? scene changed?) chooses retry, nudge, sweep back with Re-Probe, or abort.
`npm run demo:mock` runs all four cases against a mock robot. The X-Trainer and LIBERO evaluations of
this probe belong to a paper in preparation; their scripts are not in this repository yet.

## Acknowledgements

- [Opensky](https://github.com/saadkamal/opensky) (MIT) for the desktop agent loop RoboSky adapts.
  RoboSky is not affiliated with OpenAI; Skydive is OpenAI's product and only the inspiration here.
- [Show-Harness](https://github.com/showlab/Show-Harness) (Apache-2.0) for semantic action units and the idea
  of driving a robot through a key-operated interface (GUMI). RoboSky reimplements these ideas; it copies no code.
- [Harness VLA](https://github.com/RLinf/RPent) for steering frozen VLAs as retryable primitives.
- The X-Trainer Isaac Lab tasks come from leisaac / X-Trainer.

## Affiliation

Developed at the **Institute of Embodied Intelligence, Anhui University** (安徽大学具身智能研究院).

## License

[MIT](LICENSE)
