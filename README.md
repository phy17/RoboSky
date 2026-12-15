# RoboSky

**Let a vision-language model operate a robot the way [Opensky](https://github.com/saadkamal/opensky) operates a desktop: by watching a screen and pressing keys.**

[English](README.md) · [简体中文](README_CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Node.js >=20](https://img.shields.io/badge/Node.js-%3E%3D20-339933.svg)](package.json)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](python/)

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
    AG -- "keys, at most 8 per turn" --> KEYS
    SCR -- "mirror" --> VIEW["/view in any browser<br/>watch, take over, E-STOP"]
```

## Live demos (`GPT-6.1 Terra`, zero-shot screen-only control)

A general multimodal model (`gpt-6.1-terra`) receives only the rendered cell screenshot and replies with key batches—no robot fine-tuning, no privileged coordinates.

### 1. Isaac Lab X-Trainer (PhysX physics, 2/2 cubes sorted — 15 turns, 84 keys, 0 errors)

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

## Status

| Part | State |
| --- | --- |
| Cell server, key protocol, screen, viewer, E-stop and human takeover | working, unit-tested |
| Zero-GPU Task 1 sorting sim (3 clean + 3 dirty parts, blue and red box, two arms) | working; **6/6** with `gpt-6.1-terra` and 5/5 seeds with oracle |
| Screen agent: HTTP screen (default) and its own Chrome screen via DevTools (no npm deps) | working, tested end to end with oracle and live `gpt-6.1-terra` |
| Model providers: OpenAI, DashScope (Qwen), OpenRouter, Gemini, OpenAI-compatible local server | tested live with OpenAI (`gpt-6.1-terra` & `gpt-realtime-2.1`) and unit-tested with mocks |
| Isaac Lab X-Trainer cell (`backend/xtrainer_cell_server.py`) | working on 2-cube sort (**2/2** with `gpt-6.1-terra` & oracle, CPU physics + single-GPU render); irregular 6-part rim grasping & dual-arm handoff in progress |
| Real-time audio/video streaming (`scripts/bench_realtime.js`) | benchmarked on `gpt-realtime-2.1`; full streaming session on roadmap |
| Support-aware retry middleware (`src/stream-session.js`, `python/robosky/probe.py`) | unit-tested here; full X-Trainer & LIBERO evaluations in paper in preparation |

## Quick start (no GPU)

```bash
git clone https://github.com/phy17/RoboSky.git && cd RoboSky
pip install numpy pillow scipy          # Node >= 20 needs no packages

npm run test:py && npm test             # 20 Python + 14 Node tests, includes a full oracle run

python3 scripts/run_cell.py --port 8780 # the cell: http://127.0.0.1:8780/view to watch
```

In a second terminal, let something operate it:

```bash
# scripted oracle (reads privileged state, not pixels) - checks the whole key path
node scripts/screen_agent.js --cell http://127.0.0.1:8780 --policy oracle

# Qwen through Alibaba Cloud Model Studio, looking at the screen
DASHSCOPE_API_KEY=... node scripts/screen_agent.js --provider dashscope --model qwen3-vl-plus

# a local model served by vLLM / Ollama / LM Studio, watching its own headless Chrome screen
node scripts/screen_agent.js --provider local --api-url http://127.0.0.1:8000/v1/chat/completions \
     --model <served-model-name> --screen chrome          # --screen chrome-window to see it
```

Each run writes `runs/<time>_<policy>/trace.jsonl` (per turn: capture, model and press latency,
keys, the model's one-line reasoning, the cell's result) and `summary.json`; `--save-frames` also
keeps every screenshot the model saw.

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
| `g` | grasp (an empty grasp reopens) | `o` | open |
| `h` | both arms home | | |

**HTTP.** `GET /api/screen.jpg`, `POST /api/step {"keys": "w*3 a g"}`, `GET /api/state`, `POST /api/estop`,
`/agent` (the agent's own page), `/view` (watchers; `?control=1` to take over). The server binds to
127.0.0.1 and has no authentication: reach a remote cell through an SSH tunnel.

**Safety.** A batch is validated before any key runs; E-STOP refuses every key until Resume; a key
from a human viewer gives the human control for 3 s and the agent's keys are refused meanwhile;
every agent turn carries an epoch token, so a model reply that arrives after an operator stop is dropped.

## The agent loop

Per turn: capture the screen, make **one** model call with the screenshot and a short text history,
validate the keys, press them, read the result. From Opensky: thinking switched off where the
provider allows it, small JSON replies, at most 8 keys per batch, a fresh screenshot after every
batch, cancellation by epoch. Added for robots: the "screen did not change" and oscillation warnings
fed back to the model, a stop after repeated refusals, and a "done" claim is checked against the cell.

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
python/robosky/cell/      keys.py, sorting_sim.py, screen.py, server.py, pages.py, xtrainer_isaac.py
python/robosky/           probe.py, rgb_perception.py, sweep_planner.py (support-aware retry tools)
src/                      screen-agent.js, cell-screens.js, cell-keys.js, vlm-client.js, oracle-policy.js
                          stream-session.js, safety-guard.js, robot-*.js, support-probe-client.js
backend/                  xtrainer_cell_server.py (Isaac Lab), mock_robot_server.py (2x2 retry mock)
scripts/                  run_cell.py, screen_agent.js, run_xtrainer_cell.sh, make_video.py, bench_realtime.js, diag_xtrainer_*.py, demo_cli.js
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

## License

[MIT](LICENSE)
