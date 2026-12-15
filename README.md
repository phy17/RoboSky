# RoboSky

**An open-source, real-time streaming multimodal LLM harness for robotic manipulation over frozen VLAs, zero-failure support probes, and analytic contact primitives.**

[English](README.md) · [简体中文](README_CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Node.js >=20](https://img.shields.io/badge/Node.js-%3E%3D20-339933.svg)](package.json)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](backend/)

---

## Why RoboSky?

Recent breakthroughs such as **OpenAI Skydive** (real-time audio-visual streaming computer use), **Opensky** (open-source streaming desktop agent), **Skydive + Sharpa General S0**, and **Harness VLA** (*steering frozen VLAs as retryable primitives*) point to a clear paradigm shift in embodied AI:

> **Use fast general-purpose multimodal LLMs as the streaming high-level brain (1–4 Hz), and wrap frozen VLAs + analytic skills as reliable low-level robot primitives (20–100+ Hz).**

However, **99% of labs and industrial cells do not own proprietary high-resolution tactile dexterous hands (e.g., Sharpa S0)**. When you connect a general streaming LLM (such as **Qwen4-35B-A3B**, **DeepSeek-V4.1-Flash**, **GPT-6.1 Terra**, or **Gemini Live**) on top of a standard gripper and a **frozen VLA** (such as $\pi_0$ or $\pi_{0.5}$), it hits an immediate wall:

- **General LLMs are blind to the frozen VLA's training-distribution support boundary.** After a missed grasp pushes a part 150–450 mm away, the scene still looks completely normal to a vision-language model, so a pure vision LLM keeps calling `vla_act()` in a futile 0%-success retry loop.
- **Standard action-uncertainty/entropy detectors break under mode collapse.** When a frozen VLA leaves its support, its output often collapses toward stillness—making action-chunk entropy and spread *decrease* rather than increase (inverting FIPER / single-step spread signals).
- **Physical recovery is not always possible.** In real contact manipulation, ~40%+ of out-of-support failure states land in kinematic/fixture dead-zones where blind retries waste substantial cycle time.

**RoboSky bridges this gap.** It adapts the low-latency streaming agent architecture of Skydive/Opensky to physical robotics and equips the streaming LLM brain with a **zero-failure-data Support-Aware Middleware (`Pre-Probe → RGB Contact Sweep → Re-Probe`)**.

---

## Architecture

```mermaid
flowchart LR
    U["Operator Voice / Text"] --> FP{"Local Fast-Path?<br/>(home / probe / estop)"}
    FP -- "Yes (0 ms model)" --> SG["SafetyGuard<br/>(Epoch Preemption + Bounds + E-Stop)"]
    FP -- "No" --> LLM["Streaming Multimodal Brain (1-4 Hz)<br/>Qwen4-35B-A3B / DeepSeek-Flash / Gemini Live / GPT-6.1"]
    CAM["Top + Wrist Camera Stream<br/>(Frame Dedup, [0..1000] Coords)"] --> LLM
    MEM["Episodic Retry Memory"] <--> LLM
    LLM -- "Batched JSON Robot Tool (1-6 steps)" --> SG
    SG --> BR["RobotBridge (HTTP / JSON-RPC)"]
    BR --> P1["probe_support()<br/>Zero-Failure VLM kNN + Two-Sided m1"]
    BR --> P2["vla_act()<br/>Frozen pi0 / pi0.5 (20-50 Hz)"]
    BR --> P3["sweep() / nudge()<br/>Zero-GT RGB Homography + 3-DOF IK"]
    BR --> P4["abort()<br/>Dead-Zone Escalation"]
    P1 -- "2x2 Support Verdict" --> LLM
```

### The Unified 2×2 Support-Aware Retry Framework

Every post-failure decision reduces to two observable questions:

| Q1: Inside VLA Support? (`probe_support`) | Q2: Scene Changed? (Displacement Gate) | Failure Regime | RoboSky Action |
| :--- | :--- | :--- | :--- |
| **Yes (In-Support)** | **Changed** | Near-completion timeout / transient slip | `vla_act` (Direct retry) |
| **Yes (In-Support)** | **Unchanged** | Local-sticky failure (few-mm shift) | `nudge` → `vla_act` |
| **No (Out-of-Support)** | **Reachable** | Support escape (150–450 mm shift) | Directed RGB `sweep` → **Re-Probe** → `vla_act` or `abort` |
| **No (Out-of-Support)** | **Unreachable / Jammed** | Base/fixture dead-zone or contact thrashing | `abort` immediately to human |

Zero-failure-data bimodal support probe (calibrated strictly on normal demonstrations with conformal finite-sample quantiles):

$$\text{OOD}(o) = \big(d_{\text{VLM}}(o) > q_{95}^{\text{ref}}\big) \;\lor\; \big(m_1(o) < q_{05}^{\text{ref}}\big) \;\lor\; \big(m_1(o) > q_{95}^{\text{ref}}\big)$$

- **Zero extra sampling**: $d_{\text{VLM}}$ (cosine kNN on PaliGemma prefix hidden states) and $m_1$ (single-pass action-chunk path length) require **1 forward pass and 0 physical trial steps**.
- **Two-sided motor commitment**: captures both **action freeze / mode collapse** ($m_1 < q_{05}$) and **contact thrashing / jamming** ($m_1 > q_{95}$).

---

## Verified Empirical Highlights (Simulation Benchmarks)

All underlying probe, zero-GT perception, contact recovery, and held-out generalization modules powering RoboSky have been rigorously benchmarked across **Isaac Lab (X-Trainer 3 industrial tasks)** and **MuJoCo (LIBERO 40 tasks, 2,200 episodes)** across two VLA families ($\pi_0$ and $\pi_{0.5}$):

- **Zero-Failure Probe Matches 5-Fold Supervised Upper Bound**: Across 3 independent $\pi_{0.5}$ checkpoints (`10k / 20k / 30k`), zero-failure `VLM cos_knn` achieves `0.927 / 0.862 / 0.915` All-3-Fail AUC (`0.971–0.986` Out-of-Box AUC)—matching a 5-fold supervised classifier trained *with* failure labels (`0.923 / 0.857 / 0.914`) while needing as few as **10 normal demonstrations (30 frames)** (`0.905 / 0.986`).
- **Significantly Outperforms Trajectory-Level Uncertainty Baselines**: Beats authentic multi-bandwidth **STAC-MMD** (`0.676`, DeLong `p = 5.95e-6`), **FIPER-style RND + action-chunk entropy** (`0.648`, DeLong `p = 1.05e-8`), and single-step normalized spread (`0.608`, `p = 1.13e-6`).
- **End-to-End Zero-GT Top-View RGB Contact Loop**: Calibrating a static median background + homography from 44 normal frames yields **`6.5 mm` median localization error** on unseen failure states, **`0.963` Re-Probe still-OOB AUC**, **`37.5%` closed-loop rescue** (vs `25.7%` Blind 1R, McNemar `p = 2.49e-3`), and **`8.79 s` mean recovery time** (**`-62.6%`** vs Blind 2R `23.49 s`), achieving lowest expected total cost $\mathbb{E}[\text{Cost}(C)] = \mathbb{E}[T_{\text{rec}}] + (1 - \text{Succ}) \cdot C$ across realistic human intervention costs ($30\text{ s} < C < 300\text{ s}$).
- **True Held-Out Multi-Task Generalization (SHA-256 Frozen Spec)**: Frozen prior to checkpoint evaluation, transferred zero-tuning to **X-Trainer Task 3** (test-tube rack insertion: `0.0%` blind retry vs `19.4%` reset; `94.0%` OOD detection at `3.0%` normal FPR, `0.989` AUC with deployment-pose reference) and **Task 2** (multi-object gathering + lid placement: `0.0%` blind retry vs `42.2%` reset; `0.0%` normal FPR, `0.982` AUC, `-49.4%` retry time).
- **Cross-Platform / Cross-Architecture (LIBERO, 2,200 Episodes)**: On $\pi_0$ (vision-only VLM prefix where VLM distance degrades to `0.513`), two-sided motor commitment achieves `0.706` All-3-Fail AUC (DeLong `p = 8.4e-7` vs single-step spread), cutting wasted retry steps by **51.7%** while retaining **77.4%** of rescues.

---

## Quick Start (Zero-GPU Local Verification)

RoboSky ships with a zero-dependency mock robot cell covering all 4 regimes of the 2×2 framework (`in_support_changed`, `in_support_sticky`, `support_escape`, `deadzone_trap`), plus full automated tests.

```bash
git clone https://github.com/phy17/RoboSky.git
cd RoboSky

# Run full unit + end-to-end closed-loop tests (Node.js >= 20, Python 3)
npm test

# Run an end-to-end support-escape recovery episode locally
node scripts/demo_cli.js --backend mock --scenario support_escape

# Test dead-zone trap detection (Re-Probe aborts with 0 wasted VLA retries)
node scripts/demo_cli.js --backend mock --scenario deadzone_trap
```

### Connecting a Streaming Multimodal LLM (Local `Qwen4-35B-A3B` / `DeepSeek-Flash` / `GPT-6.1 Terra`)

Any OpenAI-compatible vision-language endpoint (e.g., local **vLLM / Ollama / MLX** serving `Qwen4-35B-A3B` or `Qwen3-VL`, or cloud **DeepSeek-V4.1-Flash** / **GPT-6.1 Terra**) plugs directly into `RoboSkySession`:

```bash
node scripts/demo_cli.js \
  --backend mock \
  --scenario support_escape \
  --provider openai_compat \
  --api-url http://127.0.0.1:8000/v1/chat/completions \
  --model Qwen4-35B-A3B
```

---

## Repository Structure

```text
RoboSky/
├── src/
│   ├── robot-commands.js       # Unified [0..1000] robot primitive schema + local fast-path parser
│   ├── stream-session.js       # Skydive/Opensky-style streaming orchestrator + episodic memory
│   ├── safety-guard.js         # Epoch-based barge-in preemption, workspace bounds, hard E-Stop
│   ├── support-probe-client.js # Zero-failure 2x2 support probe interpreter & E[Cost(C)] model
│   └── robot-bridge.js         # Unified HTTP/JSON-RPC robot driver (mock / Isaac Lab / real arm)
├── backend/
│   ├── mock_robot_server.py    # Zero-GPU 2x2 tabletop simulator exposing live SVG frames & /execute
│   └── xtrainer_bridge_server.py # Isaac Lab X-Trainer + frozen pi0.5 + RGB homography adapter
├── scripts/
│   └── demo_cli.js             # End-to-end CLI runner
└── test/
    └── robosky.test.js         # Automated unit & closed-loop integration tests
```

---

## Roadmap

- [x] Core streaming robot harness, `[0..1000]` primitive schema, epoch-based E-Stop & safety guard
- [x] Zero-failure 2×2 support probe engine (`Pre-Probe → Sweep → Re-Probe`) & human-cost model
- [x] Zero-GPU local mock backend + full end-to-end CI test suite
- [ ] Full Isaac Lab X-Trainer live camera streamer & real-time WebSocket operator overlay UI
- [ ] Direct Gemini Live / OpenAI Realtime bidirectional audio-video streaming adapters for physical cells
- [ ] Real-robot induced-OOD evaluation protocol & benchmark release

---

## Acknowledgments & Related Work

- Inspired by **OpenAI Skydive** and the MIT-licensed open-source desktop agent **[Opensky](https://github.com/saadkamal/opensky)** (`saadkamal/opensky`).
- Builds conceptually alongside **[Harness VLA](https://github.com/RLinf/RPent)** (steering frozen VLAs via memory-guided agents) and zero-failure runtime monitoring literature (**Sentinel/STAC**, **FAIL-Detect**, **FIPER**, **SAFE**, **VLA-FAIL**).

## License

Released under the [MIT License](LICENSE).
