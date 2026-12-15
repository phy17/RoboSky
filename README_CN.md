# RoboSky

**面向机器人的开源实时流式多模态大模型 Harness：将 Skydive / Opensky 式高速流式大脑接入冻结 VLA、零失败支撑探针与解析接触原语。**

[English](README.md) · [简体中文](README_CN.md)

---

## 为什么做 RoboSky？

**OpenAI Skydive**（实时音视频流桌面操控）、**Opensky**（开源流式桌面智能体）、**Skydive + Sharpa General S0** 以及 **Harness VLA**（将冻结 VLA 封装为可重试基元）共同指向了具身智能的新范式：

> **上层用高速通用多模态大模型做实时流式大脑（1–4 Hz），底层把冻结 VLA 与解析运动原语封装成可靠执行基元（20–100+ Hz）。**

但现实是：**99% 的实验室和工业产线没有昂贵的千像素触觉灵巧手（如 Sharpa S0）**。当把通用流式大模型（如本地 **Qwen4-35B-A3B**、**DeepSeek-V4.1-Flash**、**GPT-6.1 Terra** 或 **Gemini Live**）直接架在普通夹爪和**冻结 VLA（`π0 / π0.5`）**之上时，会立刻遇到三大硬伤：

1. **通用大模型看不出底层冻结 VLA 的训练分布支撑边界**：抓偏后零件滑出示范区 150–450 mm，在通用视觉大模型眼里“依然好好在桌上”，于是不断重调 `vla_act()` 陷入 0% 成功率的死循环。
2. **主流不确定性/熵指标在模式坍缩下会失效甚至反转**：冻结 VLA 离开支撑集后常坍缩为静止，动作块熵和采样方差反而变小，导致 FIPER 与单步归一化分歧失效。
3. **物理恢复并非总能成功**：真实接触场景中约 40%+ 的框外失败落在底座/箱缝死区根本推不回，盲目重试会白烧大量时间。

**RoboSky 正是为了填补这一空缺**：它将 Skydive / Opensky 的低延迟流式控制与毫秒级中断架构移植到机器人上，并为上层大模型装上经过严格实证的**零失败支撑感知中间件（`Pre-Probe → 零真值 RGB 接触扫推 → Re-Probe 死区止损`）**。

---

## 核心设计亮点

1. **复刻 Opensky / Skydive 的低延迟流式执行外壳**：
   - **本地快捷直通（`src/robot-commands.js`）**：`home`、`probe`、`abort / 急停`、`sweep` 等确定性指令 0 模型调用、0 延迟直通；
   - **统一 `[0..1000]` 归一化顶视像素坐标系**：跨不同多模态模型保持一致，由后端固定单应性矩阵 $H$ 精确映射至物理桌面坐标；
   - **动作批处理（最多 6 步）+ 强制关闭长思考（`enable_thinking: false`）**：兼容本地 `Qwen4-35B-A3B` / `Qwen3-VL`（vLLM / Ollama / MLX）及云端 `DeepSeek-V4.1-Flash`、`GPT-6.1 Terra`、`Gemini Live`；
   - **基于 `epoch` 版本号的物理急停与人机抢占守卫（`src/safety-guard.js`）**：人工接管或触发急停后立即递增 `epoch` 丢弃所有在途迟到指令，并做工作空间越界硬拦截。
2. **2×2 统一支持感知重试框架（`src/support-probe-client.js`）**：
   - 仅用正常示范自动标定零失败探针（0 额外采样、0 试错步）：
     $$\text{OOD}(o) = \big(d_{\text{VLM}}(o) > q_{95}^{\text{ref}}\big) \;\lor\; \big(m_1(o) < q_{05}^{\text{ref}}\big) \;\lor\; \big(m_1(o) > q_{95}^{\text{ref}}\big)$$
   - 四格闭环：支撑内且变化 → 直接 `vla_act`；支撑内未变化（局部粘滞）→ `nudge` 后重试；支撑外可达 → 零真值 RGB 定向 `sweep` + **Re-Probe**；支撑外不可达/扫后仍 OOD 死区 → 立刻 `abort` 交由人工。
3. **解耦后端驱动桥（`src/robot-bridge.js` & `backend/`）**：
   - 同一套 HTTP/JSON-RPC 接口无缝切换 **零 GPU 本地 Mock 仿真器**、**Isaac Lab X-Trainer + 冻结 `π0.5`** 及 **真实机械臂**。

---

## 核心实证数据（Isaac Lab X-Trainer 3 任务 + LIBERO 40 任务 2,200 回合）

- **零失败探针追平 5-fold 监督上界**：在 3 个独立 `π0.5` 检查点上，`VLM cos_knn` 达 `0.927 / 0.862 / 0.915` All-3-Fail AUC（`0.971–0.986` OOB AUC），追平使用失败标签的监督上界（`0.923 / 0.857 / 0.914`），且仅需 **10 条正常示范（30 帧）** 即达 `0.905 / 0.986`；显著击败轨迹级 **STAC-MMD**（`0.676`, DeLong `p=5.95e-6`）和 **FIPER-style**（`0.648`, `p=1.05e-8`）。
- **零真值纯顶视 RGB 接触闭环**：在线中位定位误差仅 **`6.5 mm`**，扫后 Re-Probe `still-OOB AUC = 0.963`，端到端成功率 **`37.5%`**（vs Blind 1R `25.7%`, `p=2.49e-3`），平均耗时 **`8.79 s`**（比 Blind 2R 省时 **62.6%**），在真实人工介入代价 $30\text{ s} < C < 300\text{ s}$ 区间总期望成本全局最低。
- **预冻结哈希真留出多任务泛化**：`task3`（三试管插架，原地重试 `0.0%` vs 复位 `19.4%`）部署同位姿标定检出率 `94.0%`、正常误报率 `3.0%`（AUC `0.989`）；`task2`（多物体收集+盖盖，原地重试 `0.0%` vs 复位 `42.2%`）正常误报率 `0.0%`（AUC `0.982`），直接省时 `49.4%`。
- **跨平台/跨架构（LIBERO 2,200 回合）**：在纯视觉 VLM 前缀的 `π0` 上，双侧运动承诺达 `0.706` AUC，省步 **51.7%** 同时保留 **77.4%** 救回。

---

## 快速体验（无需 GPU，10 秒跑通全套测试）

```bash
git clone https://github.com/phy17/RoboSky.git
cd RoboSky

# 运行完整单元测试 + 本地 Mock 机械臂 2x2 闭环联调
npm test

# 运行支撑逃逸自动恢复演示（Pre-Probe -> Sweep -> Re-Probe -> VLA Success）
node scripts/demo_cli.js --backend mock --scenario support_escape

# 运行底座死区止损演示（Pre-Probe -> Sweep -> Re-Probe 拦截 -> 0 冗余重试直接止损）
node scripts/demo_cli.js --backend mock --scenario deadzone_trap
```

### 接入本地 `Qwen4-35B-A3B` 或云端大模型 API

```bash
node scripts/demo_cli.js \
  --backend mock \
  --scenario support_escape \
  --provider openai_compat \
  --api-url http://127.0.0.1:8000/v1/chat/completions \
  --model Qwen4-35B-A3B
```

---

## 致谢与协议

架构设计受 **OpenAI Skydive**、开源桌面智能体 **[Opensky](https://github.com/saadkamal/opensky)**（MIT 协议）以及 **[Harness VLA](https://github.com/RLinf/RPent)** 启发。本项目采用 **MIT 协议**开源。
