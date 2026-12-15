# RoboSky

**让视觉语言大模型像 [Opensky](https://github.com/saadkamal/opensky) 操作电脑一样操作机器人：看屏幕、按键盘。**

[English](README.md) · [简体中文](README_CN.md)

OpenAI 的 Skydive 和开源的 Opensky 证明了一件事：只要"看屏幕 → 决策 → 按键 → 再看"这个循环足够短，通用多模态大模型就能实时操作电脑。RoboSky 把这个循环搬到机械臂上：把机器人包装成一个 **cell（工位）**，它有一块渲染好的屏幕（相机画面、抓手标记、状态栏）和一套键盘，**一个按键就是一个动作单元**（`w/a/s/d` 平移 2 cm，`r/f` 升降，`g` 抓取，`o` 松开，`1/2` 切换左右臂）。任何能看截图、能回复按键的视觉语言模型都可以直接操作机器人，不需要针对机器人做训练。按键动作词表参考了 [Show-Harness](https://github.com/showlab/Show-Harness) 的语义动作单元，智能体循环参考了 Opensky。

```mermaid
flowchart LR
    subgraph cell["Cell 服务（Python，跑在 GPU 机器上）"]
      SIM["后端：Isaac Lab X-Trainer Task 1<br/>或零 GPU 分拣模拟器"] --> SCR["Cell 屏幕 1280x720<br/>顶部相机 + 腕部相机 + 状态"]
      KEYS["按键 -> 动作单元<br/>逆运动学、夹爪、安全"] --> SIM
    end
    SCR -- "截屏" --> AG["屏幕智能体（Node）<br/>千问 / GPT / Gemini / 本地模型"]
    AG -- "按键，每轮最多 8 个" --> KEYS
    SCR -- "镜像" --> VIEW["/view 任意浏览器<br/>观看、接管、急停"]
```

## 实测演示视频（`GPT-6.1 Terra` 零样本纯看屏幕操控）

通用多模态大模型（`gpt-6.1-terra`）只看渲染出来的工位屏幕截图、直接输出按键批次，无需机器人微调，也不给任何特权真值坐标。

### 1. Isaac Lab X-Trainer 真实物理分拣（2/2 全成功：15 轮、84 键、0 失误）

![RoboSky Isaac Lab GPT-6.1 Terra Demo](demo/isaac_task1_cubes_gpt61terra_preview.gif)

- **完整高清 MP4**：[2 倍速版（42 秒，2.4 MB）](demo/isaac_task1_cubes_gpt61terra_x2.mp4) · [1 倍原速版（82 秒，3.3 MB）](demo/isaac_task1_cubes_gpt61terra_realtime.mp4) · [Oracle 脚本对照版（2 倍速）](demo/isaac_task1_cubes_keys_x2.mp4)

### 2. 零 GPU 分拣模拟器（6/6 全成功：50 轮、300 键、122 秒）

![RoboSky Zero-GPU Sim GPT-6.1 Terra Demo](demo/task1_sim_gpt61terra_preview.gif)

- **完整高清 MP4**：[4 倍速版（0.9 MB）](demo/task1_sim_gpt61terra_x4.mp4)

### 实测成绩单

| 环境与任务 | 策略 | 结果 | 轮数 / 按键 | 模型中位延迟 | 备注 |
| --- | --- | :---: | :---: | :---: | --- |
| Isaac Lab X-Trainer（2 方块，CPU 物理 + 单卡渲染） | `openai:gpt-6.1-terra` | **2 / 2** | 15 / 84 | 2.73 s | 0 抓偏、0 拒绝；输入 31.4k tokens（缓存命中 19.5k） |
| Isaac Lab X-Trainer（2 方块，CPU 物理 + 单卡渲染） | `oracle`（特权状态脚本） | **2 / 2** | 29 / 105 | — | 总耗时 43.2 s，用于校验按键到 IK 全链路 |
| 零 GPU Task 1 分拣模拟器（3 干净 + 3 脏件） | `openai:gpt-6.1-terra` | **6 / 6** | 50 / 300 | 2.32 s | 总耗时 122.2 s，0 解析错误 |
| 延迟对比测试（`scripts/bench_realtime.js`） | `gpt-realtime-2.1` vs `gpt-6.1-terra` | — | 单帧 5 次重复 | 1.4 s vs 2.2 s | Realtime 快约 35%，但视觉对位判断明显弱于 Terra（0/4 vs 5/5 方向正确） |

## 当前状态

| 模块 | 状态 |
| --- | --- |
| Cell 服务、按键协议、屏幕、观看页、急停和人工接管 | 可用，有单元测试 |
| 零 GPU 的 Task 1 分拣模拟器（3 个干净件 + 3 个脏件，蓝盒/红盒，双臂） | 可用；`gpt-6.1-terra` **6/6 全成功**，标准答案策略 5/5 种子全成功 |
| 屏幕智能体：HTTP 屏幕（默认），或通过 DevTools 控制自己的 Chrome 屏幕（无 npm 依赖） | 可用，已用标准答案策略和真实 `gpt-6.1-terra` 端到端验证 |
| 模型接入：OpenAI、阿里云百炼（千问）、OpenRouter、Gemini、本地 OpenAI 兼容服务 | 已实测 OpenAI（`gpt-6.1-terra` 与 `gpt-realtime-2.1`），其余通过模拟单测 |
| Isaac Lab X-Trainer cell（`backend/xtrainer_cell_server.py`） | 2 方块分拣已跑通（`gpt-6.1-terra` 与 Oracle 均 **2/2 成功**，CPU 物理 + 单卡渲染）；6 异形碗状零件与双臂交接持续调优中 |
| 实时音视频流（`scripts/bench_realtime.js`） | 已完成 `gpt-realtime-2.1` 实测评估；完整流式闭环在路线图中 |
| 支撑感知重试中间件（`src/stream-session.js`、`python/robosky/probe.py`） | 代码与单测在本仓库；完整 X-Trainer 与 LIBERO 实验属于在写论文 |

## 快速上手（不需要 GPU）

```bash
git clone https://github.com/phy17/RoboSky.git && cd RoboSky
pip install numpy pillow scipy          # Node >= 20 不需要装包

npm run test:py && npm test             # 20 个 Python + 14 个 Node 测试，含一次完整的标准答案运行

python3 scripts/run_cell.py --port 8780 # 启动 cell；浏览器打开 http://127.0.0.1:8780/view 观看
```

另开一个终端，让智能体来操作：

```bash
# 标准答案策略（读后台真值，不看像素），用来检查整条按键链路
node scripts/screen_agent.js --cell http://127.0.0.1:8780 --policy oracle

# 通过阿里云百炼调用千问，看屏幕操作
DASHSCOPE_API_KEY=... node scripts/screen_agent.js --provider dashscope --model qwen3-vl-plus

# 用 vLLM / Ollama / LM Studio 部署的本地模型，看它自己的无界面 Chrome 屏幕
node scripts/screen_agent.js --provider local --api-url http://127.0.0.1:8000/v1/chat/completions \
     --model <部署的模型名> --screen chrome          # 换成 --screen chrome-window 可以看到窗口
```

每次运行都会写出 `runs/<时间>_<策略>/trace.jsonl`（每轮的截屏、模型、按键耗时，按下的键，模型的一句话理由，cell 的执行结果）和 `summary.json`；加 `--save-frames` 还会保存模型看到的每一帧。

## Cell 说明

**屏幕**：顶部相机画面上每个抓手有一个圆圈（蓝色 `L` 是左臂，橙色 `R` 是右臂，旁边的数字是指尖离桌面的高度）。相机斜着拍桌面时，圆圈会拉出一条虚线连到一个实心点，这个点是指尖正下方的桌面位置，对位时要让它压在零件上。右侧是当前活动臂的腕部相机和状态栏（活动臂、步数、夹爪 `OPEN/CLOSED + PART`、高度、各盒零件数、任务是否完成）。底部一行是上一批按键的执行结果。

**按键**（定义在 `python/robosky/cell/keys.py`，`src/cell-keys.js` 保持一致，有测试保证）：

| 键 | 动作 | 键 | 动作 |
| --- | --- | --- | --- |
| `1` / `2` | 切换到左臂 / 右臂 | `r` / `f` | 上升 / 下降 2 cm |
| `w` `s` `a` `d` | 朝顶部画面的上 / 下 / 左 / 右移动 2 cm | `q` / `e` | 旋转 15 度 |
| `g` | 抓取（空抓会自动张开） | `o` | 松开 |
| `h` | 双臂回原位 | | |

**HTTP 接口**：`GET /api/screen.jpg`、`POST /api/step {"keys": "w*3 a g"}`、`GET /api/state`、`POST /api/estop`；`/agent` 是智能体专属页面，`/view` 给人看（加 `?control=1` 可以用键盘接管）。服务默认只监听 127.0.0.1，没有鉴权，远程访问请走 SSH 隧道。

**安全**：一批按键在执行前整体校验；急停后所有按键都会被拒绝，直到点 Resume；人在观看页按键后，3 秒内智能体的按键会被拒绝；智能体每一轮都带 epoch 令牌，操作员叫停后才到达的模型回复会被丢弃。

## 智能体循环

每一轮：截屏 → 带截图和简短历史调用**一次**模型 → 校验按键 → 执行 → 读结果。沿用 Opensky 的做法：能关思考就关，回复是很短的 JSON，每批最多 8 个键，每批之后都给新截图，用 epoch 取消。针对机器人新增的：画面没变化、来回抖动时给模型警告；连续被拒绝就停下来；模型说"完成"时要和 cell 的判定核对。

**部署位置**：跟 cell 放在同一台机器上。实测从实验室 Mac 到 GPU 服务器，每轮传 150 KB 截屏约 0.36 秒，按键往返约 0.12 秒，而模型调用本身约 1–3 秒。所以智能体放在 GPU 机器上，只在远程打开 `/view` 观看。

## Isaac Lab X-Trainer Task 1

`backend/xtrainer_cell_server.py` 封装了 leisaac X-Trainer 的 `task1` 场景（好件放蓝色 KLT 盒，脏件放红色 KLT 盒）。平移按键用 PhysX 雅可比对指尖中点做阻尼最小二乘逆运动学，同时保持腕部姿态；按键方向根据真实的顶部相机自动标定。在共享服务器上运行：

```bash
bash scripts/run_xtrainer_cell.sh <gpu> 8780 <seed>   # 该卡空闲显存低于 12 GB 时拒绝启动；渲染和物理只用这一张卡；nice 10；绑定 CPU 核
node scripts/screen_agent.js --cell http://127.0.0.1:8780 --policy oracle
ssh -L 8780:127.0.0.1:8780 <gpu-host>                # 然后在本机打开 http://127.0.0.1:8780/view
```

## 代码结构

```text
python/robosky/cell/      keys.py, sorting_sim.py, screen.py, server.py, pages.py, xtrainer_isaac.py
python/robosky/           probe.py, rgb_perception.py, sweep_planner.py（支撑感知重试工具）
src/                      screen-agent.js, cell-screens.js, cell-keys.js, vlm-client.js, oracle-policy.js
                          stream-session.js, safety-guard.js, robot-*.js, support-probe-client.js
backend/                  xtrainer_cell_server.py（Isaac Lab），mock_robot_server.py（2x2 重试模拟）
scripts/                  run_cell.py, screen_agent.js, run_xtrainer_cell.sh, make_video.py, bench_realtime.js, diag_xtrainer_*.py, demo_cli.js
demo/                     实录 Isaac Lab 与零 GPU 模拟器演示视频及 README 动态预览 GIF
prompts/                  opensky_cell_operator.md（用 Opensky 桌面应用操作 cell）
python/tests/, test/      Python 和 Node 测试
```

## 支撑感知重试中间件

RoboSky 早先的部分针对冻结 VLA（π0 / π0.5）抓取失败后离开训练支撑集的问题。一个只用正常示范标定的零失败探针负责识别这类状态：

$$\text{OOD}(o) = \big(d_{\text{VLM}}(o) > q_{95}^{\text{ref}}\big) \lor \big(m_1(o) < q_{05}^{\text{ref}}\big) \lor \big(m_1(o) > q_{95}^{\text{ref}}\big)$$

再用 2×2 规则（是否在支撑内？场景是否变化？）决定直接重试、微调后重试、扫回后复探，还是放弃交给人。`npm run demo:mock` 在模拟机器人上演示全部四种情况。这个探针在 X-Trainer 和 LIBERO 上的评测属于在写的论文，相关脚本还没有放进本仓库。

## 致谢

- [Opensky](https://github.com/saadkamal/opensky)（MIT）：RoboSky 改编了它的桌面智能体循环。RoboSky 与 OpenAI 无关，Skydive 是 OpenAI 的产品，这里只是灵感来源。
- [Show-Harness](https://github.com/showlab/Show-Harness)（Apache-2.0）：语义动作单元，以及用按键界面驱动机器人（GUMI）的思路。RoboSky 重新实现了这些思路，没有复制代码。
- [Harness VLA](https://github.com/RLinf/RPent)：把冻结 VLA 当作可重试原语来调度。
- X-Trainer 的 Isaac Lab 任务来自 leisaac / X-Trainer。

## 协议

[MIT](LICENSE)
