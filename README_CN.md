# RoboSky

**让视觉语言大模型像 [Opensky](https://github.com/saadkamal/opensky) 操作电脑一样操作机器人：看屏幕、按键盘。**

[English](README.md) · [简体中文](README_CN.md)

[![CI](https://github.com/phy17/RoboSky/actions/workflows/ci.yml/badge.svg)](https://github.com/phy17/RoboSky/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Node.js >=20](https://img.shields.io/badge/Node.js-%3E%3D20-339933.svg)](package.json)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](python/)

[![gpt-6.1-terra 只看一张形状示意图，桌上没有任何标记，在 Isaac Lab 里用 X-Trainer 两只机械臂拼出 Hi，并自己判断完成](demo/isaac_spell_Hi_sketch_selfjudged_gpt61terra_preview.webp)](demo/isaac_spell_Hi_sketch_selfjudged_gpt61terra_x4_1080p.mp4)

**`gpt-6.1-terra` 只看一张形状示意图，用 Isaac Lab 里 X-Trainer 的两只机械臂拼出 "Hi"**：桌上没有任何标记，屏幕上也不显示进度和"完成"。
拼在哪、拼多大由模型自己决定；右臂够不着的方块，它先放到桌子中间再交给左臂；14 次回复后它自己说"完成"并停下
（494 秒，视频 4 倍速），cell 的隐藏核对结果与它一致。这是带示意图的 3 次运行中成功的 1 次，见下文表格。
[1080p MP4（128 秒，11 MB）](demo/isaac_spell_Hi_sketch_selfjudged_gpt61terra_x4_1080p.mp4) · [叠塔中途被推倒、自己补上（47 秒，3 MB）](demo/isaac_tower3_knocked_gpt61terra_x2_1080p.mp4)

OpenAI 的 Skydive 和开源的 Opensky 证明了一件事：只要"看屏幕 → 决策 → 按键 → 再看"这个循环足够短，通用多模态大模型就能实时操作电脑。RoboSky 把这个循环搬到机械臂上：把机器人包装成一个 **cell（工位）**，它有一块渲染好的屏幕（相机画面、抓手标记、状态栏）和一套键盘，**一个按键就是一个动作单元**（`w/a/s/d` 平移 2 cm，`r/f` 升降，`g` 抓取，`o` 松开，`1/2` 切换左右臂）。任何能看截图、能回复按键的视觉语言模型都可以直接操作机器人，不需要针对机器人做训练。按键动作词表参考了 [Show-Harness](https://github.com/showlab/Show-Harness) 的语义动作单元，智能体循环参考了 Opensky。

```mermaid
flowchart LR
    subgraph cell["Cell 服务（Python，跑在 GPU 机器上）"]
      SIM["后端：Isaac Lab X-Trainer Task 1<br/>或零 GPU 分拣模拟器"] --> SCR["Cell 屏幕 1280x720<br/>顶部相机 + 腕部相机 + 状态"]
      KEYS["按键 -> 动作单元<br/>逆运动学、夹爪、安全"] --> SIM
    end
    SCR -- "截屏" --> AG["屏幕智能体（Node）<br/>千问 / GPT / Gemini / 本地模型"]
    AG -- "按键 + goto(x,y)，每轮最多 32 个" --> KEYS
    SCR -- "镜像" --> VIEW["/view 任意浏览器<br/>观看、接管、急停"]
```

## 实测演示视频（`GPT-6.1 Terra` 零样本纯看屏幕操控）

通用多模态大模型（`gpt-6.1-terra`）只看渲染出来的工位屏幕截图、直接输出按键批次，无需机器人微调，也不给任何特权真值坐标。

### 只给示意图、桌上无标记拼出 Hi，由模型自己判断完成（顶部那段视频）

在 Hi 场景上加 `--goal spell --hide_progress`：桌上什么都不画，屏幕上不显示进度，也没有"Task done"。右侧面板只有一张
**SKETCH（示意图）**：一个方格是一个方块，圆点是球。它只给出形状，不告诉摆在哪、摆多大。操作提示里写的是机器人本身的
事实：每只手臂能把零件放到桌面的哪些位置（按网格实测）、两臂回原位时会挡住哪里、两个零件贴在一起就再也抓不起来、
要保持示意图的比例。加 `--self-judge` 后，模型自己说"完成"就结束运行。cell 的核对（两个字母分别拟合，位置任意，
大小为示意图的 0.8–2.2 倍；i 在 H 右边；两字母底边对齐）从不显示给模型，只在每轮之后记进日志，用于评估。

| 第几次 | 新加给模型的信息 | 结果（cell 的隐藏核对） | 回复数 | 总用时 | 经过 |
| --- | --- | --- | :---: | :---: | --- |
| 1 | 只有任务说明，没有示意图 | 自称完成，**不对** | 19 | 574 秒 | H 拼得很大，但 i 的点压在竖上；而且拼在了手臂回原位后会挡住的地方 |
| 2 | 回原位后手臂挡住哪里 | 停滞 | 10 | 290 秒 | 一直往两只手臂都够不着的地方放 |
| 3 | 示意图、每只手臂的可达范围 | 用满 30 轮 | 30 | 788 秒 | 第 11 次回复时 H 和 i 都已拼好；一个方块被手臂的落点标记盖住，看起来像缺了，去"修"时把两个方块挤在一起，再也抓不起来 |
| 4 | 被标记盖住的情况、零件不能贴在一起 | 自称完成，**不对**（H 5/7，i 2/3） | 12 | 311 秒 | H 两条腿离得太远，横杠不在中间 |
| **5**（视频） | 保持比例、先规划好全部 10 个位置 | **自称完成，正确**（H 7/7，i 3/3） | 14 | 494 秒 | 右臂通过桌子中间把 3 个方块交给左臂；核对刚通过它就说了"完成" |

操作提示是每次失败后补充的，所以第 5 次只是最终设置的第一次运行，不代表成功率。

```bash
EXTRA="--parts_mode hi --goal spell --hide_progress" bash scripts/run_xtrainer_cell.sh <gpu> 8780 0
node scripts/screen_agent.js --cell http://127.0.0.1:8780 --provider openai --model gpt-6.1-terra --fast --self-judge
```

### 叠三层塔，中途被推倒

同一个场景加 `--goal tower3`：用其中 3 个方块叠成塔。塔叠到 2 层时，脚本把顶上那块推开（`POST /api/perturb`，横向 11 cm、
转 35°），事先没有告诉模型。它在桌上找到这块方块，重新拿起来把塔叠完：3 次回复，每次一个 `stack(...)`；因为每个路点都
渲染一帧 1080p 画面，用时 82.8 秒（第一次录制渲染的帧少，用时 38.9 秒）。两次录制都成功。这里屏幕上仍显示"Tower height"
（塔高）计数，所以模型也可以从计数上看出塔变矮了。
[1080p MP4，2 倍速（47 秒，3 MB）](demo/isaac_tower3_knocked_gpt61terra_x2_1080p.mp4)

```bash
EXTRA="--parts_mode hi --goal tower3" bash scripts/run_xtrainer_cell.sh <gpu> 8780 0
# 塔叠到 2 层时：
curl -X POST -d '{"part": "auto", "dx": 11, "dy": -2, "yaw": 35}' http://127.0.0.1:8780/api/perturb
```

### 桌上有标记：两只机械臂拼出 Hi

为这个演示专门搭的场景（`--parts_mode hi`）：桌上的白色标记拼成 "Hi"，9 个方格，加一个圆当 i 的点；9 个橙色方块和
1 个球摆在旁边，每个都放在够得着它目标的那只手臂一侧。模型拿到的只有屏幕、任务说明和一小段操作提示。

| 场景 | 策略 | 结果 | 轮数 / 按键 | 总用时 | 备注 |
| --- | --- | :---: | :---: | :---: | --- |
| "Hi"，9 方块 + 球（视频这次） | `gpt-6.1-terra --fast`，指点 | **10 / 10** | 13 / 331 | 163.5 秒 | 模型调用中位 2.9 秒；球试了 4 次（1 次没抓到，2 次滑落） |
| "Hi"，9 方块 + 球，第一次尝试 | `gpt-6.1-terra --fast`，指点 | 9 / 10 | 25（上限）/ 527 | 285.1 秒 | 一个方块放错到 H 的另一格，挪的时候碰歪了旁边的；之后把列距加大到 7 cm，目标标记改成半透明并加中心十字 |
| "HI"，10 个方块 | `gpt-6.1-terra --fast`，指点 | **10 / 10** | 12 / 286 | 150.7 秒 | |
| "Hi"，9 方块 + 球 | 指点 oracle（特权状态） | **10 / 10** | 10 / 282 | 122.6 秒 | |
| "HI"，10 个方块 | 指点 oracle（特权状态） | **10 / 10** | 10 / 282 | 116.4 秒 | |

关于视频：模型完成之后，两只手臂是手动挪到两边的（两批按键，不算在 163.5 秒里），这样整个单词都露出来。1080p 视频是
同一个回合重新渲染的：物理在 CPU 上跑、结果确定，所以 `scripts/replay_run.py` 用同一个种子按原顺序重放录下的按键批次，
相机分辨率调高（`--cam_scale 2 --screen_scale 1.5`）；13 批的结果和实时运行时完全一致，每一帧都保留原来的时间点。

```bash
EXTRA="--parts_mode hi" bash scripts/run_xtrainer_cell.sh <gpu> 8780 0    # 加 --hi_word HI 就是 10 个方块的 "HI"
node scripts/screen_agent.js --cell http://127.0.0.1:8780 --provider openai --model gpt-6.1-terra --fast
```

### 0. v0.3 在 Isaac Lab X-Trainer 上：2 个方块，2 次回复，26 秒（原来 82 秒）

左边是下面那段 v0.2 的运行（纯按键，82 秒），右边是 v0.3：`gpt-6.1-terra --fast` 加 `goto` 指点，seed 0，原速，
录制方式相同（cell 每执行一个键渲染一帧）。

- **观看**：[新旧左右对比（85 秒，3.7 MB）](demo/isaac_task1_v3_old_vs_new_side_by_side.mp4) · [只看 v0.3，1 倍原速（28 秒，1.8 MB）](demo/isaac_task1_v3_gpt61terra_seed0_realtime.mp4)

### 1. Isaac Lab X-Trainer 真实物理分拣，v0.2（2/2 全成功：15 轮、84 键、0 失误；同一回合中途续跑过一次，见下方说明）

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

**关于 Isaac Lab 这一行的说明。** 2/2 是同一个回合分两段跑完的：智能体先跑了 9 轮（48 键，黑方块放进红盒），
随后进程没有写出 summary 就结束了；第二个智能体进程从当时的 cell 状态接着跑了 6 轮（36 键，白方块放进蓝盒），
对应记录 `isaac_cubes_gpt61terra_v2` 和 `isaac_cubes_gpt61terra_v2_cont`。在此之前唯一一次不间断的 Isaac 尝试
（`isaac_cubes_gpt61terra`，旧版提示词）用完 80 轮上限，只分好 1/2。这两次都是纯按键模式；v0.3 指点模式在 Isaac 上的结果见下一节。

## 快速闭环：一次回复完成指点、抓取、放置（v0.3）

每一轮就是一次模型调用（`gpt-6.1-terra` 约 2.3–3 秒），所以想快，关键是减少轮数。只用 2 cm 的按键时，模型一个零件要 8 轮以上（上面 6 个零件用了 50 轮）：它只能一小步一小步地挪，每挪一批都要重新看画面。v0.3 给 cell 加了**鼠标**：

- **`goto(x,y)`**：把当前臂的落点移到顶部相机上的 (x, y)。顶部相机现在带**刻度尺和淡网格，两个方向都是 0–1000**，状态栏也用同样的坐标显示两只手臂的落点。抓一个零件只要一次回复 `2 goto(612,548) f*10 g r*9`，抓取加放置也是一次：`... r*9 goto(868,452) o`。在 `/agent`（`--screen chrome` 智能体用真实的 CDP 鼠标事件点击）或 `/view?control=1` 里点击顶部相机，效果相同。
- **长批次依然安全**：遇到意外（动作被拒绝、抓空）这一批立即停下；急停和人工按键现在能在一批按键**中间**打断，不用等这批执行完。在桌面上按 `f`、在最高处按 `r` 都是空操作，所以 `f*10 g` 从任何高度都能用。每批上限 32 个动作。
- **每轮只有一次往返**：按键接口的回复直接带回新画面和是否完成。
- **`--fast`**：模型先写按键、流式返回，`"keys"` 字段一写完就开始执行，不等模型把那句说明写完。

零 GPU 模拟器上的脚本策略结果（读特权状态，不是模型；10 个种子；`scripts/bench_sim.js`），代表这个动作空间的下限：

| 策略（oracle） | 成功 | 6 个零件平均轮数 |
| --- | :---: | :---: |
| 纯按键，分阶段 | 10 / 10 | 57.1 |
| `goto`，指点完全准确 | 10 / 10 | **6.0** |
| `goto`，指点误差 σ = 10 单位（≈ 1.3 cm） | 10 / 10 | 6.7 |
| `goto`，σ = 20（≈ 2.6 cm） | 10 / 10 | 10.2 |
| `goto`，σ = 30（≈ 3.8 cm） | 9 / 10 | 19.3 |
| `goto`，σ = 40（≈ 5.1 cm） | 5 / 10 | 32 |

**真实模型 `gpt-6.1-terra`**（零 GPU 模拟器，只看屏幕，`scripts/bench_sim.js`，2026-12-15）：

| 配置 | 种子 | 成功 | 轮数 | 总耗时 | 模型调用中位数 | 本轮开始到第一个键中位数 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| v0.2：纯按键（旧任务说明，`runs/sim_gpt61terra_seed3`） | 3 | 6 / 6 | 50 | 122.2 s | 2.32 s | — |
| v0.3 代码，纯按键（`--no-pointer`，新任务说明） | 3 | 6 / 6 | 44 | 122.9 s | 2.66 s | 2.67 s |
| v0.3：指点 + `--fast` | 0–4 | **5 / 5**（全部 6/6） | 每个都是 **6** | 平均 **18.5 s**（17.8–19.4） | 2.9–3.3 s | 2.4–2.6 s |
| v0.3：指点 + `--fast`，截图 640 px | 0–2 | 3 / 3 | 6–8 | 平均 20.4 s | 2.7–3.1 s | 2.2–2.3 s |
| v0.3：指点 + `--fast`，`gpt-5.4-mini` | 0–4 | 0 / 5 | 25（上限） | 37 s | 1.45 s | 1.2 s |

成功的指点运行都是一次回复处理一个零件：先悬停在零件上方，从腕部相机看清，再 `f*10 g r*9 goto(盒子) o goto(下一个零件)`。为此本版做了两处调整：模拟器的任务说明写明每个零件都有的灰色圆孔不是污渍（第一次真实指点运行没有这句，模型从很小的顶部画面里把一个干净件当成脏件，之后再没纠正回来）；提示词要求模型根据腕部相机判断干净还是脏。小模型每次调用快一倍，但一个回合都没完成；截图缩小每轮省 0.2 秒，却多用了轮数。所以默认仍是 `gpt-6.1-terra`、960 px。现在每轮剩下的时间基本就是模型调用本身（约 2.5 秒才出第一个键）。

**真实模型 `gpt-6.1-terra`，Isaac Lab X-Trainer Task 1，2 个方块**（物理在 CPU 上，相机渲染用一张卡；cell 跑在 GPU 服务器上，
智能体跑在笔记本上、经 SSH 隧道连接；只看屏幕；指点 + `--fast`）：

| 种子 | 结果 | 轮数 | 总耗时 | 模型 / 机械臂耗时 | 备注 |
| :---: | :---: | :---: | :---: | :---: | --- |
| 0 | **2 / 2** | 2 | 18.8 s | 7.2 s / 11.6 s | |
| 1 | **2 / 2** | 4 | 37.7 s | 12.8 s / 23.3 s | |
| 2 | **2 / 2** | 2 | 19.8 s | 5.7 s / 13.2 s | |
| 3 | **2 / 2** | 3 | 36.0 s | 8.6 s / 27.1 s | |
| 4 | 0 / 2 | 15（上限） | 114.6 s | 42.1 s / 76.3 s | 抓取判定成功，但搬运途中方块滑落；智能体把同一个抓取重复了 6 次 |
| 0，录制 | **2 / 2** | 2 | 26.7 s | 6.9 s / 20.2 s | 上面的视频 |
| 4，录制 | **2 / 2** | 2 | 32.0 s | 6.0 s / 25.7 s | 加了"滑落即停"后重跑；这次没有发生滑落，所以这个停止机制还没被真正触发过 |

指点版标准答案策略（读特权状态）2 轮、22.6 秒分完 2 个方块。在 Isaac 上，机械臂本身的运动（每走 2 cm 都要等 IK 稳定）
已经占了每轮的大头。seed 4 之后，Isaac cell 在移动中发现手里的零件掉了，也会停下这一批（"the part slipped out of the gripper"）并张开夹爪。

**还不能用的：原版 6 个 Nova 碗状零件。** 用 `--parts_mode nova` 时，连知道每个零件精确位姿的指点版标准答案策略在 16 轮里也是 0 / 6（seed 5）：
抓碗沿一再抓空，零件被碰倒，松开的零件没落进盒子，靠近盒子时往下降会碰到 IK 可达极限。场景本身也不稳定：试过的 7 个种子里有 5 个
（0、2、3、4、6）在重置时把零件弹出桌面或掉到桌面以下；而 cell 用最低的零件来估计桌面高度，掉下去的零件会把这个估计弄错。这两个问题都还没解决。


```bash
echo "OPENAI_API_KEY=..." > .env                     # 已被 gitignore，脚本会自动读取
node scripts/bench_sim.js --provider openai --model gpt-6.1-terra --seeds 0-4 --fast         # 指点 + 流式
node scripts/bench_sim.js --provider openai --model gpt-6.1-terra --seeds 3 --no-pointer     # 纯按键，用来对比
```

## 当前状态

| 模块 | 状态 |
| --- | --- |
| Cell 服务、按键协议、屏幕、观看页、急停和人工接管 | 可用，有单元测试；急停和人工接管现在能打断正在执行的一批按键 |
| 指点动作 `goto(x,y)` + 画面刻度尺，一次回复完成抓取和放置，抓空自动停批 | 模拟器：可用，**`gpt-6.1-terra` 5/5 个种子都是 6 轮完成，平均 18.5 秒**，也用真实 Chrome 鼠标点击跑通；Isaac（2 个方块）：`gpt-6.1-terra` **7 个回合里 6 个 2/2，2–4 轮，18.8–37.7 秒**（相机反投影 + IK 路点） |
| `--fast`（按键在前的流式回复，回复没写完就开始执行） | OpenAI 实测可用，按键比整条回复早约 0.5 秒开始执行 |
| 按键以外的动作：带参数动作、视角、技能（`actions.json`），由模型自己选 | Isaac Task 1：**`gpt-6.1-terra` 5/5 个种子都是 1 次回复**（同一轮的按键 + goto：3/5，2 次回复），但每回合 23.0 秒对 17.0 秒；Hi：10/10，14 次回复，150.8 秒 |
| 由模型自己判断完成（cell 加 `--hide_progress`，智能体加 `--self-judge`；屏幕上给一张目标示意图） | 看示意图拼 Hi：3 次运行中最后 1 次正确且自己停下，前 2 次过早自称完成或用满轮数 |
| 外部扰动（`POST /api/perturb`：像人一样推一下零件） | 叠三层塔，叠到 2 层时顶块被推开：2/2 自己补上 |
| 动作效率指标（`scripts/action_metrics.py`：每个零件的仿真用时，失败尝试单独计） | Isaac Task 1：技能版每个零件 22.5 秒（原来 32.2 秒），浪费 0 秒 |
| 零 GPU 的 Task 1 分拣模拟器（3 个干净件 + 3 个脏件，蓝盒/红盒，双臂） | 可用；`gpt-6.1-terra` **6/6 全成功**，标准答案策略 5/5 种子全成功 |
| 屏幕智能体：HTTP 屏幕（默认），或通过 DevTools 控制自己的 Chrome 屏幕（无 npm 依赖） | 可用，已用标准答案策略和真实 `gpt-6.1-terra` 端到端验证 |
| 模型接入：OpenAI、阿里云百炼（千问）、OpenRouter、Gemini、本地 OpenAI 兼容服务 | 已实测 OpenAI（`gpt-6.1-terra` 与 `gpt-realtime-2.1`），其余通过模拟单测 |
| 桥接协议 RBP/1（`docs/PROTOCOL_CN.md`、`scripts/run_bridge.py`、`scripts/check_bridge.py`） | 分拣模拟器上可用（oracle 隔着协议和进程内一样 6 轮完成）；Isaac X-Trainer 的桥接模式还没有实机跑过 |
| Isaac Lab X-Trainer cell（`backend/xtrainer_cell_server.py`） | 2 方块分拣可用（v0.3：7 个真实回合里 6 个 2/2，CPU 物理 + 单卡渲染）；6 个 Nova 碗状零件**还不能用**（标准答案策略 0/6：抓碗沿抓空、零件被碰倒；多数重置会把零件弹出桌面） |
| 实时音视频流（`scripts/bench_realtime.js`） | 已完成 `gpt-realtime-2.1` 实测评估；完整流式闭环在路线图中 |
| 支撑感知重试中间件（`src/stream-session.js`、`python/robosky/probe.py`） | 代码与单测在本仓库；完整 X-Trainer 与 LIBERO 实验属于在写论文 |

## 快速上手（不需要 GPU）

```bash
git clone https://github.com/phy17/RoboSky.git && cd RoboSky
pip install numpy pillow scipy          # Node >= 20 不需要装包

npm run test:py && npm test             # 55 个 Python + 24 个 Node 测试，含完整的标准答案运行

python3 scripts/run_cell.py --port 8780 # 启动 cell；浏览器打开 http://127.0.0.1:8780/view 观看
```

另开一个终端，让智能体来操作：

```bash
# 标准答案策略（读后台真值，不看像素），用来检查整条按键链路
node scripts/screen_agent.js --cell http://127.0.0.1:8780 --policy oracle
node scripts/screen_agent.js --cell http://127.0.0.1:8780 --policy oracle --pointer-oracle   # 指点动作空间

# OpenAI 快速模式（key 放在环境变量或 .env 里）
node scripts/screen_agent.js --provider openai --model gpt-6.1-terra --fast

# 通过阿里云百炼调用千问，看屏幕操作
DASHSCOPE_API_KEY=... node scripts/screen_agent.js --provider dashscope --model qwen3-vl-plus

# 用 vLLM / Ollama / LM Studio 部署的本地模型，看它自己的无界面 Chrome 屏幕
node scripts/screen_agent.js --provider local --api-url http://127.0.0.1:8000/v1/chat/completions \
     --model <部署的模型名> --screen chrome          # 换成 --screen chrome-window 可以看到窗口
```

每次运行都会写出 `runs/<时间>_<策略>/trace.jsonl`（每轮的截屏、模型、按键耗时，按下的键，模型的一句话理由，cell 的执行结果）和 `summary.json`；加 `--save-frames` 还会保存模型看到的每一帧。

## 动作：从单个按键到完整技能，由模型自己选

除了按键和 `goto`，模型还可以写**带参数的动作、切换视角和技能**，在同一条回复里随意混用。菜单来自当前接入的机器人，
模型只会看到这台机器人能做的动作：

| 层级 | 动作 |
| --- | --- |
| 按键（精细调整） | `w a s d r f q e g o h 1 2`、`goto(x,y)` |
| 带参数的动作 | `move(dx,dy,dz)` `rotate(yaw,pitch,roll)` `goto(x,y,h)` `push(d)` `pull(d)` `grip(w)` `wait(s)` |
| 视角 | `look(相机)` `zoom(x,y)`（顶部相机局部放大 3 倍，带标尺读数） |
| 技能 | `pick(x,y)` `place(x,y)` `pick_place` `stack` `press` `pull_open` `pour` `insert` `turn` `wipe` `push_to` `handover` |

- cell（Python）和智能体（Node）共用一份动作目录 [`python/robosky/cell/actions.json`](python/robosky/cell/actions.json)，有测试保证两边对 20 组样例的解析完全一致。
- 机器人可以自己执行某个动作（通过桥接协议声明 `MOVE`、`PICK` 等单元）；否则 cell 用基本按键**拼出**这个动作，
  比如 `pick` = goto + 下降到桌面 + 夹取 + 抬起。拼出来的技能遇到意外照样会停（夹空、动作被拒、急停、人工接管），并说明停在哪一步。
- 需要机器人自带控制器的动作（`turn`、`wipe`、`push_to`、`handover`、`wait`，以及 `rotate` 的俯仰和侧倾）只有实现了的机器人才会提供。
- `--actions all|motion|keys` 控制给模型看多少菜单（`keys` = v0.3 的提示词，用于消融实验）。

Isaac Lab X-Trainer（PhysX 物理），同一轮实验，Task 1（2 个方块）种子 0–4，`gpt-6.1-terra --fast`：

| 给模型的菜单 | 成功 | 每回合回复数（成功的回合） | 平均用时（成功的回合） |
| --- | :---: | :---: | :---: |
| 按键 + `goto`（`--actions keys`） | 3/5 | 2 | 17.0 秒 |
| 全部动作（`--actions all`） | 5/5 | **1** | 23.0 秒 |

- 有了完整菜单，每个回合都**一条回复**完成，例如 `1 pick_place(457,650,340,430) h 2 pick_place(636,740,600,430)`。
- 但每回合更慢：技能会把方块放低到盒子里再抬回来，按键版是从搬运高度直接松手。在 Isaac 上瓶颈是机械臂而不是模型
  （每回合机械臂 14–27 秒，模型约 3.3 秒）。
- 按键版的两次失败是同样两个方块（种子 1 和 4）在抬升时滑落。专门测试发现这两个抓取本来就不稳（抬升动作的细节不同，结果就不同），
  所以 5/5 对 3/5 不能说明技能抓得更稳。
- Hi 场景（9 个方块 + 1 个球）：10/10，14 次回复，150.8 秒；同一天早些时候按键版是 13 次回复、163.5 秒。模型仍然每条回复只放一个零件。

**动作效率**（`scripts/action_metrics.py`）。在共享服务器上，墙钟时间量的是电脑忙不忙，所以 Isaac 后端额外统计仿真时间和
指尖走过的路程，智能体的 trace 按动作单元记录它们（技能内部也拆开记）。每个零件拆成"伸手 + 抓取"（直到抓稳）和"搬运 + 放下"
（直到松手）两段；失败的尝试（抓空、滑落、动作被拒）单独算作浪费。Task 1，种子 0–4，仿真秒数，每个零件取中位数：

| | 伸手 + 抓取 | 搬运 + 放下 | 每个零件 | 每回合浪费 | 回复数 | 每回合模型用时 | 成功 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 技能版，改进前 | 6.6 | 24.5 | 32.2 | 10.7 秒 | 1 | 4.1 秒 | 5/5 |
| 技能版，现在 | 5.2 | 17.9 | **22.5** | **0** | 1 | 3.5 秒 | 5/5 |
| 按键 + `goto` | 4.9 | 16.1 | 21.4 | 16.9 秒 | 5.2 | 14.3 秒 | 3/5 |

- "改进前"的 `place` 会把方块一直往盒子里压，直到动作被拒（压在盒底上）。现在下降碰到东西就停，`place(x,y,h)` 在离表面
  h cm 处松手，比如 `place(868,452,10)` 从 10 cm 高处丢进盒子。
- 机械臂停住且离目标不到 1.2 cm 时，逆运动学不再继续迭代（拿着东西抬升：中位数 1000 → 608 毫秒）。
- 搬运仍然是最慢的一段（拿着东西的 `goto` 约 10 秒仿真时间），下一步是换成平滑的轨迹控制。

```bash
python3 scripts/action_metrics.py --group skills='runs/<技能版运行>_seed*' --group keys='runs/<按键版运行>_seed*'
```

## 接入任意机器人：桥接协议（RBP/1）

cell 对所有机器人都一样：屏幕、标尺、按键、`goto`、遇到意外就停的按键批次、急停、人工接管、录像。
不同的只有机器人本身，所以把这部分放到一个很小的 HTTP 协议后面，叫 **RoboSky 桥接协议**
（[docs/PROTOCOL_CN.md](docs/PROTOCOL_CN.md)，[English](docs/PROTOCOL.md)）。一个机器人只要提供 6 个 JSON 接口，
这里所有的智能体都能操作它，智能体和 cell 一行都不用改：

```
智能体 --(屏幕 + 按键)--> cell --(RBP/1: info, observe, act, goto, reset, hold)--> 桥接端 --> 你的仿真器 / 真机
```

```bash
python3 scripts/run_bridge.py --port 8790                   # 零 GPU 分拣模拟器作为桥接端（参考实现）
python3 scripts/check_bridge.py http://127.0.0.1:8790       # 合规检查（PASS / WARN / FAIL）
python3 scripts/run_cell.py --bridge http://127.0.0.1:8790  # cell；然后让任意智能体连上来
```

- **已有的桥接端**：零 GPU 分拣模拟器（`scripts/run_bridge.py`）和 Isaac Lab X-Trainer（`backend/xtrainer_cell_server.py --bridge`）。
  [docs/PROTOCOL_CN.md](docs/PROTOCOL_CN.md) 里有接新机器人用的代码骨架。
- **手臂可以随意命名**：桥接端可以有 1 条或 2 条手臂，名字随意。按键 `1`/`2` 选第一条/第二条，单臂机器人会拒绝 `2`。
- **自定义进度**：机器人自己的进度显示（`progress.chips`）会画在屏幕上。
- **不增加轮数**：桥接端在另一个进程里时，指点 oracle 在 seed 5 上分拣 6 个零件，用的轮数和进程内一样，都是 6 轮（有测试）。本机一次协议调用约 0.5 ms。

## Cell 说明

**屏幕**：顶部相机画面上每个抓手有一个圆圈（蓝色 `L` 是左臂，橙色 `R` 是右臂，旁边的数字是指尖离桌面的高度）。相机斜着拍桌面时，圆圈会拉出一条虚线连到一个实心点，这个点是指尖正下方的桌面位置，对位时要让它压在零件上。右侧是当前活动臂的腕部相机和状态栏（活动臂、步数、夹爪 `OPEN/CLOSED + PART`、高度、各盒零件数、任务是否完成）。底部一行是上一批按键的执行结果。

**按键**（定义在 `python/robosky/cell/keys.py`，`src/cell-keys.js` 保持一致，有测试保证）：

| 键 | 动作 | 键 | 动作 |
| --- | --- | --- | --- |
| `1` / `2` | 切换到左臂 / 右臂 | `r` / `f` | 上升 / 下降 2 cm |
| `w` `s` `a` `d` | 朝顶部画面的上 / 下 / 左 / 右移动 2 cm | `q` / `e` | 旋转 15 度 |
| `g` | 抓取（空抓会自动张开，并停掉这一批剩下的键） | `o` | 松开 |
| `h` | 双臂回原位 | `goto(x,y)` | 鼠标：把当前臂的落点移到刻度尺上的 (x, y)，高度不变 |

在桌面上再按 `f`、在最高处再按 `r` 都是空操作（不再拒绝），所以 `f*10` 总会停在桌面。指尖低于 8 cm 时，超过 6 cm 的 goto 会被拒绝（否则会扫过桌面）。每批最多 32 个动作。

**HTTP 接口**：`GET /api/screen.jpg`、`POST /api/step {"keys": "2 goto(612,548) f*10 g", "frame": {"w": 960}}`（带 `frame` 时回复里直接附上新画面的 base64 以及 `success`、`progress`）、`GET /api/state`、`GET /api/keys`（告诉你这个 cell 是否支持指点）、`POST /api/estop`、`POST /api/perturb {"part": "auto", "dx": 0, "dy": 10, "yaw": 30}`（像人一样推一下零件；Isaac 后端）；`/agent` 是智能体专属页面，`/view` 给人看（加 `?control=1` 可以用键盘和鼠标点击接管）。服务默认只监听 127.0.0.1，没有鉴权，远程访问请走 SSH 隧道。

**安全**：一批按键在执行前整体校验；遇到被拒绝的动作或抓空就停下这一批；急停后所有按键都会被拒绝，直到点 Resume，并且正在执行的一批会在下一个键之前停下；人在观看页按键后，正在执行的智能体批次会停下，3 秒内智能体的按键会被拒绝；智能体每一轮都带 epoch 令牌，操作员叫停后才到达的模型回复会被丢弃。

## 智能体循环

每一轮：截屏 → 带截图和简短历史调用**一次**模型 → 校验按键 → 执行 → 读结果。沿用 Opensky 的做法：能关思考就关，回复是很短的 JSON，每批之后都给新截图，用 epoch 取消。针对机器人新增的：画面没变化、来回抖动时给模型警告；连续被拒绝就停下来；模型说"完成"时要和 cell 的判定核对（加 `--self-judge` 时改为模型说"完成"就结束，cell 的判定只在每轮之后记进日志，字段是 `cell_progress`）。为提速新增的（v0.3）：指点动作和每批 32 个动作；按键接口的回复直接带回新画面和是否完成（省掉一次截屏和一次状态查询）；`--fast` 下模型先写按键、流式返回，按键字段一写完就开始执行（trace 里的 `act_ms` 是从本轮开始到第一个键发出的时间，`keys_ms` 是按键字段写完的时间）。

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
python/robosky/cell/      keys.py, actions.json + actions.py（带参数动作、视角、技能）, sorting_sim.py, screen.py, server.py, pages.py, xtrainer_isaac.py, bridge.py（RBP/1）
python/robosky/           probe.py, rgb_perception.py, sweep_planner.py（支撑感知重试工具）
src/                      screen-agent.js, cell-screens.js, cell-keys.js, vlm-client.js, oracle-policy.js
                          stream-session.js, safety-guard.js, robot-*.js, support-probe-client.js
backend/                  xtrainer_cell_server.py（Isaac Lab），mock_robot_server.py（2x2 重试模拟）
scripts/                  run_cell.py, run_bridge.py, check_bridge.py, screen_agent.js, bench_sim.js, action_metrics.py, run_xtrainer_cell.sh, make_video.py, replay_run.py, bench_realtime.js, diag_xtrainer_*.py, demo_cli.js
docs/                     PROTOCOL.md, PROTOCOL_CN.md（RoboSky 桥接协议）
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

## 所属机构

本项目研发于**安徽大学具身智能研究院**（Institute of Embodied Intelligence, Anhui University）。

## 协议

[MIT](LICENSE)
