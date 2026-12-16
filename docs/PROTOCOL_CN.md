# RoboSky 桥接协议（RBP/1）

[English](PROTOCOL.md) · [简体中文](PROTOCOL_CN.md)

RBP/1 把任意机器人或仿真器接进 RoboSky 的 cell。一个机器人只要提供 6 个 JSON-over-HTTP 接口，就能被所有
RoboSky 智能体操作：GPT、Qwen、Gemini、本地 VLM、脚本 oracle，或者浏览器里的人。智能体、cell 和安全规则一行都不用改。

```
 智能体  --(屏幕 + 按键, /api/*)-->  cell  --(RBP/1, /rbp/*)-->  桥接端  -->  你的仿真器 / 真机
 (任意 VLM)                          屏幕、按键、指点、            移动、抓取、
                                     急停、人工接管、录像          拍照
```

**cell** 负责所有机器人都一样的部分：画屏幕和标尺、解析按键与 `goto(x,y)`、按批执行（遇到意外就停）、
急停、人工接管、日志、录像。**桥接端**只负责和具体机器人有关的部分：按动作单元移动、开合夹爪、返回相机画面和少量状态。

## 快速上手

```bash
python3 scripts/run_bridge.py --port 8790                   # 零 GPU 分拣模拟器作为桥接端（参考实现）
python3 scripts/check_bridge.py http://127.0.0.1:8790       # 合规检查：PASS / WARN / FAIL
python3 scripts/run_cell.py --bridge http://127.0.0.1:8790  # cell：屏幕在 http://127.0.0.1:8780/view
node scripts/screen_agent.js --cell http://127.0.0.1:8780 --provider openai --model gpt-6.1-terra --fast
```

已经有桥接端的机器人：

| 机器人 | 启动方式 | 臂数 | 指点 |
| --- | --- | :---: | :---: |
| 零 GPU 分拣模拟器 | `python3 scripts/run_bridge.py` | 2 | 有 |
| Isaac Lab X-Trainer（Task 1、Hi 场景） | `backend/xtrainer_cell_server.py --bridge ...`（通过 `scripts/run_xtrainer_cell.sh`，`EXTRA=--bridge`） | 2 | 有 |

## 给你的机器人写桥接端

Python 里写一个后端类，交给 `BridgeServer` 对外提供服务即可；其他语言直接实现下面 6 个接口也行。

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

写完用 `python3 scripts/check_bridge.py http://127.0.0.1:8790` 检查。完整的后端可以参考 `python/robosky/cell/sorting_sim.py`
和 `python/robosky/cell/xtrainer_isaac.py`。

## 约定

- **手臂**：1 条或 2 条，名字自定，例如 `["arm"]` 或 `["left", "right"]`。按键 `1` 选第一条，`2` 选第二条。
- **顶部相机**：一台俯视工作区的主相机，就是屏幕上显示的那台。所有移动方向都按这台相机的画面定义，
  智能体不需要知道世界坐标轴：

  | 动作单元 | 按键 | 含义（由桥接端换算到自己的坐标系） |
  | --- | :---: | --- |
  | `MV_FWD` / `MV_BACK` | `w` / `s` | 夹爪平行桌面，朝顶部相机画面的上方 / 下方移动 2 cm |
  | `MV_LEFT` / `MV_RIGHT` | `a` / `d` | 朝画面左 / 右移动 2 cm |
  | `MV_UP` / `MV_DOWN` | `r` / `f` | 离开 / 靠近桌面 2 cm（低于安全抓取高度时拒绝） |
  | `ROTATE_CCW` / `ROTATE_CW` | `q` / `e` | 夹爪绕竖直轴转 15 度（可选） |
  | `GRASP` / `RELEASE` | `g` / `o` | 闭合 / 张开夹爪（重复按无副作用） |
  | `HOME` | `h` | 回到初始姿态（可选） |

  必须实现：6 个移动、`GRASP`、`RELEASE`。步长请保持 2 cm 和 15 度，因为智能体的提示词就是这么写的。
  桥接端在 `info.units` 里列出它支持的动作单元，其他按键 cell 会直接拒绝，不会发给机器人。
- **指点（可选，强烈建议）**：`goto(x, y)` 让当前手臂移动，使它正下方的桌面点落到顶部相机画面的 (x, y)。
  x、y 都是 0..1000，从左到右、从上到下，高度保持不变。正是这个能力让模型一次回复就完成一整次抓取或放置。
  像素到桌面的换算可以用相机内参加桌面高度，或者用深度图。
- **调用是同步的**：`act` 和 `goto` 等动作做完、稳定之后再返回，cell 紧接着渲染下一帧。慢的机器人就等它停稳再返回，不要排队。
- **返回结果**：`act` 和 `goto` 返回 `{"ok": bool, "msg": str, "halt": bool?}`。
  - `ok: false` 表示拒绝这个按键，比如够不着、已经贴着桌面、不认识的动作单元。cell 会把 `msg` 给智能体看，并停止这一批。
  - `halt: true` 表示 `ok` 但出了意外，比如夹空了、拿着的零件滑掉了。这一批里后面预先排好的按键不再执行。
  - `msg` 是写给模型看的话，例如 `"holding the red block"`、`"gripper closed on nothing"`。

## 接口

请求和响应都是 JSON。图片用 base64 的 JPEG（或 PNG）对象：`{"jpeg": "<base64>", "w": 640, "h": 480}`（`w`/`h` 可省）。

| 接口 | 请求 | 返回 |
| --- | --- | --- |
| `GET /rbp/info` | — | `protocol`（必须是 `"robosky-bridge/1"`）、`name`、`arms`、`pointer`、`units`、`task`、`howto`、`howto_examples`、`privileged` |
| `GET /rbp/observe` | — | `top`（顶部相机图，必填）、`wrist`（每条手臂的腕部相机图，建议）、`markers`（每条手臂：`uv` 夹爪在顶部图像中的像素位置，`ground_uv` 正下方桌面点，`z_cm` 离桌高度，`closed`）、`arms`（每条手臂：`gripper`、`holding`、`z_cm`）、`progress`（`success` 必填；可选 `chips`：最多两个 `[标签, 数值]` 显示在屏幕上）、`targets`（可选，要填的目标位置） |
| `POST /rbp/act` | `{"unit": "MV_FWD", "arm": "arm"}` | 结果对象；不认识的单元或手臂返回 `ok: false`，而不是 HTTP 错误 |
| `POST /rbp/goto` | `{"arm": "arm", "x": 412, "y": 233}` | 结果对象（只在 `pointer` 为 true 时调用） |
| `POST /rbp/reset` | `{"seed": 3}` | `{"ok": true}`；同一个种子应得到同样的初始布局 |
| `POST /rbp/hold` | `{}` | `{"ok": true}`；急停：立刻停住并保持姿态 |
| `GET /rbp/privileged` | — | 可选：给脚本 oracle、评分和日志用的真值，永远不会给智能体看 |

完整字段示例见英文版 [PROTOCOL.md](PROTOCOL.md)。

## 错误、线程与安全

- **错误**：智能体操作导致的结果一律用 HTTP 200 加结果对象返回；4xx/5xx 只留给格式错误的请求或桥接端自身故障。cell 每次调用最多等 300 秒。
- **线程**：桥接端可能被多个 HTTP 线程同时调用。如果仿真器只能单线程驱动（比如 Isaac Sim），要自己串行化。
  `BridgeServer` 会把所有后端调用放到执行 `run_forever()` 的那个线程上。
- **安全**：协议和 cell 一样没有鉴权。请只绑定 `127.0.0.1`，远程机器人用 SSH 隧道连（`ssh -L 8790:127.0.0.1:8790 机器人主机`）。
  真机上一定要保留硬件急停，`/rbp/hold` 只是软件急停。

## 版本

`protocol` 字段为 `robosky-bridge/1`。版本 1 之内只增加字段，不改名、不删除；双方都应忽略不认识的字段。
不兼容的修改会升到 `robosky-bridge/2`，协议名不一致时 cell 会拒绝连接。
