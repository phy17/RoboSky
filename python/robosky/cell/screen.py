"""The cell screen: the one picture the agent looks at.

Composes the backend's camera images and status into a fixed 1280 x 720 frame:

    +------------------------------------------------------------+
    | TASK banner                                                |
    +-------------------------------------+----------------------+
    | TOP camera (800 x 600)              | WRIST camera of the  |
    | with L / R gripper markers          | active arm (480x360) |
    |                                     +----------------------+
    |                                     | status chips         |
    +-------------------------------------+----------------------+
    | result of the last keys   |   key legend                   |
    +------------------------------------------------------------+

The same bytes are served to the agent (``/api/screen.jpg``), embedded in the browser
page ``/agent`` and mirrored to human viewers, so every consumer sees identical pixels.
"""
from __future__ import annotations

import io
import math
import os
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCREEN_W, SCREEN_H = 1280, 720
TOP_BOX = (0, 36, 800, 636)
WRIST_BOX = (800, 36, 1280, 396)
ARM_COLORS = {"left": (64, 156, 255), "right": (255, 140, 60)}

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "C:/Windows/Fonts/arial.ttf",
)
_BOLD_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
)
_CJK_CANDIDATES = (
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
)


@lru_cache(maxsize=32)
def font(size: int, bold: bool = False, cjk: bool = False):
    paths = (_CJK_CANDIDATES if cjk else ()) + (_BOLD_CANDIDATES if bold else ()) + _FONT_CANDIDATES
    for p in paths:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _has_cjk(text: str) -> bool:
    return any("\u3000" <= ch <= "\u9fff" or "\uff00" <= ch <= "\uffef" for ch in text)


def _fit(img: np.ndarray | Image.Image, w: int, h: int) -> Image.Image:
    im = img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img, dtype=np.uint8)[..., :3])
    return im.resize((w, h), Image.BILINEAR)


def _chip(d: ImageDraw.ImageDraw, x: int, y: int, label: str, value: str, color=(230, 232, 236), width: int = 228) -> None:
    d.rounded_rectangle([x, y, x + width, y + 30], radius=7, fill=(36, 39, 46), outline=(70, 74, 84))
    d.text((x + 9, y + 7), label, font=font(14), fill=(150, 156, 168))
    d.text((x + width - 9, y + 6), value, font=font(15, bold=True), fill=color, anchor="ra")


def _rulers(im: Image.Image) -> None:
    """Grid + rulers on the TOP camera: goto coordinates, 0..1000 on both axes.

    x runs left -> right (labels on the bottom edge), y top -> bottom (labels on the right
    edge), with faint grid lines every 100 so a model can read a position off the picture.
    """
    x0, y0, x1, y1 = TOP_BOX
    w, h = x1 - x0, y1 - y0
    region = im.crop(TOP_BOX).convert("RGBA")
    over = Image.new("RGBA", region.size, (0, 0, 0, 0))
    g = ImageDraw.Draw(over)
    for k in range(1, 10):
        X, Y = round(k * w / 10), round(k * h / 10)
        g.line([X, 0, X, h], fill=(255, 255, 255, 44 if k != 5 else 70), width=1)
        g.line([0, Y, w, Y], fill=(255, 255, 255, 44 if k != 5 else 70), width=1)
    for k in range(1, 20):  # ticks every 50 on the labelled edges
        L = 9 if k % 2 == 0 else 5
        X, Y = round(k * w / 20), round(k * h / 20)
        g.line([X, h - L, X, h], fill=(255, 255, 255, 230), width=2)
        g.line([w - L, Y, w, Y], fill=(255, 255, 255, 230), width=2)
    im.paste(Image.alpha_composite(region, over).convert("RGB"), (x0, y0))
    d = ImageDraw.Draw(im)
    f = font(13, bold=True)
    for k in range(1, 10):
        X, Y = x0 + round(k * w / 10), y0 + round(k * h / 10)
        d.text((X, y1 - 11), str(100 * k), font=f, fill=(255, 255, 255), anchor="ms", stroke_width=2, stroke_fill=(0, 0, 0))
        d.text((x1 - 12, Y), str(100 * k), font=f, fill=(255, 255, 255), anchor="rm", stroke_width=2, stroke_fill=(0, 0, 0))
    d.text((x0 + 6, y1 - 11), "x", font=f, fill=(255, 230, 120), anchor="ls", stroke_width=2, stroke_fill=(0, 0, 0))
    d.text((x1 - 12, y0 + 26), "y", font=f, fill=(255, 230, 120), anchor="rm", stroke_width=2, stroke_fill=(0, 0, 0))


def compose_screen(obs: dict, *, task: str, active_arm: str, step: int, last_result: dict,
                   keys_legend: str, banner: str = "", rulers: bool = False) -> Image.Image:
    """Build the 1280 x 720 cell screen from a backend observation.

    ``rulers=True`` (cells with the goto pointer) adds the 0..1000 rulers and grid to the TOP
    camera and shows each arm's dot position in those units in the status chips.
    """
    im = Image.new("RGB", (SCREEN_W, SCREEN_H), (22, 24, 29))
    d = ImageDraw.Draw(im)

    # task banner
    title = f"TASK: {task}"
    d.rectangle([0, 0, SCREEN_W, 35], fill=(31, 35, 44))
    d.text((12, 8), title, font=font(17, bold=True, cjk=_has_cjk(title)), fill=(236, 238, 242))
    if banner:
        d.text((SCREEN_W - 12, 9), banner, font=font(15, bold=True), fill=(110, 220, 140), anchor="ra")

    # top camera with gripper markers
    x0, y0, x1, y1 = TOP_BOX
    top = obs["top"]
    th, tw = np.asarray(top).shape[:2]
    im.paste(_fit(top, x1 - x0, y1 - y0), (x0, y0))
    if rulers:
        _rulers(im)
    sx, sy = (x1 - x0) / tw, (y1 - y0) / th
    dots = {}  # arm -> its dot in goto units
    for m in obs.get("markers", []):
        p = m.get("ground_uv") if m.get("ground_uv") and m["ground_uv"][0] is not None else m["uv"]
        if p and p[0] is not None:
            dots[m["arm"]] = (round(p[0] / tw * 1000), round(p[1] / th * 1000))
    for m in obs.get("markers", []):
        u, v = m["uv"]
        if u is None or v is None:
            continue
        cx, cy = x0 + u * sx, y0 + v * sy
        if not (x0 - 40 <= cx <= x1 + 40 and y0 - 40 <= cy <= y1 + 40):
            continue
        col = ARM_COLORS.get(m["arm"], (255, 255, 255))
        active = m["arm"] == active_arm
        g = m.get("ground_uv")
        if g and g[0] is not None and math.hypot(g[0] - u, g[1] - v) > 3:
            gx, gy = x0 + g[0] * sx, y0 + g[1] * sy
            n = max(2, int(math.hypot(gx - cx, gy - cy) // 8))
            for k in range(0, n, 2):  # dashed drop line from the gripper to its table point
                a0, a1 = k / n, min(1.0, (k + 1) / n)
                d.line([cx + (gx - cx) * a0, cy + (gy - cy) * a0, cx + (gx - cx) * a1, cy + (gy - cy) * a1], fill=col, width=2)
            d.ellipse([gx - 6, gy - 6, gx + 6, gy + 6], fill=col, outline=(10, 10, 12), width=2)
            d.text((gx + 8, gy - 2), "L" if m["arm"] == "left" else "R", font=font(13, bold=True), fill=col,
                   stroke_width=2, stroke_fill=(10, 10, 12))
        r = 9 + 0.55 * max(0.0, float(m.get("z_cm", 0.0)))
        w = 4 if active else 2
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=w)
        d.line([cx - 7, cy, cx + 7, cy], fill=col, width=2)
        d.line([cx, cy - 7, cx, cy + 7], fill=col, width=2)
        tag = ("L" if m["arm"] == "left" else "R") + f" {m.get('z_cm', 0):.0f}cm"
        d.text((cx + r + 4, cy - r - 2), tag, font=font(15, bold=True), fill=col, stroke_width=2, stroke_fill=(10, 10, 12))
    title = "TOP CAMERA   w = image up   s = down   a = left   d = right"
    if rulers:
        title += "   goto(x,y): rulers 0-1000"
    d.text((x0 + 8, y0 + 6), title, font=font(14, bold=True), fill=(250, 250, 250), stroke_width=2, stroke_fill=(0, 0, 0))

    # wrist camera of the active arm
    wx0, wy0, wx1, wy1 = WRIST_BOX
    wrist = obs.get("wrist", {}).get(active_arm)
    if wrist is not None:
        im.paste(_fit(wrist, wx1 - wx0, wy1 - wy0), (wx0, wy0))
    col = ARM_COLORS.get(active_arm, (255, 255, 255))
    d.rectangle([wx0, wy0, wx1 - 1, wy1 - 1], outline=col, width=3)
    d.text((wx0 + 10, wy0 + 6), f"WRIST CAMERA - {active_arm.upper()} arm (active)", font=font(14, bold=True),
           fill=col, stroke_width=2, stroke_fill=(0, 0, 0))

    # status chips
    arms = obs.get("arms", {})
    prog = obs.get("progress", {})
    cy = wy1 + 10
    _chip(d, 806, cy, "Active arm", active_arm.upper(), col)
    _chip(d, 1042, cy, "Steps", str(step))
    for i, name in enumerate(("left", "right")):
        a = arms.get(name, {})
        yy = cy + 38 + i * 38
        held = " + PART" if a.get("holding") else ""
        _chip(d, 806, yy, f"{name.upper()} grip", f"{a.get('gripper', '?')}{held}", ARM_COLORS[name])
        if rulers and name in dots:
            _chip(d, 1042, yy, f"{name.upper()} at", f"{a.get('z_cm', 0):.0f}cm  {dots[name][0]},{dots[name][1]}", ARM_COLORS[name])
        else:
            _chip(d, 1042, yy, f"{name.upper()} height", f"{a.get('z_cm', 0):.0f} cm", ARM_COLORS[name])
    yy = cy + 38 * 3
    _chip(d, 806, yy, "In BLUE box", f"{prog.get('in_blue_box', 0)}", (120, 170, 255))
    _chip(d, 1042, yy, "In RED box", f"{prog.get('in_red_box', 0)}", (255, 130, 120))
    yy += 38
    done = bool(prog.get("success"))
    _chip(d, 806, yy, "Task done", "YES" if done else "no", (110, 220, 140) if done else (200, 204, 212), width=464)

    # result line + key legend
    by = TOP_BOX[3]
    d.rectangle([0, by, SCREEN_W, SCREEN_H], fill=(28, 31, 38))
    ok = last_result.get("ok", True)
    res = last_result.get("text") or "ready - press keys to act"
    d.text((12, by + 8), "LAST KEYS:", font=font(14, bold=True), fill=(150, 156, 168))
    d.text((104, by + 7), res[:150], font=font(15, bold=True, cjk=_has_cjk(res)), fill=(140, 230, 160) if ok else (255, 120, 110))
    d.text((12, by + 34), keys_legend, font=font(14), fill=(205, 209, 216))
    hint = ("goto(x,y) puts the active arm's dot on that ruler point. A batch stops at a refused key or a missed grasp. Use the wrist camera to check alignment."
            if rulers else
            "One key = one step. Read LAST KEYS and Steps after every action. Use the wrist camera to centre the gripper over a part before lowering.")
    d.text((12, by + 58), hint, font=font(13), fill=(140, 146, 158))
    return im


def encode_jpeg(im: Image.Image, quality: int = 82) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()
