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
_ARM_PALETTE = ((64, 156, 255), (255, 140, 60))  # arms named otherwise (RBP/1 bridges): by position


def _arm_color(name, names=("left", "right")):
    if name in ARM_COLORS:
        return ARM_COLORS[name]
    names = list(names)
    return _ARM_PALETTE[names.index(name) % 2] if name in names else (255, 255, 255)


def _arm_tag(name):
    return {"left": "L", "right": "R"}.get(name, str(name)[:1].upper())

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


_SCALE = 1.0  # set by compose_screen(scale=...): the layout below is in 1280 x 720 units


def font(size: int, bold: bool = False, cjk: bool = False):
    return _font(max(1, round(size * _SCALE)), bold, cjk)


class _Scaled:
    """ImageDraw stand-in: draws the 1280 x 720 layout onto a canvas ``s`` times larger, so a
    recording can be rendered at 1920 x 1080 with sharp text instead of being upscaled."""

    def __init__(self, d: ImageDraw.ImageDraw, s: float):
        self.d, self.s = d, s

    def _xy(self, xy):
        s = self.s
        if xy and isinstance(xy[0], (tuple, list)):
            return [(p[0] * s, p[1] * s) for p in xy]
        return [v * s for v in xy]

    def _kw(self, kw):
        for k in ("width", "stroke_width", "radius"):
            if kw.get(k):
                kw[k] = max(1, round(kw[k] * self.s))
        return kw

    def line(self, xy, **kw):
        self.d.line(self._xy(xy), **self._kw(kw))

    def rectangle(self, xy, **kw):
        self.d.rectangle(self._xy(xy), **self._kw(kw))

    def rounded_rectangle(self, xy, **kw):
        self.d.rounded_rectangle(self._xy(xy), **self._kw(kw))

    def ellipse(self, xy, **kw):
        self.d.ellipse(self._xy(xy), **self._kw(kw))

    def polygon(self, xy, **kw):
        self.d.polygon(self._xy(xy), **self._kw(kw))

    def text(self, xy, text, **kw):
        self.d.text((xy[0] * self.s, xy[1] * self.s), text, **self._kw(kw))


def _box(b, s: float) -> tuple:
    return tuple(round(v * s) for v in b)


@lru_cache(maxsize=64)
def _font(size: int, bold: bool = False, cjk: bool = False):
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
    return im.resize((w, h), Image.BILINEAR if _SCALE == 1.0 else Image.LANCZOS)


def _chip(d, x: int, y: int, label: str, value: str, color=(230, 232, 236), width: int = 228) -> None:
    d.rounded_rectangle([x, y, x + width, y + 30], radius=7, fill=(36, 39, 46), outline=(70, 74, 84))
    d.text((x + 9, y + 7), label, font=font(14), fill=(150, 156, 168))
    d.text((x + width - 9, y + 6), value, font=font(15, bold=True), fill=color, anchor="ra")


def _rulers(im: Image.Image, s: float = 1.0) -> None:
    """Grid + rulers on the TOP camera: goto coordinates, 0..1000 on both axes.

    x runs left -> right (labels on the bottom edge), y top -> bottom (labels on the right
    edge), with faint grid lines every 100 so a model can read a position off the picture.
    """
    x0, y0, x1, y1 = TOP_BOX
    w, h = x1 - x0, y1 - y0
    region = im.crop(_box(TOP_BOX, s)).convert("RGBA")
    over = Image.new("RGBA", region.size, (0, 0, 0, 0))
    g = _Scaled(ImageDraw.Draw(over), s)
    for k in range(1, 10):
        X, Y = round(k * w / 10), round(k * h / 10)
        g.line([X, 0, X, h], fill=(255, 255, 255, 44 if k != 5 else 70), width=1)
        g.line([0, Y, w, Y], fill=(255, 255, 255, 44 if k != 5 else 70), width=1)
    for k in range(1, 20):  # ticks every 50 on the labelled edges
        L = 9 if k % 2 == 0 else 5
        X, Y = round(k * w / 20), round(k * h / 20)
        g.line([X, h - L, X, h], fill=(255, 255, 255, 230), width=2)
        g.line([w - L, Y, w, Y], fill=(255, 255, 255, 230), width=2)
    im.paste(Image.alpha_composite(region, over).convert("RGB"), _box((x0, y0), s))
    d = _Scaled(ImageDraw.Draw(im), s)
    f = font(13, bold=True)
    for k in range(1, 10):
        X, Y = x0 + round(k * w / 10), y0 + round(k * h / 10)
        d.text((X, y1 - 11), str(100 * k), font=f, fill=(255, 255, 255), anchor="ms", stroke_width=2, stroke_fill=(0, 0, 0))
        d.text((x1 - 12, Y), str(100 * k), font=f, fill=(255, 255, 255), anchor="rm", stroke_width=2, stroke_fill=(0, 0, 0))
    d.text((x0 + 6, y1 - 11), "x", font=f, fill=(255, 230, 120), anchor="ls", stroke_width=2, stroke_fill=(0, 0, 0))
    d.text((x1 - 12, y0 + 26), "y", font=f, fill=(255, 230, 120), anchor="rm", stroke_width=2, stroke_fill=(0, 0, 0))


def compose_screen(obs: dict, *, task: str, active_arm: str, step: int, last_result: dict,
                   keys_legend: str, banner: str = "", rulers: bool = False, scale: float = 1.0,
                   view: tuple = ("wrist",), show_progress: bool = True) -> Image.Image:
    """Build the 1280 x 720 cell screen from a backend observation.

    ``rulers=True`` (cells with the goto pointer) adds the 0..1000 rulers and grid to the TOP
    camera and shows each arm's dot position in those units in the status chips.
    ``scale`` draws the same layout ``scale`` times larger (1.5 = 1920 x 1080, for recordings).
    ``view`` picks the right panel: the active arm's wrist camera (default), ``("camera", name)``
    for another camera in ``obs["cameras"]``, or ``("zoom", x, y)`` for a 3x close-up of the TOP
    camera around ruler point (x, y).
    """
    global _SCALE
    _SCALE = float(scale)
    try:
        return _compose(obs, task=task, active_arm=active_arm, step=step, last_result=last_result,
                        keys_legend=keys_legend, banner=banner, rulers=rulers, s=float(scale), view=tuple(view or ("wrist",)),
                        show_progress=show_progress)
    finally:
        _SCALE = 1.0


def _zoom_crop(top, x: float, y: float, pw: int, ph: int, factor: float = 3.0):
    """Crop of the top image around ruler point (x, y), 1/factor of its width, with the panel's
    aspect ratio; returns (image, (x_lo, x_hi, y_lo, y_hi) in ruler units)."""
    arr = np.asarray(top)
    th, tw = arr.shape[:2]
    cw = tw / factor
    ch = min(th, cw * ph / pw)
    cx, cy = x / 1000 * tw, y / 1000 * th
    l = min(max(0.0, cx - cw / 2), tw - cw)
    t = min(max(0.0, cy - ch / 2), th - ch)
    crop = Image.fromarray(arr[int(t):int(t + ch), int(l):int(l + cw)])
    span = (round(l / tw * 1000), round((l + cw) / tw * 1000), round(t / th * 1000), round((t + ch) / th * 1000))
    return crop, span


def _compose(obs, *, task, active_arm, step, last_result, keys_legend, banner, rulers, s, view=("wrist",), show_progress=True):
    im = Image.new("RGB", (round(SCREEN_W * s), round(SCREEN_H * s)), (22, 24, 29))
    d = _Scaled(ImageDraw.Draw(im), s)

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
    im.paste(_fit(top, round((x1 - x0) * s), round((y1 - y0) * s)), _box((x0, y0), s))
    if rulers:
        _rulers(im, s)
    sx, sy = (x1 - x0) / tw, (y1 - y0) / th
    targets = obs.get("targets", [])
    if targets:  # spots to fill ("hi" scene: squares and a circle): tinted white with a centre cross, green once filled
        over = Image.new("RGBA", im.size, (0, 0, 0, 0))
        od = _Scaled(ImageDraw.Draw(over), s)
        for t in targets:
            poly = [(x0 + u * sx, y0 + v * sy) for u, v in t["poly"] if u is not None and not math.isnan(u)]
            if len(poly) < 4:
                continue
            if t.get("filled"):
                od.polygon(poly, outline=(90, 220, 120, 255), width=3)
                continue
            od.polygon(poly, fill=(255, 255, 255, 90), outline=(255, 255, 255, 255), width=3)
            cx, cy = sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly)
            od.line([cx - 5, cy, cx + 5, cy], fill=(30, 30, 34, 255), width=2)
            od.line([cx, cy - 5, cx, cy + 5], fill=(30, 30, 34, 255), width=2)
        im.paste(Image.alpha_composite(im.convert("RGBA"), over).convert("RGB"))
        d = _Scaled(ImageDraw.Draw(im), s)
    arm_names = list(obs.get("arms") or {})[:2] or ["left", "right"]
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
        col = _arm_color(m["arm"], arm_names)
        active = m["arm"] == active_arm
        g = m.get("ground_uv")
        if g and g[0] is not None and math.hypot(g[0] - u, g[1] - v) > 3:
            gx, gy = x0 + g[0] * sx, y0 + g[1] * sy
            n = max(2, int(math.hypot(gx - cx, gy - cy) // 8))
            for k in range(0, n, 2):  # dashed drop line from the gripper to its table point
                a0, a1 = k / n, min(1.0, (k + 1) / n)
                d.line([cx + (gx - cx) * a0, cy + (gy - cy) * a0, cx + (gx - cx) * a1, cy + (gy - cy) * a1], fill=col, width=2)
            d.ellipse([gx - 6, gy - 6, gx + 6, gy + 6], fill=col, outline=(10, 10, 12), width=2)
            d.text((gx + 8, gy - 2), _arm_tag(m["arm"]), font=font(13, bold=True), fill=col,
                   stroke_width=2, stroke_fill=(10, 10, 12))
        r = 9 + 0.55 * max(0.0, float(m.get("z_cm", 0.0)))
        w = 4 if active else 2
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=w)
        d.line([cx - 7, cy, cx + 7, cy], fill=col, width=2)
        d.line([cx, cy - 7, cx, cy + 7], fill=col, width=2)
        tag = _arm_tag(m["arm"]) + f" {m.get('z_cm', 0):.0f}cm"
        d.text((cx + r + 4, cy - r - 2), tag, font=font(15, bold=True), fill=col, stroke_width=2, stroke_fill=(10, 10, 12))
    title = "TOP CAMERA   w = image up   s = down   a = left   d = right"
    if rulers:
        title += "   goto(x,y): rulers 0-1000"
    d.text((x0 + 8, y0 + 6), title, font=font(14, bold=True), fill=(250, 250, 250), stroke_width=2, stroke_fill=(0, 0, 0))

    # right panel: the wrist camera of the active arm, another camera, or a close-up (view)
    wx0, wy0, wx1, wy1 = WRIST_BOX
    pw, ph = round((wx1 - wx0) * s), round((wy1 - wy0) * s)
    col = _arm_color(active_arm, arm_names)
    panel, label, span = obs.get("wrist", {}).get(active_arm), f"WRIST CAMERA - {active_arm.upper()} arm (active)", None
    if view[0] == "camera" and (obs.get("cameras") or {}).get(view[1]) is not None:
        panel, label, col = obs["cameras"][view[1]], f"{view[1].upper()} CAMERA   (look(wrist) to go back)", (235, 235, 240)
    elif view[0] == "zoom":
        panel, span = _zoom_crop(top, view[1], view[2], pw, ph)
        label, col = f"ZOOM 3x at ({view[1]},{view[2]})   (wrist camera returns at the next move)", (235, 235, 240)
    if panel is not None:
        im.paste(_fit(panel, pw, ph), _box((wx0, wy0), s))
    if span:  # ruler readings along the close-up's edges, so positions can be read off it too
        xl, xh, yl, yh = span
        for k in range(5):
            fx = k / 4
            d.text((wx0 + 4 + fx * (wx1 - wx0 - 40), wy1 - 20), str(round(xl + fx * (xh - xl))), font=font(12, bold=True),
                   fill=(255, 235, 120), stroke_width=2, stroke_fill=(0, 0, 0))
            d.text((wx1 - 36, wy0 + 28 + fx * (wy1 - wy0 - 72)), str(round(yl + fx * (yh - yl))), font=font(12, bold=True),
                   fill=(255, 235, 120), stroke_width=2, stroke_fill=(0, 0, 0))
    d.rectangle([wx0, wy0, wx1 - 1, wy1 - 1], outline=col, width=3)
    d.text((wx0 + 10, wy0 + 6), label, font=font(14, bold=True), fill=col, stroke_width=2, stroke_fill=(0, 0, 0))
    col = _arm_color(active_arm, arm_names)

    # status chips
    arms = obs.get("arms", {})
    prog = obs.get("progress", {})
    cy = wy1 + 10
    _chip(d, 806, cy, "Active arm", active_arm.upper(), col)
    _chip(d, 1042, cy, "Steps", str(step))
    for i, name in enumerate(arm_names):
        a = arms.get(name, {})
        yy = cy + 38 + i * 38
        held = " + PART" if a.get("holding") else ""
        acol = _arm_color(name, arm_names)
        _chip(d, 806, yy, f"{name.upper()} grip", f"{a.get('gripper', '?')}{held}", acol)
        if rulers and name in dots:
            _chip(d, 1042, yy, f"{name.upper()} at", f"{a.get('z_cm', 0):.0f}cm  {dots[name][0]},{dots[name][1]}", acol)
        else:
            _chip(d, 1042, yy, f"{name.upper()} height", f"{a.get('z_cm', 0):.0f} cm", acol)
    yy = cy + 38 * 3
    if not show_progress:  # self-judged runs: no progress and no "Task done" verdict on the screen
        pass
    elif prog.get("chips"):  # a bridge's own progress readouts: [[label, value], ...] (up to 2)
        chips = [c for c in prog["chips"] if isinstance(c, (list, tuple)) and len(c) == 2][:2]
        for k, (label, value) in enumerate(chips):
            _chip(d, 806 + 236 * k, yy, str(label)[:22], str(value)[:14], (255, 190, 90), width=464 if len(chips) == 1 else 228)
    elif "cells_filled" in prog:
        _chip(d, 806, yy, "Hi spots filled", f"{prog['cells_filled']} / {prog.get('cells_total', 0)}", (255, 160, 70), width=464)
    else:
        _chip(d, 806, yy, "In BLUE box", f"{prog.get('in_blue_box', 0)}", (120, 170, 255))
        _chip(d, 1042, yy, "In RED box", f"{prog.get('in_red_box', 0)}", (255, 130, 120))
    yy += 38
    done = bool(prog.get("success"))
    if show_progress:
        _chip(d, 806, yy, "Task done", "YES" if done else "no", (110, 220, 140) if done else (200, 204, 212), width=464)
    if obs.get("sketch"):
        _sketch(d, 806, (yy + 38) if show_progress else cy + 38 * 3, 1270, TOP_BOX[3] - 6, obs["sketch"])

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


def _sketch(d, x0: float, y0: float, x1: float, y1: float, pattern) -> None:
    """A goal sketch: the SHAPE to build ("X" = a cube, "O" = the ball, "." = empty), not where or how big."""
    if y1 - y0 < 50:
        return
    d.rounded_rectangle([x0, y0, x1, y1], radius=7, fill=(36, 39, 46), outline=(70, 74, 84))
    d.text((x0 + 9, y0 + 7), "SKETCH", font=font(14, bold=True), fill=(255, 190, 90))
    for k, line in enumerate(("square = one cube, dot = the ball", "shape only: where on the table", "and how big is up to you")):
        d.text((x0 + 9, y0 + 28 + 18 * k), line, font=font(13), fill=(170, 176, 188))
    rows, cols = len(pattern), max(len(r) for r in pattern)
    ax0, ax1, ay0, ay1 = x0 + 250, x1 - 12, y0 + 8, y1 - 8
    pitch = min((ax1 - ax0) / cols, (ay1 - ay0) / (rows + 0.3))
    size = pitch * 0.8
    ox = ax0 + ((ax1 - ax0) - pitch * cols) / 2
    oy = ay0 + ((ay1 - ay0) - pitch * rows) / 2
    for r, line in enumerate(pattern):
        for c, ch in enumerate(line):
            px, py = ox + c * pitch + (pitch - size) / 2, oy + r * pitch + (pitch - size) / 2
            if ch == "X":
                d.rectangle([px, py, px + size, py + size], fill=(255, 160, 40), outline=(150, 85, 15), width=1)
            elif ch == "O":
                rr, mx, my = size * 0.45, px + size / 2, py + size / 2 - pitch * 0.2
                d.ellipse([mx - rr, my - rr, mx + rr, my + rr], fill=(255, 160, 40), outline=(150, 85, 15), width=1)


def encode_jpeg(im: Image.Image, quality: int = 82) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()
