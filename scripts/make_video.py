#!/usr/bin/env python3
"""Turn a recorded run into an MP4 (needs ffmpeg).

Two inputs are understood:
  * a cell recording (``--record-dir`` of the cell server): frames.jsonl + one JPEG per frame;
  * an agent run (``scripts/screen_agent.js --save-frames``): frames/turn_*.jpg + trace.jsonl.

Each frame stays on screen for as long as it really did (``--speed 4`` plays 4x faster).

    python3 scripts/make_video.py runs/sim_gpt61terra_seed3 --out demo.mp4 --speed 1
"""
import argparse
import json
import os
import shutil
import subprocess
import tempfile


def frames_from_cell_record(d):
    rows = [json.loads(line) for line in open(os.path.join(d, "frames.jsonl"), encoding="utf-8")]
    return [(os.path.join(d, r["file"]), r["t"]) for r in rows]


def frames_from_agent_run(d):
    trace = [json.loads(line) for line in open(os.path.join(d, "trace.jsonl"), encoding="utf-8")]
    turns = {r["turn"]: r["t"] / 1000.0 for r in trace if "turn" in r and "t" in r}  # agent traces use ms
    out = []
    fdir = os.path.join(d, "frames")
    for name in sorted(os.listdir(fdir)):
        if name.startswith("turn_") and name.endswith(".jpg"):
            n = int(name[5:9])
            if n in turns:
                out.append((os.path.join(fdir, name), turns[n]))
    final = os.path.join(fdir, "final.jpg")
    if os.path.exists(final) and out:
        out.append((final, out[-1][1] + 2.0))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--out", default="")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed-up")
    ap.add_argument("--hold-last", type=float, default=3.0, help="seconds to hold the final frame")
    ap.add_argument("--max-frame-s", type=float, default=8.0, help="cap any single frame's display time (before speed-up)")
    ap.add_argument("--hq", action="store_true",
                    help="for publishing: 1080p (lanczos upscale keeps the small screen text sharp), CRF 16, light sharpening")
    ap.add_argument("--crf", type=int, default=None, help="x264 quality (lower = better; default 22, 16 with --hq)")
    ap.add_argument("--height", type=int, default=None, help="scale to this height (default: as recorded, 1080 with --hq)")
    args = ap.parse_args()
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not found")
    d = args.run_dir
    frames = frames_from_cell_record(d) if os.path.exists(os.path.join(d, "frames.jsonl")) else frames_from_agent_run(d)
    if len(frames) < 2:
        raise SystemExit("not enough frames")
    out = args.out or os.path.join(d, f"video_x{args.speed:g}.mp4")
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as lst:
        for (path, t), (_next, t_next) in zip(frames, frames[1:]):
            dur = min(max(t_next - t, 0.04), args.max_frame_s) / args.speed
            lst.write(f"file '{os.path.abspath(path)}'\nduration {dur:.3f}\n")
        lst.write(f"file '{os.path.abspath(frames[-1][0])}'\nduration {args.hold_last:.3f}\n")
        lst.write(f"file '{os.path.abspath(frames[-1][0])}'\n")
        list_path = lst.name
    height = args.height if args.height is not None else (1080 if args.hq else 0)
    vf = ["fps=30"]
    if height:
        vf.append(f"scale=-2:{height}:flags=lanczos")
    if args.hq:
        vf.append("unsharp=5:5:0.5:3:3:0.0")  # undo some of the recording's JPEG softness (luma only)
    vf.append("format=yuv420p")
    crf = args.crf if args.crf is not None else (16 if args.hq else 22)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", list_path,
           "-vf", ",".join(vf), "-c:v", "libx264", "-preset", "slow" if args.hq else "medium", "-crf", str(crf),
           "-movflags", "+faststart", out]
    subprocess.run(cmd, check=True)
    os.unlink(list_path)
    total = sum(min(max(b[1] - a[1], 0.04), args.max_frame_s) for a, b in zip(frames, frames[1:])) / args.speed + args.hold_last
    print(f"{out}: {len(frames)} frames, {total:.1f} s")


if __name__ == "__main__":
    main()
