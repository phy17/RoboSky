#!/usr/bin/env python3
"""Replay an agent run's key batches on a cell, e.g. to re-record it at a higher resolution.

The cell must run the same scene and code (physics is deterministic for the same seed and the
same keys); start it with --cam_scale 2 --screen_scale 1.5 --jpeg_quality 95 --record_dir DIR to
get a sharp 1920x1080 recording of the very same episode. Every batch's result line is compared
with the original trace, so a replay that drifted is reported, not silently kept.

    python3 scripts/replay_run.py runs/isaac_hi3_gpt61terra_seed0/trace.jsonl --seed 0 \\
        --cell http://127.0.0.1:8780 --then "h" --then "1 goto(200,560) 2 goto(800,560)"

Retime the new recording with the original's frame times (same frames, same order), so the
video keeps the real pacing of the original run (model think time included):

    python3 scripts/replay_run.py --retime runs/rec_orig/frames.jsonl runs/rec_new/frames.jsonl
"""
import argparse
import json
import sys
import urllib.request


def call(cell, path, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(cell + path, data=data, headers={"Content-Type": "application/json"},
                                 method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def replay(args):
    rows = [json.loads(line) for line in open(args.trace, encoding="utf-8")]
    turns = [r for r in rows if "turn" in r and r.get("keys") and r.get("result")]
    call(args.cell, "/api/reset", {"seed": args.seed})
    same = 0
    for r in turns:
        call(args.cell, "/api/step", {"keys": r["keys"], "source": "agent"})
        got = call(args.cell, "/api/state")["last_result"].get("text", "")
        ok = got == r["result"]
        same += ok
        print(f"t{r['turn']:<3} {'same' if ok else 'DIFFERENT'}  {r['keys']}", flush=True)
        if not ok:
            print(f"      was: {r['result']}\n      now: {got}", flush=True)
    for keys in args.then:
        call(args.cell, "/api/step", {"keys": keys, "source": "agent"})
        print(f"then  {keys} -> {call(args.cell, '/api/state')['last_result'].get('text', '')}", flush=True)
    st = call(args.cell, "/api/state")
    print(f"replayed {len(turns)} batches, {same} with the same result; progress {st.get('progress')}", flush=True)
    return 0 if same == len(turns) else 1


def retime(orig_path, new_path):
    """Give the new recording the original's frame times, frame by frame (the steps must match)."""
    orig = [json.loads(line) for line in open(orig_path, encoding="utf-8")]
    new = [json.loads(line) for line in open(new_path, encoding="utf-8")]
    n = min(len(orig), len(new))
    bad = [i for i in range(n) if orig[i]["step"] != new[i]["step"]]
    if bad:
        raise SystemExit(f"step mismatch at frame {bad[0]}: {orig[bad[0]]} vs {new[bad[0]]}")
    for i in range(n):
        new[i]["t"] = orig[i]["t"]
        if "note" in orig[i]:
            new[i]["note"] = orig[i]["note"]
    with open(new_path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in new[:n])
    print(f"retimed {n} frames ({len(orig)} original, {len(new)} new)")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace", nargs="?")
    ap.add_argument("--cell", default="http://127.0.0.1:8780")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--then", action="append", default=[], help="extra key batches after the run (e.g. move the arms aside)")
    ap.add_argument("--retime", nargs=2, metavar=("ORIG_FRAMES", "NEW_FRAMES"))
    args = ap.parse_args()
    if args.retime:
        return retime(*args.retime)
    if not args.trace:
        ap.error("trace.jsonl required")
    return replay(args)


if __name__ == "__main__":
    sys.exit(main())
