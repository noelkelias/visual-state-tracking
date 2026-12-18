#!/usr/bin/env python3
"""Tracking the state of an object you cannot see: the tilt-box task.

This is the most robot-relevant task in VSTAT and it needs a different
architecture from everything else we built. A ball is placed in a box, the box
is CLOSED, and then tilted repeatedly. The question asks which corner the ball
ends in. The ball is never visible, so:

  * no tracker can follow it - there is nothing to segment
  * the final frame cannot answer the question
  * the answer exists only as a state that must be MAINTAINED

So the pipeline splits observation from state:

  observation   a frozen VLM reports, per sampled frame, which corner of the
                box is currently lowest (or that it is level). This is a static,
                single-frame question - the kind VLMs are good at.
  state update  code maintains the ball's corner: a ball rolls to the lowest
                corner, so each observed tilt updates the state. The model is
                never asked to remember anything.

Baselines: the same VLM asked the question directly over N uniform frames, and
a single-frame control. Both should fail, since the information is not present
in any frame - only in the sequence.

This is exactly the robot situation of a part inside a fixture or container:
you cannot see it, so you must carry its state through the manipulation.

Usage:
  python evaluation/unseen_object.py --videos data/tilt_box --task tilt_box \
      --qa data/meta/vstat_qa_clean.json --fps 2 --out tilt.json
"""
import argparse
import json
import pathlib
import re
import sys
import time
from collections import Counter

import cv2
import numpy as np

import sys, pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from infra.vlm_client import VLMClient, jpeg  # noqa: E402

TILT_PROMPT = """This is one frame from a video of a person holding a closed rectangular box.

Looking at the box from the camera's point of view, the four corners of its top face are numbered:
  1 = top-left (far-left)
  2 = top-right (far-right)
  3 = bottom-right (near-right)
  4 = bottom-left (near-left)

Which ONE of those four corners is currently the LOWEST, i.e. the corner the box is tilted down toward?

If the box looks level, answer 0.

Reply with a single digit 0, 1, 2, 3 or 4 and nothing else."""

DIRECT_PROMPT = """These {n} frames are in time order from a video.

{question}

Answer with the option letter alone."""


def sample(path, fps):
    cap = cv2.VideoCapture(str(path))
    src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(src / fps)))
    out = []
    for i in range(0, total, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if ok:
            out.append((round(i / src, 2), f))
    cap.release()
    return out


def start_corner(question):
    """The question states where the ball was placed, e.g. 'corner 1 (Top-Left)'."""
    m = re.search(r"corner\s+(\d)", question or "", re.I)
    return int(m.group(1)) if m else 1


def observe_tilts(br, frames, workers=4):
    """Per-frame: which corner is lowest (0 = level)."""
    import concurrent.futures as cf

    def one(item):
        t, f = item
        txt = br.ask([jpeg(f, max_side=900)], TILT_PROMPT, max_tokens=16) or ""
        m = re.findall(r"[0-4]", txt)
        return t, (int(m[-1]) if m else None)

    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        return sorted(ex.map(one, frames), key=lambda r: r[0])


def update_state(start, observations, min_run=2):
    """A ball rolls to the lowest corner; hold state while the box is level.

    `min_run` consecutive agreeing observations are required before committing a
    move, so one misread frame cannot corrupt the state.
    """
    corner = start
    run_val, run_len = None, 0
    trace = []
    for t, obs in observations:
        if obs in (None, 0):
            run_val, run_len = None, 0
        elif obs == run_val:
            run_len += 1
        else:
            run_val, run_len = obs, 1
        if run_val is not None and run_len >= min_run and corner != run_val:
            corner = run_val
            trace.append((t, corner))
    return corner, trace


def direct_vlm(br, path, question, n_frames=16):
    frames = sample(path, 30.0)
    idx = np.linspace(0, len(frames) - 1, min(n_frames, len(frames))).astype(int)
    imgs = [jpeg(frames[int(i)][1]) for i in idx]
    txt = br.ask(imgs, DIRECT_PROMPT.format(n=len(imgs), question=question),
                 max_tokens=64) or ""
    m = re.findall(r"\b([ABCD])\b", txt.upper())
    return m[-1] if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, type=pathlib.Path)
    ap.add_argument("--qa", required=True, type=pathlib.Path)
    ap.add_argument("--task", default="tilt_box")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--direct-frames", type=int, default=16)
    ap.add_argument("--model", default="anthropic.claude-sonnet-5-5")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("tilt.json"))
    args = ap.parse_args()

    qa = json.loads(args.qa.read_text())
    recs = [r for v in qa["data"].values() for r in v
            if r["source_task"] == args.task]
    by = {pathlib.Path(r["video_path"]).stem.split("_pt")[0]: r for r in recs}
    vids = [p for p in sorted(args.videos.glob("*.mp4"))
            if p.stem.split("_pt")[0] in by][: args.limit]
    br = VLMClient(args.model)
    print(f"{args.task}: {len(vids)} clips", flush=True)

    rows = []
    t0 = time.perf_counter()
    for i, vp in enumerate(vids, 1):
        rec = by[vp.stem.split("_pt")[0]]
        frames = sample(vp, args.fps)
        obs = observe_tilts(br, frames)
        start = start_corner(rec["question"])
        final, trace = update_state(start, obs)
        # map the corner number onto the offered choices
        pred = None
        for li, c in enumerate(rec["choices"]):
            if c.strip() == str(final):
                pred = "ABCD"[li]
        direct = direct_vlm(br, vp, rec["question"], args.direct_frames)
        rows.append(dict(video=vp.name, answer=rec["answer"], choices=rec["choices"],
                         start=start, final=final, pred=pred, ok=bool(pred == rec["answer"]),
                         direct=direct, direct_ok=bool(direct == rec["answer"]),
                         n_obs=len(obs), n_moves=len(trace),
                         obs=[o for _, o in obs]))
        print(f"[{i}/{len(vids)}] {vp.name} start={start} -> final={final} "
              f"pred={pred} gt={rec['answer']} {'OK' if rows[-1]['ok'] else ''} | "
              f"direct={direct} {'OK' if rows[-1]['direct_ok'] else ''} "
              f"moves={len(trace)} ({time.perf_counter()-t0:.0f}s)", flush=True)

    args.out.write_text(json.dumps(rows, indent=1))
    n = len(rows)
    y = [r["answer"] for r in rows]
    mode, mn = Counter(y).most_common(1)[0]

    def rep(name, key):
        ok = [r for r in rows if r[key.replace("_ok", "")] is not None] if key.endswith("_ok") else rows
        a = 100 * sum(r[key] for r in rows) / max(1, n)
        se = 100 * float(np.sqrt((a / 100) * (1 - a / 100) / max(1, n)))
        print(f"{name:<40}{a:5.1f}% +/- {se:4.1f}")

    print(f"\n=== {args.task}: tracking an object that is never visible (n={n}) ===")
    rep("observe + state update (ours)", "ok")
    rep(f"VLM direct, {args.direct_frames} frames", "direct_ok")
    print(f"{'answer prior':<40}{100*mn/n:5.1f}%  (always '{mode}')")
    print(f"{'random':<40}{25.0:5.1f}%")
    print(f"\ncalls={br.calls} tokens_in={br.in_tok} out={br.out_tok} "
          f"({time.perf_counter()-t0:.0f}s)")


if __name__ == "__main__":
    main()
