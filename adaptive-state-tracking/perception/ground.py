#!/usr/bin/env python3
"""Stage A for funnel_ball and shuffle_puzzle: grounding, plus binding where needed.

These two environments extend the method beyond the one that worked:

  funnel_ball     6 balls, indexed left-to-right in the last frame before any
                  release; the answer is which ball took longest to fall through
                  the hole. Needs grounding + per-object timing, no binding
                  (identity is positional, as in the shell game).

  shuffle_puzzle  3x3 sliding puzzle; the answer is the final row/column of the
                  tile showing the letter "A". Identity here is by APPEARANCE,
                  not position, so this exercises the binding step we have not
                  used yet: number the grounded tiles, then ask the VLM which
                  number carries the letter. This is their Queen-of-Hearts case.

Binding follows the paper: a static question, asked on a frame where the
identifying evidence is visible, with the tracks drawn as numbered boxes.

Usage:
  python ground_envs.py --videos <dir> --qa <qa.json> --env shuffle_puzzle \
      --out boxes_puzzle.json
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

from infra.vlm_client import VLMClient, jpeg, parse_boxes  # noqa: E402

ENV_CFG = {
    "funnel_ball": dict(
        k=6, noun="BALL",
        prompt="""This frame is from a video of several small balls resting on a surface with a hole.

Find every BALL in this frame. Ignore the surface, the hole, the background and any other object.

For each ball give a bounding box as four numbers x0 y0 x1 y1, normalised to 0-1000 (top-left then bottom-right).

Reply with one line per ball, exactly as:
ball: x0 y0 x1 y1

No other text.""",
        bind=None),
    "real_shell": dict(
        k=3, noun="CUP",
        prompt="""This frame is from a real video of a shell game played on a table with identical paper cups.

Find every CUP in this frame. Ignore the table, the person, their hands, chairs and the background.

For each cup give a bounding box as four numbers x0 y0 x1 y1, normalised to 0-1000 (top-left then bottom-right).

Reply with one line per cup, exactly as:
cup: x0 y0 x1 y1

No other text.""",
        bind="""Each cup in this frame has been outlined and labelled with a number.

One of these cups has a smaller cup placed inside or under it.

Which numbered cup contains the smaller cup?

Reply with the number alone and nothing else."""),
    "shuffle_puzzle": dict(
        k=8, noun="TILE",
        prompt="""This frame is from a video of a 3x3 sliding-tile puzzle. Each tile is a square with a letter on it. One cell of the board is empty.

Find every TILE on the board. Ignore the board frame, the background and the empty cell.

For each tile give a bounding box as four numbers x0 y0 x1 y1, normalised to 0-1000 (top-left then bottom-right).

Reply with one line per tile, exactly as:
tile: x0 y0 x1 y1

No other text.""",
        bind="""Each tile on this board has been outlined and labelled with a number.

Which numbered tile shows the letter A?

Reply with the number alone and nothing else."""),
}


def frames_at(path, idxs):
    cap = cv2.VideoCapture(str(path))
    out = {}
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            out[int(i)] = f
    cap.release()
    return out


def separation(boxes):
    """Smallest gap between neighbouring box centres, in median box widths."""
    if len(boxes) < 2:
        return 0.0
    bs = sorted(boxes, key=lambda b: b[0])
    cx = [(b[0] + b[2]) / 2.0 for b in bs]
    w = float(np.median([b[2] - b[0] for b in bs])) or 1.0
    gaps = [cx[i + 1] - cx[i] for i in range(len(cx) - 1)]
    return min(gaps) / w


def ground(br, path, cfg, n_frames=8, min_gap=0.0, window_frac=1.0):
    """Box the objects on sampled frames and pick a frame to seed the tracker.

    The original rule was "earliest frame showing the most common number of
    boxes". That is not enough: the right COUNT of boxes does not mean the
    boxes are on DIFFERENT objects. On real footage the cups were 115-180 px
    wide but the chosen boxes were only 53-102 px apart, so two boxes sat on
    one cup and the tracker then followed that cup twice (minimum pairwise
    track distance 0.0 px on 9 of 10 clips, accuracy 10%).

    `min_gap` adds the missing requirement: neighbouring boxes must be at least
    that many box-widths apart. `window_frac` restricts candidates to the start
    of the clip, which matters when the read-out identifies its target by where
    it started -- a well-separated frame 70% of the way in would bind the wrong
    object.
    """
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    end = max(1, int(total * window_frac))
    idxs = np.unique(np.linspace(0, max(0, end - 1), n_frames).astype(int))
    got = frames_at(path, idxs)
    H, W = next(iter(got.values())).shape[:2]
    per = {}
    for i, f in sorted(got.items()):
        txt = br.ask([jpeg(f)], cfg["prompt"], max_tokens=600)
        per[i] = sorted(parse_boxes(txt, W, H), key=lambda b: b[0])
    counts = [len(b) for b in per.values() if b]
    modal = Counter(counts).most_common(1)[0][0] if counts else 0

    pframe, met = None, False
    if min_gap > 0:
        # earliest frame with the expected count AND properly separated boxes
        want = cfg.get("k", modal)
        for i in sorted(per):
            if len(per[i]) == want and separation(per[i]) >= min_gap:
                pframe, met = i, True
                break
        if pframe is None:  # fall back to the best-separated frame, and say so
            cands = [(i, separation(b)) for i, b in per.items()
                     if len(b) == want]
            pframe = max(cands, key=lambda c: c[1])[0] if cands else None
    if pframe is None:
        pframe = next((i for i in sorted(per) if len(per[i]) == modal), None)
    boxes = per.get(pframe, [])
    return dict(n_frames_total=total, fps=round(fps, 2), W=W, H=H,
                modal_instances=modal, prompt_frame=pframe,
                boxes={str(i): b for i, b in sorted(per.items())},
                prompt_boxes=boxes,
                separation=round(separation(boxes), 2),
                constraint_met=met)


def draw_numbered(frame, boxes):
    vis = frame.copy()
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        cv2.rectangle(vis, (int(x0), int(y0)), (int(x1), int(y1)), (0, 0, 255), 2)
        cv2.putText(vis, str(i), (int(x0) + 2, int(y0) + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3, cv2.LINE_AA)
        cv2.putText(vis, str(i), (int(x0) + 2, int(y0) + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def bind(br, path, g, cfg):
    """Static binding question on the prompt frame, tracks drawn as numbers."""
    if not cfg.get("bind") or not g.get("prompt_boxes"):
        return None, None
    f = frames_at(path, [g["prompt_frame"]]).get(g["prompt_frame"])
    if f is None:
        return None, None
    vis = draw_numbered(f, g["prompt_boxes"])
    txt = br.ask([jpeg(vis, max_side=1100)], cfg["bind"], max_tokens=64)
    m = re.search(r"\d+", txt or "")
    idx = int(m.group()) if m else None
    if idx is not None and not (0 <= idx < len(g["prompt_boxes"])):
        idx = None
    return idx, (txt or "")[:120]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, type=pathlib.Path)
    ap.add_argument("--qa", required=True, type=pathlib.Path)
    ap.add_argument("--env", required=True, choices=sorted(ENV_CFG),
                    help="which grounding/binding config to use")
    ap.add_argument("--task", default=None,
                    help="VSTAT source_task to select clips (defaults to --env); "
                         "needed because the real recorded shell game is "
                         "source_task 'shell_game' while the synthetic one is "
                         "'shell_game_rotate'")
    ap.add_argument("--model", default="anthropic.claude-sonnet-5-5")
    ap.add_argument("--min-gap", type=float, default=0.0,
                    help="require neighbouring boxes to be this many box-widths "
                         "apart; 0 keeps the original modal-count rule")
    ap.add_argument("--window-frac", type=float, default=1.0,
                    help="only consider frames in the first fraction of the "
                         "clip, for read-outs that identify the target by "
                         "where it started")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    args = ap.parse_args()

    cfg = ENV_CFG[args.env]
    qa = json.loads(args.qa.read_text())
    task = args.task or args.env
    recs = [r for v in qa["data"].values() for r in v if r["source_task"] == task]
    by = {pathlib.Path(r["video_path"]).stem.split("_pt")[0]: r for r in recs}
    vids = [p for p in sorted(args.videos.glob("*.mp4"))
            if p.stem.split("_pt")[0] in by][: args.limit]

    br = VLMClient(args.model)
    print(f"{args.env} (task={task}): {len(vids)} clips, "
          f"expecting ~{cfg['k']} {cfg['noun']}s",
          flush=True)
    out = {}
    t0 = time.perf_counter()
    for n, vp in enumerate(vids, 1):
        rec = by[vp.stem.split("_pt")[0]]
        try:
            g = ground(br, vp, cfg, min_gap=args.min_gap,
                       window_frac=args.window_frac)
            bidx, braw = bind(br, vp, g, cfg)
            g.update(bind_idx=bidx, bind_raw=braw)
        except Exception as e:                           # noqa: BLE001
            g = {"error": str(e)[:200]}
        g.update(answer=rec["answer"], choices=rec["choices"],
                 question=rec["question"])
        out[vp.name] = g
        print(f"[{n}/{len(vids)}] {vp.name} modal={g.get('modal_instances')} "
              f"bind={g.get('bind_idx')} {g.get('error','')}", flush=True)

    args.out.write_text(json.dumps(out, indent=1))
    modal = Counter(v.get("modal_instances") for v in out.values())
    bound = sum(1 for v in out.values() if v.get("bind_idx") is not None)
    print(f"\nwrote {args.out} ({time.perf_counter()-t0:.0f}s, {br.calls} calls)")
    print(f"modal instance counts: {dict(modal)}  (expected ~{cfg['k']})")
    if cfg.get("bind"):
        print(f"clips where the letter tile was bound: {bound}/{len(out)}")


if __name__ == "__main__":
    main()
