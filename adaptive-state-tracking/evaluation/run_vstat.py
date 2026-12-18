#!/usr/bin/env python3
"""Run the fixed tracker + state-type-conditioned read-out on several VSTAT
environments, so the conditioning claim is tested rather than asserted.

Why this matters for the contribution. Our stated contribution is that the
read-out operator should be selected by the question's state TYPE, with the
tracks shared across types. So far that has only been shown for one operator
(`location_atomic`) on one environment (the shell game), which demonstrates the
pipeline but not the conditioning. This runs:

  shell_game_rotate  location / atomic      -> location_atomic
  funnel_ball        location / dictionary  -> order_by_duration
  dice               count    / atomic      -> count_transitions
  hockey             location / atomic      -> location_atomic

Same grounding, same tracker, same tracks; only the operator changes. If
conditioning is doing real work, the matched operator should beat the others on
each environment - which is the ablation this script also runs (`--cross` scores
every operator on every environment).

Tracking uses the two fixes established on real video: BOX prompts (point
prompts let a low-contrast mask grow into the background) and chunked
propagation (SAM 2's processor tensorises a whole session, so memory bounds
frame rate rather than compute).

Usage:
  python run_envs.py --videos data --boxes boxes_dice.json --env dice \
      --fps 12 --out dice_readout.json [--cross 1]
"""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

import argparse
import json
import pathlib
import sys
import time
from collections import Counter

import numpy as np

from perception.frames import read_frames  # noqa: E402
from perception.segment import load_sam2, track_chunked  # noqa: E402
from readout import (OPERATORS, answer_letter, as_tracks,  # noqa: E402
                           pick_operator)

# state element / structure per environment, from VSTAT's own labels
ENV_STATE = {
    "shell_game_rotate": ("location", "atomic"),
    "shell_game": ("location", "atomic"),
    "funnel_ball": ("location", "dictionary"),
    "dice": ("count", "atomic"),
    "hockey": ("location", "atomic"),
    "tilt_v2": ("location", "atomic"),
    "shuffle_puzzle": ("location", "atomic"),
}
# how many objects the read-out expects to index, and the default target
ENV_TARGET = {"shell_game_rotate": 1, "shell_game": 1, "hockey": 1,
              "funnel_ball": None, "dice": None}


def score(rows, key="ok"):
    n = len(rows)
    if not n:
        return float("nan"), float("nan"), 0
    a = 100 * sum(r[key] for r in rows) / n
    se = 100 * float(np.sqrt((a / 100) * (1 - a / 100) / n))
    return a, se, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, type=pathlib.Path)
    ap.add_argument("--boxes", required=True, type=pathlib.Path)
    ap.add_argument("--env", required=True)
    ap.add_argument("--fps", type=float, default=12.0)
    ap.add_argument("--size", default="tiny")
    ap.add_argument("--max-side", type=int, default=448)
    ap.add_argument("--cap-frames", type=int, default=480)
    ap.add_argument("--window", type=int, default=280)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--cross", type=int, default=1,
                    help="also score every other operator, as the ablation "
                         "that tests whether conditioning matters")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    args = ap.parse_args()

    B = json.loads(args.boxes.read_text())
    names = [n for n in sorted(B) if B[n].get("prompt_boxes")][: args.limit]
    model, proc, dev, dt = load_sam2(args.size, args.dtype)
    element, structure = ENV_STATE.get(args.env, ("location", "atomic"))
    print(f"{args.env}: {len(names)} clips | state=({element},{structure}) "
          f"fps={args.fps}", flush=True)

    rows, t0 = [], time.perf_counter()
    for i, name in enumerate(names, 1):
        rec = B[name]
        cand = sorted(args.videos.rglob(name.split(".")[0] + "*.mp4"))
        if not cand:
            print(f"[{i}/{len(names)}] {name} NO VIDEO", flush=True)
            continue
        t1 = time.perf_counter()
        frames, src, scale = read_frames(
            cand[0], args.fps, args.max_side, False, args.cap_frames,
            start_frame=rec.get("prompt_frame") or 0)
        tr, rej, _ = track_chunked(
            model, proc, dev, frames, rec["prompt_boxes"], scale,
            mode="box", dt=dt, window=args.window)
        tracks = as_tracks({str(k): {str(f): v for f, v in t.items()}
                            for k, t in tr.items()})
        q = rec.get("question", "")
        chosen = pick_operator(q, element, structure)
        tgt = ENV_TARGET.get(args.env)
        if tgt is None:
            tgt = rec.get("bind_idx")
            tgt = 0 if tgt is None else int(tgt)

        per_op = {}
        ops = sorted(OPERATORS) if args.cross else [chosen]
        for op in ops:
            try:
                r = OPERATORS[op](tracks, target=tgt)
            except Exception:                              # noqa: BLE001
                r = None
            pred = answer_letter((r or {}).get("word"), rec["choices"]) \
                if r else None
            per_op[op] = dict(pred=pred, ok=bool(pred == rec["answer"]),
                              raw={k: v for k, v in (r or {}).items()
                                   if k != "durations"})
        rows.append(dict(video=name, answer=rec["answer"],
                         choices=rec["choices"], chosen_operator=chosen,
                         pred=per_op[chosen]["pred"], ok=per_op[chosen]["ok"],
                         n_frames=len(frames), n_tracks=len(tr),
                         per_operator=per_op))
        print(f"[{i}/{len(names)}] {name} op={chosen} "
              f"pred={per_op[chosen]['pred']} gt={rec['answer']} "
              f"{'OK' if per_op[chosen]['ok'] else ''} "
              f"({time.perf_counter()-t1:.1f}s)", flush=True)

    args.out.write_text(json.dumps(rows, indent=2))
    if not rows:
        print("nothing scored")
        return
    y = [r["answer"] for r in rows]
    mode, mn = Counter(y).most_common(1)[0]
    a, se, n = score(rows)
    print(f"\n=== {args.env} | state=({element},{structure}) n={n} ===")
    print(f"{'matched operator (' + rows[0]['chosen_operator'] + ')':<40}"
          f"{a:5.1f}% +/- {se:4.1f}")
    if args.cross:
        print("  cross-operator ablation (same tracks, operator swapped):")
        for op in sorted(OPERATORS):
            sub = [dict(ok=r["per_operator"][op]["ok"]) for r in rows]
            aa, ss, _ = score(sub)
            tag = "  <- matched" if op == rows[0]["chosen_operator"] else ""
            print(f"    {op:<36}{aa:5.1f}% +/- {ss:4.1f}{tag}")
    print(f"{'answer prior':<40}{100*mn/len(y):5.1f}%  (always '{mode}')")
    print(f"{'chance':<40}{100/max(2, len(rows[0]['choices'])):5.1f}%")
    print(f"\ntotal {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
