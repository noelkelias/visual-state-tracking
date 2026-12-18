#!/usr/bin/env python3
"""Run the perception pipeline on a set of clips and score the answers.

This is the driver: it reads frames, prompts the segmenter from the grounded
boxes, propagates masks, and reads out a location answer. The pieces live in
frames.py, prompts.py, segment.py and readout_location.py; everything here is
argument handling and reporting.

The configuration that matters is exposed as flags, because each one was an
experiment:
  --fps            temporal density, the dominant factor for identical objects
                   (32% at 6 fps, 100% at 24 fps on the synthetic shell game)
  --prompt-mode    box prompts avoid the background capture that point prompts
                   cause on low-contrast scenes
  --clahe          local contrast enhancement for white-on-white footage
  --window         frames per segmenter session, which bounds GPU memory and so
                   decouples frame rate from clip length
  --size           segmenter capacity; recovers about half of what density does

Usage:
  python perception/track.py --videos data/shell --boxes boxes.json --fps 24
"""

import argparse
import json
import pathlib
import time
from collections import Counter

import numpy as np

from .frames import read_frames
from .readout_location import read_out
from .segment import DTYPES, load_sam2, track_chunked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, type=pathlib.Path)
    ap.add_argument("--boxes", required=True, type=pathlib.Path)
    ap.add_argument("--fps", type=float, default=6.0)
    ap.add_argument("--size", default="large", choices=sorted(HF_IDS))
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--clahe", type=int, default=1)
    ap.add_argument("--window", type=int, default=300,
                    help="frames per SAM 2 session; bounds GPU memory so the "
                         "frame rate can be raised independently of clip "
                         "length (the processor tensorises a whole session at "
                         "1024x1024, which is what overflows a 22 GB GPU)")
    ap.add_argument("--dtype", default="float32",
                    choices=sorted(("float32", "bfloat16", "float16")),
                    help="bfloat16 halves video-session memory, which is what "
                         "bounds dense sampling on long clips")
    ap.add_argument("--neg-points", type=int, default=4,
                    help="negative prompts on the table around each cup; 0 "
                         "reproduces the table-capture failure")
    ap.add_argument("--prompt-mode", default="box",
                    choices=("point", "box", "both"),
                    help="how SAM 2 is seeded from the grounded boxes")
    ap.add_argument("--area-mult", type=float, default=6.0,
                    help="reject a mask larger than this multiple of its "
                         "grounded box area (table capture)")
    ap.add_argument("--cap-frames", type=int, default=400)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--offset", type=int, default=0,
                    help="skip this many clips first, so one config can be "
                         "split across machines")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("fix.json"))
    args = ap.parse_args()

    B = json.loads(args.boxes.read_text())
    names = [n for n in sorted(B) if B[n].get("prompt_boxes")]
    names = names[args.offset: args.offset + args.limit]
    model, proc, dev, dt = load_sam2(args.size, args.dtype)
    print(f"{len(names)} clips | fps={args.fps} size={args.size} "
          f"max_side={args.max_side} clahe={bool(args.clahe)} "
          f"prompt={args.prompt_mode} {args.tag}",
          flush=True)

    out, hits, n, covs = {}, 0, 0, []
    t0 = time.perf_counter()
    for i, name in enumerate(names, 1):
        rec = B[name]
        cand = sorted(args.videos.glob(name.split(".")[0] + "*.mp4"))
        if not cand:
            print(f"[{i}/{len(names)}] {name} NO VIDEO", flush=True)
            continue
        t1 = time.perf_counter()
        frames, src, scale = read_frames(cand[0], args.fps, args.max_side,
                                         bool(args.clahe), args.cap_frames,
                                         start_frame=rec.get("prompt_frame") or 0)
        tr, rej, used_mode = track_chunked(
            model, proc, dev, frames, rec["prompt_boxes"], scale,
            n_neg=args.neg_points, area_mult=args.area_mult,
            mode=args.prompt_mode, dt=dt, window=args.window)
        # Target index 1 is the centre cup, which is where the recording
        # protocol places the small cup at the start. Driving this from the
        # binding stage instead was MEASURED and is worse - 6/10 -> 4/10 sparse
        # and 4/10 -> 3/10 dense - because binding on real video never selects
        # cup 2 and splits between 0 and 1, i.e. it is guessing. So the protocol
        # prior is used and the binding output is recorded but not trusted.
        bidx = rec.get("bind_idx")
        tgt = 1
        pred, ch, ncom = read_out(tr, rec["choices"], target=tgt)
        cov = {j: len(t) for j, t in tr.items()}
        mincov = min(cov.values()) if cov else 0
        covs.append(mincov / max(1, len(frames)))
        ok = pred == rec["answer"]
        n += 1
        hits += int(ok)
        out[name] = dict(answer=rec["answer"], choices=rec["choices"],
                         bind_idx=bidx, target=tgt,
                         prompt_frame=rec.get("prompt_frame"),
                         separation=rec.get("separation"),
                         constraint_met=rec.get("constraint_met"),
                         n_frames=len(frames), pred=pred, ok=bool(ok),
                         order_changes=ch, n_common=ncom,
                         coverage={str(k): v for k, v in cov.items()},
                         min_cov_frac=round(mincov / max(1, len(frames)), 3),
                         rejected={str(k): v for k, v in rej.items()},
                         mask_areas={str(j): (int(np.median(
                             [v[2] for v in t.values()])) if t else 0)
                             for j, t in tr.items()},
                         cfg=dict(fps=args.fps, size=args.size,
                                  max_side=args.max_side,
                                  clahe=bool(args.clahe),
                                  neg_points=args.neg_points,
                                  area_mult=args.area_mult,
                                  prompt_mode=used_mode),
                         tracks={str(j): {str(f): v for f, v in t.items()}
                                 for j, t in tr.items()})
        med = out[name]["mask_areas"]
        print(f"[{i}/{len(names)}] {name} f={len(frames)} "
              f"mincov={mincov}/{len(frames)} changes={ch} "
              f"areas={list(med.values())} rej={list(rej.values())} "
              f"pred={pred} gt={rec['answer']} {'OK' if ok else ''} "
              f"({time.perf_counter()-t1:.1f}s)", flush=True)

    args.out.write_text(json.dumps(out, indent=1))
    if not n:
        print("nothing scored")
        return
    acc = 100 * hits / n
    se = 100 * float(np.sqrt((acc / 100) * (1 - acc / 100) / n))
    y = [v["answer"] for v in out.values()]
    mode, mn = Counter(y).most_common(1)[0]
    print(f"\n=== real recorded shell game | size={args.size} "
          f"max_side={args.max_side} clahe={bool(args.clahe)} ===")
    print(f"{'accuracy':<34}{acc:5.1f}% +/- {se:4.1f}  ({hits}/{n})")
    print(f"{'answer prior':<34}{100*mn/len(y):5.1f}%  (always '{mode}')")
    print(f"{'random (3-way)':<34}{33.3:5.1f}%")
    print(f"{'median mask coverage':<34}{100*float(np.median(covs)):5.1f}% "
          f"of frames  <- the quantity the fix targets")
    print(f"\ntotal {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
