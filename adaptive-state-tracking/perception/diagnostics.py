#!/usr/bin/env python3
"""Image and video measurements used to diagnose tracking failures.

Every decision in this project was made from one of these numbers rather than
from intuition about what "looked wrong", so they are collected here as a single
tool. Each check answers a specific question that came up while debugging:

  camera motion     Is the camera moving? Phase correlation between successive
                    frames. A tripod reads well under a pixel. This ruled out
                    camera motion as the cause of the real-video failure
                    (0.18 px median) before any time was spent on stabilisation.

  local contrast    Can a segmenter see an object boundary at all? Greyscale
                    standard deviation and percentile spread inside a region.
                    White cups on a white table gave std 9.1 and a 5th-95th
                    spread of 23 of 256 levels; CLAHE on the CIELAB L channel
                    raised those to 22.2 and 72.

  mask extent       Did the mask capture the object or the background? Mask area
                    as a multiple of the prompt box area. A cup mask is within a
                    few times its box; the table masks measured 20-250x, which
                    is how background capture was identified.

  track separation  Are two tracks on the same object? Minimum pairwise distance
                    between track centroids, in object widths. Independent
                    objects stay apart; 0.0 px on 9 of 10 clips revealed that
                    grounding had put several boxes on one cup.

  activity trace    How much is happening, and when? Mean absolute inter-frame
                    difference. Used two ways: to disqualify an environment
                    whose answer correlates with overall motion (r = 0.903), and
                    constructively, to count manipulation events for difficulty
                    estimation (r = 0.96 against the true count).

Usage:
  python perception/diagnostics.py --video clip.mp4 --check motion
  python perception/diagnostics.py --video clip.mp4 --check contrast --region 0.55 1.0
  python perception/diagnostics.py --video clip.mp4 --check activity
  python perception/diagnostics.py --tracks tracks.json --check separation
"""

import argparse
import json
import pathlib

import cv2
import numpy as np

from .frames import enhance as enhance_clahe


# ------------------------------------------------------------------ frames ----
def sample_frames(path, n=40, max_side=480):
    """`n` frames spread over the clip, downscaled. None of these measurements
    need full resolution, and downscaling keeps them fast."""
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = np.unique(np.linspace(0, max(0, total - 1), n).astype(int))
    out = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if not ok:
            continue
        h, w = f.shape[:2]
        s = min(1.0, max_side / max(h, w))
        out.append(cv2.resize(f, (int(w * s), int(h * s)),
                              interpolation=cv2.INTER_AREA) if s < 1.0 else f)
    cap.release()
    return out


# ----------------------------------------------------------- camera motion ----
def camera_motion(frames):
    """Median and worst background shift between successive frames, in pixels.

    Phase correlation estimates a global translation, which is what a handheld
    camera produces and what breaks any statistic indexed by pixel position.
    """
    g = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]
    d = []
    for a, b in zip(g[:-1], g[1:]):
        try:
            (dx, dy), _ = cv2.phaseCorrelate(a, b)
            d.append(float(np.hypot(dx, dy)))
        except Exception:                                  # noqa: BLE001
            pass
    if not d:
        return {}
    return dict(median_px=round(float(np.median(d)), 3),
                p90_px=round(float(np.percentile(d, 90)), 3),
                max_px=round(float(np.max(d)), 3),
                verdict="static" if np.median(d) < 1.0 else "moving")


# ---------------------------------------------------------- local contrast ----
def local_contrast(frame, y0=0.0, y1=1.0):
    """Contrast statistics inside a horizontal band, before and after CLAHE.

    Reported as a percentile spread as well as a standard deviation, because
    what matters to a segmenter is the range of values available to separate
    object from background, not the variance of the whole region.
    """
    h = frame.shape[0]
    band = slice(int(h * y0), int(h * y1))

    def stats(img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[band, :]
        p5, p95 = np.percentile(g, [5, 95])
        return dict(mean=round(float(g.mean()), 1),
                    std=round(float(g.std()), 1),
                    p5=int(p5), p95=int(p95), spread=int(p95 - p5))

    before, after = stats(frame), stats(enhance_clahe(frame))
    return dict(raw=before, clahe=after,
                verdict=("low contrast - a point prompt has no boundary to "
                         "stop at" if before["spread"] < 40 else "adequate"))


# -------------------------------------------------------------- mask extent ---
def mask_extent(tracks, boxes):
    """Median mask area per object as a multiple of its prompt box area.

    A value far above 1 means the mask has grown past the object into the
    background; this is what identified the segmenter capturing the table.
    """
    out = {}
    for j, t in tracks.items():
        if not t or int(j) >= len(boxes):
            continue
        b = boxes[int(j)]
        box_area = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
        areas = [v[2] for v in t.values()]
        out[str(j)] = round(float(np.median(areas)) / box_area, 2)
    worst = max(out.values()) if out else 0.0
    return dict(area_over_box=out, worst=worst,
                verdict=("background capture" if worst > 6
                         else "masks are object-sized"))


# ---------------------------------------------------------- track separation ---
def track_separation(tracks, object_width_px=40.0):
    """Minimum distance between any two track centroids, over time.

    Independent objects stay at least about one width apart. Values near zero
    mean two tracks are following the same object, which no amount of tracker
    tuning fixes - it is a grounding failure.
    """
    tr = {int(k): {int(f): tuple(v) for f, v in t.items()}
          for k, t in tracks.items()}
    if len(tr) < 2 or not all(tr.values()):
        return dict(verdict="fewer than two complete tracks")
    common = sorted(set.intersection(*[set(t) for t in tr.values()]))
    ds = []
    for f in common:
        xs = [tr[j][f][0] for j in sorted(tr)]
        ds.append(min(abs(a - b) for i, a in enumerate(xs) for b in xs[i + 1:]))
    ds = np.array(ds)
    frac_close = float((ds < object_width_px).mean())
    return dict(min_px=round(float(ds.min()), 1),
                median_px=round(float(np.median(ds)), 1),
                frac_within_one_width=round(frac_close, 3),
                verdict=("tracks collapsed onto one object" if ds.min() < 2.0
                         else "tracks stay separated"))


# ------------------------------------------------------------ activity trace ---
def activity_trace(frames):
    """Mean absolute difference between successive frames."""
    g = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
                 ).astype(np.float32)
    return np.abs(np.diff(g, axis=0)).mean(axis=(1, 2))


def count_events(frames, smooth=3, rel_thresh=0.30, min_gap=1):
    """Number of activity bursts, as a proxy for the number of manipulations.

    Each lift-carry-place is one contiguous run of above-baseline motion,
    separated from the next by a short pause. `min_gap` must be smaller than
    that pause or consecutive events merge into one; at 4 every clip returned 1
    regardless of difficulty.
    """
    d = activity_trace(frames)
    if d.size < 3:
        return 0, d
    sm = np.convolve(d, np.ones(smooth) / smooth, mode="same")
    thr = sm.min() + rel_thresh * (sm.max() - sm.min())
    above = sm > thr
    runs, last_end, i = 0, -min_gap - 1, 0
    while i < len(above):
        if above[i]:
            j = i
            while j < len(above) and above[j]:
                j += 1
            if i - last_end > min_gap:
                runs += 1
            last_end, i = j, j
        else:
            i += 1
    return runs, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=pathlib.Path)
    ap.add_argument("--tracks", type=pathlib.Path,
                    help="a tracks JSON written by perception/track.py")
    ap.add_argument("--check", required=True,
                    choices=("motion", "contrast", "activity", "extent",
                             "separation", "all"))
    ap.add_argument("--region", nargs=2, type=float, default=(0.0, 1.0),
                    metavar=("Y0", "Y1"),
                    help="horizontal band for the contrast check, as fractions")
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--clip", default=None,
                    help="which clip inside a tracks JSON to inspect")
    args = ap.parse_args()

    if args.check in ("motion", "contrast", "activity", "all") and args.video:
        frames = sample_frames(args.video, args.frames)
        if not frames:
            print("could not read any frames")
            return
        if args.check in ("motion", "all"):
            print("camera motion :", camera_motion(frames))
        if args.check in ("contrast", "all"):
            print("local contrast:", local_contrast(frames[0], *args.region))
        if args.check in ("activity", "all"):
            n, d = count_events(frames)
            print(f"activity      : {n} bursts, trace mean "
                  f"{d.mean():.2f} max {d.max():.2f}")

    if args.check in ("extent", "separation", "all") and args.tracks:
        data = json.loads(args.tracks.read_text())
        name = args.clip or next(iter(data))
        rec = data[name]
        if "tracks" not in rec:
            print(f"{name}: no tracks in this record")
            return
        print(f"clip {name}")
        if args.check in ("separation", "all"):
            print("  separation  :", track_separation(rec["tracks"]))
        if args.check in ("extent", "all") and rec.get("prompt_boxes"):
            tr = {int(k): {int(f): tuple(v) for f, v in t.items()}
                  for k, t in rec["tracks"].items()}
            print("  mask extent :", mask_extent(tr, rec["prompt_boxes"]))


if __name__ == "__main__":
    main()
