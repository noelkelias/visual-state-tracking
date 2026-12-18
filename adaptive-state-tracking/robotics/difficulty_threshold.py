#!/usr/bin/env python3
"""Downstream robotics task, redesigned: tracking an identical part through swaps.

Two earlier attempts failed for task-design reasons, not method reasons:

  v1  "did the block end in the green bin?" was answerable from the final frame.
      A VLM scored 96.4% and the single-frame control would have caught it.
  v2  outcome hidden behind opaque bins, so the single-frame control dropped to
      48.3% - a valid task - but a VLM given 8 frames still matched our tracker
      (94.8 vs 93.3). One moving object over 40 frames is something a VLM
      handles well.

So this version inherits the properties that actually break VLMs, which VSTAT
documents and which our shell-game result exploits: several VISUALLY IDENTICAL
objects, repeated rearrangement, and a question about one specific object.

Scene: four identical parts sit in four slots. A gripper repeatedly lifts one
part and exchanges it with another slot, several times, under a moving camera.
Nothing distinguishes the parts after the first frames.

Question: which slot holds the part that started in slot 2? This is the state a
robot actually needs - "where did that component end up" - and it cannot be
answered from any single frame.

Arms:
  state tracking   track all four parts, carry identity through the swaps and
                   through the gripper occlusion, read the target's final slot
  vlm-frames       frozen VLM on N uniform frames, asked directly
  vlm-last-frame   single-frame control; if this scores well the task is invalid
  prior            majority slot

Honest scope: simulation with a simple renderer. It demonstrates the mechanism -
explicit identity tracking supports a downstream decision that frame-reading
cannot - not sim-to-real transfer.

Usage:
  python threshold.py --clips 60 --swaps 4 --vlm 1 --out threshold.json
"""
import argparse
import json
import pathlib
import time

import cv2
import numpy as np

SIZE = 288
T = 72
SLOT_X = [0.18, 0.39, 0.61, 0.82]
N_PARTS = 4
TARGET_SLOT = 1          # 0-indexed; "slot 2" in the question


def make_episode(rng, n_swaps=4):
    """Clip length scales with the swap count.

    Previously T was fixed at 72 frames with swaps every 13, so any request
    beyond ~4 swaps silently did not fit: "8 swaps" and "12 swaps" produced
    4, which made a difficulty sweep meaningless.
    """
    order = list(range(N_PARTS))          # order[slot] = part id
    target_part = order[TARGET_SLOT]
    swap_len = 10
    gap = 3
    starts = [6 + i * (swap_len + gap) for i in range(n_swaps)]
    T_ep = starts[-1] + swap_len + 6 if starts else 40

    frames = []
    anim = None
    for t in range(T_ep):
        for s in starts:
            if t == s and anim is None:
                a, b = rng.choice(N_PARTS, size=2, replace=False)
                anim = (int(a), int(b), t)
        img = np.full((SIZE, SIZE, 3), 238, np.uint8)
        cv2.rectangle(img, (0, int(0.72 * SIZE)), (SIZE, SIZE), (205, 196, 182), -1)
        cam = 0.07 * np.sin(2 * np.pi * t / T_ep)

        def proj(xf, yf):
            dx = (xf - 0.5) * SIZE
            return (int(SIZE / 2 + dx * np.cos(cam)),
                    int(yf * SIZE + dx * np.sin(cam) * 0.12))

        xpos = {order[s]: SLOT_X[s] for s in range(N_PARTS)}
        ypos = {p: 0.66 for p in range(N_PARTS)}
        lifted = None
        if anim is not None:
            a, b, t0 = anim
            prog = (t - t0) / swap_len
            if prog >= 1.0:
                order[a], order[b] = order[b], order[a]
                anim = None
                xpos = {order[s]: SLOT_X[s] for s in range(N_PARTS)}
            else:
                pa, pb = order[a], order[b]
                xpos[pa] = SLOT_X[a] + (SLOT_X[b] - SLOT_X[a]) * prog
                xpos[pb] = SLOT_X[b] + (SLOT_X[a] - SLOT_X[b]) * prog
                # the lifted part arcs upward, briefly behind the gripper
                ypos[pa] = 0.66 - 0.26 * np.sin(np.pi * prog)
                lifted = pa

        # slots
        for s in range(N_PARTS):
            X, Y = proj(SLOT_X[s], 0.70)
            cv2.rectangle(img, (X - 20, Y + 6), (X + 20, Y + 12), (170, 165, 155), -1)

        for p in range(N_PARTS):
            X, Y = proj(xpos[p], ypos[p])
            cv2.rectangle(img, (X - 13, Y - 13), (X + 13, Y + 13), (120, 150, 215), -1)
            cv2.rectangle(img, (X - 13, Y - 13), (X + 13, Y + 13), (40, 60, 110), 2)
        if lifted is not None:                 # gripper occludes the carried part
            X, Y = proj(xpos[lifted], ypos[lifted])
            cv2.rectangle(img, (X - 16, Y - 30), (X + 16, Y - 6), (90, 90, 95), -1)
        if t < 5:                              # mark the target part at the start
            X, Y = proj(xpos[target_part], ypos[target_part])
            cv2.circle(img, (X, Y - 22), 5, (40, 40, 220), -1)
        frames.append(img)

    final_slot = order.index(target_part)
    return np.stack(frames), dict(final_slot=final_slot, n_swaps=len(starts))


# ------------------------------------------------------------- state arm ------
def track_parts(frames):
    """Track the four identical parts by colour blob + nearest-neighbour
    association, carrying the last known position through gripper occlusion."""
    tracks = None
    out = []
    for f in frames:
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        # parts are drawn BGR (120,150,215): a warm light red, hue ~10 in
        # OpenCV's 0-180 scale. (Specifying a "blue" range here is the same
        # BGR/RGB slip that cost a run earlier.)
        m = cv2.inRange(hsv, (0, 55, 140), (22, 220, 255))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        # parts are 26x26 (~676 px); the target marker dot is ~78 px, so a
        # minimum area excludes it and keeps the part count at four
        dets = [(float(cen[i][0]), float(cen[i][1]))
                for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 250]
        if tracks is None:
            tracks = {k: p for k, p in enumerate(sorted(dets, key=lambda d: d[0]))}
        else:
            pairs = sorted(((np.hypot(d[0] - p[0], d[1] - p[1]), di, k)
                            for di, d in enumerate(dets)
                            for k, p in tracks.items()), key=lambda z: z[0])
            used_d, used_k, new = set(), set(), {}
            for dist, di, k in pairs:
                if dist > 0.22 * SIZE or di in used_d or k in used_k:
                    continue
                new[k] = dets[di]
                used_d.add(di); used_k.add(k)
            for k, p in tracks.items():
                new.setdefault(k, p)           # permanence through occlusion
            tracks = new
        out.append(dict(tracks))
    return out


def state_arm(frames):
    seq = track_parts(frames)
    if not seq or len(seq[0]) < N_PARTS:
        return None
    first, last = seq[0], seq[-1]
    # which track started in slot 2 (second from the left)?
    start_order = sorted(first, key=lambda k: first[k][0])
    if len(start_order) <= TARGET_SLOT:
        return None
    tgt = start_order[TARGET_SLOT]
    final_order = sorted(last, key=lambda k: last[k][0])
    return final_order.index(tgt) if tgt in final_order else None


# ------------------------------------------------------------ VLM arms --------
Q = """A robot gripper repeatedly swaps four IDENTICAL parts between four slots, numbered 1 to 4 from the camera's left.

At the start of the video, one part is marked with a small red dot. That mark disappears after the first few frames.

Which slot holds the marked part at the END of the video?

Answer with a single digit 1, 2, 3 or 4 and nothing else."""


def vlm_arm(br, frames, n_frames):
    import re
    idx = np.linspace(0, len(frames) - 1, n_frames).astype(int)
    imgs = []
    for i in idx:
        ok, buf = cv2.imencode(".jpg", frames[int(i)], [cv2.IMWRITE_JPEG_QUALITY, 92])
        imgs.append(buf.tobytes())
    txt = br.ask(imgs, Q, max_tokens=64) or ""
    m = re.findall(r"[1-4]", txt)
    return int(m[-1]) - 1 if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, default=60)
    ap.add_argument("--swaps", type=int, default=4)
    ap.add_argument("--vlm", type=int, default=1)
    ap.add_argument("--vlm-frames", type=int, default=8)
    ap.add_argument("--model", default="anthropic.claude-sonnet-5-5")
    ap.add_argument("--out", type=pathlib.Path,
                    default=pathlib.Path("threshold.json"))
    args = ap.parse_args()

    br = None
    if args.vlm:
        import sys
        import sys, pathlib
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
        from infra.vlm_client import VLMClient
        br = VLMClient(args.model)

    rng = np.random.default_rng(0)
    rows = []
    t0 = time.perf_counter()
    for i in range(args.clips):
        frames, gt = make_episode(rng, args.swaps)
        rows.append(dict(
            i=i, truth=gt["final_slot"], n_swaps=gt["n_swaps"],
            state=state_arm(frames),
            vlm=vlm_arm(br, frames, args.vlm_frames) if br else None,
            vlm_last=vlm_arm(br, frames[-1:], 1) if br else None))
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{args.clips} ({time.perf_counter()-t0:.0f}s)", flush=True)

    def acc(key):
        ok = [r for r in rows if r[key] is not None]
        if not ok:
            return None, None, 0
        a = 100 * sum(r[key] == r["truth"] for r in ok) / len(ok)
        return a, 100 * float(np.sqrt((a / 100) * (1 - a / 100) / len(ok))), len(ok)

    truths = [r["truth"] for r in rows]
    prior = 100 * max(truths.count(v) for v in set(truths)) / len(truths)
    args.out.write_text(json.dumps(dict(rows=rows), indent=1))
    print(f"\nwrote {args.out} ({time.perf_counter()-t0:.0f}s)")
    print(f"\n=== which slot holds the marked part? (n={len(rows)}, "
          f"{args.swaps} swaps, 4 identical parts) ===")
    for name, key in (("state tracking (ours)", "state"),
                      (f"VLM on {args.vlm_frames} frames", "vlm"),
                      ("VLM, final frame only (control)", "vlm_last")):
        a, se, n = acc(key)
        print(f"{name:<34}" + ("skipped" if a is None
                               else f"{a:5.1f}% +/- {se:4.1f}  (n={n})"))
    print(f"{'majority slot':<34}{prior:5.1f}%")
    print(f"{'random':<34}{25.0:5.1f}%")


if __name__ == "__main__":
    main()
