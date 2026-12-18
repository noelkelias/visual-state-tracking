#!/usr/bin/env python3
"""Making the threshold actionable: route between frame reading and tracking.

The threshold experiment established *that* a frame-reading VLM wins below
roughly six rearrangements and a state tracker wins above it. On its own that is
a description. A deployed system does not get to choose its difficulty, so the
useful question is whether the boundary can be *detected from the video* and
used, which turns the finding into a mechanism:

    estimate how many manipulation events occurred -> pick the method that the
    threshold curve says is better in that regime.

That is the claim this script tests. It is falsifiable in two ways: the event
estimator may not track the true count, and the router may fail to beat both
single methods on a mixed-difficulty distribution. Both are measured, and an
oracle router (given the true count) upper-bounds what routing can buy.

Everything here reuses the validated components from threshold.py - the same
renderer, the same colour-blob tracker with permanence through gripper
occlusion, the same VLM arm - so the comparison is not confounded by a new
implementation. A from-scratch reimplementation was attempted first and
abandoned: its tracker decayed to chance with rearrangement count, the opposite
of the prediction, which is a tooling failure rather than evidence.

The event estimator is deliberately cheap and classical: mean absolute frame
difference gives a 1-D activity trace, and each rearrangement shows up as a
burst, so counting bursts estimates the number of rearrangements. This is the
same activity statistic used by the confound screen, here put to constructive
use rather than used to disqualify an environment.

Usage:
  python router.py --clips 150 --vlm 1 --out router.json
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np

from difficulty_threshold import (N_PARTS, SIZE, make_episode, state_arm,  # noqa: E402
                         vlm_arm)

# the difficulty mix a deployed system would face: easy and hard interleaved
SWAP_MIX = [2, 4, 8, 12, 16]


def activity_trace(frames, stride=1):
    """Mean absolute inter-frame difference, as a 1-D activity signal."""
    g = frames[::stride].astype(np.float32).mean(axis=3)
    d = np.abs(np.diff(g, axis=0)).mean(axis=(1, 2))
    return d


def count_events(frames, smooth=3, rel_thresh=0.30, min_gap=1):
    """Number of activity bursts = estimated number of rearrangements.

    A rearrangement is a lift-carry-place, which appears as one contiguous
    run of above-baseline motion separated from the next by a 2-3 frame pause.
    Counting runs rather than peaks avoids double-counting the lift and the
    place within one rearrangement.

    `min_gap` must be SMALLER than that pause: an earlier value of 4 exceeded
    it, so consecutive rearrangements merged into a single run and the estimate
    was 1 for every clip regardless of difficulty.
    """
    d = activity_trace(frames)
    if d.size < 3:
        return 0
    k = np.ones(smooth) / smooth
    sm = np.convolve(d, k, mode="same")
    thr = sm.min() + rel_thresh * (sm.max() - sm.min())
    above = sm > thr
    runs, last_end = 0, -min_gap - 1
    i = 0
    while i < len(above):
        if above[i]:
            j = i
            while j < len(above) and above[j]:
                j += 1
            if i - last_end > min_gap:
                runs += 1
            last_end = j
            i = j
        else:
            i += 1
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, default=150)
    ap.add_argument("--vlm", type=int, default=1)
    ap.add_argument("--vlm-frames", type=int, default=8)
    ap.add_argument("--model", default="anthropic.claude-sonnet-5-5")
    ap.add_argument("--boundary", type=float, default=6.0,
                    help="rearrangement count at which to switch methods; 6 is "
                         "the crossover measured by the threshold experiment, "
                         "fixed in advance rather than tuned here")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--calib", type=int, default=50,
                    help="clips used to calibrate the event estimator, drawn "
                         "with a different seed from the evaluation clips")
    ap.add_argument("--out", type=pathlib.Path,
                    default=pathlib.Path("router.json"))
    args = ap.parse_args()

    br = None
    if args.vlm:
        import sys, pathlib
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
        from infra.vlm_client import VLMClient
        br = VLMClient(args.model)

    # Calibrate the estimator on a SEPARATE seed, never on the evaluation
    # clips. The estimator undercounts (16 rearrangements read as ~14), so the
    # boundary measured in true counts has to be mapped into estimator units
    # before it can be used; doing that on the evaluation set would be tuning
    # the router on its own test data.
    crng = np.random.default_rng(args.seed + 9973)
    ck, ce = [], []
    for i in range(args.calib):
        k = int(SWAP_MIX[i % len(SWAP_MIX)])
        fr, g = make_episode(crng, k)
        ck.append(g["n_swaps"])
        ce.append(count_events(fr))
    ck, ce = np.array(ck, float), np.array(ce, float)
    if ck.std() > 0:
        slope, icept = np.polyfit(ck, ce, 1)
    else:
        slope, icept = 1.0, 0.0
    est_boundary = slope * args.boundary + icept
    print(f"calibration on {args.calib} held-out clips: "
          f"est = {slope:.3f}*k {icept:+.3f}; "
          f"true boundary {args.boundary:g} -> estimator boundary "
          f"{est_boundary:.2f}", flush=True)

    rng = np.random.default_rng(args.seed)
    rows, t0 = [], time.perf_counter()
    for i in range(args.clips):
        k_true = int(SWAP_MIX[i % len(SWAP_MIX)])
        frames, gt = make_episode(rng, k_true)
        st = state_arm(frames)
        vl = vlm_arm(br, frames, args.vlm_frames) if br else None
        k_hat = count_events(frames)
        rows.append(dict(i=i, truth=gt["final_slot"], k_true=gt["n_swaps"],
                         k_hat=int(k_hat), state=st, vlm=vl))
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{args.clips} ({time.perf_counter()-t0:.0f}s)",
                  flush=True)

    # Serialise BOTH boundaries. Writing only args.boundary (the true-count
    # boundary) meant a later pooling step thresholded the undercounting
    # estimate at 6 and routed every 8-rearrangement clip to the VLM, which
    # understated the router by 5 points.
    args.out.write_text(json.dumps(
        dict(rows=rows, boundary=args.boundary,
             est_boundary=float(est_boundary),
             calib=dict(slope=float(slope), intercept=float(icept),
                        n=args.calib)), indent=1))

    def pick(r, use_state):
        return r["state"] if use_state else r["vlm"]

    def score(sel):
        sub = [r for r in rows if sel(r) is not None]
        if not sub:
            return float("nan"), float("nan"), 0
        a = 100 * sum(sel(r) == r["truth"] for r in sub) / len(sub)
        se = 100 * float(np.sqrt((a / 100) * (1 - a / 100) / len(sub)))
        return a, se, len(sub)

    def rep(name, sel):
        a, se, n = score(sel)
        print(f"{name:<40}{a:5.1f}% +/- {se:4.1f}  (n={n})")

    B = est_boundary
    print(f"\n=== routing on estimated rearrangement count "
          f"(n={len(rows)}, mix={SWAP_MIX}, "
          f"estimator boundary={B:.2f}) ===")
    rep("VLM only", lambda r: r["vlm"])
    rep("state tracking only", lambda r: r["state"])
    rep("ROUTER (estimated count)",
        lambda r: pick(r, r["k_hat"] > B))
    rep("oracle router (true count)",
        lambda r: pick(r, r["k_true"] > args.boundary))
    truths = [r["truth"] for r in rows]
    prior = 100 * max(truths.count(v) for v in set(truths)) / len(truths)
    print(f"{'majority-slot prior':<40}{prior:5.1f}%")
    print(f"{'chance':<40}{100/N_PARTS:5.1f}%")

    # is the estimator any good? report it rather than assume it
    kt = np.array([r["k_true"] for r in rows], float)
    kh = np.array([r["k_hat"] for r in rows], float)
    if kt.std() > 0 and kh.std() > 0:
        r_pear = float(np.corrcoef(kt, kh)[0, 1])
    else:
        r_pear = float("nan")
    side = np.mean((kt > args.boundary) == (kh > B))
    print(f"\nevent estimator: r={r_pear:.3f} with the true count; "
          f"agrees on which side of the boundary {100*side:.1f}% of clips")
    print("per-difficulty accuracy (state / VLM):")
    for k in SWAP_MIX:
        sub = [r for r in rows if r["k_true"] == k]
        if not sub:
            continue
        sa = 100 * sum(r["state"] == r["truth"] for r in sub
                       if r["state"] is not None) / max(1, len(sub))
        va = 100 * sum(r["vlm"] == r["truth"] for r in sub
                       if r["vlm"] is not None) / max(1, len(sub))
        print(f"  {k:>2} rearrangements   state {sa:5.1f}   VLM {va:5.1f}"
              f"   (n={len(sub)})")
    if br is not None:
        print(f"\ncalls={br.calls} tokens_in={br.in_tok} out={br.out_tok}")
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
