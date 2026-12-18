#!/usr/bin/env python3
"""Downstream task: does explicit state tracking help manipulation success detection?

Why this task. Success detection is the standard weak point of VLM-based reward
models in robot learning: given a video of an attempt, did the intended state
change actually occur? It is a state-change question, so it is exactly where a
state tracker should pay off over reading frames.

Setup. A controlled pick-and-place simulator: a gripper lifts a block, carries it
toward one of three bins, and either releases it into the target bin (success) or
drops it short / into the wrong bin (failure). The scene includes a moving
camera and an occluder that can hide the block mid-trajectory. Ground truth -
success, target bin, and the block's position at every frame - is known by
construction.

Two answers to the same question, "did the block end up in the target bin?":

  state-tracking  track the block and the bins, then decide from the final
                  state table in code. Occlusion handled by carrying the last
                  known position, i.e. object permanence.
  vlm-frames      a frozen VLM shown N uniformly sampled frames and asked
                  directly. This is the standard approach it must beat.

Honest scope: this is simulation with a simple renderer, so it demonstrates the
mechanism (state estimate -> better downstream decision), not sim-to-real
transfer. It is the controlled half of the claim; a real-robot dataset would be
needed for the rest.

Usage:
  python success_detect.py --clips 60 --out robot.json [--vlm 1]
"""
import argparse
import base64
import json
import pathlib
import time

import cv2
import numpy as np

SIZE = 256
T = 40
BIN_X = [0.2, 0.5, 0.8]


def make_episode(rng, occlude=True):
    """Returns frames, ground-truth dict."""
    target = int(rng.integers(0, 3))
    outcome = rng.random()
    if outcome < 0.5:
        result, land = "success", target
    elif outcome < 0.75:
        result, land = "wrong_bin", int((target + 1 + rng.integers(0, 2)) % 3)
    else:
        result, land = "dropped", None            # falls on the floor

    release = int(rng.integers(int(0.55 * T), int(0.8 * T)))
    start_x = 0.1 + 0.1 * rng.random()
    end_x = BIN_X[land] if land is not None else start_x + 0.25
    occ_x = 0.35 + 0.3 * rng.random()
    frames, gt_pos = [], []
    for t in range(T):
        img = np.full((SIZE, SIZE, 3), 235, np.uint8)
        cv2.rectangle(img, (0, int(0.78 * SIZE)), (SIZE, SIZE), (200, 190, 175), -1)
        cam = 0.05 * np.sin(2 * np.pi * t / T)      # mild camera motion

        def proj(xf, yf):
            dx = (xf - 0.5) * SIZE
            return (int(SIZE / 2 + dx * np.cos(cam)),
                    int(yf * SIZE + dx * np.sin(cam) * 0.15))

        # bins: drawn later as opaque fronts so a block inside is HIDDEN. The
        # first version left the outcome visible in the final frame, which made
        # the task answerable from one frame and therefore useless as a test of
        # state tracking.
        bin_boxes = []
        for bi, bx in enumerate(BIN_X):
            X, Y = proj(bx, 0.76)
            bin_boxes.append((bi, X, Y))

        # block trajectory: lift, carry, then fall at release
        if t < release:
            frac = t / max(1, release)
            bx = start_x + (end_x - start_x) * min(1.0, frac * 1.15)
            by = 0.70 - 0.35 * min(1.0, frac * 1.3)
        else:
            bx = end_x
            fall = (t - release) / max(1, T - release)
            by = 0.35 + (0.70 - 0.35) * min(1.0, fall * 1.6)
        X, Y = proj(bx, by)
        gt_pos.append((bx, by))

        # gripper above the block until release
        if t < release:
            cv2.rectangle(img, (X - 10, Y - 26), (X + 10, Y - 14), (70, 70, 180), -1)
        cv2.rectangle(img, (X - 9, Y - 9), (X + 9, Y + 9), (60, 90, 200), -1)
        cv2.rectangle(img, (X - 9, Y - 9), (X + 9, Y + 9), (20, 30, 90), 2)

        # occluder hides the block for part of the carry
        if occlude:
            OX, OY = proj(occ_x, 0.55)
            cv2.rectangle(img, (OX - 26, OY - 48), (OX + 26, OY + 40),
                          (210, 205, 195), -1)
        # opaque bin fronts, drawn last: once the block is low enough it is
        # occluded, so the outcome must be inferred from the trajectory
        for bi, X, Y in bin_boxes:
            col = (90, 140, 90) if bi == target else (150, 150, 150)
            cv2.rectangle(img, (X - 24, Y - 20), (X + 24, Y + 12), col, -1)
            cv2.rectangle(img, (X - 24, Y - 20), (X + 24, Y + 12), (40, 40, 40), 2)
        frames.append(img)

    return np.stack(frames), dict(target=target, land=land, result=result,
                                  success=result == "success",
                                  release=release, gt_pos=gt_pos)


# ------------------------------------------------------- state-tracking arm ---
def track_block(frames):
    """Track the blue block by colour; carry the last known position when hidden."""
    seq = []
    last = None
    for f in frames:
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        # the block is drawn with BGR (60, 90, 200), i.e. reddish-orange
        m = cv2.inRange(hsv, (0, 110, 90), (22, 255, 255))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        best = None
        for i in range(1, n):
            a = int(st[i, cv2.CC_STAT_AREA])
            if a < 40:
                continue
            if best is None or a > best[0]:
                best = (a, float(cen[i][0]), float(cen[i][1]))
        if best is None:
            seq.append(last)                      # object permanence
        else:
            last = (best[1], best[2])
            seq.append(last)
    return seq


def find_target_bin(frame):
    """Centre of the GREEN target bin.

    Only the target bin is needed to answer the question, and keying on its
    colour avoids the earlier failure where a loose grey range swallowed the
    whole table into one component.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (35, 50, 50), (95, 255, 210))
    m[: int(0.55 * SIZE), :] = 0
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    best = None
    for i in range(1, n):
        a = int(st[i, cv2.CC_STAT_AREA])
        if a < 40:
            continue
        if best is None or a > best[0]:
            best = (a, float(cen[i][0]), float(cen[i][1]),
                    int(st[i, cv2.CC_STAT_WIDTH]))
    return None if best is None else (best[1], best[2], best[3])


def state_arm(frames, target=None):
    """Decide from the final state: is the block inside the green target bin?

    Uses the tracked block position with object permanence (last known position
    carried through occlusion) and the target bin's own extent.
    """
    seq = track_block(frames)
    tb = find_target_bin(frames[-1])
    if tb is None:
        return None
    gx, gy, gw = tb
    # the block vanishes behind the bin front, so use its LAST SEEN position and
    # whether it was descending into the target bin's column: object permanence
    seen = [(i, p) for i, p in enumerate(seq) if p is not None]
    if not seen:
        return None
    i_last, (bx, by) = seen[-1]
    descending = True
    if len(seen) >= 3:
        descending = seen[-1][1][1] >= seen[-3][1][1] - 2
    return bool(abs(bx - gx) <= max(16.0, gw * 0.6) and by > 0.42 * SIZE
                and descending)


# ------------------------------------------------------------ VLM baseline ----
VLM_PROMPT = """These {n} frames are in time order from a video of a robot pick-and-place attempt.

A gripper carries a blue block toward one of three bins. The TARGET bin is outlined in green; the other two are grey. An occluder may hide the block briefly.

Did the block end up inside the GREEN target bin?

Answer with exactly one word, yes or no."""


LAST_FRAME_PROMPT = """This is the FINAL frame of a robot pick-and-place attempt.

A gripper carried a blue-ish block toward one of three bins. The TARGET bin is green; the others are grey.

Did the block end up inside the GREEN target bin?

Answer with exactly one word, yes or no."""


def vlm_last_frame(br, frames):
    """Control: can one frame answer it? If yes, the task does not test state
    tracking at all - the same logic as the pixel control used on VSTAT."""
    ok, buf = cv2.imencode(".jpg", frames[-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
    txt = (br.ask([buf.tobytes()], LAST_FRAME_PROMPT, max_tokens=64) or "").lower()
    if "yes" in txt:
        return True
    if "no" in txt:
        return False
    return None


def vlm_arm(br, frames, n_frames=8):
    import re
    idx = np.linspace(0, len(frames) - 1, n_frames).astype(int)
    imgs = []
    for i in idx:
        ok, buf = cv2.imencode(".jpg", frames[int(i)],
                               [cv2.IMWRITE_JPEG_QUALITY, 92])
        imgs.append(buf.tobytes())
    txt = br.ask(imgs, VLM_PROMPT.format(n=len(imgs)), max_tokens=64) or ""
    t = txt.strip().lower()
    if "yes" in t:
        return True
    if "no" in t:
        return False
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0,
                    help="episode generator seed; shards use distinct seeds so "
                         "their episode sets do not overlap")
    ap.add_argument("--vlm", type=int, default=1)
    ap.add_argument("--vlm-frames", type=int, default=8)
    ap.add_argument("--model", default="anthropic.claude-sonnet-5-5")
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("robot.json"))
    args = ap.parse_args()

    br = None
    if args.vlm:
        import sys
        import sys, pathlib
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
        from infra.vlm_client import VLMClient
        br = VLMClient(args.model)

    rng = np.random.default_rng(args.seed)
    rows = []
    t0 = time.perf_counter()
    for i in range(args.clips):
        frames, gt = make_episode(rng)
        s = state_arm(frames, gt["target"])
        v = vlm_arm(br, frames, args.vlm_frames) if br else None
        v1 = vlm_last_frame(br, frames) if br else None
        rows.append(dict(i=i, result=gt["result"], success=gt["success"],
                         target=gt["target"], land=gt["land"],
                         state_pred=s, vlm_pred=v, vlm_last_pred=v1))
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{args.clips} ({time.perf_counter()-t0:.0f}s)", flush=True)

    def acc(key):
        ok = [r for r in rows if r[key] is not None]
        if not ok:
            return None, None, 0
        a = 100 * sum(r[key] == r["success"] for r in ok) / len(ok)
        return a, 100 * float(np.sqrt((a / 100) * (1 - a / 100) / len(ok))), len(ok)

    maj = 100 * max(sum(r["success"] for r in rows),
                    len(rows) - sum(r["success"] for r in rows)) / len(rows)
    args.out.write_text(json.dumps(dict(rows=rows), indent=1))
    print(f"\nwrote {args.out} ({time.perf_counter()-t0:.0f}s)")
    print(f"\n=== manipulation success detection (n={len(rows)}) ===")
    for name, key in (("state tracking (ours)", "state_pred"),
                      ("VLM on uniform frames", "vlm_pred"),
                      ("VLM, FINAL FRAME ONLY (control)", "vlm_last_pred")):
        a, se, n = acc(key)
        if a is None:
            print(f"{name:<26} skipped")
        else:
            print(f"{name:<26} {a:5.1f}% +/- {se:4.1f}  (n={n})")
    print(f"{'majority-class baseline':<26} {maj:5.1f}%")
    print(f"\noutcome mix: "
          f"{ {k: sum(1 for r in rows if r['result'] == k) for k in ('success','wrong_bin','dropped')} }")


if __name__ == "__main__":
    main()
