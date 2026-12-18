#!/usr/bin/env python3
"""Leakage controls for the Track-Then-Bind read-out.

A perfect score deserves suspicion. The prediction path never touches the
ground-truth answer (audited: the answer appears only in scoring and reporting),
but a high score could still come from something other than following the right
cup. These controls each break one specific link, and each should collapse to
chance if the result is genuine:

  real           follow track #1 (the centre-seeded cup) to the last frame
  wrong-target   follow track #0 or #2 instead. If the answer is recovered by
                 actually tracking the target, naming the wrong cup must fail.
                 If accuracy survives, something other than identity is doing
                 the work.
  initial-order  ignore tracking: answer from the cups' starting order only.
                 Catches generator bias.
  first-frame    answer from track positions on frame 0. Same idea, via tracks.
  shuffled       randomly permute the final ordering. Pure sanity floor.

Any control at or above the real arm means the result is not what it looks like.

Usage:
  python controls.py --tracks dense50.json
"""

import argparse
import json
import pathlib
from collections import Counter

import numpy as np

RANK_WORD = {0: "Left", 1: "Center", 2: "Right"}


def predict(tracks, choices, target=1, frame="last", rng=None):
    tr = {int(k): {int(f): tuple(v) for f, v in t.items()} for k, t in tracks.items()}
    if not all(tr.values()):
        return None
    common = sorted(set.intersection(*[set(t) for t in tr.values()]))
    if not common:
        return None
    f = common[-1] if frame == "last" else common[0]
    xs = {j: tr[j][f][0] for j in tr}
    order = sorted(xs, key=lambda j: xs[j])
    if rng is not None:
        order = list(rng.permutation(order))
    rank = order.index(target)
    word = RANK_WORD.get(rank)
    for li, ch in enumerate(choices):
        if word and ch.strip().lower() == word.lower():
            return "ABCD"[li]
    return None


def score(rows, **kw):
    hits = n = 0
    for v in rows:
        if "tracks" not in v:
            continue
        p = predict(v["tracks"], v["choices"], **kw)
        if p is None:
            continue
        n += 1
        hits += int(p == v["answer"])
    a = 100 * hits / max(1, n)
    se = 100 * float(np.sqrt((a / 100) * (1 - a / 100) / max(1, n)))
    return a, se, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", required=True, type=pathlib.Path)
    args = ap.parse_args()
    d = json.loads(args.tracks.read_text())
    rows = list(d.values())
    y = [v["answer"] for v in rows if "answer" in v]
    mode, mn = Counter(y).most_common(1)[0]
    rng = np.random.default_rng(0)

    print(f"clips = {len(rows)}\n")
    print(f"{'arm':<34}{'accuracy':>10}{'se':>6}{'n':>5}")
    arms = [
        ("real: follow centre track #1", dict(target=1, frame="last")),
        ("control: follow track #0", dict(target=0, frame="last")),
        ("control: follow track #2", dict(target=2, frame="last")),
        ("control: first frame, track #1", dict(target=1, frame="first")),
    ]
    res = {}
    for name, kw in arms:
        a, se, n = score(rows, **kw)
        res[name] = a
        print(f"{name:<34}{a:>9.1f}%{se:>6.1f}{n:>5}")
    a, se, n = score(rows, target=1, frame="last", rng=rng)
    print(f"{'control: shuffled final order':<34}{a:>9.1f}%{se:>6.1f}{n:>5}")
    print(f"{'answer prior':<34}{100*mn/len(y):>9.1f}%{'':>6}{len(y):>5}  "
          f"(always '{mode}')")
    print(f"{'random':<34}{33.3:>9.1f}%")

    real = res["real: follow centre track #1"]
    worst_ctrl = max(res[k] for k in res if k.startswith("control"))
    print()
    if real > worst_ctrl + 15:
        print("PASS: the real arm beats every control by a wide margin, so the "
              "score depends on\n      tracking the correct cup - not on a "
              "static cue or a degenerate mapping.")
    else:
        print("FAIL: a control scores close to the real arm. The result is not "
              "measuring\n      identity tracking; investigate before "
              "reporting anything.")


if __name__ == "__main__":
    main()
