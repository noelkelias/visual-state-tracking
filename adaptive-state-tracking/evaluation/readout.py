#!/usr/bin/env python3
"""Contribution #1 — state-type-conditioned read-out operators.

Track-Then-Bind (arXiv:2610.31471) answers one kind of question: *which object
is the target*. It binds a target to a track and reports where that track is.
VSTAT needs more: its questions are labelled by state element (count, location,
attribute) and state structure (atomic, sequence, set, dictionary), and the
operator that turns tracks into an answer differs by type.

Our proposal: read the state type off the question, then apply the read-out
operator whose invariance matches it. The tracks are shared; only the operator
changes.

Operators implemented here, each with the invariance its state type requires:

  location_atomic   where is the bound object at the end?
                    -> final left-to-right rank of its track.
                       (This is Track-Then-Bind's case; included as the baseline.)

  location_grid     where is the bound object on an R x C board?
                    -> quantise its final centroid into grid cells, using the
                       other tracks to estimate the board extent, so the answer
                       is invariant to camera pose rather than to pixel position.

  order_by_duration which object did something for longest?
                    -> per-object interval between its own release and its
                       disappearance, then argmax. Invariant to absolute time
                       and to how long the clip is.

  count_transitions how many times did a state change?
                    -> count steps in a quantised per-object series and SUM over
                       objects. The sum is permutation-invariant, so it degrades
                       gracefully when identity is imperfect - which our own
                       measurements showed matters (per-object r = 0.41 vs
                       aggregate r = 0.76 on identical readings).

The empirical motivation for conditioning at all: on `tilt_v2` (location) a
spatially-decomposed representation beat a global one 0.364 vs 0.056, while on
`make_coffee` (attribute) the global one won 0.430 vs 0.319. The right invariance
depends on the state type, so the read-out should too.

Usage (as a library, or to score a tracks file):
  python readout.py --tracks dense50.json --operator location_atomic
"""

import argparse
import json
import re
import pathlib
from collections import Counter

import numpy as np

RANK_WORD = {0: "Left", 1: "Center", 2: "Right"}


# --------------------------------------------------------------- utilities ----
def as_tracks(raw):
    """{obj: {frame: (cx, cy, area, [w, h])}} with int keys."""
    return {int(k): {int(f): tuple(v) for f, v in t.items()} for k, t in raw.items()}


def common_frames(tr):
    if not tr or not all(tr.values()):
        return []
    return sorted(set.intersection(*[set(t) for t in tr.values()]))


# --------------------------------------------------------------- operators ----
def location_atomic(tr, target=1, **_):
    """Final left-to-right rank of the target track. Track-Then-Bind's case."""
    cf = common_frames(tr)
    if not cf or target not in tr:
        return None
    f = cf[-1]
    xs = {j: tr[j][f][0] for j in tr}
    order = sorted(xs, key=lambda j: xs[j])
    return dict(rank=order.index(target), word=RANK_WORD.get(order.index(target)))


def location_grid(tr, target=0, rows=3, cols=3, **_):
    """Grid cell of the target, with the board inferred from all tracks.

    Quantising against the spread of the other objects rather than against image
    coordinates keeps the answer stable under camera pose, which is what defeats
    pixel-indexed read-outs.
    """
    cf = common_frames(tr)
    if not cf or target not in tr:
        return None
    f = cf[-1]
    xs = np.array([tr[j][f][0] for j in tr], float)
    ys = np.array([tr[j][f][1] for j in tr], float)
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    # one cell of padding, because the extremes are cell centres not board edges
    px = (x1 - x0) / max(1, cols - 1) / 2 if x1 > x0 else 1.0
    py = (y1 - y0) / max(1, rows - 1) / 2 if y1 > y0 else 1.0
    cx, cy = tr[target][f][0], tr[target][f][1]
    col = int(np.clip((cx - (x0 - px)) / max(1e-6, (x1 + px) - (x0 - px)) * cols,
                      0, cols - 1))
    row = int(np.clip((cy - (y0 - py)) / max(1e-6, (y1 + py) - (y0 - py)) * rows,
                      0, rows - 1))
    return dict(row=row + 1, col=col + 1,
                word=f"Row {row + 1}, Column {col + 1}")


def order_by_duration(tr, min_run=2, **_):
    """Which object persisted longest between its own start of motion and its
    disappearance. Used for "which took longest" questions."""
    durations = {}
    for j, t in tr.items():
        if len(t) < min_run:
            continue
        fr = sorted(t)
        ys = np.array([t[f][1] for f in fr], float)
        # release = first frame where this object starts moving downward
        dy = np.diff(ys)
        moving = np.nonzero(dy > 0.5)[0]
        start = fr[moving[0]] if moving.size else fr[0]
        durations[j] = fr[-1] - start
    if not durations:
        return None
    best = max(durations, key=lambda j: durations[j])
    # `word` must be set or the answer can never be mapped onto a choice. The
    # operators that returned word=None were structurally unable to produce an
    # answer, which is why only location_atomic ever scored above zero.
    # Objects are indexed from 0 but the choices ("Game 1", "Ball 2") count
    # from 1, so the label is the 1-based index.
    return dict(obj=best, durations={str(k): int(v) for k, v in durations.items()},
                word=str(best + 1), index_1based=best + 1)


def count_transitions(tr, levels=3, min_sep=2, **_):
    """Permutation-invariant transition count: quantise each object's own series,
    count level changes, then sum over objects."""
    total = 0
    per = {}
    for j, t in tr.items():
        if len(t) < 3:
            per[str(j)] = 0
            continue
        fr = sorted(t)
        v = np.array([t[f][1] for f in fr], float)      # vertical state
        if v.max() - v.min() < 1e-6:
            per[str(j)] = 0
            continue
        q = np.clip(((v - v.min()) / (v.max() - v.min()) * levels).astype(int),
                    0, levels - 1)
        ch, last = 0, -min_sep - 1
        for i in range(1, len(q)):
            if q[i] != q[i - 1] and i - last > min_sep:
                ch += 1
                last = i
        per[str(j)] = ch
        total += ch
    # a count answers with a number, so the number IS the word
    return dict(total=total, per_object=per, word=str(total))


OPERATORS = {
    "location_atomic": location_atomic,
    "location_grid": location_grid,
    "order_by_duration": order_by_duration,
    "count_transitions": count_transitions,
}

# which operator a question's VSTAT state labels imply
STATE_TYPE_TO_OPERATOR = {
    ("location", "atomic"): "location_atomic",
    ("location", "dictionary"): "order_by_duration",
    ("count", "atomic"): "count_transitions",
    ("count", "dictionary"): "count_transitions",
    ("attribute", "set"): "count_transitions",
}


def pick_operator(question, element, structure):
    """Read the state type off the question and its VSTAT labels."""
    q = (question or "").lower()
    if "row" in q and "column" in q:
        return "location_grid"
    if "longest" in q or "shortest" in q or "first" in q or "last" in q:
        return "order_by_duration"
    return STATE_TYPE_TO_OPERATOR.get((element, structure), "location_atomic")


def answer_letter(word, choices):
    """Map a predicted state description onto one of the offered choices.

    Exact match first. For grid answers an exact match often does not exist -
    a 3x3 board has 9 cells but only 4 options are offered - so fall back to the
    closest offered cell by Manhattan distance. Returning None there would be
    declining to answer a multiple-choice question, which cost 24 of 37 clips on
    shuffle_puzzle and made the arm unscoreable.
    """
    if not word:
        return None
    w = word.strip().lower()
    for li, c in enumerate(choices):
        if c.strip().lower() == w:
            return "ABCD"[li]

    # A numeric answer (a transition count, or a 1-based object index for
    # "which took longest") has to match choices written as bare numbers ("2")
    # or as labelled numbers ("Game 1", "Ball 3"). Exact string matching misses
    # both, which made the count and duration operators unscoreable.
    wn = re.findall(r"\d+", w)
    if len(wn) == 1:
        for li, c in enumerate(choices):
            cn = re.findall(r"\d+", c or "")
            if len(cn) == 1 and int(cn[0]) == int(wn[0]):
                return "ABCD"[li]

    def cell(s):
        m = re.findall(r"\d+", s or "")
        return (int(m[0]), int(m[1])) if len(m) >= 2 else None

    pw = cell(word)
    if pw is None:
        return None
    best, bd = None, None
    for li, c in enumerate(choices):
        pc = cell(c)
        if pc is None:
            continue
        d = abs(pc[0] - pw[0]) + abs(pc[1] - pw[1])
        if bd is None or d < bd:
            best, bd = "ABCD"[li], d
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", required=True, type=pathlib.Path)
    ap.add_argument("--operator", default="location_atomic", choices=sorted(OPERATORS))
    ap.add_argument("--target", type=int, default=1)
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--cols", type=int, default=3)
    args = ap.parse_args()

    d = json.loads(args.tracks.read_text())
    op = OPERATORS[args.operator]
    hits = n = 0
    for v in d.values():
        if "tracks" not in v:
            continue
        tgt = v.get("bind_idx")
        tgt = args.target if tgt is None else int(tgt)
        r = op(as_tracks(v["tracks"]), target=tgt, rows=args.rows, cols=args.cols)
        if not r:
            continue
        pred = answer_letter(r.get("word"), v["choices"])
        if pred is None:
            continue
        n += 1
        hits += int(pred == v["answer"])
    y = [v["answer"] for v in d.values() if "answer" in v]
    mode, mn = Counter(y).most_common(1)[0]
    acc = 100 * hits / max(1, n)
    se = 100 * float(np.sqrt((acc / 100) * (1 - acc / 100) / max(1, n)))
    print(f"operator = {args.operator}")
    print(f"accuracy = {acc:.1f}% +/- {se:.1f}  (scored {n}/{len(d)})")
    print(f"prior    = {100*mn/len(y):.1f}%  (always '{mode}')")


if __name__ == "__main__":
    main()
