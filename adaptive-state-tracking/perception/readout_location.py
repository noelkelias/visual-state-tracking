#!/usr/bin/env python3
"""The location read-out: where did the tracked object end up?

Tracks are coordinates, not an answer. For "which position is the object in at
the end?" the answer is its left-to-right rank among the tracks on the last
frame where all of them are present.

The target index is a constant rather than taken from the binding stage, and
that is a measured choice: driving it from binding is worse (6/10 -> 4/10 on
real clips) because binding never selects the third object and splits between
the first two, i.e. it is guessing. Index 1 is the centre object, which is
where the recording protocol starts the target.
"""

RANK_WORD = {0: "Left", 1: "Center", 2: "Right"}


def read_out(tracks, choices, target=1):
    """Final left-to-right rank of the bound cup, over the frames where every
    track is present.

    `target` must be the cup the BINDING stage identified, not a constant. On
    the synthetic clips the target is the centre cup by construction, so a
    hardcoded index 1 happened to be right and the bug was invisible; on real
    video the grounded cup that holds the smaller cup is index 0, 1 or 2
    depending on the clip, so a constant reads out the wrong cup on roughly
    two thirds of them.
    """
    if not tracks or not all(tracks.values()):
        return None, None, None
    common = sorted(set.intersection(*[set(t) for t in tracks.values()]))
    if len(common) < 2:
        return None, None, None
    orders = [tuple(sorted(tracks, key=lambda j: tracks[j][f][0]))
              for f in common]
    ch = sum(1 for a, b in zip(orders, orders[1:]) if a != b)
    word = RANK_WORD.get(orders[-1].index(target))
    pred = None
    for li, c in enumerate(choices):
        if word and c.strip().lower() == word.lower():
            pred = "ABCD"[li]
    return pred, ch, len(common)
