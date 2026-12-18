"""Choosing frames: half the budget evenly, the rest where the model says it needs to look.

The model gives a probability for each quarter of the video (or all of it), and the remaining frames are spread over
the quarters in those proportions."""
import math

import numpy as np

from . import prompts


def quarter_weights(vlm, item, frames, duration, stats=None):
    """Weight of each quarter: its probability plus a quarter of the probability of "all of it"."""
    p = dict.fromkeys("ABCDE", 0.0)
    for tok, v in vlm.logprobs(prompts.where_to_look(item, duration), frames, stats=stats).items():
        t = tok.strip().strip(".").upper()
        if t in p:
            p[t] += math.exp(v)
    z = sum(p.values()) or 1.0
    return [round((p[c] + p["E"] / 4) / z, 3) for c in "ABCD"]


def spread_by_weight(weight, n, taken):
    """Pick n frame indices not taken yet, spread according to the weight."""
    cdf = np.cumsum(np.asarray(weight) + 1e-6)
    cdf /= cdf[-1]
    used, out = set(taken), []
    for q in (np.arange(n) + 0.5) / n:
        k = int(np.searchsorted(cdf, q))
        for d in range(len(weight)):
            j = next((j for j in (k + d, k - d) if 0 <= j < len(weight) and j not in used), None)
            if j is not None:
                used.add(j)
                out.append(j)
                break
    return sorted(out)


def frames_for(video, base, weights):
    """Keep every other baseline frame and spread the rest over the quarters by weight."""
    kept = base[::2]
    weight = np.repeat(weights, math.ceil(video.n / 4))[:video.n]
    extra = spread_by_weight(weight, len(base) - len(kept), {f.meta["idx"] for f in kept})
    return sorted(kept + video.frames(extra), key=lambda f: f.meta["idx"])


def choose_frames(vlm, item, video, base, stats=None):
    """Ask the model where to look; returns the chosen frames and the quarter weights."""
    w = quarter_weights(vlm, item, base[::2], video.n / video.fps, stats)
    return frames_for(video, base, w), w
