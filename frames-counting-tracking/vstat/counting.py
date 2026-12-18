"""Counting by parts: the model counts each short part of the video, and the counts are added up.

Each part gives a probability for every count; the total's distribution is their convolution, and the answer is the
count with the highest expected score."""
import math
import re

import cv2
import numpy as np

from . import prompts
from .scoring import mean_relative_accuracy

DIGITS = [str(d) for d in range(10)]

ADDITIVE = re.compile(
    r"\bhow many times\b"
    r"|^how many \w+( \w+)? (are|were|is|was) (made|hit|thrown|scored|attempted|committed|pushed|touched)\b"
    r"|\bhow many \w+ (does|did) .* (throw|make|hit|score|commit|attempt|touch|push)\b"
    r"|how many pages were turned"
    r"|how many (tightening|untightening|goals|punches|hits|shots|passes|touches)\b", re.I)
# counts that are not sums over time
NOT_ADDITIVE = re.compile(r"different|distinct|remain|need|left\b|percentage|rank|consecutive", re.I)


def is_additive(item):
    """Whether the question asks for a number of events that can be added up over time."""
    if item["is_mcq"]:
        return False
    q = item["question"].split("\n")[0].replace("*", "")
    return bool(ADDITIVE.search(q)) and not NOT_ADDITIVE.search(q)


def parts(frames, k, min_frames=4):
    """Cut the frames into up to k consecutive parts, where the picture changes least."""
    n = len(frames)
    k = max(1, min(k, n // min_frames))
    if k == 1:
        return [frames]
    small = [cv2.resize(cv2.cvtColor(f.img, cv2.COLOR_RGB2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
             for f in frames]
    change = [float(np.abs(small[c] - small[c - 1]).mean()) for c in range(1, n)]  # change[c - 1]: cut before frame c
    lo, hi = max(min_frames, round(0.5 * n / k)), max(min_frames, round(1.5 * n / k))
    # best[i][c]: least change at the cuts when i parts cover frames[:c]
    best = [[math.inf] * (n + 1) for _ in range(k + 1)]
    back = [[0] * (n + 1) for _ in range(k + 1)]
    best[0][0] = 0.0
    for i in range(1, k + 1):
        for c in range(1, n + 1):
            for prev in range(max(0, c - hi), c - lo + 1):
                cost = best[i - 1][prev] + (change[c - 1] if c < n else 0.0)
                if cost < best[i][c]:
                    best[i][c], back[i][c] = cost, prev
    if best[k][n] == math.inf:
        bounds = [round(i * n / k) for i in range(k + 1)]
    else:
        bounds = [n]
        for i in range(k, 0, -1):
            bounds.append(back[i][bounds[-1]])
        bounds = bounds[::-1]
    return [frames[bounds[i]:bounds[i + 1]] for i in range(k)]


def part_distribution(vlm, item, seg, i, k, min_p=0.02, stats=None):
    """The model's probability for each count in one part."""
    text = prompts.count_part(item, i, k, seg[0].t, seg[-1].t)
    first = {t: math.exp(v) for t, v in vlm.logprobs(text, seg, stats=stats).items()}
    digits = {int(t): p for t, p in first.items() if t in DIGITS}
    neg = first.get("-", 0.0)
    z = sum(digits.values()) + neg
    if z <= 0:
        return {0: 1.0}
    dist = {n: p / z for n, p in digits.items()}
    if neg / z >= min_p:
        nxt = {t: math.exp(v) for t, v in vlm.logprobs(text, seg, "-", stats=stats).items()}
        zz = sum(nxt.get(t, 0.0) for t in DIGITS) or 1.0
        for t in DIGITS:
            if nxt.get(t, 0.0) > 0:
                dist[-int(t)] = dist.get(-int(t), 0.0) + (neg / z) * nxt[t] / zz
    return dist


def convolve(a, b):
    out = {}
    for x, p in a.items():
        for y, q in b.items():
            out[x + y] = out.get(x + y, 0.0) + p * q
    return out


def best_count(dist):
    """The count with the highest expected score under dist."""
    lo, hi = min(min(dist), 0), max(dist)
    return max(range(lo, hi + 1), key=lambda c: sum(p * mean_relative_accuracy(c, g) for g, p in dist.items()))


def count(vlm, item, frames, k=8, stats=None):
    """Count by parts; returns the answer and the distribution of each part."""
    segs = parts(frames, k)
    per = [part_distribution(vlm, item, seg, i, len(segs), stats=stats) for i, seg in enumerate(segs)]
    total = {0: 1.0}
    for d in per:
        total = convolve(total, d)
    return best_count(total), per
