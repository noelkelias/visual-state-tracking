#!/usr/bin/env python3
"""Turning grounded boxes into prompts for the segmenter.

Which prompt type is used is the single most consequential choice in the
pipeline on low-contrast footage. A positive POINT on a white cup against a
white table has no intensity boundary to stop at, so the mask grows outward
until it fills the table: measured areas were 32% of the frame each at 448 px
and 63% at 1024 px, three masks per clip with centroids 0-1 px apart. A BOX
bounds the extent directly and returns object-sized masks (~1.4k px).

Negative points are kept as an option because they were tried first. They help
but are not sufficient on their own: two of three tracks still ended up on the
background. They are placed left, right and below the box, never above, since
above is where neighbouring objects and the hand appear.
"""

import cv2
import numpy as np


def prompt_points(box, scale, W, H, n_neg=4, pad=0.55):
    """One positive point inside the cup, several negatives on the table.

    This is the fix for the dominant real-video failure. A white cup on a white
    table has no intensity boundary for SAM 2 to stop at, so a single positive
    point grows to the whole table: measured mask areas were 32% of the frame at
    448 px and 63% at 1024 px, three per clip, with centroids 0-1 px apart - the
    three "cups" were one table. Negative points just outside the grounded box
    say explicitly that the table is not the object, which is what the geometry
    cannot say on its own.

    Negatives are placed left, right and below the box - never above, because
    above is where the next cup in the row and the person's hand appear, and a
    negative there would fight the cup we want when the hand crosses it.
    """
    x0, y0, x1, y1 = [v * scale for v in box]
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    w, h = max(1.0, x1 - x0), max(1.0, y1 - y0)
    pos = [[cx, cy]]
    cand = [[x0 - pad * w, cy], [x1 + pad * w, cy],
            [cx, y1 + pad * h], [x0 - pad * w, y1 + pad * h],
            [x1 + pad * w, y1 + pad * h]]
    neg = [[float(np.clip(px, 1, W - 2)), float(np.clip(py, 1, H - 2))]
           for px, py in cand][:n_neg]
    return pos + neg, [1] + [0] * len(neg)


def draw_numbered(frame, boxes):
    """Outline and number each box, for asking a VLM which object is which."""
    vis = frame.copy()
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        cv2.rectangle(vis, (int(x0), int(y0)), (int(x1), int(y1)),
                      (0, 0, 255), 2)
        for col, th in (((0, 0, 255), 4), ((255, 255, 255), 1)):
            cv2.putText(vis, str(i), (int(x0) + 2, int(y0) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, th, cv2.LINE_AA)
    return vis
