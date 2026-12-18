#!/usr/bin/env python3
"""Reading frames out of a clip, and making low-contrast scenes segmentable.

Two things live here because every stage needs them and getting either wrong
breaks everything downstream.

Sampling has to SPAN the clip. An earlier version capped the frame count
without widening the step, so it covered only the first 16 s of a 47 s video
and never saw the end the question asks about.

Contrast enhancement is local (CLAHE on the CIELAB L channel) rather than
global, because these scenes are uniformly bright and a global stretch simply
clips the background. Chroma is untouched, so colour cues are unchanged.
Measured effect on a white-table region: greyscale std 9.1 -> 22.2, and the
5th-95th percentile spread 23 -> 72 of 256 levels.
"""

import cv2
import numpy as np


def enhance(frame, clip_limit=3.0, grid=8):
    """CLAHE on L only. Local equalisation is the right tool here because the
    scene is globally bright: a global stretch would just clip the table."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)
    L = cv2.createCLAHE(clipLimit=clip_limit,
                        tileGridSize=(grid, grid)).apply(L)
    return cv2.cvtColor(cv2.merge([L, A, B]), cv2.COLOR_LAB2BGR)


def read_frames(path, fps, max_side, clahe, cap_frames=400, start_frame=0):
    """Evenly spaced frames spanning the WHOLE clip.

    Spanning matters: an earlier run capped the frame count without widening
    the step, so it only covered the first 16 s of a 47 s video and never saw
    the end the question asks about.
    """
    cap = cv2.VideoCapture(str(path))
    src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # propagation starts at the grounded prompt frame, not necessarily frame 0:
    # the separation-constrained grounding stage may only find three distinct
    # cups a little way into the clip. Everything after it is still covered, and
    # the question asks about the end.
    s0 = max(0, min(int(start_frame), max(0, total - 2)))
    span = max(1, total - s0)
    want = min(cap_frames, max(1, int(span / max(1, round(src / fps)))))
    idx = np.unique(np.linspace(s0, max(s0, total - 1), want).astype(int))
    frames, scale = [], 1.0
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if not ok:
            continue
        h, w = f.shape[:2]
        s = min(1.0, max_side / max(h, w))
        if s < 1.0:
            f = cv2.resize(f, (int(w * s), int(h * s)),
                           interpolation=cv2.INTER_AREA)
        scale = s
        frames.append(enhance(f) if clahe else f)
    cap.release()
    return frames, src, scale
