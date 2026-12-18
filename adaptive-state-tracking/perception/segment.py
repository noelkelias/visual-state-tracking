#!/usr/bin/env python3
"""Loading the video segmenter and propagating masks through a clip.

Two implementation details are load-bearing and were each found the hard way.

Masks are copied out of the processor's buffers immediately. The processor
reuses that storage, so reading it lazily produced masks that measured 14k
nonzero pixels and then came back empty within the same loop iteration.

Long clips are propagated in WINDOWS. The processor resizes every frame to
1024x1024 and tensorises a whole session at once, so a 39 s clip at 24 fps
needs 10.55 GiB and overflows a 22 GB GPU inside the processor, where the model
dtype cannot help. Each window after the first is re-prompted from the previous
window's final mask boxes, so identity carries across the seam, and memory
becomes a function of window size rather than clip length. Windows are kept
large (280 frames) to keep seams rare.

A mask larger than a few times its prompt box is rejected rather than used: it
has captured the background, and contributing its centroid to a left-to-right
ordering is worse than contributing nothing.
"""

import numpy as np
import torch

from .prompts import prompt_points

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16,
          "float16": torch.float16}

HF_IDS = {"tiny": "facebook/sam2.1-hiera-tiny",
          "small": "facebook/sam2.1-hiera-small",
          "base": "facebook/sam2.1-hiera-base-plus",
          "large": "facebook/sam2.1-hiera-large"}
RANK_WORD = {0: "Left", 1: "Center", 2: "Right"}


def load_sam2(size, dtype="float32"):
    from transformers import Sam2VideoModel, Sam2VideoProcessor
    hf = HF_IDS.get(size, HF_IDS["large"])
    dt = DTYPES[dtype]
    # Dense sampling on a 39 s clip means ~900 frames of video session state,
    # which overflows a 22 GB GPU in float32 (it tried to allocate 10.55 GiB).
    # bfloat16 halves the activation memory and is lossless for this use: the
    # read-out only needs mask centroids, not fine mask boundaries.
    m = Sam2VideoModel.from_pretrained(hf, torch_dtype=dt).eval()
    p = Sam2VideoProcessor.from_pretrained(hf)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loaded {hf} on {dev}", flush=True)
    return m.to(dev), p, dev, dt


def track_clip(model, proc, dev, frames, boxes, scale, n_neg=4,
               area_mult=6.0, mode="point", dt=None):
    """{obj: {frame: (cx, cy, area, w, h)}}.

    Masks are copied out of the processor's buffers immediately: SAM 2 reuses
    that storage, and reading it lazily produced masks that measured 14k
    nonzero pixels and then empty within the same loop iteration.
    """
    rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]
    H, W = frames[0].shape[:2]
    n_obj = len(boxes)
    if n_obj == 0:
        return {}
    per_pts, per_lbl, max_area = [], [], []
    for b in boxes:
        p, l = prompt_points(b, scale, W, H, n_neg=n_neg)
        per_pts.append([[float(x), float(y)] for x, y in p])
        per_lbl.append(l)
        bw = max(1.0, (b[2] - b[0]) * scale)
        bh = max(1.0, (b[3] - b[1]) * scale)
        # a cup mask cannot plausibly exceed a few times its grounded box; the
        # table masks measured 20-250x the box area
        max_area.append(area_mult * bw * bh)
    sess = proc.init_video_session(video=rgb, inference_device=dev,
                                   dtype=dt or torch.float32)
    kw = dict(inference_session=sess, frame_idx=0,
              obj_ids=list(range(n_obj)), original_size=(H, W))
    scaled_boxes = [[float(b[0] * scale), float(b[1] * scale),
                     float(b[2] * scale), float(b[3] * scale)] for b in boxes]
    if mode in ("box", "both"):
        # A box bounds the object's extent directly, which is what a white cup
        # on a white table cannot supply through intensity. Points alone left
        # two of three tracks on the table (rejected 240/240 frames).
        kw["input_boxes"] = [scaled_boxes]
        if mode == "both":
            kw["input_points"] = [per_pts]
            kw["input_labels"] = [per_lbl]
    else:
        kw["input_points"] = [per_pts]
        kw["input_labels"] = [per_lbl]
    try:
        proc.add_inputs_to_inference_session(**kw)
    except Exception as e:                                 # noqa: BLE001
        # fall back to points so a signature mismatch degrades rather than
        # kills the run; the mode actually used is recorded per clip
        print(f"  prompt mode {mode} rejected ({str(e)[:90]}); using points",
              flush=True)
        mode = "point"
        proc.add_inputs_to_inference_session(
            inference_session=sess, frame_idx=0,
            obj_ids=list(range(n_obj)), original_size=(H, W),
            input_points=[per_pts], input_labels=[per_lbl])
    tracks = {j: {} for j in range(n_obj)}
    rejected = {j: 0 for j in range(n_obj)}
    with torch.inference_mode():
        for seg in model.propagate_in_video_iterator(sess, start_frame_idx=0):
            fidx = int(seg["frame_idx"] if isinstance(seg, dict)
                       else seg.frame_idx)
            raw = seg["pred_masks"] if isinstance(seg, dict) else seg.pred_masks
            if raw is None:
                continue
            post = proc.post_process_masks([raw], original_sizes=[(H, W)],
                                           binarize=True)[0]
            arr = np.array(post.detach().cpu().numpy(), copy=True)
            for j in range(min(n_obj, arr.shape[0])):
                m = np.array(arr[j], copy=True).astype(bool)
                while m.ndim > 2:
                    m = m[0]
                a = int(m.sum())
                if a < 20:
                    continue
                if a > max_area[j]:
                    # the mask has swallowed the table: drop this frame for
                    # this object rather than contribute a table centroid to
                    # the left-to-right ordering
                    rejected[j] += 1
                    continue
                ys, xs = np.nonzero(m)
                tracks[j][fidx] = (round(float(xs.mean()), 1),
                                   round(float(ys.mean()), 1), a,
                                   int(xs.max() - xs.min() + 1),
                                   int(ys.max() - ys.min() + 1))
    return tracks, rejected, mode


def track_chunked(model, proc, dev, frames, boxes, scale, n_neg=4,
                  area_mult=6.0, mode="box", dt=None, window=300, stride_ov=1):
    """Track a long clip in bounded memory by re-prompting across windows.

    Why this exists. Temporal density is the dominant axis for identical
    objects (6 fps -> 24 fps took the synthetic shell game from 32% to 100%),
    but SAM 2's processor resizes every frame to 1024x1024 and tensorises the
    WHOLE clip at `init_video_session`. A 39 s clip at 24 fps is ~900 frames,
    which is 10.55 GiB in float32 and overflows a 22 GB GPU - and it overflows
    inside the processor, so model dtype does not help.

    So the clip is tracked in windows of `window` frames. Window 0 is seeded
    from the grounded boxes; every later window is seeded from the bounding
    boxes of the previous window's final masks, per object and in the same
    object order, so identity carries across the seam. Memory is now set by
    `window` rather than by clip length, which decouples frame rate from
    whether the clip fits on the GPU.

    The seam is the one place identity can be lost, so windows are deliberately
    large (300 frames) to keep seams rare: a 900-frame clip has two.
    """
    n_obj = len(boxes)
    if n_obj == 0:
        return {}, {}, mode
    all_tracks = {j: {} for j in range(n_obj)}
    all_rej = {j: 0 for j in range(n_obj)}
    cur_boxes = list(boxes)
    cur_scale = scale
    start = 0
    used_mode = mode
    while start < len(frames):
        end = min(len(frames), start + window)
        sub = frames[start:end]
        tr, rej, used_mode = track_clip(
            model, proc, dev, sub, cur_boxes, cur_scale, n_neg=n_neg,
            area_mult=area_mult, mode=mode, dt=dt)
        for j in range(n_obj):
            for f, v in tr.get(j, {}).items():
                all_tracks[j][start + f] = v
            all_rej[j] += rej.get(j, 0)
        if end >= len(frames):
            break
        # re-seed from where each object actually ended this window
        nxt, ok = [], True
        for j in range(n_obj):
            t = tr.get(j, {})
            if not t:
                ok = False
                break
            lf = max(t)
            cx, cy, a, w, h = t[lf]
            half_w, half_h = max(4.0, w / 2.0), max(4.0, h / 2.0)
            # boxes are consumed in ORIGINAL coordinates and scaled inside
            # track_clip, so undo the scale here
            nxt.append([(cx - half_w) / cur_scale, (cy - half_h) / cur_scale,
                        (cx + half_w) / cur_scale, (cy + half_h) / cur_scale])
        if not ok:
            break                       # an object was lost; stop extending
        cur_boxes = nxt
        start = end - stride_ov if stride_ov else end
    return all_tracks, all_rej, used_mode
