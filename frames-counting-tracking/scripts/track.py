"""Run SAM 3 on the jobs in tracks/jobs.json, in the SAM 3 environment.

Objects are found once, on the first frame that shows any, and then only followed, so each keeps its number."""
import argparse
import json
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import sam3
import torch
from decord import VideoReader, cpu
from PIL import Image
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_video_model

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vstat.config import DATA_DIR, TRACKS_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(DATA_DIR / "vstat"))
ap.add_argument("--max-objects", type=int, default=20)
args = ap.parse_args()

jobs = [j for j in json.loads((TRACKS_DIR / "jobs.json").read_text()) if not (TRACKS_DIR / f"{j['key']}.json").exists()]
print(f"{len(jobs)} jobs", flush=True)

bpe = Path(sam3.__file__).parent / "assets" / "bpe_simple_vocab_16e6.txt.gz"
detector = Sam3Processor(build_sam3_image_model(bpe_path=str(bpe)), confidence_threshold=0.5)
video_model = build_sam3_video_model()
tracker = video_model.tracker
tracker.backbone = video_model.detector.backbone


def detect(img, noun):
    """Boxes and scores of every `noun` on one frame."""
    state = detector.set_image(Image.fromarray(img))
    state = detector.set_text_prompt(state=state, prompt=noun)
    boxes, scores = state["boxes"].float().cpu().numpy(), state["scores"].float().cpu().numpy()
    order = np.argsort(-scores)[:args.max_objects]
    return boxes[order], scores[order]


def follow(frames, boxes):
    """Follow the objects in `boxes` from frames[0]; returns {number: [x, y, area] or None per frame}."""
    h, w = frames.shape[1:3]
    tracks = {k + 1: [None] * len(frames) for k in range(len(boxes))}
    tmp = tempfile.mkdtemp()
    try:
        for i, img in enumerate(frames):
            Image.fromarray(img).save(f"{tmp}/{i:05d}.jpg", quality=95)
        state = tracker.init_state(video_path=tmp)
        for k, b in enumerate(boxes):
            tracker.add_new_points_or_box(state, frame_idx=0, obj_id=k + 1,
                                          box=torch.tensor(b / [w, h, w, h], dtype=torch.float32))
        for fi, ids, _, masks, _ in tracker.propagate_in_video(state, start_frame_idx=0, max_frame_num_to_track=len(frames),
                                                               reverse=False, propagate_preflight=True, tqdm_disable=True):
            for oid, m in zip(ids, masks):
                m = (m[0] > 0).cpu().numpy()
                if m.any():
                    ys, xs = np.nonzero(m)
                    tracks[int(oid)][fi] = [round(float(xs.mean()) / w, 4), round(float(ys.mean()) / h, 4),
                                            round(float(m.mean()), 5)]
        tracker.clear_all_points_in_video(state)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return tracks


for n, job in enumerate(jobs, 1):
    try:
        frames = VideoReader(str(Path(args.data) / job["video"]), ctx=cpu(0)).get_batch(job["idx"]).asnumpy()
        start, boxes, scores = 0, np.zeros((0, 4)), np.zeros(0)
        for start in range(max(1, len(frames) // 4)):  # first frame with any objects
            boxes, scores = detect(frames[start], job["noun"])
            if len(boxes):
                break
        res = {"key": job["key"], "noun": job["noun"], "idx": job["idx"], "start": start, "objects": {}}
        if len(boxes):
            tracks = follow(frames[start:], boxes)
            res["objects"] = {str(k): {"score": round(float(scores[k - 1]), 3), "track": [None] * start + t}
                              for k, t in tracks.items()}
        (TRACKS_DIR / f"{job['key']}.json").write_text(json.dumps(res))
        print(f"[{n}/{len(jobs)}] {job['key']}: {len(res['objects'])} objects", flush=True)
    except Exception:
        print(f"[{n}/{len(jobs)}] {job['key']} failed\n{traceback.format_exc(limit=3)}", flush=True)
        torch.cuda.empty_cache()
