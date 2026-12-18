#!/usr/bin/env python3
"""Our own VLM baseline on the same 50 shell_game_rotate clips.

We run this ourselves rather than quoting a number from the VSTAT paper, so the
headline comparison is against a baseline we controlled: same clips, same
question, N uniformly spaced frames.

Usage:
  python baseline_vlm.py --videos data/shell --boxes boxes_shell50.json \
      --frames 16 --out vlm_shell.json
"""
import argparse
import json
import pathlib
import re
import sys
import time
from collections import Counter

import cv2
import numpy as np

import sys, pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from infra.vlm_client import VLMClient  # noqa: E402

PROMPT = """These {n} frames are in time order from a video.

{question}

Answer with the option letter alone."""


def frames_of(path, n_frames):
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for f in np.linspace(0, max(0, total - 1), n_frames).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, fr = cap.read()
        if ok:
            _, buf = cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            out.append(buf.tobytes())
    cap.release()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", type=pathlib.Path, required=True)
    ap.add_argument("--boxes", type=pathlib.Path, required=True)
    ap.add_argument("--qa", type=pathlib.Path,
                    default=pathlib.Path("data/meta/vstat_qa_clean.json"))
    ap.add_argument("--task", default="shell_game_rotate")
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--model", default="anthropic.claude-sonnet-5-5")
    ap.add_argument("--out", type=pathlib.Path,
                    default=pathlib.Path("vlm_shell.json"))
    args = ap.parse_args()

    B = json.loads(args.boxes.read_text())
    # the first grounding script stored answer/choices but not the question
    # text, so questions come from the annotation file when they are missing
    qmap = {}
    if args.qa.exists():
        qa = json.loads(args.qa.read_text())
        qmap = {pathlib.Path(r["video_path"]).stem.split("_pt")[0]: r["question"]
                for v in qa["data"].values() for r in v
                if r["source_task"] == args.task}

    br = VLMClient(args.model)
    names = sorted(B)[: args.limit]
    rows, t0 = [], time.perf_counter()
    for i, name in enumerate(names, 1):
        rec = B[name]
        cand = sorted(args.videos.glob(name.split(".")[0] + "*.mp4"))
        if not cand:
            continue
        imgs = frames_of(cand[0], args.frames)
        qtext = rec.get("question") or qmap.get(name.split(".")[0], "")
        txt = br.ask(imgs, PROMPT.format(n=len(imgs), question=qtext),
                     max_tokens=64) or ""
        m = re.findall(r"\b([ABCD])\b", txt.upper())
        pred = m[-1] if m else None
        rows.append(dict(video=name, answer=rec["answer"], pred=pred,
                         ok=bool(pred == rec["answer"])))
        if i % 10 == 0:
            print(f"  {i}/{len(names)} ({time.perf_counter()-t0:.0f}s)",
                  flush=True)

    if not rows:
        print("no clips scored")
        return
    args.out.write_text(json.dumps(rows, indent=1))
    parsed = [r for r in rows if r["pred"]]
    acc = 100 * sum(r["ok"] for r in parsed) / max(1, len(parsed))
    se = 100 * float(np.sqrt((acc / 100) * (1 - acc / 100) / max(1, len(parsed))))
    y = [r["answer"] for r in rows]
    mode, mn = Counter(y).most_common(1)[0]
    print(f"\n=== VLM baseline, {args.frames} uniform frames, {args.task} ===")
    print(f"accuracy = {acc:.1f}% +/- {se:.1f}  "
          f"(parsed {len(parsed)}/{len(rows)})")
    print(f"prior    = {100*mn/len(y):.1f}%  (always '{mode}')")
    print(f"random   = 33.3%")


if __name__ == "__main__":
    main()
