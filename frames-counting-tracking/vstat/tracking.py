"""Answer with the tracker's object numbers drawn on the frames, the one to follow in red.

The model names the kind of object to track, SAM 3 follows every such object (scripts/track.py), and the model then
picks the one numbered object it needs."""
import json
import re

import cv2
import numpy as np

from . import prompts
from .config import TRACKS_DIR

TRACK_FPS = 8
MAX_TRACK_FRAMES = 240
RED, DARK = (230, 30, 30), (30, 30, 30)


def name(vlm, item, frames, stats=None):
    """Ask the model which kind of object the tracker should follow."""
    reply = vlm.chat(prompts.what_to_track(item), frames, stats, max_tokens=8)
    return reply.strip().strip(".").strip('"').lower().replace("_", " ")


def key(item, noun):
    return re.sub(r"[^a-z0-9]+", "_", f"{item['video_path'].rsplit('.', 1)[0]}_{noun}".lower()).strip("_")


def job(item, noun, video):
    """A SAM 3 job: the video's frames at about 8 fps, at most 240 of them."""
    step = max(1, round(video.fps / TRACK_FPS), -(-video.n // MAX_TRACK_FRAMES))
    return {"key": key(item, noun), "video": item["video_path"], "noun": noun, "idx": list(range(0, video.n, step))}


def load(item, noun):
    """The track for this question, or None if it has not been made yet."""
    path = TRACKS_DIR / f"{key(item, noun)}.json"
    return json.loads(path.read_text()) if path.exists() else None


def draw(frames, track, red=None):
    """Draw each object's number at its top-left corner, in red for object `red`."""
    idx = np.array(track["idx"])
    out = []
    for fr in frames:
        img = fr.img.copy()
        h, w = img.shape[:2]
        r = max(8, round(0.03 * w))
        j = int(np.abs(idx - fr.meta["idx"]).argmin())
        if j >= track["start"]:
            for k, obj in track["objects"].items():
                p = obj["track"][j]
                if p is None:
                    continue
                half = 0.5 * np.sqrt(p[2] * h * w)
                c = (int(np.clip(p[0] * w - half, r, w - r)), int(np.clip(p[1] * h - half, r, h - r)))
                cv2.circle(img, c, r, RED if k == red else DARK, -1)
                cv2.putText(img, k, (c[0] - int(0.45 * r), c[1] + int(0.45 * r)), cv2.FONT_HERSHEY_SIMPLEX,
                            r / 22, (255, 255, 255), max(1, r // 7))
        out.append(type(fr)(fr.t, img, fr.meta))
    return out


def answer(vlm, item, frames, track, stats=None):
    """Let the model pick the object to follow, then answer with its number in red."""
    reply = vlm.chat(prompts.pick_object(item, track["noun"]), draw(frames, track), stats, max_tokens=8)
    numbers = re.findall(r"\d+", reply)
    focus = numbers[0] if len(numbers) == 1 and numbers[0] in track["objects"] else None
    text = prompts.answer_with_numbers(item, track["noun"], red=focus is not None)
    return focus, vlm.chat(text, draw(frames, track, focus), stats)
