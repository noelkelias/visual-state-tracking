from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import FRAME_MAX_SIDE, SAMPLE_FPS


@dataclass
class Frame:
    t: float
    img: np.ndarray
    meta: dict = field(default_factory=dict)


def shrink(img, max_side=FRAME_MAX_SIDE):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


class Video:
    def __init__(self, path):
        from decord import VideoReader, cpu
        self.vr = VideoReader(str(path), ctx=cpu(0))
        self.fps = float(self.vr.get_avg_fps())
        self.n = len(self.vr)

    def frames(self, idx):
        out = []
        for i in range(0, len(idx), 16):
            batch = idx[i:i + 16]
            for j, img in zip(batch, self.vr.get_batch(batch).asnumpy()):
                out.append(Frame(j / self.fps, shrink(img), {"idx": int(j), "fps": self.fps, "total": self.n}))
        return out

    def sample(self, num_frames):
        """Sample frames as the official setup does: 2 fps first, then num_frames of those, evenly spaced."""
        import torch
        nframes = self.n / self.fps * SAMPLE_FPS
        max_frames = (min(768, self.n) // 2) * 2
        nframes = int(min(min(max(nframes, 4), max_frames), self.n) // 2 * 2)
        idx = torch.linspace(0, self.n - 1, nframes).round().long().tolist()
        keep = np.unique(np.linspace(0, nframes - 1, num_frames, dtype=int))
        if nframes - 1 not in keep:
            keep = np.unique(np.append(keep, nframes - 1))
        return self.frames([idx[i] for i in keep])
