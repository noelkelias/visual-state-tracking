import math
import queue
import threading
from concurrent.futures import Future

import numpy as np

from .config import MAX_NEW_TOKENS, MAX_PIXELS, MIN_PIXELS, PATCH_SIZE, SYSTEM_PROMPT


def smart_resize(height, width, factor, min_pixels, max_pixels):
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def qwen_video(frames):
    """Resize frames the way the official Qwen setup does."""
    import torch
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as TF

    factor = PATCH_SIZE * 2
    max_pixels = max(min(768 * factor * factor, 128000 * factor * factor * 0.9 / len(frames) * 2), int(MIN_PIXELS * 1.05))
    h, w = smart_resize(*frames[0].img.shape[:2], factor, MIN_PIXELS, min(MAX_PIXELS, max_pixels))
    video = torch.from_numpy(np.stack([f.img for f in frames])).permute(0, 3, 1, 2)
    video = TF.resize(video, [h, w], interpolation=InterpolationMode.BICUBIC, antialias=True).float()
    video = video.round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()
    return video, _meta(frames)


def molmo_video(frames):
    """Molmo2 resizes frames itself, so only the metadata is added."""
    h, w = frames[0].img.shape[:2]
    meta = {**_meta(frames), "duration": frames[0].meta["total"] / frames[0].meta["fps"], "width": w, "height": h,
            "do_sample_frames": False}
    return np.stack([f.img for f in frames]), meta


def _meta(frames):
    m = frames[0].meta
    return {"fps": m["fps"], "frames_indices": [f.meta["idx"] for f in frames], "total_num_frames": m["total"],
            "video_backend": "decord"}


class VLM:
    """Qwen3-VL or Molmo2 on vLLM; calls from many threads are batched together."""

    def __init__(self, model):
        from transformers import AutoProcessor
        from vllm import LLM
        self.molmo = "molmo" in model.lower()
        self.max_tokens = 1024 if self.molmo else MAX_NEW_TOKENS
        if self.molmo:
            self.processor = AutoProcessor.from_pretrained(model, trust_remote_code=True)
            self.processor.chat_template = open(f"{model}/chat_template.jinja").read()
            self.llm = LLM(model=model, dtype="bfloat16", trust_remote_code=True, max_model_len=12288,
                           max_num_batched_tokens=8192, gpu_memory_utilization=0.85,
                           limit_mm_per_prompt={"video": {"count": 1, "num_frames": 64, "width": 640, "height": 640},
                                                "image": 0})
        else:
            self.processor = AutoProcessor.from_pretrained(model, max_pixels=MAX_PIXELS, min_pixels=MIN_PIXELS)
            self.llm = LLM(model=model, dtype="bfloat16", max_model_len=32768, gpu_memory_utilization=0.85,
                           limit_mm_per_prompt={"video": 1, "image": 0})
        self.q = queue.Queue()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        engine = self.llm.llm_engine
        pending, n = {}, 0
        while True:
            # block only when nothing is running
            while True:
                try:
                    req, params, fut = self.q.get() if not pending else self.q.get_nowait()
                except queue.Empty:
                    break
                rid, n = str(n), n + 1
                try:
                    engine.add_request(rid, req, params)
                    pending[rid] = fut
                except Exception as e:
                    fut.set_exception(e)
                if self.q.empty():
                    break
            if not pending:
                continue
            try:
                outs = engine.step()
            except Exception as e:
                for fut in pending.values():
                    fut.set_exception(e)
                pending.clear()
                continue
            for o in outs:
                if o.finished and o.request_id in pending:
                    pending.pop(o.request_id).set_result(o.outputs[0])

    def _submit(self, text, frames, params, prefix=""):
        content = ([{"type": "video"}] if frames else []) + [{"type": "text", "text": text}]
        msgs = [{"role": "user", "content": content}]
        if not self.molmo:
            msgs.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
        prompt = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        req = {"prompt": prompt + prefix}
        if frames:
            req["multi_modal_data"] = {"video": [molmo_video(frames) if self.molmo else qwen_video(frames)]}
            req["mm_processor_kwargs"] = {"do_sample_frames": False} if self.molmo else \
                {"do_sample_frames": False, "do_resize": False}
        fut = Future()
        self.q.put((req, params, fut))
        return fut.result()

    def chat(self, text, frames=(), stats=None, max_tokens=None):
        """Greedy answer, as in the official evaluation."""
        from vllm import SamplingParams
        frames = list(frames)
        out = self._submit(text, frames, SamplingParams(temperature=0.0, max_tokens=max_tokens or self.max_tokens))
        _count(stats, frames)
        return out.text

    def logprobs(self, text, frames=(), prefix="", stats=None, top=20):
        """{token: log-probability} for the next token after `prefix`."""
        from vllm import SamplingParams
        frames = list(frames)
        out = self._submit(text, frames, SamplingParams(temperature=0.0, max_tokens=1, logprobs=top), prefix)
        _count(stats, frames)
        return {lp.decoded_token: lp.logprob for lp in out.logprobs[0].values()}


def _count(stats, frames):
    if stats is not None:
        stats["calls"] = stats.get("calls", 0) + 1
        stats["frames"] = stats.get("frames", 0) + len(frames)
