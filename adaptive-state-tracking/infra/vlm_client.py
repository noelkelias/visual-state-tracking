#!/usr/bin/env python3
"""Client for a hosted vision-language model, plus two small helpers.

Everything that talks to the model goes through here, so swapping providers
means editing one file. The transport is configured entirely from the
environment and nothing about the provider is hardcoded in the logic:

  VLM_SERVICE   the API the SDK should talk to   (default below)
  VLM_REGION    region, if the provider needs one
  VLM_PROFILE   named credential profile, optional - otherwise the SDK's
                default credential chain is used

Credentials are never read or printed by this module.

The retry loop handles the things that actually went wrong in practice: rate
limits (back off and retry rather than lose the clip), a model that rejects the
`thinking` or `temperature` field, a model that needs a regional prefix on its
id, and an empty reply caused by hitting the token cap (retry with a larger
cap).

`jpeg` and `parse_boxes` live here because every caller needs them: images go
to the model as JPEG, and box replies come back as text that has to be parsed.
"""

import os
import re
import time

import cv2
import numpy as np

import boto3

SERVICE = os.environ.get("VLM_SERVICE", "bedrock-runtime")
REGION = os.environ.get("VLM_REGION", "us-east-1")
PROFILE = os.environ.get("VLM_PROFILE") or None

class VLMClient:
    def __init__(self, model, profile=PROFILE, region=REGION):
        self.model = model
        # Try a named profile if one was given, otherwise use the default
        # credential chain (environment variables or the SDK's config file).
        # Credentials are never read or printed here.
        sess = None
        if profile:
            try:
                sess = boto3.Session(profile_name=profile, region_name=region)
                sess.client("sts").get_caller_identity()
            except Exception:                             # noqa: BLE001
                sess = None
        if sess is None:
            sess = boto3.Session(region_name=region)
        self.client = sess.client(SERVICE)
        self.calls = self.in_tok = self.out_tok = 0
        self.use_temp = True
        self.no_think = True

    def ask(self, images, text, max_tokens=512, retries=8):
        content = [{"image": {"format": "jpeg", "source": {"bytes": im}}}
                   for im in images]
        content.append({"text": text})
        last = None
        for a in range(retries):
            try:
                cfg = {"maxTokens": max_tokens}
                if self.use_temp:
                    cfg["temperature"] = 0.0
                kw = {}
                if self.no_think:
                    kw["additionalModelRequestFields"] = {
                        "thinking": {"type": "disabled"}}
                r = self.client.converse(
                    modelId=self.model,
                    messages=[{"role": "user", "content": content}],
                    inferenceConfig=cfg, **kw)
                u = r.get("usage", {})
                self.in_tok += u.get("inputTokens", 0)
                self.out_tok += u.get("outputTokens", 0)
                self.calls += 1
                blocks = r["output"]["message"].get("content", [])
                txt = " ".join(b["text"] for b in blocks if "text" in b).strip()
                if not txt and r.get("stopReason") == "max_tokens" and max_tokens < 6000:
                    max_tokens *= 4
                    continue
                return txt
            except Exception as e:                       # noqa: BLE001
                last = e
                msg = str(e)
                if "Throttling" in msg or "Too many tokens" in msg:
                    # large models have tight token quotas; back off hard and
                    # serially rather than failing the clip
                    time.sleep(15 * (a + 1))
                    continue
                if ("thinking" in msg.lower() or "additionalModelRequest" in msg) \
                        and self.no_think:
                    self.no_think = False
                    continue
                if "temperature" in msg and self.use_temp:
                    self.use_temp = False
                    continue
                if "inference profile" in msg and not self.model.startswith("us."):
                    self.model = "us." + self.model
                    continue
                time.sleep(1.5 * (2 ** a))
        raise RuntimeError(f"VLM request failed: {last}")



def jpeg(frame, max_side=960, q=92):
    h, w = frame.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        frame = cv2.resize(frame, (int(w * s), int(h * s)),
                           interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, q])
    return buf.tobytes()



def parse_boxes(txt, W, H):
    """Lines like 'cup: 120 340 260 520' with coords normalised to 0-1000."""
    out = []
    for line in (txt or "").splitlines():
        nums = re.findall(r"\d+(?:\.\d+)?", line)
        if len(nums) < 4:
            continue
        x0, y0, x1, y1 = (float(v) for v in nums[-4:])
        if max(x0, y0, x1, y1) <= 1.01:            # already 0-1
            sx = sy = 1.0
        else:
            sx = sy = 1 / 1000.0
        x0, x1 = sorted((x0 * sx * W, x1 * sx * W))
        y0, y1 = sorted((y0 * sy * H, y1 * sy * H))
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        if (x1 - x0) * (y1 - y0) > 0.5 * W * H:    # reject table-sized boxes
            continue
        out.append([round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)])
    return out


