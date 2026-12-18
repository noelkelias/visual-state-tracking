"""Run one question through the baseline and each step of our system: choosing frames, counting by parts and
tracking. Every answer is kept, so each step can be scored on its own."""
from . import prompts, routing, tracking
from .config import NUM_FRAMES, TRACKED_TASKS
from .counting import count, is_additive
from .scoring import score
from .selection import choose_frames, frames_for
from .video import Video


def _answer(item, raw):
    pred, s = score(item, raw)
    return {"raw": raw, "pred": pred, "score": s}


def run(vlm, item, video_root, rec=None, num_frames=NUM_FRAMES, ablate="none"):
    """Fill in whatever is still missing from the record `rec`.

    ablate in {"none", "no_frames", "no_counting", "no_tracking"} leaves one tool out.
    """
    rec = dict(rec or {})
    stats = rec.setdefault("stats", {})
    video = Video(video_root / item["video_path"])
    base = video.sample(num_frames)
    rec["metric"] = "MCQ_ACC" if item["is_mcq"] else "Numeric_MRA"

    if "baseline" not in rec:
        rec["baseline"] = _answer(item, vlm.chat(prompts.direct_answer(item), base, stats))

    if "frames" in rec:
        chosen = base if ablate == "no_frames" else frames_for(video, base, rec["quarters"])
    elif ablate == "no_frames":
        chosen, rec["quarters"] = base, [0.25] * 4
        rec["frames"] = _answer(item, vlm.chat(prompts.direct_answer(item), chosen, stats))
    else:
        chosen, rec["quarters"] = choose_frames(vlm, item, video, base, stats)
        rec["frames"] = _answer(item, vlm.chat(prompts.direct_answer(item), chosen, stats))

    if ablate != "no_counting" and is_additive(item) and "p_strike" not in rec:
        rec["p_strike"] = round(routing.strike_count(vlm, item, stats), 3)
        if rec["p_strike"] > 0.5:
            n, _ = count(vlm, item, chosen, stats=stats)
            rec["counting"] = _answer(item, str(n))

    if ablate != "no_tracking" and item["source_task"] in TRACKED_TASKS:
        if "noun" not in rec:
            rec["noun"] = tracking.name(vlm, item, chosen, stats)
        track = tracking.load(item, rec["noun"])
        if track is not None and "tracking" not in rec:
            rec["focus"], rec["tracking"] = None, None
            if track["objects"]:
                rec["focus"], raw = tracking.answer(vlm, item, chosen, track, stats)
                rec["tracking"] = _answer(item, raw)
    return rec
