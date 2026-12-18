"""Run the baseline and our system on VSTAT and print the scores.

A rerun only does what is missing, so running it again after scripts/track.py adds the tracking answers."""
import argparse
import json
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vstat import tracking
from vstat.config import DATA_DIR, MODELS, NUM_FRAMES, RESULTS_DIR, TRACKED_TASKS, TRACKS_DIR
from vstat.data import available, load_items
from vstat.video import Video

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen3-vl-4b", choices=list(MODELS))
ap.add_argument("--frames", type=int, default=NUM_FRAMES)
ap.add_argument("--workers", type=int, default=16)
ap.add_argument("--data", default=str(DATA_DIR / "vstat"))
ap.add_argument("--ablate", default="none",
                choices=["none", "no_frames", "no_counting", "no_tracking"],
                help="leave one tool out: no_frames / no_counting / no_tracking")
ap.add_argument("--out", help="default: results/<model>.jsonl, or results/<model>_<ablate>.jsonl")
ap.add_argument("--report", action="store_true", help="only print the scores of an existing results file")
args = ap.parse_args()

data = Path(args.data)
items = available(load_items(data / "vstat_qa_clean.json"), data)
if args.out:
    out = Path(args.out)
elif args.ablate == "none":
    out = RESULTS_DIR / f"{args.model}.jsonl"
else:
    out = RESULTS_DIR / f"{args.model}_{args.ablate}.jsonl"


def load(path):
    """Read a results file, keeping the last record of each question."""
    if not path.exists():
        return {}
    return {r["id"]: r for r in map(json.loads, filter(str.strip, path.read_text().splitlines()))}


def waiting_for_tracks(it, rec):
    return (args.ablate != "no_tracking"
            and it["source_task"] in TRACKED_TASKS and "tracking" not in rec)


if not args.report:
    from vstat.pipeline import run
    from vstat.vlm import VLM

    out.parent.mkdir(parents=True, exist_ok=True)
    done = load(out)
    todo = [it for it in items if it["id"] not in done
            or waiting_for_tracks(it, done[it["id"]]) and tracking.load(it, done[it["id"]]["noun"]) is not None]
    vlm = VLM(MODELS[args.model])

    def one(it):
        old = done.get(it["id"], {})
        start = time.time()
        try:
            rec = run(vlm, it, data, old, args.frames, ablate=args.ablate)
        except Exception:
            print(f"{it['id']} failed:\n{traceback.format_exc(limit=3)}", flush=True)
            return None
        return {"id": it["id"], "task": it["source_task"], **rec,
                "seconds": round(old.get("seconds", 0) + time.time() - start, 1)}

    with open(out, "a") as f, ThreadPoolExecutor(args.workers) as ex:
        for fut in tqdm(as_completed([ex.submit(one, it) for it in todo]), total=len(todo)):
            if fut.result() is not None:
                f.write(json.dumps(fut.result()) + "\n")
                f.flush()
    done = load(out)
    out.write_text("".join(json.dumps(done[i]) + "\n" for i in sorted(done)))

    waiting = [it for it in items if it["id"] in done and waiting_for_tracks(it, done[it["id"]])]
    if waiting:
        TRACKS_DIR.mkdir(exist_ok=True)
        jobs_file = TRACKS_DIR / "jobs.json"
        jobs = {j["key"]: j for j in (json.loads(jobs_file.read_text()) if jobs_file.exists() else [])}
        for it in waiting:
            j = tracking.job(it, done[it["id"]]["noun"], Video(data / it["video_path"]))
            jobs[j["key"]] = j
        jobs_file.write_text(json.dumps(list(jobs.values())))
        print(f"{len(waiting)} questions wait for tracks: run scripts/track.py, then this again.")


def mean(xs):
    return 100 * sum(xs) / len(xs) if xs else float("nan")


def paired(recs, answer):
    """Mean of (answer - baseline) per question, with a 95% interval."""
    d = [answer(r)["score"] - r["baseline"]["score"] for r in recs]
    m = sum(d) / len(d)
    sd = (sum((x - m) ** 2 for x in d) / max(1, len(d) - 1)) ** 0.5
    return f"{100 * m:+.2f} ± {196 * sd / len(d) ** 0.5:.2f}"


SYSTEMS = {
    "Baseline": lambda r: r["baseline"],
    "+ Frames": lambda r: r["frames"],
    "+ Counting": lambda r: r.get("counting") or r["frames"],
    "+ Tracking": lambda r: r.get("tracking") or r.get("counting") or r["frames"],
}

recs = list(load(out).values())
print(f"{out}: {len(recs)} of {len(items)} questions")
if recs:
    print(f"{'':12s}{'all':>8s}{'MCQ':>8s}{'numeric':>9s}   vs baseline")
    for name, answer in SYSTEMS.items():
        cols = [mean([answer(r)["score"] for r in recs if m is None or r["metric"] == m])
                for m in (None, "MCQ_ACC", "Numeric_MRA")]
        print(f"{name:12s}" + "".join(f"{c:8.2f}" for c in cols) + ("" if name == "Baseline" else f"   {paired(recs, answer)}"))
    print(f"counted by parts: {sum('counting' in r for r in recs)}; answered with tracks: "
          f"{sum(bool(r.get('tracking')) for r in recs)}; model calls per question: "
          f"{sum(r['stats'].get('calls', 0) for r in recs) / len(recs):.1f}")
