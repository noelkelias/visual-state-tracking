#!/usr/bin/env python3
"""Real-robot arm: is manipulation success detection actually a TEMPORAL problem?

`success_detect.py` showed, in simulation, that an explicit state estimate beats
a frozen VLM at deciding "did the block end up in the target bin?". Its own
scope note says a real-robot dataset is needed for the rest of the claim. This
is that dataset: BridgeData V2 (via the LeRobot mp4 mirror
`IPEC-COMMUNITY/bridge_orig_lerobot`), 53k teleoperated kitchen episodes.

Before comparing methods we have to establish that there is a problem to solve.
Our whole contribution only pays off when the answer is NOT present in any
single frame, and that is an empirical property of a dataset, not an assumption.
So this script runs the observability screen from the VSTAT arms on real robot
video, and reports the one number that decides it:

    gap = (VLM given the whole episode) - (VLM given only the final frame)

A large gap means success detection needs temporal integration, and a state
tracker has room to help. A gap near zero means the final frame already answers
it, and no amount of tracking will help - which would be a negative result for
applying our method to this data, and worth reporting as such.

Task construction, and why the labels are free. BridgeData is demonstrations
only, so every episode is a success and "did it succeed?" has a degenerate
always-yes prior. We get balanced labels from time instead:

  positive   the full episode          -> the object IS in the container
  negative   the episode truncated to  -> the object is NOT in the container yet
             `--trunc` of its length

Both halves of each pair come from the same episode and the same scene, so
nothing but the elapsed time distinguishes them. Chance is 50% by construction.
This is exactly the signal a robot policy needs (a termination / verification
test), and it is honest about what it is: a progress question, not a
success-vs-failure question, because this data contains no failures.

Honest limitations, stated up front rather than in a footnote:
  * episodes are short - 35 frames at 5 fps, about 7 seconds - so a VLM shown 16
    frames sees nearly every frame. The temporal-density mechanism that drove
    our shell-game result has no room to operate here.
  * truncation negatives are constructed, not naturally occurring failures.
  * the instruction names the target container, so the question names it too.
    That is correct for verification (a robot knows its own goal) but it means
    this measures state estimation, not goal inference.

Usage:
  python bridgedata.py --n 60 --trunc 0.45 --out robot_real.json
"""
import argparse
import concurrent.futures as cf
import json
import pathlib
import re
import sys
import time
import urllib.request
from collections import Counter

import cv2
import numpy as np

import sys, pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from infra.vlm_client import VLMClient, jpeg  # noqa: E402

REPO = "IPEC-COMMUNITY/bridge_orig_lerobot"
RESOLVE = f"https://huggingface.co/datasets/{REPO}/resolve/main"

CONTAINER = r"(drawer|pot|pan|bowl|bin|basket|sink|tray|box|container|cupboard|cabinet)"

FULL_PROMPT = """These {n} frames are in time order from a video of a robot arm working on a table.

At the END of this video, is the {obj} inside the {cont}?

Answer with one word, yes or no."""

LAST_PROMPT = """This is the FINAL frame of a video of a robot arm working on a table.

Is the {obj} inside the {cont}?

Answer with one word, yes or no."""


# -------------------------------------------------------------------- data ----
def get(url, retries=4, timeout=240):
    last = None
    for a in range(retries):
        try:
            rq = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
            with urllib.request.urlopen(rq, timeout=timeout) as r:
                return r.read()
        except Exception as e:                            # noqa: BLE001
            last = e
            time.sleep(3 * (a + 1))
    raise RuntimeError(f"{url}: {last}")


def parse_instruction(text):
    """'put the piece of chocolate into the drawer' -> (object, container).

    Only instructions of the form '<verb> <object> in/into <container>' are
    usable, because only those state a containment relation we can verify.
    """
    t = (text or "").strip().rstrip(".")
    m = re.search(r"\b(?:in|into|inside)\s+(?:the\s+|a\s+)?" + CONTAINER, t, re.I)
    if not m:
        return None
    cont = m.group(1).lower()
    head = t[: m.start()].strip()
    # drop the leading verb phrase
    head = re.sub(r"^(?:please\s+)?(?:put|place|move|pick(?:ed)?(?:\s+up)?|"
                  r"drop|set|throw|take|push)\s+", "", head, flags=re.I).strip()
    head = re.sub(r"^(?:the|a|an)\s+", "", head, flags=re.I).strip()
    head = re.sub(r"\s+(?:from|off|on)\s+.*$", "", head, flags=re.I).strip()
    if not head or len(head) > 40 or re.search(CONTAINER, head, re.I):
        return None                                       # ambiguous or circular
    return head, cont


def select_episodes(meta_dir, n, min_len, seed=0):
    eps = [json.loads(l) for l in (meta_dir / "episodes.jsonl").open()]
    cand = []
    for e in eps:
        if e["length"] < min_len or not e.get("tasks"):
            continue
        p = parse_instruction(e["tasks"][0])
        if p:
            cand.append(dict(ep=e["episode_index"], length=e["length"],
                             instruction=e["tasks"][0], obj=p[0], cont=p[1]))
    rng = np.random.default_rng(seed)
    rng.shuffle(cand)
    # cap per container so the set is not 60% 'pot'
    per, out = Counter(), []
    cap = max(2, int(np.ceil(n / 4)))
    for c in cand:
        if per[c["cont"]] >= cap:
            continue
        per[c["cont"]] += 1
        out.append(c)
        if len(out) >= n:
            break
    return out


def fetch_video(ep, dest_dir, cam="image_0"):
    dest = dest_dir / f"episode_{ep:06d}.mp4"
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    chunk = ep // 1000
    url = (f"{RESOLVE}/videos/chunk-{chunk:03d}/observation.images.{cam}/"
           f"episode_{ep:06d}.mp4")
    dest.write_bytes(get(url))
    return dest


# ------------------------------------------------------------------ frames ----
def decode_all(path):
    """Every frame of the clip as BGR arrays.

    BridgeData's mp4s are AV1. OpenCV builds without libdav1d decode them to
    nothing (silently - `read()` just returns False), so PyAV is tried first
    because it bundles a working AV1 decoder, with OpenCV as the fallback. A
    silent empty decode is the dangerous case: it would have scored zero clips
    and looked like "no usable data" rather than a missing codec.
    """
    try:
        import av                                          # noqa: PLC0415

        out = []
        with av.open(str(path)) as c:
            for frame in c.decode(video=0):
                out.append(frame.to_ndarray(format="bgr24"))
        if out:
            return out
    except Exception:                                      # noqa: BLE001
        pass
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    return out


def frames_of(path, upto=1.0, n_frames=16, upscale=512, cache={}):
    """`n_frames` evenly spaced over the first `upto` fraction of the clip.

    BridgeData is 256x256; upscaling before JPEG encoding costs nothing and
    stops the VLM from being handicapped purely by resolution, which would
    confound the observability measurement.
    """
    key = str(path)
    if key not in cache:
        cache[key] = decode_all(path)
    allf = cache[key]
    if not allf:
        return []
    end = max(0, int(len(allf) * upto) - 1)
    idx = np.unique(np.linspace(0, end, min(n_frames, end + 1)).astype(int))
    out = []
    for i in idx:
        f = allf[int(i)]
        h, w = f.shape[:2]
        s = upscale / max(h, w)
        out.append(cv2.resize(f, (int(w * s), int(h * s)),
                              interpolation=cv2.INTER_CUBIC) if s > 1.0 else f)
    return out


def yesno(txt):
    t = (txt or "").strip().lower()
    if re.search(r"\byes\b", t):
        return True
    if re.search(r"\bno\b", t):
        return False
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60, help="episodes (2 items each)")
    ap.add_argument("--trunc", type=float, default=0.45,
                    help="fraction of the episode kept for the negative item")
    ap.add_argument("--min-len", type=int, default=35)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--model", default="anthropic.claude-sonnet-5-5")
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path("bridge"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=pathlib.Path,
                    default=pathlib.Path("robot_real.json"))
    args = ap.parse_args()

    meta = args.data / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    for f in ("episodes.jsonl", "tasks.jsonl"):
        p = meta / f
        if not p.exists():
            p.write_bytes(get(f"{RESOLVE}/meta/{f}"))
    sel = select_episodes(meta, args.n, args.min_len, args.seed)
    print(f"selected {len(sel)} episodes with a containment instruction; "
          f"containers={dict(Counter(c['cont'] for c in sel))}", flush=True)

    vdir = args.data / "videos"
    vdir.mkdir(parents=True, exist_ok=True)
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        paths = list(ex.map(lambda c: fetch_video(c["ep"], vdir), sel))
    print(f"downloaded {sum(1 for p in paths if p.exists())} clips", flush=True)

    # fail loudly on a codec problem rather than scoring zero clips and
    # reporting it as an empty dataset
    probe = next((p for p in paths if p.exists()), None)
    nprobe = len(decode_all(probe)) if probe else 0
    print(f"decode probe: {probe.name if probe else None} -> {nprobe} frames",
          flush=True)
    if nprobe == 0:
        raise SystemExit("cannot decode BridgeData mp4 (AV1): `pip install av`")

    br = VLMClient(args.model)

    def one(job):
        c, path, label = job
        upto = 1.0 if label else args.trunc
        fr = frames_of(path, upto=upto, n_frames=args.frames)
        if not fr:
            return None
        full = yesno(br.ask([jpeg(f) for f in fr],
                            FULL_PROMPT.format(n=len(fr), obj=c["obj"],
                                               cont=c["cont"]), max_tokens=16))
        last = yesno(br.ask([jpeg(fr[-1])],
                            LAST_PROMPT.format(obj=c["obj"], cont=c["cont"]),
                            max_tokens=16))
        return dict(ep=c["ep"], instruction=c["instruction"], obj=c["obj"],
                    cont=c["cont"], length=c["length"], label=label,
                    upto=round(upto, 2), n_frames=len(fr),
                    full=full, last=last,
                    full_ok=bool(full == label), last_ok=bool(last == label))

    jobs = [(c, p, lab) for c, p in zip(sel, paths) if p.exists()
            for lab in (True, False)]
    rows, t0 = [], time.perf_counter()
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(one, jobs), 1):
            if r is None:
                continue
            rows.append(r)
            print(f"[{i}/{len(jobs)}] ep{r['ep']} {r['obj']}->{r['cont']} "
                  f"label={r['label']} upto={r['upto']} "
                  f"all={r['full']}{'*' if r['full_ok'] else ''} "
                  f"last={r['last']}{'*' if r['last_ok'] else ''} "
                  f"({time.perf_counter()-t0:.0f}s)", flush=True)

    args.out.write_text(json.dumps(rows, indent=1))
    if not rows:
        print("nothing scored")
        return

    def acc(subset, key):
        if not subset:
            return float("nan"), float("nan"), 0
        a = 100 * sum(r[key] for r in subset) / len(subset)
        se = 100 * float(np.sqrt((a / 100) * (1 - a / 100) / len(subset)))
        return a, se, len(subset)

    def rep(name, key, subset=None):
        s = rows if subset is None else subset
        a, se, n = acc(s, key)
        print(f"{name:<46}{a:5.1f}% +/- {se:4.1f}  (n={n})")

    print(f"\n=== real robot episodes: is success detection temporal? "
          f"(n={len(rows)} items, {len(rows)//2} episodes) ===")
    rep(f"VLM, whole episode ({args.frames} frames)", "full_ok")
    rep("VLM, FINAL FRAME ONLY (observability screen)", "last_ok")
    af, _, _ = acc(rows, "full_ok")
    al, _, _ = acc(rows, "last_ok")
    print(f"{'temporal information gap':<46}{af-al:+5.1f} points")
    print(f"{'chance (balanced by construction)':<46}{50.0:5.1f}%")

    pos = [r for r in rows if r["label"]]
    neg = [r for r in rows if not r["label"]]
    print("\nby item type:")
    rep("  positives (full episode)", "full_ok", pos)
    rep("  negatives (truncated)", "full_ok", neg)
    rep("  positives, final frame only", "last_ok", pos)
    rep("  negatives, final frame only", "last_ok", neg)

    # the subset where the final frame is NOT sufficient is where our method
    # could help; name it explicitly so stage 2 can be run on exactly these
    hard = [r for r in rows if not r["last_ok"]]
    print(f"\nfinal frame insufficient on {len(hard)}/{len(rows)} items "
          f"({100*len(hard)/len(rows):.0f}%) - the subset a state tracker "
          f"could help on")
    heps = sorted({r["ep"] for r in hard})
    print(f"episodes involved: {heps[:40]}{' ...' if len(heps) > 40 else ''}")
    print(f"\ncalls={br.calls} tokens_in={br.in_tok} out={br.out_tok} "
          f"({time.perf_counter()-t0:.0f}s)")


if __name__ == "__main__":
    main()
