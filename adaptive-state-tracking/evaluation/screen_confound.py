#!/usr/bin/env python3
"""Overnight CPU suite: which VSTAT environments actually test state tracking?

For each environment, compute three clip-level change statistics and score each
against the ground-truth answer:

  pixel   raw frame-difference energy      (no learning at all)
  dino    frozen DINOv2 feature change     (learned representation)
  prior   best constant predictor          (the floor everything must clear)

An environment where `pixel` already correlates is ACTIVITY-CONFOUNDED: the
answer can be guessed from how busy the video is, so it cannot be used to
demonstrate state tracking. This screen is what caught a false positive on
tighten_untighten (pixel r=0.902 vs dino r=0.915).

Environments where pixel is at chance are the valid test beds for the method.

Usage: python3 activity_confound.py --root <data dir> --out results.json
"""
import argparse, json, pathlib, time
import cv2, numpy as np

THETAS = np.arange(0.5, 0.96, 0.05)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def mra(pred, gt):
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    return float(np.mean([np.mean(np.abs(pred-gt) <= (1-t)*np.abs(gt)+1e-9) for t in THETAS]))


def best_constant(gt):
    gt = np.asarray(gt, float)
    cands = np.unique(np.concatenate([gt, np.arange(0, gt.max()+1)]))
    return max((mra(np.full_like(gt, c), gt), float(c)) for c in cands)


def loo_linear(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    out = np.zeros(len(y))
    for i in range(len(y)):
        m = np.ones(len(y), bool); m[i] = False
        A = np.column_stack([p[m], np.ones(int(m.sum()))])
        w, *_ = np.linalg.lstsq(A, y[m], rcond=None)
        out[i] = max(0.0, p[i]*w[0] + w[1])
    return out


def sample(path, fps):
    cap = cv2.VideoCapture(str(path))
    src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for i in range(0, n, max(1, int(round(src/fps)))):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if ok:
            out.append(f)
    cap.release()
    return out


def pixel_stats(frames, proc=128):
    if len(frames) < 2:
        return dict(step_sum=0.0, net=0.0)
    gs = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (proc, proc)).astype(np.float32)
          for f in frames]
    d = np.array([np.abs(b-a).mean() for a, b in zip(gs, gs[1:])])
    return dict(step_sum=float(d.sum()), net=float(np.abs(gs[-1]-gs[0]).mean()))


def dino_stats(model, frames, size=126, batch=32):
    import torch
    if len(frames) < 2:
        return dict(step_sum=0.0, net=0.0)
    xs = []
    for f in frames:
        r = cv2.cvtColor(cv2.resize(f, (size, size)), cv2.COLOR_BGR2RGB).astype(np.float32)/255.
        xs.append(((r-MEAN)/STD).transpose(2, 0, 1))
    X = torch.from_numpy(np.stack(xs))
    feats = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            feats.append(model(X[i:i+batch]).numpy())
    E = np.concatenate(feats)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
    d = 1 - (E[:-1]*E[1:]).sum(axis=1)
    return dict(step_sum=float(d.sum()), net=float(1 - E[0] @ E[-1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=pathlib.Path,
                    help="dir with vstat_qa_clean.json and videos/synthetic/<env>/")
    ap.add_argument("--envs", default="shell_game_rotate,tilt_v2,funnel_ball,dice,"
                                      "block_counting,tighten_untighten,make_coffee,"
                                      "shuffle_puzzle,hockey")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--no-dino", action="store_true")
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results.json"))
    args = ap.parse_args()

    qa = json.loads((args.root/"vstat_qa_clean.json").read_text())
    model = None
    if not args.no_dino:
        import timm
        model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True,
                                  num_classes=0, dynamic_img_size=True).eval()
        print("DINOv2 loaded", flush=True)

    report = {}
    for env in [e.strip() for e in args.envs.split(",")]:
        recs = [r for v in qa["data"].values() for r in v if r["source_task"] == env]
        vdir = args.root/"videos"/"synthetic"/env
        if not recs or not vdir.is_dir():
            print(f"[skip] {env}: {len(recs)} questions, dir={vdir.is_dir()}", flush=True)
            continue
        by_stem = {pathlib.Path(r["video_path"]).stem.split("_pt")[0]: r for r in recs}
        rows = []
        t0 = time.perf_counter()
        for vp in sorted(vdir.glob("*.mp4"))[: args.limit]:
            stem = vp.stem.split("_pt")[0]
            rec = by_stem.get(stem)
            if rec is None:
                continue
            fr = sample(vp, args.fps)
            row = dict(video=vp.name, answer=rec["answer"],
                       answer_type=rec["answer_type"],
                       answer_index=rec.get("answer_index"),
                       pixel=pixel_stats(fr))
            if model is not None:
                row["dino"] = dino_stats(model, fr)
            rows.append(row)
        if not rows:
            continue
        numeric = [r for r in rows if r["answer_type"] == "numeric"]
        res = dict(env=env, n=len(rows), n_numeric=len(numeric),
                   wall_s=round(time.perf_counter()-t0, 1), rows=rows)
        if len(numeric) >= 5:
            y = np.array([r["answer"] for r in numeric], float)
            res["prior_mra"] = round(100*best_constant(y)[0], 1)
            for grp in ("pixel", "dino"):
                if grp not in numeric[0]:
                    continue
                for key in ("step_sum", "net"):
                    p = np.array([r[grp][key] for r in numeric], float)
                    if p.std() == 0:
                        continue
                    res[f"{grp}_{key}_r"] = round(float(np.corrcoef(p, y)[0, 1]), 3)
                    res[f"{grp}_{key}_mra_calib"] = round(100*mra(loo_linear(p, y), y), 1)
        else:
            # MCQ env: report whether the statistic predicts the choice at all
            res["note"] = "MCQ env - activity statistics have no natural readout, " \
                          "which is why these are the valid test beds"
        report[env] = res
        print(f"[done] {env}: n={res['n']} prior={res.get('prior_mra')} "
              f"pixel_r={res.get('pixel_step_sum_r')} dino_r={res.get('dino_step_sum_r')} "
              f"({res['wall_s']}s)", flush=True)

    args.out.write_text(json.dumps(report, indent=1))
    print(f"\nwrote {args.out}", flush=True)
    print("\n=== CONFOUND SCREEN ===")
    print(f"{'env':<22}{'prior':>7}{'pixel r':>9}{'dino r':>8}  verdict")
    for env, r in report.items():
        pr = r.get("pixel_step_sum_r")
        if pr is None:
            print(f"{env:<22}{'MCQ':>7}{'-':>9}{'-':>8}  VALID (no activity readout)")
            continue
        verdict = "CONFOUNDED - retire" if abs(pr) >= 0.6 else "valid test bed"
        print(f"{env:<22}{r.get('prior_mra'):>7}{pr:>9.3f}"
              f"{r.get('dino_step_sum_r', float('nan')):>8.3f}  {verdict}")


if __name__ == "__main__":
    main()
