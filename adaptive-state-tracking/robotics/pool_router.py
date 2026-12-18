#!/usr/bin/env python3
"""Pool the router shards and score the four arms on the combined set.

Each shard calibrated its own estimator boundary on its own held-out clips, so
the routing decision is recomputed per row from that shard's boundary rather
than from a single pooled threshold - pooling the boundaries would leak one
shard's calibration into another's decisions.

Usage:
  python pool_router.py results/raw/router_s*.json
"""

import json
import pathlib
import sys

import numpy as np

SWAP_MIX = [2, 4, 8, 12, 16]
TRUE_BOUNDARY = 6.0
# calibrated estimator boundaries, each read from the log of the job that
# wrote that shard (matched by the output filename, not by listing order)
# calibration line in its log (est = slope*k + icept, evaluated at k=6)
OVERRIDE = {"router_s0.json": 4.41, "router_s1.json": 4.03,
            "router_s2.json": 4.26}


def main():
    paths = [pathlib.Path(p) for p in sys.argv[1:]]
    if not paths:
        print("usage: pool_router.py <router_s*.json>")
        return
    rows, bounds = [], {}
    for p in paths:
        d = json.loads(p.read_text())
        # The run serialised args.boundary (the TRUE-count boundary) rather
        # than the calibrated estimator boundary, so prefer an explicit
        # override: thresholding the undercounting estimate at 6 sent every
        # 8-rearrangement clip to the VLM, which is the wrong side.
        b = d.get("est_boundary") or OVERRIDE.get(p.name) \
            or d.get("boundary", TRUE_BOUNDARY)
        for r in d["rows"]:
            r["_bound"] = b
            rows.append(r)
        bounds[p.name] = b
    if not rows:
        print("no rows")
        return

    def score(sel, name):
        sub = [r for r in rows if sel(r) is not None]
        if not sub:
            print(f"{name:<40}   n/a")
            return float("nan")
        a = 100 * sum(sel(r) == r["truth"] for r in sub) / len(sub)
        se = 100 * float(np.sqrt((a / 100) * (1 - a / 100) / len(sub)))
        print(f"{name:<40}{a:5.1f}% +/- {se:4.1f}  (n={len(sub)})")
        return a

    def pick(r, use_state):
        return r["state"] if use_state else r["vlm"]

    print(f"=== routing on estimated rearrangement count "
          f"(pooled n={len(rows)}, mix={SWAP_MIX}) ===")
    print(f"shard estimator boundaries: "
          f"{ {k: round(v, 2) for k, v in bounds.items()} }")
    v = score(lambda r: r["vlm"], "VLM only")
    s = score(lambda r: r["state"], "state tracking only")
    rt = score(lambda r: pick(r, r["k_hat"] > r["_bound"]),
               "ROUTER (estimated count)")
    orc = score(lambda r: pick(r, r["k_true"] > TRUE_BOUNDARY),
                "oracle router (true count)")
    truths = [r["truth"] for r in rows]
    prior = 100 * max(truths.count(x) for x in set(truths)) / len(truths)
    print(f"{'majority-slot prior':<40}{prior:5.1f}%")
    print(f"{'chance':<40}{25.0:5.1f}%")

    best_single = max(v, s)
    print(f"\nrouter vs best single method: {rt - best_single:+.1f} points")
    print(f"oracle vs best single method: {orc - best_single:+.1f} points "
          f"(upper bound on what routing can buy)")
    print(f"estimator cost: {rt - orc:+.1f} points")

    kt = np.array([r["k_true"] for r in rows], float)
    agree = np.mean([(r["k_true"] > TRUE_BOUNDARY)
                     == (r["k_hat"] > r["_bound"]) for r in rows])
    print(f"\nboundary-side agreement: {100*agree:.1f}% of clips")
    print("per-difficulty accuracy:")
    for k in SWAP_MIX:
        sub = [r for r in rows if r["k_true"] == k]
        if not sub:
            continue
        sa = 100 * np.mean([r["state"] == r["truth"] for r in sub
                            if r["state"] is not None])
        va = 100 * np.mean([r["vlm"] == r["truth"] for r in sub
                            if r["vlm"] is not None])
        ra = 100 * np.mean([pick(r, r["k_hat"] > r["_bound"]) == r["truth"]
                            for r in sub])
        print(f"  {k:>2} rearrangements   state {sa:5.1f}   VLM {va:5.1f}   "
              f"router {ra:5.1f}   (n={len(sub)})")


if __name__ == "__main__":
    main()
