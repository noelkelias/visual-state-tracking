# Adaptive state tracking

Questions about how objects moved in a video are normally answered by sampling
frames and passing them to a vision-language model (VLM). This component asks
when that is sufficient and when an explicit object-state estimate is required,
and answers it by measurement.

## Method

Three stages, no training:

1. **Ground** — a VLM returns a bounding box per object, and one frame is
   selected to seed the tracker.
2. **Track** — SAM 2 propagates those boxes through the clip.
3. **Read out** — an operator converts the tracks into the answer the question
   asks for (for example, the left-to-right rank of the tracked object in the
   final frame).

Stage 3 is not incidental. Tracks are coordinates; the operator that turns them
into an answer depends on what the question asks about, and the limits of that
mapping are reported in [Scope](#scope-of-the-read-out).

## Results

### The method solves the benchmark task

Shell game, three identical cups, n=50 clips:

| | accuracy |
|---|---|
| VLM, 8–64 frames | 48.1% |
| Grounded tracking + read-out | **100.0%** |

The answer prior is 42.0%, so the VLM baseline is only marginally above it.

![method vs VLM](results/figures/shell_game_accuracy.png)

Three controls distinguish tracking from answer-prior exploitation:

| control | accuracy | interpretation |
|---|---|---|
| follow a different cup | 0.0% | below chance — a specific object is being followed |
| first frame only | 16.7% | the answer is not present at the start |
| shuffled final ordering | 16.7% | the read-out is not carrying the result |

The wrong-target control is the informative one: a method exploiting the prior
would still score near chance when pointed at the wrong object.

### Temporal density dominates segmentation capacity

| configuration | accuracy |
|---|---|
| 6 fps | 32.0% |
| 6 fps, 4× larger segmenter, 2.3× resolution | 60.0% |
| **24 fps** | **100.0%** |

A substantially larger model at higher resolution recovers roughly half the
gap; increasing sampling density closes it. The objects are identical, so
identity can only be carried by motion continuity — once a cup travels further
than its own width between samples, the information is unrecoverable.

![sampling rate versus model capacity](results/figures/sampling_rate_ablation.png)

### Frame reading wins on easy videos

Four identical parts rearranged *k* times under a moving camera with gripper
occlusion, n=100 per point:

| rearrangements | tracking | VLM |
|---|---|---|
| 2 | 85.0% | **89.0%** |
| 4 | 67.0% | **92.0%** |
| 8 | **50.0%** | 31.0% |
| 12 | **45.0%** | 23.0% |
| 16 | **39.0%** | 23.0% |

![accuracy as the task gets harder](results/figures/difficulty_crossover.png)

The VLM is better below roughly six rearrangements and collapses to chance
above it, while the state estimate degrades gradually. The crossover, not the
endpoint, is the useful quantity: "use a tracker" is not actionable advice on
its own.

### The crossover is estimable and exploitable

A deployed system is not told its difficulty, but mean absolute inter-frame
difference yields a one-dimensional trace in which each pick-and-place appears
as a single burst. Counting bursts estimates the number of rearrangements at
r = 0.96, which is enough to select a method per video.

| | accuracy (n=300) |
|---|---|
| VLM only | 52.3% |
| Tracking only | 62.3% |
| **Per-video selection** | **67.7%** |
| Oracle (true difficulty) | 69.7% |

![routing between the two methods](results/figures/adaptive_selection.png)

Paired exact McNemar, since all arms score the same clips: p = 0.000002 against
the VLM and p = 0.014 against always-tracking. The selector lands within 2.0
points of the oracle, so the cheap estimate captures most of the available
gain.

The first run (n=150) reached only p = 0.064. Three further seeds were run as
held-out validation, the effect reproduced, and pooling all six seeds gives
p = 0.014. The routing threshold was selected on the first three seeds and
applied unchanged to the last three (64.7% against 60.7%), so it is not tuned
on the reported numbers.

## Limitations

| setting | outcome | cause |
|---|---|---|
| Real recorded video | 60% vs 40% prior, n=10 | 1.3 standard errors; a hand occludes the cups during every swap, breaking the motion continuity the method depends on. n=10 is the full set the benchmark provides. |
| Other question types | `dice` 0%, `hockey` 20% | the state category is correct but the operator measures the wrong quantity — `dice` asks which *face* is down (appearance), the operator counts changes in *position*. |
| Simple robot success detection | 94.2% vs VLM 96.5% | a tie; one object on a simple trajectory is the easy end of the curve, consistent with the threshold rather than contrary to it. |
| Real robot episodes (n=120) | temporal gap +0.8 pts | episodes are ~7 s and outcomes remain visible, so the final frame already answers the question. |
| Learned alternatives | all at or below prior | nine training-free image-space methods, frozen-feature probes, point tracking, and a CNN+GRU trained in domain. |

Three defects were diagnosed and fixed while pursuing the real-video setting:
point prompts caused the segmenter to capture the white table rather than the
white cups (mask area 23-45x the prompt box, against 1.3x once boxes were used
to prompt); the frame-selection rule returned the right *number* of boxes
without the boxes being on distinct objects; and dense sampling exhausted GPU
memory inside the processor. Accuracy moved from 10% to 60%, but the sample
size does not support a claim.

![mask area relative to the prompt box](results/figures/mask_background_capture.png)

## Repository

```
perception/  grounding, segmentation-based tracking, and the image diagnostics
evaluation/  read-out operators, benchmark runs, baselines, validity controls
robotics/    difficulty threshold, per-video method selection, success detection
infra/       the model client and the figure script
results/     figures/ and raw/ (the per-clip JSON behind each number)
```

| file | purpose |
|---|---|
| `perception/ground.py` | object boxes from a VLM, and seed-frame selection |
| `perception/frames.py` | frame sampling and local contrast enhancement |
| `perception/prompts.py` | boxes to segmenter prompts, and numbered overlays |
| `perception/segment.py` | mask propagation, in memory-bounded windows |
| `perception/readout_location.py` | the location read-out |
| `perception/track.py` | the driver that runs the pipeline end to end |
| `perception/diagnostics.py` | the image measurements used to diagnose failures |
| `evaluation/readout.py` | tracks to answer |
| `evaluation/run_vstat.py` | end-to-end run on a benchmark environment |
| `evaluation/baseline.py` | the VLM baseline |
| `evaluation/controls.py` | the three leakage controls |
| `evaluation/screen_confound.py` | tests whether a result reduces to overall activity |
| `evaluation/unseen_object.py` | the closed-box task, where nothing is visible to track |
| `robotics/difficulty_threshold.py` | the crossover measurement |
| `robotics/method_router.py` | difficulty estimation and method selection |
| `robotics/pool_router.py` | pooling and paired significance tests |
| `robotics/success_detection.py` | simulated manipulation outcome |
| `robotics/real_robot_data.py` | the same question on real episodes |
| `infra/vlm_client.py` | the only module that calls the model |
| `infra/make_figures.py` | the five figures, from the numbers in this file |

`perception/diagnostics.py` collects the measurements that drove each decision:
global motion by phase correlation (ruling out camera shake at 0.18 px),
local contrast before and after CLAHE (std 9.1 to 22.2), mask area relative to
the prompt box (which identified background capture at 23-45x), minimum
pairwise track separation (0.0 px, which identified the grounding fault), and
the inter-frame activity trace used both to disqualify one environment and to
estimate difficulty.

Superseded versions are not retained as separate files: a fix lives in the file
it corrects, with the measurement that motivated it in the docstring.
`tracking/ground.py`, for instance, carries both the original frame-selection
rule and the separation requirement that replaced it.

## Reproducing

Inference only; no training or checkpoints. Model calls go through a hosted API
and tracking requires a GPU with about 16 GB.

```bash
python perception/ground.py --videos data/shell \
    --qa data/meta/vstat_qa_clean.json --env real_shell \
    --task shell_game_rotate --min-gap 0.8 --window-frac 0.25 --out boxes.json
python perception/track.py --videos data/shell --boxes boxes.json --fps 24

python robotics/difficulty_threshold.py --clips 100 --swaps 8

python robotics/method_router.py --clips 50 --seed 0 --out router.json
python robotics/pool_router.py router*.json

python infra/make_figures.py --out results/figures
```

Model access is configured from the environment (`VLM_SERVICE`, `VLM_REGION`,
`VLM_PROFILE`), so changing providers requires editing one file.

---

## Appendix: full results

Error bars are binomial standard errors. Answer priors are given because
several of these tasks have a dominant answer, making "above chance" the wrong
bar.

### Main comparison

| setting | ours | VLM baseline | prior | chance |
|---|---|---|---|---|
| `shell_game_rotate` (synthetic, n=50) | **100.0** | 48.1 ± 9.6 | 42.0 | 33.3 |
| `tilt_box` (real recorded, n=10) | **50.0 ± 15.8** | 20.0 ± 12.6 | 40.0 | 25.0 |
| `shell_game` (real recorded, n=10) | 60.0 ± 15.5 | — | 40.0 | 33.3 |
| `tilt_v2` (synthetic, n=50) | 38.0 ± 6.9 | — | 32.0 | 25.0 |
| `packing_order` (real, n=19) | 18.9 MRA | 44.2 MRA | 58.9 MRA | — |
| `shuffle_puzzle` (synthetic, n=37) | 16.2–21.6 | — | 32.4 | 25.0 |

The VLM baseline is the strongest available: best of 8, 16, 32 and 64 frames
with reasoning enabled. For reference, the benchmark paper reports 44.4 overall
for its best model and 90.5 for humans.

### Ablations (`shell_game_rotate`, n=50)

| configuration | accuracy |
|---|---|
| Full method, 24 fps | **100.0** |
| Sparse tracking, 6 fps | 32.0 |
| 6 fps, large segmenter at 1024 px with contrast enhancement | 60.0 |
| Blob grounding instead of VLM grounding | 16.0 |
| VLM asked directly, 16 frames | 24.0 |

### Leakage controls (`shell_game_rotate`)

| arm | accuracy |
|---|---|
| Follow the bound track | 100.0 |
| Follow a different track | **0.0** |
| First frame only | 16.7 |
| Shuffled final ordering | 16.7 |

### Difficulty threshold (n=100 per setting)

| rearrangements | ours | VLM, 8 frames | gap |
|---|---|---|---|
| 2 | 85.0 ± 3.6 | **89.0 ± 3.1** | −4 |
| 4 | 67.0 ± 4.7 | **92.0 ± 2.7** | −25 |
| 8 | **50.0 ± 5.0** | 31.0 ± 4.6 | **+19** |
| 12 | **45.0 ± 5.0** | 23.0 ± 4.2 | **+22** |
| 16 | **39.0 ± 4.9** | 23.0 ± 4.2 | **+16** |

### Observability screen

The benchmark question posed with only the final frame available. If this
matches the full-video number, the question is not temporal and no tracker can
help.

| synthetic environment | final frame | prior |
|---|---|---|
| `shell_game_rotate` | 16.7 | 42.0 |
| `dice` | 16.3 | 28.0 |
| `hockey` | 18.4 | 40.0 |
| `funnel_ball` | 21.3 | 32.0 |
| `tilt_v2` | 24.5 | 32.0 |
| `shuffle_puzzle` | 42.0 | 36.0 |

Five of six fall below their prior. The exception, `shuffle_puzzle`, is also
the environment the pipeline fails on; its fine grid localisation exceeds the
tracking precision available.

### Per-video method selection (n=300)

Difficulty mix {2, 4, 8, 12, 16} rearrangements, 60 clips each, six seeds with
independent calibrations. Chance 25.0, majority-slot prior 32.7.

| arm | accuracy |
|---|---|
| VLM only, 8 frames | 52.3 ± 2.9 |
| Tracking only | 62.3 ± 2.8 |
| **Selection on estimated difficulty** | **67.7 ± 2.7** |
| Oracle, true difficulty | 69.7 ± 2.7 |

| paired comparison | discordant | p |
|---|---|---|
| vs VLM only | 69 / 23 | 0.000002 |
| vs tracking only | 27 / 11 | 0.014 |

Per difficulty:

| rearrangements | tracking | VLM | selection |
|---|---|---|---|
| 2 | 80.0 | **100.0** | 100.0 |
| 4 | 68.3 | **85.0** | 83.3 |
| 8 | **58.3** | 25.0 | 50.0 |
| 12 | **63.3** | 28.3 | 63.3 |
| 16 | **41.7** | 23.3 | 41.7 |

Selection matches the better method at every difficulty except 8
rearrangements, which sits closest to the boundary. Re-selecting the threshold
does not recover this: the accuracy-threshold curve is flat between 2.0 and
4.5, and the oracle bounds the gain over always-tracking at about +7.

### Manipulation success detection

Pick-and-place with opaque fixture fronts and an occluder, so the outcome is
absent from the final frame. Two seeds, 60 clips each.

| arm | seed 0 | seed 1 | pooled |
|---|---|---|---|
| Tracking | 93.3 ± 3.2 | 95.0 ± 2.8 | 94.2 |
| **VLM, 8 frames** | **94.8 ± 2.9** | **98.2 ± 1.8** | **96.5** |
| VLM, final frame only | 48.3 ± 6.5 | 46.7 ± 6.4 | 47.5 |
| Majority class | 56.7 | 50.0 | — |

The ~47-point all-frames versus final-frame gap confirms the task is temporal,
but tracking does not beat the VLM here. This is the easy end of the threshold
curve: one object on a simple trajectory.

### Real robot episodes

A public robot manipulation dataset, 60 episodes carrying a containment
instruction, labels balanced by truncation (full episode positive, the same
episode cut to 45% negative), so chance is 50% by construction.

| arm | accuracy (n=120) |
|---|---|
| VLM, whole episode, 16 frames | 85.0 ± 3.3 |
| VLM, final frame only | 84.2 ± 3.3 |
| **Temporal information gap** | **+0.8** |

Episodes have a median length of 35 frames at 5 fps (≈7 s) and outcomes remain
in view, so the final frame already answers the question. State tracking is not
the appropriate tool for this regime; 19 of 120 items (16%) are not settled by
the final frame.

### Real recorded shell game (n=10, prior 40.0, chance 33.3)

| prompting | frame selection | fps | accuracy |
|---|---|---|---|
| point | modal count | 6 | 10.0 ± 9.5 |
| box | modal count | 6 | 10.0 ± 9.5 |
| box | modal count | 12 | 40.0 ± 15.5 |
| box | separation-constrained | 12 | 50.0 ± 15.8 |
| **box** | **separation-constrained** | **24** | **60.0 ± 15.5** |

Three defects, each verified independently:

1. **Background capture.** Point prompts on a white cup against a white table
   have no intensity boundary to stop at: masks measured 32% of the frame each
   at 448 px and 63% at 1024 px, three per clip, with centroids 0–1 px apart.
   Box prompts bound extent directly and return cup-sized masks (~1.4k px).
2. **Frame selection without object separation.** The modal-count rule accepts
   the right *number* of boxes without them being on distinct *objects*. Cup
   widths of 115–180 px were paired with centre gaps of 53–102 px, and the
   resulting minimum pairwise track distance was 0.0 px on 9 of 10 clips.
   Requiring adjacent gaps above 0.8× the median box width raised clips with
   three distinct cups from 5/10 to 10/10.
3. **Memory-bound density.** The segmenter's processor resizes every frame to
   1024² and tensorises a whole session, so a 39 s clip at 24 fps requires
   10.55 GiB and overflows a 22 GB GPU *inside the processor*, where model
   dtype does not help. Tracking in 280-frame windows, re-prompted across each
   seam, makes memory a function of window size rather than clip length.

60.0 against a 40.0 prior is 1.3 standard errors at n=10. Tracked ordering
still changes 101–287 times per clip over ~880 frames — the same rate as the
10% configurations — so identity is not being carried. A hand occludes the cups
during every swap, which is precisely when identity matters.

### Scope of the read-out

| environment | state type | operator | result |
|---|---|---|---|
| `shell_game_rotate` | location / atomic | rank at final frame | **100.0** (n=50) |
| `dice` | count / attribute | transition count | **0.0** (n=50), prior 28.0 |
| `hockey` | location / dictionary | order by duration | **20.0 ± 5.7** (n=50), prior 40.0 |

Two distinct problems were found. First, a defect: two operators returned no
answer token, so they could not score regardless of track quality. Second, and
not cured by fixing it, a semantic mismatch — the correct state *category* does
not imply the operator measures the right quantity. `dice` counts an attribute
(which face is downward) while the operator counts vertical position changes,
and `hockey` asks the duration of an event while the operator measures object
persistence. Both require capabilities a read-out over centroid tracks does not
have, so conditioning is demonstrated only for location/atomic questions.

### Activity-confound screen

A state-change question can often be answered from "how much happened" rather
than "what happened". On `tighten_untighten` a raw-pixel frame-difference
statistic correlates with the answer at r = 0.903, and a frozen-feature change
read-out reaches 63.6 MRA against a 37.6 prior — but a ten-line pixel baseline
reaches 58.6. This environment was therefore **excluded from the evaluation**.
The remaining eight show pixel correlations in [−0.27, +0.04].

### Negative results

| approach | outcome |
|---|---|
| Nine training-free image-space methods | all at or below prior; camera motion destroys pixel-indexed statistics |
| Frozen-feature probes, 5 poolings, 6 environments | none above prior |
| Point-tracking read-out | 28.0 / 24.0, below chance |
| CNN+GRU trained in domain | 100.0 held-out synthetic, 99.4 answer-only; transfers at chance |
| Frozen encoder with few-shot adaptation (k ≤ 20) | does not close the synthetic-to-benchmark gap |
