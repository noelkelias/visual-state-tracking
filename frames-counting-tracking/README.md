# Helping small video models keep track on VSTAT

[VSTAT](https://huggingface.co/datasets/nyu-visionx/vstat) tests whether a video model can keep track of how
things change over a clip: how many times a ball was hit, where the cup with the ball ended up, which tile moved
where. The official setup shows the model 64 evenly spaced frames and asks the question directly.

We looked at where two 4B models, Qwen3-VL-4B-Instruct and Molmo2-4B, go wrong in that setup, and added three steps
on top of it, keeping the model, the frame budget and the resolution of the official setup:

1. **Choosing frames.** The model says which part of the video it needs to see, and half of the 64 frames go there.
2. **Counting by parts.** Counts of quick actions (hits, punches) are done on short pieces of the video and added up.
3. **Tracking.** On Shuffle Puzzle, SAM 3 follows every tile and the model answers with the tiles numbered.

The model makes every judgement about the video itself; the code only picks frames, reads probabilities, adds them
up and draws numbers.

## Results

All 1,469 VSTAT questions whose videos are available. Scores follow the benchmark: accuracy for multiple choice,
mean relative accuracy for numeric answers. **Each row adds one step to the row above it.** The last column is the
per-question difference to the baseline, with a 95% interval.

**Qwen3-VL-4B-Instruct**

|              |   All | Multiple choice | Numeric | vs. baseline |
|--------------|------:|----------------:|--------:|-------------:|
| Baseline     | 30.63 |           30.81 |   30.52 |              |
| + Frames     | 32.00 |           31.95 |   32.03 | +1.38 ± 1.32 |
| + Counting   | 33.14 |           31.95 |   33.81 | +2.51 ± 1.48 |
| + Tracking   | 33.61 |           33.27 |   33.81 | +2.99 ± 1.50 |

**Molmo2-4B**

|              |   All | Multiple choice | Numeric | vs. baseline |
|--------------|------:|----------------:|--------:|-------------:|
| Baseline     | 35.10 |           35.16 |   35.06 |              |
| + Frames     | 35.15 |           34.97 |   35.24 | +0.05 ± 1.21 |
| + Counting   | 35.62 |           34.97 |   35.99 | +0.52 ± 1.43 |
| + Tracking   | 35.55 |           34.78 |   35.99 | +0.46 ± 1.47 |

With all three steps, 169 questions get better and 109 worse for Qwen; for Molmo2 it is 143 and 146.

**Choosing frames** helps Qwen where it is sure about where to look. On the screw-tightening videos it puts 0.82 on
the first quarter and goes from 24.8 to 38.6; on both shell games it puts everything on the last quarter (26.0 →
36.0 and 20.0 → 50.0). It loses where it is sure and wrong: on Shuffle Puzzle it always picks the first quarter and
drops from 38.0 to 34.0, and on making coffee from 22.2 to 18.0. Molmo2's answers are much vaguer: on average it puts
about half on the last quarter whatever the question, and only 0.37 on the first quarter for the screws. Its frames
get moved around without much reason, and the wins and losses cancel out.

**Counting by parts** is used on 108 questions with Qwen, which go from 22.1 to 37.6: tennis 13.1 → 47.6,
volleyball 30.5 → 57.4, table tennis 23.9 → 39.4, boxing 8.6 → 44.3. It loses on the basketball and soccer questions
that get through the routing, mostly counts of made shots and goals (29.1 → 7.8 on 23 basketball questions). Molmo2
counts 122 questions by parts and goes from 21.1 to 26.9. It gains even more on volleyball (1.1 → 54.7) and boxing
(17.1 → 35.0), but barely on tennis (19.6 → 20.9). It also lets through more soccer questions (12 against 5) and
drops to almost nothing on them (51.7 → 4.2), and on its 12 basketball questions (28.3 → 0.0).

**Tracking** is used on the 50 Shuffle Puzzle questions, which all ask where the tile with a given letter ends up.
Both models ask the tracker to follow "tile", SAM 3 finds all 8 tiles in every video, and both models always pick a
single valid number. Qwen goes from 34.0 to 48.0 (baseline 38.0). Molmo2 doesn't use the numbers well and goes from
34.0 to 32.0.

A question takes about 4 model calls on average instead of one: about 12 when it is counted by parts, 6 when it is
tracked.

## How it works

Every question first gets the baseline answer from the official 64 frames. The steps below then run in order, and
each keeps its own answer, so every row of the tables comes from the same run.

**Choosing frames.** The model watches every other baseline frame (32 of 64) and is asked which part of the video it
needs to see in more detail: the first, second, third or last quarter, or all of it equally. We read its
probabilities for the five options and spread the other 32 frames over the quarters in those proportions, with "all
of it" counting a quarter towards each. A model that is sure about one quarter sees 40 of its 64 frames there; an
unsure one ends up close to the baseline's even spacing. The question is then asked again on these frames, and the
next two steps use them too.

**Counting by parts.** For a numeric question that adds up events over time, the model is asked, from the question
alone, whether it counts quick strikes (a racket, hand or foot hitting a ball, a punch). We ask with the two options
in both orders and average, so a preference for one letter cancels out. If the answer is yes, the chosen frames are
cut into up to 8 parts and the question is asked about each part on its own ("count only what happens within these
frames"). The cuts go where little changes from one frame to the next, so a swing is rarely split in two. From each
part we read the model's probabilities for 0 to 9 rather than one answer, add the parts up as distributions, and
answer with the count that has the highest expected score under the benchmark's metric.

This only works when each event is something the model can spot in a few frames. Counting goals, made shots or
turns of a screwdriver part by part makes things worse (made shots get counted in almost every part, screw turns in
none), which is why the routing question spells out what does and doesn't count as a strike.

**Tracking.** On Shuffle Puzzle the model is first asked, without answering, which kind of object a tracker should
follow. SAM 3 looks for that object on the first frames until it finds some, then follows each one it found through
the video at about 8 fps, so every object keeps its number. We draw the numbers on the chosen frames and ask the
model which single object is most worth following. Then it answers the question on the same frames with that
number in red and a sentence explaining what the numbers mean. If the reply isn't exactly one valid number, all
numbers stay dark.

The final answer is the tracking answer where there is one, otherwise the counting answer, otherwise the answer from
the chosen frames.

## Setup

### Data

The questions and most videos come from the Hugging Face dataset. The YouTube clips aren't redistributed and have to
be fetched with the dataset's own scripts, which need `yt-dlp` and `ffmpeg`:

```bash
pip install -U huggingface_hub yt-dlp
hf download nyu-visionx/vstat --repo-type dataset --local-dir data/vstat

cd data/vstat
python scripts/download_youtube.py --resolution-map youtube_resolutions.json
bash scripts/redact.sh
cd ../..
```

When we did this, 13 of the YouTube clips (31 questions) were no longer online, so our numbers cover the other 1,469
questions. Questions without a video are skipped.

### Models

Qwen3-VL and Molmo2 run with vLLM. We used one A10G (24 GB), Python 3.12, vLLM 0.33 and transformers 5.20.

```bash
conda create -n vstat python=3.12 && conda activate vstat
pip install -r requirements.txt
python scripts/prepare_molmo.py
```

Qwen3-VL-4B-Instruct is downloaded from Hugging Face on first use. `prepare_molmo.py` downloads
[allenai/Molmo2-4B](https://huggingface.co/allenai/Molmo2-4B) and puts a copy in `models/Molmo2-4B` with a small change
to its processor so that it loads with transformers 5.

SAM 3 runs in its own environment, set up as in its README. Its weights are gated: request access on
[facebook/sam3](https://huggingface.co/facebook/sam3) first, then log in.

```bash
conda create -n sam3 python=3.12 && conda activate sam3
pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
git clone https://github.com/facebookresearch/sam3.git ~/sam3 && pip install -e ~/sam3
pip install decord
hf auth login
```

## Running it

```bash
conda activate vstat
python scripts/evaluate.py --model qwen3-vl-4b    # everything except tracking
python scripts/evaluate.py --model molmo2-4b

conda activate sam3
python scripts/track.py                           # SAM 3 on the Shuffle Puzzle videos

conda activate vstat
python scripts/evaluate.py --model qwen3-vl-4b    # adds the tracking answers
python scripts/evaluate.py --model molmo2-4b
```

The first pass writes the tracker's jobs to `tracks/jobs.json`, and `track.py` saves one track per video and object
name there. Both models asked for "tile", so they share the same tracks. A rerun of `evaluate.py` only does what is
still missing; `--report` just prints the scores of an existing results file.

If vLLM fails because there is no CUDA toolkit on the machine, set `VLLM_USE_FLASHINFER_SAMPLER=0`. On our A10G, the
first pass takes about 20 minutes with Qwen and 2 hours with Molmo2, which turns each frame into many more tokens.
Tracking the 50 puzzle videos takes about an hour, and the second pass a few minutes.

Both models see the same frames (sampled at 2 fps, then evenly thinned to 64, as in lmms-eval). Qwen3-VL gets them at
the official lmms-eval resolution; Molmo2 resizes them with its own processor.

### Results files

`results/<model>.jsonl` has one line per question. `baseline`, `frames`, `counting` and `tracking` hold the answer of
each step (the raw reply, the parsed answer and its score); `counting` only exists for questions counted by parts
and `tracking` only for Shuffle Puzzle. The line also keeps the quarter weights (`quarters`), the routing
probability (`p_strike`), the object the model asked to track (`noun`), the number it picked (`focus`), the number of
model calls and the time taken.

## Code

```
vstat/
  config.py      models, frame settings, which tasks use the tracker
  data.py        loading the questions
  video.py       the official frame sampling
  vlm.py         Qwen3-VL and Molmo2 on vLLM: answers and next-token probabilities
  prompts.py     every prompt
  selection.py   choosing frames
  routing.py     the strike-count question
  counting.py    counting by parts
  tracking.py    naming the object, picking a number, drawing the tracks
  pipeline.py    one question through the baseline and every step
  scoring.py     answer parsing and the benchmark metrics
scripts/
  evaluate.py      runs a model on VSTAT and prints the scores
  track.py         runs SAM 3 on the tracker's jobs
  prepare_molmo.py
```

## Caveats

- The prompts and the cutting rule were worked out on Qwen while looking at results on these same questions, so its
  numbers are somewhat optimistic. Molmo2 uses them unchanged.
- Tracking is turned on for Shuffle Puzzle by hand. In a run with Qwen where the model decided for itself when to
  use the tracker, it clearly helped only on this task and cost points on others.
- vLLM batches requests, which shifts the numerics a little, so a rerun can move a score by a few tenths.
- The counting route still lets through some counts of made shots and goals and loses points on them, more so with
  Molmo2.
