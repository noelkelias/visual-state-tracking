# Visual State Tracking

We study how well vision-language models keep track of how objects change over a
video, using the [VSTAT](https://huggingface.co/datasets/nyu-visionx/vstat) benchmark,
and test ways to help them: explicit object tracking and smarter frame selection.

## Repository layout

| Folder | What it contains |
|---|---|
| [`adaptive-state-tracking/`](adaptive-state-tracking/) | Training-free pipeline: a VLM grounds objects, SAM 2 tracks them, and an operator reads the answer out of the tracks. |
| [`frames-counting-tracking/`](frames-counting-tracking/) | Frame selection, counting by parts, and tile tracking on top of small 4B video models (Qwen3-VL-4B, Molmo2-4B). |
| [`ablations-leave-one-out/`](ablations-leave-one-out/) | Leave-one-out ablation results and figures. |

Each folder has its own README with setup instructions, results, and how to reproduce them.
