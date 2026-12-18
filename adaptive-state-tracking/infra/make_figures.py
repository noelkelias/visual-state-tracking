#!/usr/bin/env python3
"""Figures for the write-up.

Numbers are hardcoded from the tables in README.md on purpose, so the figures
and the tables can't drift apart. Three figures, each making one point:

  fig1  our method vs the VLM on the benchmark task        (does it work?)
  fig2  accuracy as the task gets harder                   (when does it work?)
  fig3  routing between the two methods                    (can we use that?)

Colours are the blue/orange/green set checked for colour-blind separation
(worst adjacent dE 9.2, normal-vision dE 27.6 in light mode). Every bar carries
its value as text, so the figure is readable in greyscale and in print.

Usage:  python make_figures.py --out ../results/figures
"""

import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#1a1a19", "#4a4a47", "#8a8a85", "#e4e3df"


def style(ax, xlabel=None, ylabel=None, title=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=9, length=3, width=0.8)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=10)
    if title:
        ax.set_title(title, color=INK, fontsize=11, fontweight="bold",
                     loc="left", pad=12)


def save(fig, out, name):
    fig.tight_layout()
    # PNG only: these go into a LaTeX document that handles raster fine, and
    # one format means no chance of a stale PDF shadowing a fresh PNG
    fig.savefig(out / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


# -------------------------------------------------------------------- fig 1 ---
def fig_method(out):
    """Does it work? Our method against the VLM on the shell game."""
    labels = ["VLM\n(8-64 frames)", "Our method\n(track + read out)"]
    vals = [48.1, 100.0]
    errs = [9.6, 0.0]
    fig, ax = plt.subplots(figsize=(4.8, 2.7), dpi=200)
    bars = ax.bar(labels, vals, width=0.5, color=[ORANGE, BLUE], linewidth=0,
                  zorder=3)
    ax.errorbar([0], [48.1], yerr=[9.6], color=INK2, lw=1.2, capsize=5,
                fmt="none", zorder=4)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%",
                ha="center", color=INK, fontsize=12, fontweight="bold")
    ax.axhline(42.0, color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=2)
    ax.text(1.42, 43.5, "guessing the\nmost common answer", color=MUTED,
            fontsize=8, ha="right", va="bottom")
    ax.set_ylim(0, 118)
    ax.yaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    style(ax, ylabel="Accuracy (%)",
          title="Shell game: tracking the cup, n=50")
    save(fig, out, "shell_game_accuracy")


# -------------------------------------------------------------------- fig 2 ---
def fig_harder(out):
    """Accuracy as the number of rearrangements grows.

    Deliberately plain: two lines, a chance line, direct labels instead of
    shaded regions and callout text. The crossing point is the message and it
    reads without annotation.
    """
    ks = [2, 4, 8, 12, 16]
    ours = [85.0, 67.0, 50.0, 45.0, 39.0]
    vlm = [89.0, 92.0, 31.0, 23.0, 23.0]
    fig, ax = plt.subplots(figsize=(5.4, 2.5), dpi=200)
    ax.axhline(25.0, color=MUTED, lw=1.0, ls=(0, (1, 3)), zorder=1)
    # chance level is stated in the caption rather than annotated in-plot
    ax.plot(ks, vlm, color=ORANGE, lw=2.0, marker="s", markersize=6,
            label="VLM", zorder=3)
    ax.plot(ks, ours, color=BLUE, lw=2.0, marker="o", markersize=6,
            label="Tracking", zorder=3)
    ax.set_xticks(ks)
    ax.set_xlim(1.5, 19)
    ax.set_ylim(15, 100)
    ax.yaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK2)
    style(ax, xlabel="Rearrangements", ylabel="Accuracy (%)")
    save(fig, out, "difficulty_crossover")


# -------------------------------------------------------------------- fig 3 ---
def fig_router(out):
    """The four arms, plain bars with values on top. No arrows or callouts."""
    labels = ["VLM", "Tracking", "Per video", "Oracle"]
    vals = [52.3, 62.3, 67.7, 69.7]
    errs = [2.9, 2.8, 2.7, 2.7]
    cols = [ORANGE, GREEN, BLUE, MUTED]
    fig, ax = plt.subplots(figsize=(5.0, 2.5), dpi=200)
    bars = ax.bar(labels, vals, width=0.55, color=cols, linewidth=0, zorder=3)
    ax.errorbar(range(len(vals)), vals, yerr=errs, color=INK2, lw=1.1,
                capsize=3, fmt="none", zorder=4)
    for b, v, e in zip(bars, vals, errs):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 1.6, f"{v:.1f}",
                ha="center", color=INK, fontsize=9.5)
    ax.axhline(25.0, color=MUTED, lw=1.0, ls=(0, (1, 3)), zorder=1)
    # chance level is stated in the caption rather than annotated in-plot
    ax.set_ylim(0, 80)
    ax.yaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    style(ax, ylabel="Accuracy (%)")
    save(fig, out, "adaptive_selection")


# ------------------------------------------------------------------ fig 4 ----
def fig_sampling_rate(out):
    """The headline vision result: how often you look beats how well you look.

    Two axes on one chart would be a dual-axis error, so both are accuracies
    and the x axis is the configuration, ordered by the change being made.
    """
    labels = ["6 fps\nsmall model\n448 px", "6 fps\nlarge model\n1024 px + CLAHE",
              "24 fps\nsmall model\n448 px"]
    vals = [32.0, 60.0, 100.0]
    cols = [ORANGE, GREEN, BLUE]
    fig, ax = plt.subplots(figsize=(5.6, 2.8), dpi=200)
    bars = ax.bar(labels, vals, width=0.55, color=cols, linewidth=0, zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.0f}%",
                ha="center", color=INK, fontsize=12, fontweight="bold")
    ax.annotate("", xy=(2, 100), xytext=(1, 60),
                arrowprops=dict(arrowstyle="->", color=INK2, lw=1.4,
                                shrinkA=3, shrinkB=3))
    ax.text(1.5, 52, "sampling 4x faster\nbeats a 4x bigger model",
            color=INK, fontsize=9, fontweight="bold", ha="center", va="top")
    ax.axhline(42.0, color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=2)
    ax.text(-0.42, 43.5, "answer prior", color=MUTED, fontsize=8, va="bottom")
    ax.set_ylim(0, 118)
    ax.yaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    style(ax, ylabel="Accuracy (%)",
          title="Temporal sampling beats segmentation capacity, n=50")
    save(fig, out, "sampling_rate_ablation")


# ------------------------------------------------------------------ fig 5 ----
def fig_mask_capture(out):
    """Why real video failed: the measurement that found it.

    Mask area as a multiple of the prompt box, which is the quantity that
    separated "tracking a cup" from "tracking the table".
    """
    labels = ["point prompt\n448 px", "point prompt\n1024 px",
              "box prompt\n448 px"]
    mult = [23.0, 45.0, 1.3]
    cols = [ORANGE, ORANGE, BLUE]
    fig, ax = plt.subplots(figsize=(5.6, 2.8), dpi=200)
    bars = ax.bar(labels, mult, width=0.55, color=cols, linewidth=0, zorder=3)
    for b, v in zip(bars, mult):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:g}x",
                ha="center", color=INK, fontsize=12, fontweight="bold")
    ax.axhline(1.0, color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=2)
    ax.text(-0.44, 1.12, "object-sized", color=MUTED, fontsize=8,
            ha="left", va="bottom")
    ax.set_yscale("log")
    ax.set_ylim(0.5, 160)
    ax.set_yticks([1, 10, 100])
    ax.set_yticklabels(["1x", "10x", "100x"])
    ax.yaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    style(ax, ylabel="Mask area / prompt box area",
          title="White cups on a white table: the mask grows into the table")
    save(fig, out, "mask_background_capture")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path,
                    default=pathlib.Path("../results/figures"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fig_method(args.out)
    fig_harder(args.out)
    fig_router(args.out)
    fig_sampling_rate(args.out)
    fig_mask_capture(args.out)
    print(f"wrote 5 figures (png) to {args.out.resolve()}")


if __name__ == "__main__":
    main()
