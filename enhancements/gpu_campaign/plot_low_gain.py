"""Render the measured value-edit trade-off at ACL two-column width."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np


COLORS = ("#355c8a", "#168b79")
INK, SLATE, GRID, CORAL = "#20272f", "#64748b", "#e1e7eb", "#d65c61"
CORPORA = (("ewt", "EWT"), ("gum", "GUM"), ("wiki", "WikiText-2"), ("domain", "TinyStories validation"))
POS = (0, 1, 3, 5, 7, 8)
LABELS = ("0", "1/256", "1/64", "1/16", "1/4", "1/2")

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
                     "axes.labelcolor": INK, "text.color": INK, "xtick.color": SLATE,
                     "ytick.color": INK, "pdf.fonttype": 42, "svg.fonttype": "none"})


def style(axis):
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    for spine in axis.spines.values():
        spine.set(linewidth=0.5, color=SLATE)
    axis.grid(axis="y", linewidth=0.5, color=GRID)
    axis.tick_params(length=2.5, width=0.55, pad=2)
    axis.set_xlim(-0.25, 8.25)


def ribbon(axis, x, center, band, color):
    axis.fill_between(x, band[:, 0], band[:, 1], color=color, alpha=0.12, linewidth=0)
    axis.plot(x, center, color=color, lw=1.25, marker="o", ms=3.0, mec="white", mew=0.35)


def draw(report):
    banks = list(report["banks"].items())
    gains = [row["gain"] for row in banks[0][1]["trials"]]
    if gains != [0, 1 / 256, 1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2]:
        raise ValueError("The axis ticks describe the prespecified gain grid")
    x = np.arange(len(gains))
    fig = plt.figure(figsize=(7.1, 3.25), facecolor="white")
    left = fig.add_axes((0.077, 0.19, 0.384, 0.616))
    style(left)
    left.set(ylim=(-3, 77), yticks=(0, 15, 30, 45, 60, 75), ylabel="Unrestricted digit accuracy (%)",
             xlabel="Value-edit gain", xticks=POS, xticklabels=LABELS)
    left.axhline(30, lw=0.95, color=CORAL, ls=(0, (3, 2)))
    for (_, bank), color in zip(banks, COLORS, strict=True):
        series = bank["trials"]
        im = np.asarray([r["image"]["point"] for r in series]) * 100
        ci = np.asarray([r["image"]["ci95"] for r in series]) * 100
        ribbon(left, x, im, ci, color)
        left.plot(x, [r["shuffled"]["point"] * 100 for r in series], color=color, lw=1.0, ls=(0, (2, 2)))

    mini_positions = ((0.565, 0.555), (0.818, 0.555), (0.565, 0.19), (0.818, 0.19))
    ticks = (0, 5, 50, 500, 5000)
    for index, ((key, title), (x0, y0)) in enumerate(zip(CORPORA, mini_positions, strict=True)):
        axis = fig.add_axes((x0, y0, 0.17, 0.25))
        style(axis)
        axis.set_title(title, size=9, loc="left", pad=2)
        axis.set_yscale("symlog", linthresh=5, linscale=1.1)
        upper, lower = 10.0, -1.0
        axis.axhline(5, lw=0.85, color=CORAL, ls=(0, (3, 2)))
        for (_, bank), color in zip(banks, COLORS, strict=True):
            results = [row["retention"][key] for row in bank["trials"]]
            band = (np.asarray([row["ci95"] for row in results]) - 1) * 100
            center = (np.asarray([row["ppl_ratio"] for row in results]) - 1) * 100
            upper = max(upper, float(band.max()) * 1.2)
            lower = min(lower, float(band.min()) - 0.2)
            ribbon(axis, x, center, band, color)
        axis.set_ylim(lower, upper)
        axis.yaxis.set_major_locator(FixedLocator([tick for tick in ticks if tick <= upper]))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}%"))
        axis.set_xticks((0, 3, 5, 8), ("0", "1/64", "1/16", "1/2") if index >= 2 else ("",) * 4)
        axis.tick_params(labelsize=7)

    fig.text(0.077, 0.913, "A  Suffix retrieval", fontsize=11, weight="bold")
    fig.text(0.565, 0.913, "B  Language perplexity change", fontsize=11, weight="bold")
    fig.text(0.773, 0.075, "Value-edit gain", ha="center")
    handles = [Line2D([], [], color=color, marker="o", ms=3, lw=1.25, label=f"Bank {name}")
               for (name, _), color in zip(banks, COLORS, strict=True)]
    handles.extend((Line2D([], [], color=SLATE, lw=1, ls=(0, (2, 2)), label="Shuffled image"),
                    Line2D([], [], color=CORAL, lw=1, ls=(0, (3, 2)), label="Pilot threshold")))
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.064, 0.005), ncol=4, frameon=False,
               fontsize=8, columnspacing=1.0, handlelength=1.55)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output_stem", type=Path)
    args = parser.parse_args()
    fig = draw(json.loads(args.summary.read_bytes()))
    for extension, date_key in (("pdf", "CreationDate"), ("svg", "Date")):
        fig.savefig(args.output_stem.with_suffix(f".{extension}"), metadata={date_key: None}, facecolor="white")
    plt.close(fig)
