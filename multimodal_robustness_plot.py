"""Plot translation response from the recorded paired visual comparisons."""

import os
import sys
from pathlib import Path

from multimodal_robustness_summary import ROOT, HOSTS, CLIPPED, PADDED, load, image_values, conditions


runtime = Path("assets/replication/plot_runtime")
if runtime.is_dir():
    sys.path.insert(0, str(runtime.resolve()))
os.environ.setdefault("MPLCONFIGDIR", str(Path("assets/replication/plot_config").resolve()))

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


def points(results, panels):
    measured = []
    for names in panels:
        values = image_values(results, names)
        measured.append(sum(values) / len(values))
    return measured


def main():
    fig, plots = plt.subplots(1, 3, figsize=(10.6, 4.0), sharey=True)
    cases = (("apparel", "Fashion-MNIST", (("clean",), CLIPPED, ("left2", "right2"))),
             ("digit", "MNIST transfer", (("clean",), CLIPPED, ("left2", "right2"))),
             ("apparel", "Fashion-MNIST without clipping",
              (("padded_clean",), PADDED, tuple(f"centered_{key}" for key in PADDED))))
    external = load(ROOT / "conventional.json")
    names = ("Pythia", "TinyStories", "BabyLlama")
    colors = ("#146ca5", "#a55223", "#198066")
    host_data = {name: load(ROOT / name / "visual.json") for name in HOSTS}
    ticks = ("Clean", "1 cell", "2 cells")
    for i, (ax, (mode, title, panels)) in enumerate(zip(plots, cases, strict=True)):
        for name, label, color in zip(HOSTS, names, colors, strict=True):
            values = conditions(host_data[name], mode, "joint", "choice")
            ax.plot(range(3), points(values, panels), label=label, color=color, marker="o", linewidth=1.7)
        for method, label, line in (("pixel_cosine_1nn", "Pixel 1-NN", "--"),
                                    ("geometric_threshold_vote", "Prototype vote", ":")):
            ax.plot(range(3), points(external[mode][method], panels), label=label, linewidth=1.5,
                    linestyle=line, color="#555555", marker="s", markersize=3.5)
        current_ticks = ticks if i < 2 else ("Padded", "Shifted", "Centered")
        ax.set(xticks=range(3), xticklabels=current_ticks, xlim=(-0.18, 2.18), ylim=(0, 1), title=title)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", color="#d9dfe3", alpha=0.8, linewidth=0.55)
        ax.spines[["right", "top"]].set_visible(False)
    plots[0].set_ylabel("Forced-choice accuracy")
    handles, labels = plots[-1].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 0.015), frameon=False)
    fig.subplots_adjust(left=0.08, right=0.965, bottom=0.23, top=0.87, wspace=0.25)
    fig.savefig(ROOT / "translation.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
