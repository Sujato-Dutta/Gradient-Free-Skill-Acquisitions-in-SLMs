"""Render publication-style capacity and matched interference curves from the summary."""

import json
import os
import sys
from pathlib import Path


ROOT = Path("results/replication")
PLOT_RUNTIME = Path("assets/replication/plot_runtime")
if PLOT_RUNTIME.exists():
    sys.path.insert(0, str(PLOT_RUNTIME))
os.environ.setdefault("MPLCONFIGDIR", str(Path("assets/replication/plot_config").resolve()))

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


STYLE = {
    "pythia": ("Pythia", "#1767a0", "o"),
    "babyllama": ("BabyLlama", "#20846a", "s"),
    "datadecide": ("DataDecide", "#b65a1e", "^"),
    "gpt2": ("GPT-2", "#8a4a88", "D"),
}


def main():
    models = json.loads((ROOT / "summary.json").read_text(encoding="utf-8"))["models"]
    if set(models) != set(STYLE):
        raise ValueError("The four-family figure requires completed measurements on all four hosts")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, (recovery, joint) = plt.subplots(1, 2, figsize=(9.0, 4.5), gridspec_kw={"wspace": 0.38})
    handles = []
    for name, host in models.items():
        label, color, marker = STYLE[name]
        curve = host["host_only_curve"]
        x = [row["dose"] for row in curve]
        y = [row["ppl_ratio"] - 1 for row in curve]
        interval = [[y[i] + 1 - row["ci95"][0] for i, row in enumerate(curve)],
                    [row["ci95"][1] - 1 - y[i] for i, row in enumerate(curve)]]
        recovery.errorbar(x, y, yerr=interval, color=color, marker=marker, linewidth=1.65,
                          markersize=5, capsize=3, elinewidth=1)
        runs = [host["arms"][arm] for arm in ("joint40", "joint80", "joint160")]
        slots = [sum(run["slots"].values()) for run in runs]
        joint.plot(slots, [run["text_ppl_ratio"] - 1 for run in runs], color=color, marker=marker,
                   linewidth=1.65, markersize=5)
        joint.plot(slots, [run["matched_muted_ppl_ratio"] - 1 for run in runs], color=color,
                   marker=marker, markerfacecolor="white", linewidth=1.3, markersize=5, linestyle="--")
        handles.append(Line2D([], [], color=color, marker=marker, label=label))
    dose_ticks = (0.08, 0.24, 0.48, 0.72)
    recovery.set(xticks=dose_ticks, xlabel="Reclaimed fraction per suffix MLP", ylabel="Text perplexity change",
                 title="Host-only reconstruction")
    recovery.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    joint.set(xticks=slots, xlabel="Reused MLP slots across three layers", title="Joint installation and matched control")
    for ax in (recovery, joint):
        ax.axhspan(0, 0.05, color="#e8edf1", zorder=-3)
        ax.axhline(0.05, color="#667784", linestyle=":", linewidth=1, zorder=-2)
        ax.grid(axis="y", color="#d9dfe3", alpha=0.7, linewidth=0.55)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    handles.extend((Line2D([], [], color="#424b52", label="Active"),
                    Line2D([], [], color="#424b52", linestyle="--", label="Writes muted")))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=6, frameon=False)
    fig.subplots_adjust(left=0.11, bottom=0.23, right=0.975, top=0.9)
    fig.savefig(ROOT / "capacity_curves.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
