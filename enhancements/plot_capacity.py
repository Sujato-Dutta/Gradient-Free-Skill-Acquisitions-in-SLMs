"""Render the registered capacity sweep and exact same-bank comparisons."""

from math import sqrt

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator
import numpy as np

from summarize import HERE, HOSTS, OUT, read, read_boundaries


FIGURES = HERE / "figures"
MODELS = ("Pythia-14M", "GPT-BERT", "TinyStories-33M", "BabyLlama-10M")
DOMAIN = ("Pile validation", "BabyLM proxy", "TinyStories validation", "BabyLM proxy")
WIDTH = {"pythia": 512, "gptbert": 1280, "tinystories": 3072, "babyllama": 1024}
INK = "#233344"
RETENTION = (
    ("reconstruction/native", "Reconstruction", "#355C8A", "s", ":"),
    ("muted/native", "New reads, writes muted", "#98731D", "x", "--"),
    ("active/native", "Full installation", "#168B79", "o", "-"),
)
BASELINES = (
    ("pixel_cosine_1nn", "Pixel 1-NN", "#355C8A", "s", "--"),
    ("frequency_cosine_1nn", "Frequency 1-NN", "#4289CB", "^", "-."),
    ("geometric_cosine_1nn", "Geometric 1-NN", "#98731D", "D", ":"),
    ("geometric_threshold_vote", "Threshold vote", "#AB6058", "v", "--"),
    ("installed", "Installed circuit", "#168B79", "o", "-"),
)


def setting():
    mpl.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                        "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                        "xtick.color": INK, "ytick.color": INK, "axes.linewidth": .6,
                        "axes.edgecolor": "#AAB7BF", "pdf.fonttype": 42, "svg.fonttype": "none",
                        "legend.handlelength": 2.4, "legend.columnspacing": 1.2})


def doses(host):
    directory = OUT / host
    ledger = read_boundaries(directory)
    result = [read(directory / file) for file in ledger["doses"]]
    x = np.array([100 * record["fractions"]["final"] for record in result])
    return x, result


def panel(ax, x, model_index):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#DAE2E6", lw=.6)
    ax.set_axisbelow(True)
    maximum = x[-1]
    step = 25 if maximum >= 75 else 10 if maximum >= 30 else 5
    ax.set_xlim(-.012 * maximum, 1.037 * maximum)
    ax.set_xticks(np.arange(0, maximum * 1.03 + .1, step))
    ax.tick_params(length=2.6, pad=3, labelsize=9.2)
    if ax.get_subplotspec().is_first_col():
        fig = ax.get_figure()
        panel_position = ax.get_position()
        fig.text(.058, panel_position.y1-.006, MODELS[model_index], fontsize=10.5,
                 fontweight="bold", ha="left", va="top")
        width = WIDTH[HOSTS[model_index]]
        fig.text(.058, panel_position.y1-.035, f"Early layer\n80/{width} ({100*80/width:.2f}%)",
                 ha="left", va="top", linespacing=1.2, fontsize=8.5, color="#536773")


def series(ax, x, values, color, marker, linestyle, band=False):
    value, lo, hi = np.asarray(values).T
    lw = 1.6 if linestyle == "-" else 1.15
    if band:
        ax.fill_between(x, lo, hi, color=color, alpha=.14, linewidth=0)
    else:
        ax.vlines(x, lo, hi, color=color, lw=.65, alpha=.35)
    ax.plot(x, value, color=color, marker=marker, markersize=3.5, lw=lw, ls=linestyle,
            zorder=4 if linestyle == "-" else 3)


def legend(fig, entries):
    artists = [Line2D([], [], color=color, marker=marker, ms=4, ls=style, lw=1.35, label=label)
               for _, label, color, marker, style in entries]
    fig.legend(handles=artists, loc="upper center", bbox_to_anchor=(.54, .911), frameon=False,
               ncols=len(artists), fontsize=9.3)


def canvas(title, subtitle):
    fig, axes = plt.subplots(4, 2, figsize=(8.6, 8.15))
    fig.subplots_adjust(left=.238, right=.977, bottom=.103, top=.846, wspace=.27, hspace=.53)
    fig.text(.058, .974, title, va="top", fontsize=18, fontweight="bold")
    fig.text(.058, .932, subtitle, va="top", fontsize=10.7, color="#536773")
    fig.supxlabel("Final MLP channels rewritten (%)", y=.05, x=.61, fontsize=11)
    return fig, axes


def finish(fig, name):
    for suffix in ("pdf", "svg"):
        fig.savefig(FIGURES / f"{name}.{suffix}", facecolor="white")
    plt.close(fig)


def ratio_axis(ax, limits):
    edge, slope = .08, 24

    def rescale(values, pivot, multiplier):
        magnitude = np.abs(values)
        return np.sign(values) * (multiplier * np.minimum(magnitude, pivot) + np.maximum(magnitude-pivot, 0))

    def forward(y):
        return rescale(np.log(np.maximum(y, 1e-9)), edge, slope)

    def inverse(y):
        return np.exp(np.clip(rescale(y, edge*slope, 1/slope), -40, 40))

    if limits[1] > 10:
        ax.set_yscale("function", functions=(forward, inverse))
        ticks = [t for t in (1, 1.10, 10, 100, 1000, 10000, 100000) if limits[0] < t < limits[1]]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.set_ylim(*limits)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:,g}×"))
    ax.axhline(1.05, ls=(0, (3, 2)), lw=1, color="#D65C61", zorder=2)


def retention():
    fig, axes = canvas("Retention across the capacity sweep",
                       "Paired perplexity ratios to the native host, with the 5% margin in coral.")
    for i, host in enumerate(HOSTS):
        x, records = doses(host)
        observed = [point for record in records for corpus in record["retention"].values()
                    for key, *_ in RETENTION for point in corpus[key]["ci95"]]
        limits = (min(.962, min(observed) * .98), max(1.14, max(observed) * 1.06))
        for j, corpus in enumerate(("ewt", "domain")):
            ax = axes[i, j]
            panel(ax, x, i)
            ax.set_title(("EWT · common corpus", DOMAIN[i])[j], fontsize=11, pad=4)
            ratio_axis(ax, limits)
            curves = [[(r["ppl_ratio"], *r["ci95"]) for r in
                       (record["retention"][corpus][key] for record in records)] for key, *_ in RETENTION]
            coincident = all(np.array_equal(curves[-1], other) for other in curves[:-1])
            for data, (key, *_, color, marker, linestyle) in zip(curves, RETENTION, strict=True):
                if key == "active/native" or not coincident:
                    series(ax, x, data, color, marker, linestyle, band=(key == "active/native"))
            if coincident:
                ax.text(.045, .90, "Curves coincide", va="top", transform=ax.transAxes,
                        fontsize=8.5, color="#536773")
    legend(fig, RETENTION)
    fig.text(.058, .022, "Ribbons and thin lines show paired 95% intervals. The GPT-BERT scale expands near 1×.",
             fontsize=9, color="#536773")
    finish(fig, "capacity_retention")


def wilson(entry):
    n = entry["n"]
    p = entry["correct"] / n
    z = 1.95996398454
    c = 1 + z * z / n
    midpoint = (p + z * z / (2 * n)) / c
    radius = z * sqrt(p * (1-p)/n + z*z/(4*n*n)) / c
    return 100*p, 100*max(0, midpoint-radius), 100*min(1, midpoint+radius)


def prototypes():
    fig, axes = canvas("Installed recognition and matched prototypes",
                       "Each comparison uses the same reference bank and held-out images at that dose.")
    for i, host in enumerate(HOSTS):
        x, records = doses(host)
        for j, task in enumerate(("apparel", "digit")):
            ax = axes[i, j]
            panel(ax, x, i)
            ax.set_ylim(0, 102)
            ax.set_yticks((0, 25, 50, 75, 100), ("0%", "25%", "50%", "75%", "100%"))
            ax.set_title(("Garments · 4 classes", "Digits · 10 classes")[j], fontsize=11, pad=4)
            for key, _, color, marker, linestyle in BASELINES:
                scores = [record["tasks"][task]["choice"] if key == "installed" else
                          record["external"][task][key] for record in records]
                series(ax, x, [wilson(score) for score in scores], color, marker, linestyle,
                       band=(key == "installed"))
    legend(fig, BASELINES)
    fig.text(.058, .014, "Forced-choice accuracy with 95% Wilson intervals. External rules consume no model slots.",
             fontsize=9, color="#536773")
    finish(fig, "capacity_prototypes")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    setting()
    retention()
    prototypes()
