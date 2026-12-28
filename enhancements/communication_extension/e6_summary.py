"""Paired gain-frontier inference and scientific plots for E6."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np


PROTOCOL = Path(__file__).with_name("review2_protocol.json")
ENDPOINTS = {"unrelated_emission": "Unrelated digit emission (%)",
             "excess_nll": "Excess continuation NLL (nats/token)",
             "worst_ppl": "Largest corpus perplexity increase (%)"}
METHODS = ("D2", "CF")


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def weights(rng, samples, groups):
    n = sum(map(len, groups))
    out = np.ones((samples + 1, n), dtype=float)
    for members in groups:
        if len(members):
            m = len(members)
            out[1:, members] = rng.multinomial(m, np.full(m, 1 / m), size=samples)
    return out


def summary(values):
    values = np.asarray(values, dtype=float)
    ok = np.isfinite(values[1:])
    return {"estimate": float(values[0]) if np.isfinite(values[0]) else None,
            "ci95": np.quantile(values[1:][ok], [.025, .975]).tolist() if ok.any() else None,
            "bootstrap_support": float(ok.mean())}


def divide(num, den):
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0)


def points_at(x, y, target, low):
    """Extreme y where the adjacent-gain path crosses a fixed x."""
    target = np.asarray(target)
    if target.ndim == 1:
        if len(target) != len(x):
            raise ValueError("A target array must provide one target per bootstrap draw")
        target = target[:, None]
    valid = ((x[:, :-1] <= target) & (target <= x[:, 1:])) | ((x[:, 1:] <= target) & (target <= x[:, :-1]))
    span = x[:, 1:] - x[:, :-1]
    fraction = np.divide(target - x[:, :-1], span, out=np.zeros_like(span), where=span != 0)
    interp = y[:, :-1] + fraction * (y[:, 1:] - y[:, :-1])
    endpoint = np.minimum if low else np.maximum
    interp = np.where(span == 0, endpoint(y[:, :-1], y[:, 1:]), interp)
    default = np.inf if low else -np.inf
    mask = np.where(valid, interp, default)
    arg = mask.argmin(axis=1) if low else mask.argmax(axis=1)
    selected = mask[np.arange(len(arg)), arg]
    return np.where(np.isfinite(selected), selected, np.nan), arg


def matching(a, b, gains, axis):
    output = {}
    for exact, dependent, low in (("retrieval", axis, True), (axis, "retrieval", False)):
        left, right = a[exact], b[exact]
        lo = max(left[0].min(), right[0].min())
        hi = min(left[0].max(), right[0].max())
        if hi <= lo:
            output[exact] = {"overlap": None, "comparisons": []}
            continue
        rows = []
        for target in [lo + frac * (hi - lo) for frac in (.25, .50, .75)]:
            av, ai = points_at(left, a[dependent], target, low)
            bv, bi = points_at(right, b[dependent], target, low)
            rows.append({"target": float(target), "D2": summary(av), "CF": summary(bv), "CF_minus_D2": summary(bv - av),
                         "point_bracket_D2": gains[ai[0]:ai[0] + 2], "point_bracket_CF": gains[bi[0]:bi[0] + 2]})
        output[exact] = {"overlap": [float(lo), float(hi)], "comparisons": rows}
    return output


def summarize(folder):
    spec = read(PROTOCOL)
    banks, labels = spec["banks"], spec["E6"]["gain_labels"]
    boot = spec["bootstrap"]
    rows = {}
    for method in METHODS:
        rows[method] = []
        for gain in labels:
            saved_method = "D2" if Fraction(gain) == 0 else method
            rows[method].append([read(folder / f"{bank}-{saved_method}-{gain.replace('/', '_')}.json") for bank in banks])
    ref = rows["D2"][0][0]
    if ref["protocol_sha256"] != hashlib.sha256(PROTOCOL.read_bytes()).hexdigest():
        raise ValueError("E6 results were produced under another protocol")
    for method, gain_rows in rows.items():
        for gain, bank_rows in zip(labels, gain_rows, strict=True):
            for bank, row in zip(banks, bank_rows, strict=True):
                identity = (row["bank"], row["gain"], row["ids"], row["labels"], row["protocol_sha256"])
                if identity != (bank, gain, ref["ids"], ref["labels"], ref["protocol_sha256"]):
                    raise ValueError("A matched E6 gain row uses different inputs")
                if row["method"] != (method if Fraction(gain) else "D2"):
                    raise ValueError("A matched E6 gain row uses the wrong edit")
    truth = np.array(ref["labels"])
    rng = np.random.default_rng(boot["seed"])
    img = weights(rng, boot["draws"], [np.flatnonzero(truth == digit) for digit in np.unique(truth)])
    txt = {corpus: weights(rng, boot["draws"], [np.arange(len(d["tokens"]))]) for corpus, d in ref["retention"].items()}
    denom = img.sum(1, keepdims=True)
    curves, report = {}, {}
    for method, gain_rows in rows.items():
        image_metrics = {name: np.stack([np.mean([b[name] for b in cell], axis=0) for cell in gain_rows], axis=1)
                         for name in ("retrieval", "identity_emission", "unrelated_emission", "excess_nll", "continuation_nll")}
        combined = {name: img @ value / denom for name, value in image_metrics.items()}
        combined["conditional_digit_accuracy"] = divide(combined["retrieval"], combined["identity_emission"])
        ppl = {}
        bank_ppl = {bank: {} for bank in banks}
        for corpus, w in txt.items():
            tokens = ref["retention"][corpus]["tokens"]
            for cell in gain_rows:
                if any(b["retention"][corpus]["tokens"] != tokens for b in cell):
                    raise ValueError("Text resampling units or token counts changed across edits")
            delta = np.stack([np.mean([b["retention"][corpus]["nll_delta"] for b in cell], axis=0)
                              for cell in gain_rows], axis=1)
            denominators = (w @ tokens)[:, None]
            ppl[corpus] = np.expm1((w @ delta) / denominators)
            for index, bank in enumerate(banks):
                bank_delta = np.stack([cell[index]["retention"][corpus]["nll_delta"] for cell in gain_rows], axis=1)
                bank_ppl[bank][corpus] = np.expm1((w @ bank_delta) / denominators)
        combined["worst_ppl"] = np.maximum.reduce(list(ppl.values()))
        switch = {}
        for shift in ("1", "2"):
            field = {}
            for name in ("following", "sham", "digit_emission"):
                n = np.stack([np.mean([np.asarray(b["switch"][shift]["verified"]) * b["switch"][shift][name]
                                      for b in cell], axis=0) for cell in gain_rows], axis=1)
                d = np.stack([np.mean([b["switch"][shift]["verified"] for b in cell], axis=0)
                              for cell in gain_rows], axis=1)
                field[name] = divide(img @ n, img @ d)
            switch[shift] = field | {"paired_gain_over_sham": field["following"] - field["sham"]}
        curves[method] = combined
        report[method] = [{"gain": gain, **{k: summary(a[:, idx]) for k, a in combined.items()},
                           "corpora": {k: summary(a[:, idx]) for k, a in ppl.items()},
                           "worst_bank_corpus_upper_ppl_change": max(
                               float(np.quantile(a[1:, idx], .975)) for c in bank_ppl.values() for a in c.values()),
                           "corpora_per_bank": {bank: {k: summary(a[:, idx]) for k, a in estimates.items()}
                                                for bank, estimates in bank_ppl.items()},
                           "switch": {s: {k: summary(a[:, idx]) for k, a in values.items()} for s, values in switch.items()},
                           "effective_projected_rms": float(np.mean([cell["effective_projected_rms"] for cell in gain_rows[idx]])),
                           "weight_delta_frobenius": float(np.mean([cell["weight_delta_frobenius"] for cell in gain_rows[idx]]))}
                          for idx, gain in enumerate(labels)]
    matched = {name: matching(curves["D2"], curves["CF"], labels, name) for name in ENDPOINTS}
    return {"curves": report, "matched_operating_points": matched,
            "bank_count": len(banks), "image_count": len(truth), "bootstrap_draws": boot["draws"]}


def plots(report, folder):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42,
                                 "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                                 "text.color": "#222222", "axes.labelcolor": "#222222", "xtick.color": "#333333",
                                 "ytick.color": "#333333", "axes.edgecolor": "#9A9387"})
    from matplotlib import pyplot as plt

    styles = {"D2": ("#267A72", "Original"), "CF": ("#B4543C", "Counterfactual")}
    for metric, axis_label in ENDPOINTS.items():
        figure, ax = plt.subplots(figsize=(3.35, 2.24), layout="constrained")
        factor = 1 if metric == "excess_nll" else 100
        ax.set_axisbelow(True)
        ax.grid(axis="both", color="#E8E3D9", linewidth=.45)
        for method, (color, label) in styles.items():
            values = report["curves"][method]
            x = factor * np.array([r[metric]["estimate"] for r in values])
            y = 100 * np.array([r["retrieval"]["estimate"] for r in values])
            lo, hi = (100 * np.array([r["retrieval"]["ci95"][j] for r in values]) for j in (0, 1))
            ax.plot(x, y, "-", marker="o" if method == "D2" else "s", c=color, lw=1.2, ms=3.2, label=label)
            ax.vlines(x, lo, hi, color=color, linewidth=.65, alpha=.55)
            anchor = next(i for i, row in enumerate(values) if row["gain"] == "1/32")
            ax.scatter([x[anchor]], [y[anchor]], s=28, linewidth=.7, edgecolor="#2C2C2C", color=color, zorder=4)
        if metric == "worst_ppl":
            ax.axvline(5, color="#767466", linestyle=":", lw=.9)
            ax.set_xscale("symlog", linthresh=5, linscale=.8)
            ax.set_xticks([0, 5, 20, 100, 300], ["0", "5", "20", "100", "300"])
            points = [100 * row[metric]["estimate"] for rows in report["curves"].values() for row in rows]
            ax.set_xlim(min(-.3, min(points) - .3), max(315, max(points) * 1.15))
            axis_label += "\n(log spacing above 5%)"
        ax.set(xlabel=axis_label, ylabel="Identity retrieval (%)")
        ax.legend(frameon=False, fontsize=8, loc="best")
        with (folder / f"e6_vs_{metric}.pdf").open("xb") as stream:
            figure.savefig(stream, format="pdf")
        plt.close(figure)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("records", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--summary-only", action="store_true", help="Write metrics without requiring Matplotlib")
    args = cli.parse_args()
    result = summarize(args.records)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "e6_frontier.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    if not args.summary_only:
        plots(result, args.output)
