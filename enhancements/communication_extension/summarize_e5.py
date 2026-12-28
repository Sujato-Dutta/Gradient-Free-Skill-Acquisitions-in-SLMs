"""Summarize mixed contexts with paired image and prompt-family uncertainty."""

import argparse
from pathlib import Path

import numpy as np

from cpu_frozen_followup import write
from e3_accessibility import load_design
from multimodal_hosts import read


ARMS = ("placement", "original_value", "counterfactual_value", "oracle", "rank_one")


def weights(rng, samples, groups):
    result = np.zeros((samples, sum(map(len, groups))), dtype=np.float64)
    for members in groups:
        if len(members):
            n = len(members)
            counts = rng.multinomial(n, np.full(n, 1 / n), size=samples)
            result[:, members] = counts
    return result


def interval(a):
    point, draws = a[0], a[1:]
    finite = draws[np.isfinite(draws)]
    return {"point": float(point) if np.isfinite(point) else None,
            "ci95": np.quantile(finite, [.025, .975]).tolist() if len(finite) else None,
            "valid_draws": len(finite)}


def bootstrap_panel(banks, records, categories, seed, draws):
    c = records[banks[0]][ARMS[0]]
    ids = np.array(c["image_ids"])
    rng = np.random.default_rng(seed)
    y = np.array(c["labels"])
    digits = np.array(c["digits"])
    aliases = c["digit_aliases"]
    families = sorted({tuple(k.split("/")[:2]) for k in c["raster"] if k.split("/")[0] in categories})
    keys = [[k for k in c["raster"] if tuple(k.split("/")[:2]) == family] for family in families]
    w_image = weights(rng, draws, [np.flatnonzero(y == label) for label in sorted(set(y))])
    w_family = weights(rng, draws, [np.flatnonzero([v[0] == k for v in families]) for k in categories])
    w_image = np.vstack([np.ones(len(ids)), w_image])
    w_family = np.vstack([np.ones(len(families)), w_family])

    def ratio(num, denom):
        total = np.einsum("bi,bi->b", w_family @ num, w_image)
        count = np.einsum("bi,bi->b", w_family @ denom, w_image)
        return np.divide(total, count, out=np.full(len(total), np.nan), where=count > 0)

    out = {}
    support = {}
    bank_results = {}
    is_identity = set(categories).issubset({"direct", "indirect"})
    for bank in banks:
        archive = records[bank]
        base = archive["placement"]
        if any(r["image_ids"] != c["image_ids"] or r["labels"] != c["labels"] or r["digits"] != c["digits"]
               or list(r["raster"]) != list(c["raster"]) for r in archive.values()):
            raise ValueError("Matched context order or image labels changed")
        support[bank] = sum(len(base["placement_competent_rows"].get(k, [])) for seq in keys for k in seq)
        bank_results[bank] = {}
        for arm, row in archive.items():
            buckets = {"digit_emission": ([], []), "premature": ([], [])}
            if is_identity:
                buckets["accuracy"] = ([], [])
            else:
                buckets |= {"excess_tail_nll": ([], []), "competent_excess_tail_nll": ([], []),
                            "competent_digit_emission": ([], [])}
            for family in keys:
                family_num = {k: np.zeros(len(ids)) for k in buckets}
                family_den = {k: np.zeros(len(ids)) for k in buckets}
                for key in family:
                    r = row["raster"][key]
                    found = np.array(r["answer_ids"])
                    contains = np.isin(found, aliases)
                    sample = {"digit_emission": (contains, 1), "premature": (r["premature_rate"], 1)}
                    if is_identity:
                        sample["accuracy"] = (found == digits[y], 1)
                    else:
                        eligible = np.isin(ids, base["placement_competent_rows"][key])
                        tail = np.array(r["tail_nll"]) - base["raster"][key]["tail_nll"]
                        n = r["tail_tokens"]
                        sample |= {"excess_tail_nll": (tail * n, n), "competent_excess_tail_nll": (tail * n * eligible, n * eligible),
                                   "competent_digit_emission": (contains & eligible, eligible)}
                    for k, (num, den) in sample.items():
                        family_num[k] += num
                        family_den[k] += den
                for k, (num, den) in buckets.items():
                    num.append(family_num[k])
                    den.append(family_den[k])
            bank_results[bank][arm] = {k: ratio(np.array(num), np.array(den)) for k, (num, den) in buckets.items()}
    names = next(iter(bank_results[banks[0]].values())).keys()
    for arm in ARMS:
        results = [bank_results[b][arm] for b in banks]
        out[arm] = {name: interval(np.mean([result[name] for result in results], axis=0)) for name in names}
    for arm, reference in (("counterfactual_value", "original_value"), ("rank_one", "counterfactual_value"),
                           ("oracle", "counterfactual_value")):
        paired = [{n: result[arm][n] - result[reference][n] for n in names} for result in bank_results.values()]
        out[f"{arm}_minus_{reference}"] = {k: interval(np.mean([d[k] for d in paired], axis=0)) for k in names}
    return {"templates": len(families), "competent_rows": support, "total_rows_per_bank": sum(map(len, keys)) * len(ids),
            "averaged_fixed_banks": out,
            "per_bank": {b: {arm: {k: interval(v) for k, v in m.items()} for arm, m in r.items()} for b, r in bank_results.items()}}


def summarize(folder, output):
    protocol, design = load_design()
    banks = protocol["E3"]["banks"]
    boot = protocol["bootstrap"]
    panels = {}
    for domain in ("optdigits", "mnist"):
        records = {bank: {arm: read(folder / f"e5_{bank}_{domain}_{arm}.json") for arm in ARMS} for bank in banks}
        categories = list(design["prompts"])
        groups = [[c] for c in categories] + [["direct", "indirect"], ["factual", "story", "ignore", "distractor"]]
        panels[domain] = {"paired": {"+".join(g): bootstrap_panel(banks, records, g, boot["seed"], boot["draws"]) for g in groups}}
        controls = {}
        for arm in ARMS:
            controls[arm] = {}
            for condition in ("no_image", "marker_only"):
                controls[arm][condition] = {
                    cat: float(np.mean([np.isin(r["answer_ids"], rec["digit_aliases"]).mean()
                                        for b in banks for rec in [records[b][arm]]
                                        for k, r in rec["controls"][condition].items() if k.startswith(cat + "/")]))
                    for cat in categories
                }
        panels[domain]["control_digit_emission"] = controls
    write(output, panels)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    summarize(args.folder, args.output)
