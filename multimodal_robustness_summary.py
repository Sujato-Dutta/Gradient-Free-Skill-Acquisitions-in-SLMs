"""Summarize paired visual comparisons and the wider frozen-weight language tests."""

import json
import random
from pathlib import Path


ROOT = Path("results/multimodal/robustness")
HOSTS = ("pythia", "tinystories", "babyllama")
TEXT_HOSTS = ("pythia", "gptbert", "tinystories", "babyllama")
CLIPPED = ("left1", "right1", "up1", "down1")
PADDED = ("padded_right1", "padded_down1")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def image_values(conditions, keys):
    groups = [conditions[key]["per_item"] for key in keys]
    return [sum(items) / len(groups) for items in zip(*groups, strict=True)]


def paired(a, b):
    differences = [x - y for x, y in zip(a, b, strict=True)]
    rng = random.Random(26241)
    resamples = sorted(sum(rng.choices(differences, k=len(a))) / len(a) for _ in range(3000))
    return {"delta": sum(differences) / len(a), "ci95": [resamples[75], resamples[2924]]}


def ac(conditions, keys):
    values = image_values(conditions, keys)
    return f"{sum(values) / len(values):.1%}"


def bound(data):
    return f"{data['ppl_ratio'] - 1:+.2%} [{', '.join(f'{x - 1:+.2%}' for x in data['ci95'])}]"


def rendered(effect):
    lower, upper = effect["ci95"]
    return f"{effect['delta'] * 100:+.1f} [{lower * 100:+.1f}, {upper * 100:+.1f}]"


def conditions(visual, mode, arm, metric):
    return {key: value[metric] for key, value in visual["scores"][arm][mode].items()}


def metric_rows(visual, external, mode):
    def row(host, method, metric, results):
        return (host, method, metric, ac(results, ("clean",)), ac(results, CLIPPED), ac(results, ("padded_clean",)),
                ac(results, PADDED))
    for name, scores in external[mode].items():
        yield row("External", name, "Choice", scores)
    for host, runs in visual.items():
        for arm in ("native", f"isolated_{mode}", "shared_features_muted", "frequency_only_same_slots", "joint"):
            for metric in ("choice", "greedy"):
                yield row(host, arm, metric, conditions(runs, mode, arm, metric))


def table_rows(rows):
    for row in rows:
        yield "| " + " | ".join(row) + " |"


def main():
    external = load(ROOT / "conventional.json")
    visual = {name: load(ROOT / name / "visual.json") for name in HOSTS}
    text = {name: load(ROOT / name / "language.json") for name in TEXT_HOSTS}
    out = ["# Frozen multimodal follow-up", "",
           "Fashion-MNIST contributes 384 images and MNIST contributes 240. The classifiers within each task use the identical reference images or averaged reference prototypes. External classifiers always choose a class. The comparable installed-model column is choice accuracy. Greedy accuracy uses the complete pretrained vocabulary.", "",
           "The lossless panel downsamples to 6×6 before padding to 8×8. Its two translated views preserve every raster value. The ordinary panel translates the 8×8 raster with zeros and can clip edge pixels.", ""]
    for mode in ("apparel", "digit"):
        out.extend([f"## {'Fashion-MNIST apparel' if mode == 'apparel' else 'MNIST transfer'}", "",
                    "| Host | Method | Metric | Clean | Clipped ±1 mean | Padded clean | Lossless +1 mean |",
                    "|---|---|---|---:|---:|---:|---:|", *table_rows(metric_rows(visual, external, mode)), ""])
    out.extend(["## Translation and centering on the frozen joint weights", "",
                "| Host | Task | Metric | Clipped horizontal ±2 | Lossless accuracy change [95%] | Lossless centered accuracy | Centering gain [95%] |",
                "|---|---|---|---:|---:|---:|---:|"])
    all_effects = {}
    for host, runs in visual.items():
        all_effects[host] = {}
        for mode in ("apparel", "digit"):
            for metric in ("choice", "greedy"):
                score = conditions(runs, mode, "joint", metric)
                shifted = image_values(score, PADDED)
                centered = tuple(f"centered_{name}" for name in PADDED)
                deltas = {"lossless_loss": paired(shifted, image_values(score, ("padded_clean",))),
                          "center_gain": paired(image_values(score, centered), shifted)}
                all_effects[host][f"{mode}/{metric}"] = deltas
                out.extend(table_rows([(host, mode, metric, ac(score, ("left2", "right2")),
                                       rendered(deltas["lossless_loss"]), ac(score, centered), rendered(deltas["center_gain"]))]))
    out.extend(["", "Intervals are paired image bootstraps in percentage points. Each image contributes both lossless views.", "",
                "## Effect of input centering on ordinary, potentially clipped apparel",
                "",
                "| Host | Metric | Clean | Centered clean | Left/up shifted | Centered left/up | Paired gain [95%] |",
                "|---|---|---:|---:|---:|---:|---:|"])
    for host, runs in visual.items():
        for metric in ("choice", "greedy"):
            score = conditions(runs, "apparel", "joint", metric)
            moved = ("left1", "up1")
            fixed = ("centered_left1", "centered_up1")
            change = paired(image_values(score, fixed), image_values(score, moved))
            all_effects[host][f"apparel/{metric}"]["center_gain_clipped"] = change
            out.extend(table_rows([(host, metric, ac(score, ("clean",)), ac(score, ("centered_clean",)),
                                   ac(score, moved), ac(score, fixed), rendered(change))]))
    out.extend(["", 
                "## Matched clean-image comparison with conventional prototypes", "",
                "| Host | Task | Choice difference vs pixel 1-NN [95%] | Choice difference vs matched threshold votes [95%] |",
                "|---|---|---:|---:|"])
    for host, runs in visual.items():
        for mode in ("apparel", "digit"):
            choice = image_values(conditions(runs, mode, "joint", "choice"), ("clean",))
            entries = {}
            for classic in ("pixel_cosine_1nn", "geometric_threshold_vote"):
                entries[classic] = paired(choice, image_values(external[mode][classic], ("clean",)))
            all_effects[host][f"{mode}/clean_matched"] = entries
            out.extend(table_rows([(host, mode, *(rendered(entry) for entry in entries.values()))]))
    overlap_path = ROOT / "digit_overlap.json"
    if overlap_path.exists():
        overlap = load(overlap_path)
        positions = {row[0] for row in overlap["overlap"]}
        out.extend(["", "## MNIST overlap sensitivity",
                    "",
                    f"The locked panel includes {len(positions)} images previously scored in an archived gate audit. The sensitivity calculation excludes those positions from the frozen joint results below.",
                    "",
                    "| Host | Clean choice on all 240 | Clean choice on 234 disjoint images | Clipped ±1 on all 240 | Clipped ±1 on 234 disjoint images |",
                    "|---|---:|---:|---:|---:|"])
        for host, runs in visual.items():
            score = conditions(runs, "digit", "joint", "choice")
            retained = {key: {"per_item": [hit for i, hit in enumerate(result["per_item"]) if i not in positions]}
                        for key, result in score.items()}
            out.extend(table_rows([(host, ac(score, ("clean",)), ac(retained, ("clean",)),
                                   ac(score, CLIPPED), ac(retained, CLIPPED))]))
    out.extend(["", "## Language cost of the same-slot installation controls", "",
                "| Host | EWT PPL after muting shared visual features | EWT PPL with a frequency-only readout |",
                "|---|---:|---:|"])
    for host, runs in visual.items():
        scores = runs["ewt_matched_controls"]
        out.extend(table_rows([(host, bound(scores["shared_features_muted"]), bound(scores["frequency_only_same_slots"]))]))
    out.extend(["", "## Broader language retention", "",
                "| Host | Overlay | WikiText-2 PPL change [95%] | LAMBADA exact 32 context tokens | LAMBADA exact 96 context tokens | Final-word PPL 96 context tokens [95%] |",
                "|---|---|---:|---:|---:|---:|"])
    for host, report in text.items():
        stories = report["lambada"]
        exact = [f"{scores['native_exact']} → {scores['edited_exact']}/{scores['examples']}" for scores in stories.values()]
        overlay = "Centered joint" if host == "gptbert" else "Joint"
        out.extend(table_rows([(host, overlay, bound(report["wikitext"]), *exact, bound(stories["96"]["last_word_ppl"]))]))
    out.extend(["", "WikiText-2 intervals resample articles. The LAMBADA intervals resample passages. The LAMBADA target uses the final published word and strict tokenizer-level greedy matching. Each window uses up to the stated number of context tokens.", ""])
    (ROOT / "tables.md").write_text("\n".join(out), encoding="utf-8")
    (ROOT / "paired_effects.json").write_text(json.dumps(all_effects, indent=2) + "\n", encoding="utf-8")
    print("Wrote follow-up tables", flush=True)


if __name__ == "__main__":
    main()
