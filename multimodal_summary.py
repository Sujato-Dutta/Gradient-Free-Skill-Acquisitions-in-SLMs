"""Summarize the revised study using its saved item-level evidence."""

import json
import random

from pathlib import Path


ROOT = Path("results/multimodal")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def accuracy(row, metric="greedy"):
    value = row[metric]
    return f"{value['correct']}/{value['n']}"


def interval(row):
    def percent(ratio):
        difference = ratio - 1
        return f"{difference:+.2%}" if abs(difference) >= 0.00005 else "0.00%"
    return f"{percent(row['ppl_ratio'])} [{', '.join(percent(p) for p in row['ci95'])}]"


def paired(first, second, metric):
    x = first[metric]["per_item"]
    y = second[metric]["per_item"]
    delta = [int(a) - int(b) for a, b in zip(x, y, strict=True)]
    rng = random.Random(16317)
    estimates = sorted(sum(rng.choices(delta, k=len(delta))) / len(delta) for _ in range(3000))
    return {"change": sum(delta) / len(delta), "ci95": [estimates[75], estimates[2924]]}


def token_agreement(native, current):
    return sum(a == b for prompt_a, prompt_b in zip(native, current, strict=True)
               for a, b in zip(prompt_a["ids"], prompt_b["ids"], strict=True))


def lines(inventory, results, effects):
    yield "# Active four-SLM multimodal study"
    yield ""
    yield "All text perplexity changes are relative to the same unedited host, with paired 95% sentence-bootstrap intervals."
    yield ""
    yield "| Host | Exact parameters | Greedy steps equal to full-prefix decoding | Generation interface |"
    yield "|---|---:|---:|---|"
    for name, item in inventory.items():
        interface = "Stock" if item["upstream_generate_available"] else "Uncached native-forward adapter"
        yield f"| {name} | {item['parameters']:,} | {item['generation']['steps']} | {interface} |"
    yield ""
    yield "## Non-digit vision and causal controls"
    yield ""
    yield "| Host | Arm | Clean unrestricted / forced | Translated unrestricted / forced | Shuffled unrestricted / forced | Vote muted unrestricted / forced |"
    yield "|---|---|---:|---:|---:|---:|"
    for name, model in results.items():
        native = model["native"]["task"]["apparel"]
        values = [f"{accuracy(native[k])} / {accuracy(native[k], 'choice')}" for k in ("clean", "translated", "spatial_shuffle")]
        yield f"| {name} | native | {' | '.join(values)} | — |"
        for arm in ("apparel", "joint"):
            record = model["arms"][arm]
            scores = record["tasks"]["apparel"]
            pairs = [scores[k] for k in ("clean", "translated", "spatial_shuffle")] + [record["apparel_vote_knockout"]]
            values = [f"{accuracy(s)} / {accuracy(s, 'choice')}" for s in pairs]
            yield f"| {name} | {arm} | {' | '.join(values)} |"
    yield ""
    yield "## Fixed-parameter coexistence and retention"
    yield ""
    yield "| Host | Arm | Reused slots | OptDigits unrestricted | Fashion unrestricted | Uniform dot product unrestricted | Active PPL | Matched muted PPL |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|"
    dataset = {"digit": "optdigits_writer_pool", "apparel": "clean", "dot": "uniform"}
    for name, model in results.items():
        for arm, record in model["arms"].items():
            scores = [accuracy(record["tasks"][mode][key]) if mode in record["tasks"] else "—" for mode, key in dataset.items()]
            yield (f"| {name} | {arm} | {sum(record['slots'].values())} | {' | '.join(scores)} | "
                   f"{interval(record['active'])} | {interval(record['matched_muted'])} |")
    yield ""
    yield "## Language competence beyond perplexity"
    yield ""
    yield "| Host | Determiner agreement | Existential quantifiers | PIQA | Greedy token agreement | Joint fit time |"
    yield "|---|---:|---:|---:|---:|---:|"
    for name, model in results.items():
        base, joint = model["native"], model["arms"]["joint"]
        cells = [f"{base['language'][key]['correct']} → {row['correct']}/{row['n']}" for key, row in joint["language"].items()]
        agree = token_agreement(base["generation"], joint["generation"])
        steps = sum(len(row["ids"]) for row in joint["generation"])
        yield f"| {name} | {' | '.join(cells)} | {agree}/{steps} | {joint['fit_seconds']:.3f}s |"
    yield ""
    yield "Fixed-prompt token agreement measures preservation of greedy continuations. Complete continuations, native task scores, digit transfer cohorts, and individual paired language intervals are saved with each model."
    yield ""
    yield "## Paired garment effects in the joint arm"
    yield ""
    yield "Accuracy differences are absolute percentage points. Intervals use a paired image bootstrap."
    yield ""
    yield "| Host | Metric | Improvement over native [95%] | Loss when muting garment writes [95%] |"
    yield "|---|---|---:|---:|"
    for name, metrics in effects.items():
        for metric, controls in metrics.items():
            cells = [f"{100 * row['change']:+.1f} [{', '.join(f'{100 * p:+.1f}' for p in row['ci95'])}]" for row in controls.values()]
            yield f"| {name} | {metric} | {' | '.join(cells)} |"
    tests = {name: load(ROOT / name / "gum_retention.json") for name in results
             if (ROOT / name / "gum_retention.json").exists()}
    if tests:
        yield ""
        yield "## Independent GUM text retention"
        yield ""
        yield "The archived joint overlays were scored on a separate corpus. Intervals resample documents."
        yield ""
        yield "| Host | Sentences | Documents | Text PPL change [95%] |"
        yield "|---|---:|---:|---:|"
        for name, test in tests.items():
            yield f"| {name} | {test['sentences']} | {test['documents']} | {interval(test)} |"
    lowered_path = ROOT / "gptbert" / "centered_lowering.json"
    if lowered_path.exists():
        lowered = load(lowered_path)
        labels = {"native_apparel": "Native", "original_lowering_apparel": "Initial lowering",
                  "centered_apparel": "Centered lowering", "apparel_vote_knockout": "Centered lowering with garment votes muted"}
        yield ""
        yield "## Supplemental centered GPT-BERT lowering"
        yield ""
        yield "| Condition | Fresh garment unrestricted | Fresh garment forced choice |"
        yield "|---|---:|---:|"
        for key, label in labels.items():
            yield f"| {label} | {accuracy(lowered[key])} | {accuracy(lowered[key], 'choice')} |"
        yield ""
        yield f"The centered joint overlay changes GUM perplexity by {interval(lowered['gum_ppl'])}."


def main():
    inventory = load(ROOT / "inventory.json")["models"]
    results = {name: load(ROOT / name / "results.json") for name in inventory}
    effects = {}
    for name, model in results.items():
        joint = model["arms"]["joint"]
        installed = joint["tasks"]["apparel"]["clean"]
        controls = {"native": model["native"]["task"]["apparel"]["clean"], "muted": joint["apparel_vote_knockout"]}
        effects[name] = {key: {mode: paired(installed, reference, key) for mode, reference in controls.items()}
                         for key in ("greedy", "choice")}
    (ROOT / "tables.md").write_text("\n".join(lines(inventory, results, effects)) + "\n", encoding="utf-8")
    (ROOT / "paired_garment_effects.json").write_text(json.dumps(effects, indent=2) + "\n", encoding="utf-8")
    print("Wrote multimodal summary for", ", ".join(results), flush=True)


if __name__ == "__main__":
    main()
