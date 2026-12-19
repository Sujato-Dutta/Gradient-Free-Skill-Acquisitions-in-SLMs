"""Run the two-core feasibility experiment and save paired evidence."""

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

from inference import CPU_IDS, Experiment, torch

from agreement_data import Pair, blimp_prefix, blimp_sentence, controlled, syntaxgym
from fetch_assets import ASSETS, BLIMP, MODEL_REVISION, SYNTAXGYM
from mechanisms import calibration, edit


DEV_VERBS = (("is", "are"), ("has", "have"), ("does", "do"))
TEST_VERBS = (("was", "were"), ("looks", "look"), ("seems", "seem"), ("needs", "need"),
              ("stands", "stand"), ("waits", "wait"))
CONTROLLED = ("test_pp", "ood_rc", "ood_fronted", "ood_long", "ood_irregular")


def grouped_indices(rows):
    indices = defaultdict(list)
    for i, row in enumerate(rows):
        indices[row.group].append(i)
    return list(indices.values())


def measurements(rows, margins):
    correct = margins > 0
    groups = grouped_indices(rows)
    result = {"n": len(rows), "correct": int(correct.sum()), "ties": int((margins == 0).sum()),
              "accuracy": float(correct.float().mean()), "mean_margin": float(margins.mean()),
              "n_groups": len(groups), "all_correct_within_group": sum(bool(correct[group].all()) for group in groups) / len(groups)}
    if rows[0].subject_number >= 0:
        numbers = torch.tensor([row.subject_number for row in rows])
        distractors = torch.tensor([row.distractor_number for row in rows])
        edits = margins * (2 * numbers - 1)
        quartet = edits[torch.tensor(groups)]
        result.update(
            singular_accuracy=float(correct[numbers == 0].float().mean()),
            plural_accuracy=float(correct[numbers == 1].float().mean()),
            attractor_conflict_accuracy=float(correct[numbers != distractors].float().mean()),
            both_subjects_correct=float(correct[torch.tensor(groups)].reshape(-1, 2, 2).all(dim=1).float().mean()),
            subject_flip=float(((quartet[:, 2] + quartet[:, 3] - quartet[:, 0] - quartet[:, 1]) / 2).mean()),
            attractor_flip=float(((quartet[:, 1] + quartet[:, 3] - quartet[:, 0] - quartet[:, 2]) / 2).mean()),
        )
    return result


def paired(rows, baseline, candidate):
    outcome = (candidate > 0).float() - (baseline > 0).float()
    groups = grouped_indices(rows)
    counts = torch.tensor([len(group) for group in groups])
    totals = torch.tensor([float(outcome[group].sum()) for group in groups])
    rng = torch.Generator().manual_seed(742)
    sample = torch.randint(len(groups), (2000, len(groups)), generator=rng)
    deltas = totals[sample].sum(dim=1) / counts[sample].sum(dim=1)
    return {"accuracy_delta": float(outcome.mean()), "repaired": int((outcome > 0).sum()),
            "regressed": int((outcome < 0).sum()), "ci95": torch.quantile(deltas, torch.tensor([0.025, 0.975])).tolist()}


def weight_audit(exp, moments):
    rows = []
    config = exp.model.config
    width = config.hidden_size // config.num_attention_heads
    for i, block in enumerate(exp.model.gpt_neox.layers):
        projections = block.attention.query_key_value.weight.view(config.num_attention_heads, 3, width, -1)
        for j, slot in enumerate(projections):
            norms = slot.norm(dim=(1, 2)).tolist()
            spectra = torch.linalg.svdvals(slot).tolist()
            direction = moments[i]["number"].mean(dim=0).float()
            rows.append({"layer": i, "head": j, "qkv_frobenius": norms, "qkv_singular_values": spectra,
                         "retain_covariance_trace": float(moments[i]["cov"].trace()),
                         "mean_inflection_qkv_response_l2": (slot @ direction).norm(dim=1).tolist()})
    return rows


def verify_stock_scoring(exp, rows):
    tokens = exp.padded([row.good for row in rows] + [row.bad for row in rows])
    logits = exp.model(tokens, use_cache=False).logits.log_softmax(-1)
    expected = []
    for index, row in enumerate(rows):
        scores = []
        for j, ids in enumerate((row.good, row.bad)):
            positions = list(range(row.common, len(ids)))
            scores.append(sum(float(logits[index + j * len(rows), pos - 1, ids[pos]]) for pos in positions))
        expected.append(scores[0] - scores[1])
    result, _ = exp.score(rows)
    error = float((result - torch.tensor(expected)).abs().max())
    if error > 1e-4:
        raise AssertionError(f"Sparse scoring disagrees with the stock LM by {error}")
    return error


def retention_text(exp, count):
    path = ASSETS / "retention" / "en_ewt-ud-test.conllu"
    lines = [line[9:] for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("# text = ")]
    sample = [lines[i * len(lines) // count] for i in range(count)]
    return [(0, *ids) for ids in exp.tokenizer(sample, add_special_tokens=False).input_ids]


def retention(exp, rows):
    losses, count = 0.0, 0
    for begin in range(0, len(rows), 8):
        batch = rows[begin:begin + 8]
        tokens = exp.padded(batch)
        output = exp.forward(tokens).last_hidden_state
        active = torch.arange(tokens.shape[1] - 1)[None, :] < torch.tensor([len(row) - 1 for row in batch])[:, None]
        hidden = output[:, :-1][active]
        targets = tokens[:, 1:][active]
        for start in range(0, len(targets), 128):
            indices = slice(start, start + 128)
            logits = exp.model.embed_out(hidden[indices])
            losses += float(torch.nn.functional.cross_entropy(logits, targets[indices], reduction="sum"))
        count += len(targets)
    return {"sentence_count": len(rows), "tokens": count, "nll_per_token": losses / count, "perplexity": math.exp(losses / count)}


def candidate_set(heads):
    for layer, head in heads:
        common = {"layer": layer, "head": head}
        for rank in (4, 12):
            for branches in ((1,), (0, 1)):
                yield {**common, "family": "quotient", "rank": rank, "branches": branches}
        for lag in (-4, -2, 2, 4):
            yield {**common, "family": "phase", "lag": lag}
        for gain in (0.5, 1.5, 3.0):
            for plane in (None, 1):
                yield {**common, "family": "gate", "gain": gain, "lag": 4, "plane": plane}


def report_trace(trace):
    mean = trace.mean(dim=0)
    return {"subject": mean[..., 0].tolist(), "attractor": mean[..., 1].tolist(),
            "ratio_subject_over_attractor_log": (trace[..., 0].clamp_min(1e-12).log() -
                                                 trace[..., 1].clamp_min(1e-12).log()).mean(dim=0).tolist()}


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    partial.replace(path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Smoke test on development data only")
    parser.add_argument("--output", type=Path, default=Path("results/pilot.json"))
    args = parser.parse_args()
    started = time.perf_counter()
    exp = Experiment()
    print(f"Loaded Pythia-14M on CPUs {CPU_IDS}", flush=True)
    dev = exp.encode(controlled("development", 12 if args.quick else 48, DEV_VERBS))
    moments = calibration(exp)
    dev_base, dev_trace = exp.score(dev, trace=True)
    report = {"model_revision": MODEL_REVISION, "torch_version": torch.__version__, "cpu_ids": CPU_IDS,
              "quick": args.quick, "weight_audit": weight_audit(exp, moments),
              "dev_baseline": measurements(dev, dev_base), "dev_baseline_attention": report_trace(dev_trace),
              "assets": json.loads((ASSETS / "manifest.json").read_text(encoding="utf-8"))}
    print("Development baseline", report["dev_baseline"], flush=True)
    report["stock_scoring_max_error"] = verify_stock_scoring(exp, dev[:6])
    print("Scanning subject and attractor oracle routing in all 24 heads", flush=True)
    oracle = []
    for layer in range(exp.model.config.num_hidden_layers):
        for head in range(exp.model.config.num_attention_heads):
            subject, _ = exp.score(dev, oracle=(layer, head, "subject"))
            attractor, _ = exp.score(dev, oracle=(layer, head, "distractor"))
            oracle.append({"layer": layer, "head": head, "subject": measurements(dev, subject),
                           "attractor": measurements(dev, attractor),
                           "subject_minus_attractor_margin": float((subject - attractor).mean())})
    oracle.sort(key=lambda row: row["subject_minus_attractor_margin"], reverse=True)
    report["dev_oracle"] = oracle
    candidates = []
    heads = [(row["layer"], row["head"]) for row in oracle[:6]]
    for candidate in candidate_set(heads):
        with edit(exp, candidate, moments) as geometry:
            margins, _ = exp.score(dev)
        stats = measurements(dev, margins)
        candidates.append({"edit": candidate, "dev": stats, "geometry": geometry})
    report["development_screens"] = candidates
    winners = {family: max((row for row in candidates if row["edit"]["family"] == family), key=lambda row: (
        row["dev"]["all_correct_within_group"], row["dev"]["attractor_conflict_accuracy"], row["dev"]["mean_margin"],
    ))["edit"] for family in ("quotient", "phase", "gate")}
    write(args.output, report | {"selected": winners})
    print("Development selections", winners, flush=True)
    if args.quick:
        sample = exp.encode(blimp_sentence(BLIMP[0])[:6], sentences=True)
        report["stock_scoring_max_error_multi"] = verify_stock_scoring(exp, sample)
        write(args.output, report | {"selected": winners})
        return

    heldout_text = {name: controlled(name, 48, TEST_VERBS) for name in CONTROLLED}
    datasets = {name: exp.encode(rows) for name, rows in heldout_text.items()}
    for name in BLIMP:
        datasets[f"blimp_sentence/{name}"] = exp.encode(blimp_sentence(name), sentences=True)
        datasets[f"blimp_prefix/{name}"] = exp.encode(blimp_prefix(name))
    datasets.update({f"syntaxgym/{name}": exp.encode(syntaxgym(name)) for name in SYNTAXGYM})
    report["stock_scoring_max_error_multi"] = verify_stock_scoring(exp, datasets[f"blimp_sentence/{BLIMP[0]}"][:6])
    retain_rows = retention_text(exp, 120)
    edits = {"base": {"family": "base"}, **winners}
    quotient, phase, gate = (winners[family] for family in ("quotient", "phase", "gate"))
    edits.update(quotient_random=quotient | {"random": True}, quotient_unprotected=quotient | {"protected": False},
                 quotient_euclidean=quotient | {"euclidean": True}, phase_reversed=phase | {"lag": -phase["lag"]},
                 gate_random=gate | {"axis": "random"}, gate_constant=gate | {"axis": "constant"},
                 gate_reversed=gate | {"gain": -gate["gain"]}, gate_removed=gate | {"gain": 0})
    baseline, report["heldout"], report["selected"] = {}, {}, winners
    control_benchmarks = set(CONTROLLED) | {f"syntaxgym/{name}" for name in SYNTAXGYM} | {
        f"blimp_prefix/{name}" for name in BLIMP[:2]
    }
    for name, candidate in edits.items():
        before = time.perf_counter()
        result = {"edit": candidate, "datasets": {}}
        with edit(exp, candidate, moments) as geometry:
            result["geometry"] = geometry
            for dataset, rows in datasets.items():
                if name not in ("base", *winners) and dataset not in control_benchmarks:
                    continue
                margins, trace = exp.score(rows, trace=dataset in CONTROLLED)
                result["datasets"][dataset] = measurements(rows, margins)
                result["datasets"][dataset]["margins"] = margins.tolist()
                if trace is not None:
                    result["datasets"][dataset]["attention"] = report_trace(trace)
                if name == "base":
                    baseline[dataset] = margins
                else:
                    result["datasets"][dataset]["paired_to_base"] = paired(rows, baseline[dataset], margins)
            result["retention"] = retention(exp, retain_rows)
        report["heldout"][name] = result
        report["seconds"] = round(time.perf_counter() - started, 2)
        write(args.output, report)
        print(name, {key: round(value["accuracy"], 3) for key, value in result["datasets"].items()
                     if key in CONTROLLED or "syntaxgym" in key}, f"{time.perf_counter() - before:.1f}s", flush=True)

    report["heldout_diagnostics"] = {}
    top_head = (oracle[0]["layer"], oracle[0]["head"])
    exemplar = "The florist beside the cooks is patient. The musicians beside the librarian are excited. "
    for name, rows in heldout_text.items():
        prompted = exp.encode([Pair(exemplar + row.prefix, row.good, row.bad, row.group,
                                  subject_number=row.subject_number, distractor_number=row.distractor_number)
                               for row in rows])
        subjects, _ = exp.score(datasets[name], oracle=(*top_head, "subject"))
        attractors, _ = exp.score(datasets[name], oracle=(*top_head, "distractor"))
        demos, _ = exp.score(prompted)
        report["heldout_diagnostics"][name] = {"subject_oracle": measurements(datasets[name], subjects),
                                               "attractor_oracle": measurements(datasets[name], attractors),
                                               "two_shot_prompt": measurements(prompted, demos)}
    report["seconds"] = round(time.perf_counter() - started, 2)
    write(args.output, report)


if __name__ == "__main__":
    main()
