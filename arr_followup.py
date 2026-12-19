"""Frozen-checkpoint diagnostics and capacity comparisons for the four-SLM study."""

import argparse
from importlib.metadata import version
import json
import math
import os
import platform
import random
import time
from pathlib import Path

from inference import CPU_IDS, torch
from multimodal_data import fashion, garment_cohorts, retention_data
from multimodal_gptbert_lowering import centered_fit, new_apparel
from multimodal_hosts import MODELS, OUT, StudyHost, read
from multimodal_robustness import conventional, matched_banks
from multimodal_study import Experiments, fit, trace
from multimodal_verify import apply_overlay
from pilot import write
from replication_core import Reconstruction, sentence_batches, text_inputs, text_nll
from replication_data import image_sets, reference_indices
from replication_inventory import digest
from replication_study import active_apply, boot_accuracy, pair_text, task_metrics
from validation_data import DATA, language_cohorts, reduced
from visual_pilot import load_digits


RESULTS = OUT / "arr_followup"
ASSETS = Path("assets/replication/arr_followup")
MANIFEST = OUT / "frozen_checkpoints.json"
SEEDS = (27501, 27503, 27509, 27511, 27527)
BUDGETS = ((10, 4), (20, 8), (30, 16), (40, 32))
MARGIN_EDGES = (0., .025, .075, .15, .30, math.inf)
TASK_KEYS = {"apparel": "clean", "digit": "optdigits_writer_pool", "dot": "uniform"}
ADAM_STEPS = (48, 96)
ADAM_LR = (.001, .003)
KL_WEIGHT = 2.0
MIXED = {
    "apparel": ("Identify the garment:", " What garment is shown?"),
    "digit": ("Identify the digit:", " What digit is shown?"),
}


def spec():
    return {
        "models": list(MODELS), "cpu_ids": CPU_IDS, "training_attribution": "No gradient update to analytical edits.",
        "base_study_sha256": digest(MANIFEST),
        "bank_seeds": list(SEEDS), "budget_digits_and_garments": [list(x) for x in BUDGETS],
        "slot_fixed": {"penultimate": 80, "last_boolean": 2},
        "accuracy_cohorts": TASK_KEYS, "margin_edges": list(MARGIN_EDGES[:-1]) + ["infinity"],
        "text_margin": 1.05, "mixed_prompt_pairs": {m: list(x) for m, x in MIXED.items()},
        "mixed_examples_per_class": 12, "mixed_shuffle": "roll by 12 examples across class blocks",
        "language": {"kl_positions_per_sentence": 2, "sample_seed": 27531, "blimp_per_phenomenon": 96,
                     "piqa_pairs": 192, "extra_public_choice_items": 96},
        "gradient": {"steps": list(ADAM_STEPS), "learning_rates": list(ADAM_LR), "kl_weight": KL_WEIGHT,
                     "seed": 27533, "modality_batch": 18, "text_sentences": 2,
                     "evaluation_constraint": "paired 95% EWT PPL upper bound at most 1.05",
                     "calibration_constraint": "same 76 text sentences, apply the same bound for checkpoint selection",
                     "initializations": ["random_slots", "analytic_slots"],
                     "task_examples": "same frozen modality prototypes and 24 protected dot operands with derived labels",
                     "selection": "highest calibration task macro accuracy among eligible snapshots, otherwise lowest calibration PPL upper bound"},
    }


def freeze_protocol():
    path = RESULTS / "protocol.json"
    proposal = spec()
    if path.exists():
        recorded = read(path)
        ids = recorded.pop("cpu_ids")
        if len(ids) != 2 or len(proposal.pop("cpu_ids")) != 2 or recorded != proposal:
            raise ValueError("The follow-up protocol differs from the frozen file")
    else:
        write(path, proposal)


def execution():
    return {"python": platform.python_version(), "platform": platform.system(), "torch": torch.__version__,
            "transformers": version("transformers"), "cpu_ids": CPU_IDS,
            "intra_op": torch.get_num_threads(), "inter_op": torch.get_num_interop_threads(),
            "slurm_job": os.environ.get("SLURM_JOB_ID")}


def overlay(host, label):
    entry = read(MANIFEST)["files"][label]
    path = Path(entry["path"])
    if digest(path) != entry["sha256"]:
        raise ValueError(f"Unexpected checkpoint digest for {label}")
    apply_overlay(host, path)


def metric_summary(record):
    return {key: {k: score[k] for k in ("n", "correct")} for key, score in record.items()}


def packed_score(host, task, name, cohort):
    pixels, target = task.datasets[name][cohort]
    return task_metrics(host, pixels, target, task.vocab[name])


def primary(host, task):
    return {mode: metric_summary(packed_score(host, task, mode, cohort))
            for mode, cohort in TASK_KEYS.items()}


def get_state(name, reconstruct=True):
    host = StudyHost(name)
    train, held, _ = retention_data()
    train_batches, held_batches = sentence_batches(host, train), sentence_batches(host, held)
    calibration = trace(host, train_batches)
    if os.environ.get("WSP_ARR_PORTABLE") == "1":
        from arr_portability import build_tasks
        task = build_tasks(host, calibration)
    else:
        task = Experiments(host, calibration, garment_cohorts())
    recovery = {i: Reconstruction(host.blocks[i], values[0]) for i, values in calibration.items()} if reconstruct else {}
    return host, task, recovery, calibration, train_batches, held_batches


def slim_text(after, before, counts):
    result = pair_text(after, before, counts)
    result.pop("nll_sum_by_sentence")
    result.update(native_ppl=math.exp(float(before.sum()/counts.sum())),
                  edited_ppl=math.exp(float(after.sum()/counts.sum())), scored_tokens=int(counts.sum()))
    return result


def arithmetic(host, task):
    gen = torch.Generator().manual_seed(16309)
    uniform = torch.rand((240, 6), generator=gen, dtype=torch.float64) * 2 - 1
    corner = (.7+.3*torch.rand((120, 6), generator=gen, dtype=torch.float64)) * (
        2*torch.randint(0, 2, (120, 6), generator=gen).double()-1)
    report = {}
    for name, vectors in (("uniform", uniform), ("corner", corner)):
        margins = (vectors[:, :3]*vectors[:, 3:]).sum(dim=1).abs()
        result = packed_score(host, task, "dot", name)
        bins = []
        for low, high in zip(MARGIN_EDGES, MARGIN_EDGES[1:]):
            keep = (margins >= low) & (margins < high)
            bins.append({"low": low, "high": None if math.isinf(high) else high, "n": int(keep.sum()),
                         **{mode: int(torch.as_tensor(out["per_item"])[keep].sum()) for mode, out in result.items()}})
        report[name] = bins
    return report


def mixed_context(host, task):
    report = {}
    for mode, (prefix, suffix) in MIXED.items():
        single, labels = task.datasets[mode][TASK_KEYS[mode]]
        chosen = torch.cat([torch.where(labels == label)[0][:12] for label in labels.unique(sorted=True)])
        image, labels = single[chosen], labels[chosen]
        shuffled = image.roll(12, dims=0)

        def words(text):
            ids = torch.tensor(host.tokenizer(text, add_special_tokens=False).input_ids).unsqueeze(0)
            values = host.input(ids)
            if host.name == "gptbert":
                values = host.base.embedding.word_layer_norm(values)
            return values.expand(len(image), -1, -1)

        before, after = words(prefix), words(suffix)
        controls = {
            "raster_only": image, "prefix_then_raster": torch.cat((before, image), dim=1),
            "raster_then_suffix": torch.cat((image, after), dim=1),
            "prefix_raster_suffix": torch.cat((before, image, after), dim=1),
            "prefix_shuffled_raster_suffix": torch.cat((before, shuffled, after), dim=1),
            "prefix_suffix_text_only": torch.cat((before, after), dim=1),
            "prefix_shuffled_raster": torch.cat((before, shuffled), dim=1),
        }
        report[mode] = {name: metric_summary(task_metrics(host, x, labels, task.vocab[mode]))
                        for name, x in controls.items()}
    return report


def strong_pairs():
    pairs = {}
    original_ids = read(OUT / "protocol_v2.json")["language_ids"]
    root = Path("assets/replication")
    domains = {
        "determiner_noun_agreement_1": root, "existential_there_quantifiers_1": root,
        "wh_island": Path("assets/blimp"), "anaphor_number_agreement": Path("assets/blimp"),
    }
    rng = random.Random(27531)
    for name, folder in domains.items():
        rows = [json.loads(line) for line in (folder/f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
        seen = {int(idx) for idx in original_ids.get(name, ())}
        ids = rng.sample([i for i in range(len(rows)) if i not in seen], 96)
        pairs[name] = [(rows[i]["sentence_good"], rows[i]["sentence_bad"], str(i)) for i in ids]
    piqa = [json.loads(line) for line in (DATA/"piqa-valid.jsonl").read_text(encoding="utf-8").splitlines()]
    labels = (DATA/"piqa-valid-labels.lst").read_text().splitlines()
    seen = {int(i) for i in original_ids["piqa"]} | {int(row[-1]) for row in language_cohorts()["piqa"]}
    pairs["piqa"] = [(f"Goal: {piqa[i]['goal']}\nSolution: "+piqa[i][f"sol{int(labels[i])+1}"],
                      f"Goal: {piqa[i]['goal']}\nSolution: "+piqa[i][f"sol{2-int(labels[i])}"], str(i))
                     for i in rng.sample([j for j in range(len(piqa)) if j not in seen], 192)]
    arc = ASSETS/"arc_easy_rows.json"
    if arc.exists():
        multiple = json.loads(arc.read_text(encoding="utf-8"))["rows"][:96]
        rows = []
        for item in multiple:
            row = item["row"]
            labels, choices = row["choices"]["label"], row["choices"]["text"]
            rows.append((str(item["row_idx"]), row["question"], choices, labels.index(row["answerKey"])))
        pairs["arc_easy"] = rows
    wino = ASSETS/"winogrande_rows.json"
    if wino.exists():
        multiple = json.loads(wino.read_text(encoding="utf-8"))["rows"][:96]
        pairs["winogrande"] = [(item["row"]["sentence"].replace("_", item["row"][f"option{item['row']['answer']}"], 1),
                               item["row"]["sentence"].replace("_", item["row"][f"option{3-int(item['row']['answer'])}"], 1),
                               str(item["row_idx"])) for item in multiple]
    return pairs


def benchmark_choices(host, tasks):
    scores = {}
    for name, rows in tasks.items():
        if name == "arc_easy":
            texts = [f"Question: {question}\nAnswer: {candidate}" for _, question, choices, _ in rows for candidate in choices]
            nll, length = text_nll(host, sentence_batches(host, texts))
            values = (nll / length).split([len(row[2]) for row in rows])
            decisions = [int(score.argmin()) == row[-1] for row, score in zip(rows, values, strict=True)]
        else:
            texts = [line for good, bad, _ in rows for line in (good, bad)]
            nll, count = text_nll(host, sentence_batches(host, texts))
            effective = nll/count if name == "winogrande" else nll
            decisions = (effective[::2] < effective[1::2]).tolist()
        scores[name] = decisions
    return scores


def logp(host, batches):
    stacks = []
    for batch in batches:
        ids, _ = text_inputs(host, batch)
        hidden = host.forward(input_ids=ids)
        lengths = torch.tensor(list(map(len, batch)))
        rows = torch.arange(len(batch)).repeat_interleave(2)
        cols = torch.stack(((lengths-1)//3, (2*(lengths-1))//3), dim=1).flatten()
        stacks.append(host.head(hidden[rows, cols]).log_softmax(dim=-1))
    return stacks


def distribution_change(before, after):
    values = torch.cat([torch.sum(a.exp() * (a-b), dim=-1).clamp_min(0)
                        for a, b in zip(before, after, strict=True)])
    return {"positions": len(values), "mean_kl_nats": float(values.mean()),
            "p95_kl_nats": float(values.quantile(.95)),
            "top1_agreement": float(torch.cat([a.argmax(dim=-1) == b.argmax(dim=-1)
                                               for a, b in zip(before, after, strict=True)]).float().mean())}


def domain_text(name):
    if name == "tinystories":
        path = ASSETS/"tinystories_valid.txt"
        if path.exists():
            rows = [story.strip() for story in path.read_text(encoding="utf-8").split("<|endoftext|>") if story.strip()]
            ids = random.Random(27531).sample(range(len(rows)), min(96, len(rows)))
            return path, ids, [" ".join(rows[i].split()[:48]) for i in ids]
    elif name == "pythia":
        path = ASSETS/"pile_rows.json"
        if path.exists():
            rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
            texts = [(r["row_idx"], r["row"]["text"]) for r in rows if isinstance(r["row"].get("text"), str)
                     and len(r["row"]["text"].split()) >= 12][:96]
            if texts:
                return path, [i for i, _ in texts], [" ".join(t.split()[:48]) for _, t in texts]
    else:
        path = ASSETS/"babylm_rows.json"
        components = [ASSETS/f"{part}.dev" for part in ("switchboard","bnc_spoken","simple_wiki")]
        if not path.exists() and all(p.exists() for p in components):
            rows = []
            for component in components:
                source = component.read_text(encoding="utf-8").splitlines()
                eligible = [i for i, line in enumerate(source) if 12 <= len(line.split()) <= 140]
                chosen = random.Random(27531).sample(eligible, 32)
                rows.extend((f"{component.name}:{i}", " ".join(source[i].split()[:48])) for i in chosen)
            write(path, {"sources": {p.name: digest(p) for p in components}, "rows": rows})
        if path.exists():
            rows = read(path)["rows"]
            return path, [i for i, _ in rows], [t for _, t in rows]
    return None


@torch.inference_mode()
def diagnostics(name):
    path = RESULTS / name / "diagnostics.json"
    if path.exists():
        return
    started = time.perf_counter()
    host, task, _, _, _, held = get_state(name, reconstruct=False)
    checks = strong_pairs()
    before, counts = text_nll(host, held)
    native_log = logp(host, held)
    native_bench = benchmark_choices(host, checks)
    print(f"{name}: native language probes complete", flush=True)
    outside = domain_text(name)
    if outside:
        source, ids, sentences = outside
        sentences = sentence_batches(host, sentences)
        baseline, tokens = text_nll(host, sentences)
    digits, digit_truth, _ = image_sets()["optdigits_writer_pool"]
    x, y = matched_banks()["digit"]
    nn = conventional({"clean": digits}, digit_truth, x, y, task.source.spec["strength"], task.source.spec["cutoff"])
    result = {"original_architecture": {"width": host.width, "layers": max(host.layer_indices.values())+1,
                                         "edited_layers_zero_based": [host.layer_indices[key] for key in (4, 5)],
                                         "widths": [host.blocks[key].writes.shape[1] for key in (4, 5)]},
              "optdigits_external": {label: {k: v for k, v in result["clean"].items() if k != "per_item"}
                                     for label, result in nn.items()},
              "benchmark_ids": {k: [v[0] if k == "arc_easy" else v[-1] for v in rows] for k, rows in checks.items()},
              "arms": {}}
    arms = {"native": None, "joint": f"{name}/joint"}
    if name == "gptbert":
        arms["centered"] = "gptbert/centered_joint"
    for key, checkpoint in arms.items():
        if checkpoint:
            host.reset()
            overlay(host, checkpoint)
            nll, _ = text_nll(host, held)
            current = benchmark_choices(host, checks)
            language = {bench: {"native": sum(native_bench[bench]), "edited": sum(value), "n": len(value),
                                **boot_accuracy(value, native_bench[bench])} for bench, value in current.items()}
            retention = {"ewt": slim_text(nll, before, counts), "ewt_distribution": distribution_change(native_log, logp(host, held)),
                         "benchmark": language}
            if outside:
                extra, _ = text_nll(host, sentences)
                retention["in_domain"] = {"file": source.name, "sha256": digest(source), "ids": ids,
                                           **slim_text(extra, baseline, tokens)}
        else:
            retention = {}
        result["arms"][key] = {"primary": primary(host, task), "arithmetic_margin": arithmetic(host, task),
                               "mixed": mixed_context(host, task), "retention": retention}
        print(f"{name}: {key} diagnostics complete", flush=True)
    result["seconds"] = time.perf_counter()-started
    result["execution"] = execution()
    write(path, result)
    print(f"{name} diagnostics completed in {result['seconds']:.1f}s", flush=True)


def bind_bank(host, task, recovery, calibration, digit_bank, apparel_bank):
    old = task.modal
    try:
        replacement = {}
        for mode, (pixels, indices) in (("digit", digit_bank), ("apparel", apparel_bank)):
            _, program = task.source.vision.programs(pixels, indices, task.source.spec)
            ref = old[mode]["writes"]
            first = {int(label): j for j, label in reversed(list(enumerate(
                task.source.labels[reference_indices(task.source.labels, 40)] if mode == "digit"
                else torch.arange(4).repeat_interleave(8))))}
            program["writes"] = ref[torch.tensor([first[int(i)] for i in indices])]
            program["marker"] = old[mode]["marker"]
            replacement[mode] = program
        task.modal = replacement
        selected, compiled, calibration_report, _, _, _ = fit(host, task, "joint", calibration, recovery)
        active_apply(recovery, selected, compiled)
        return selected, calibration_report
    finally:
        task.modal = old


def banks(seed, counts):
    dig_count, app_count = counts
    rng = torch.Generator().manual_seed(seed)
    digits, target = load_digits("optdigits.tra")
    candidates = reference_indices(target, 80)
    indices = torch.cat([part[torch.randperm(len(part), generator=rng)[:dig_count//10]]
                         for digit in range(10) for part in (candidates[target[candidates] == digit],)])
    _, _, _, stored, _ = garment_cohorts()
    photos, _ = fashion("train")
    garment_ids = torch.stack([ids[torch.randperm(64, generator=rng)[:app_count*2]].reshape(-1, 8)
                               for ids in stored[:, :64]])
    rasters = reduced(photos[garment_ids.flatten()])
    prototypes = torch.nn.functional.normalize(torch.nn.functional.normalize(rasters).reshape(-1, 8, 64).mean(dim=1))
    return ((digits[indices], target[indices]), (prototypes, torch.arange(4).repeat_interleave(app_count//4)),
            {"digit_reference_ids": indices.tolist(), "garment_reference_ids": garment_ids.tolist()})


@torch.inference_mode()
def capacity(name, slots=None):
    host, task, recovery, calibration, _, held = get_state(name)
    before, counts = text_nll(host, held)
    for budget in BUDGETS:
        # The four budgets vary only prototype slots. The core circuit and allocator stay fixed.
        total = 82+sum(budget)
        if slots is not None and slots != total:
            continue
        for seed in SEEDS:
            if budget != BUDGETS[-1] and seed != SEEDS[0]:
                continue
            path = RESULTS / name / f"capacity_{total}_{seed}.json"
            if path.exists():
                continue
            host.reset()
            digit, apparel, provenance = banks(seed, budget)
            selected, gates = bind_bank(host, task, recovery, calibration, digit, apparel)
            host.verify_head()
            after, _ = text_nll(host, held)
            write(path, {"seed": seed, "slots": {str(key): len(row[0]) for key, row in selected.items()},
                         "bank_sources": provenance, "primary": primary(host, task),
                         "ewt": slim_text(after, before, counts), "gate_calibration": gates,
                         "execution": execution()})
            print(f"{name} {total} slots, bank seed {seed}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("plan", "diagnostics", "capacity", "repair"))
    cli.add_argument("--model", choices=MODELS)
    cli.add_argument("--slots", type=int, choices=[82+sum(budget) for budget in BUDGETS])
    args = cli.parse_args()
    freeze_protocol()
    if args.phase != "plan":
        if args.phase == "repair":
            from arr_train import gptbert_repair
            gptbert_repair()
        else:
            for name in ([args.model] if args.model else MODELS):
                if args.phase == "capacity":
                    capacity(name, args.slots)
                else:
                    diagnostics(name)
