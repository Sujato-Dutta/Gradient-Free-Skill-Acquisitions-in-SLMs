"""Evaluate two preregistered gradient-free relay alternatives without external answers."""

import argparse
from contextlib import contextmanager
import hashlib

from arr_followup import execution, get_state, overlay, primary, reference_indices
from inference import torch
from multimodal_retention import cohort as gum_documents, document_ratio
from replication_core import sentence_batches, text_nll
from replication_inventory import digest
from replication_study import pair_text

from data import COHORT, FAMILIES, HERE, PROTOCOL, case_grid, images, input_groups, read, write_once
from installer import (attention_modules, build_writers, collect, compile_reader, free_slots,
                       head_choice, install_relay, private_axes, text_entries)


@contextmanager
def mute(tensor, indices):
    restore = tensor[:, indices].clone()
    tensor[:, indices] = 0
    try:
        yield
    finally:
        tensor[:, indices] = restore


def predict(host, task, rows, packed):
    answer_tokens = [task.vocab["digit"] if row["kind"] == 0 else task.vocab["dot"] for row in rows]
    labels = torch.tensor([tokens[row["target"]] for row, tokens in zip(rows, answer_tokens, strict=True)])
    top = torch.empty_like(labels)
    forced = torch.empty_like(labels)
    for indices, args in input_groups(host, rows, packed):
        logits = host.head(host.forward(**args)[:, -1])
        choices = torch.tensor([answer_tokens[i] for i in indices.tolist()])
        top[indices] = logits.argmax(1)
        forced[indices] = choices[torch.arange(len(choices)), logits.gather(1, choices).argmax(1)]
    return {"greedy": (top == labels).tolist(), "forced": (forced == labels).tolist(), "tokens": top.tolist()}


def family(row):
    return FAMILIES[0 if row["kind"] == 0 else 1 if row["kind"] in (1, 2) else 2]


def scores(rows, prediction):
    result = {}
    for name in (*FAMILIES, "all"):
        indices = [i for i, row in enumerate(rows) if family(row) == name or name == "all"]
        result[name] = {"n": len(indices), **{kind: sum(prediction[kind][i] for i in indices)
                                            for kind in ("greedy", "forced")}}
    return result


def difference(rows, prediction, baseline, name, rng_seed):
    indices = [i for i, row in enumerate(rows) if family(row) == name]
    owners = torch.tensor([rows[i]["image"] for i in indices])
    n = int(owners.max())+1
    diff = torch.tensor([int(prediction["greedy"][i])-int(baseline["greedy"][i]) for i in indices], dtype=torch.float64)
    group_sum = torch.zeros(n, dtype=torch.float64).index_add_(0, owners, diff)
    sizes = torch.bincount(owners, minlength=n)
    resampled = torch.randint(n, (3000, n), generator=torch.Generator().manual_seed(rng_seed))
    draws = group_sum[resampled].sum(1)/sizes[resampled].sum(1)
    return {"delta": float(diff.mean()), "ci95": torch.quantile(draws, torch.tensor([.025, .975], dtype=draws.dtype)).tolist()}


def counterfactual(rows, pred):
    answers = {(row["image"], row["kind"], row["threshold"]): good
               for row, good in zip(rows, pred["greedy"], strict=True)}
    pairs = {"parity": [], "comparison": []}
    for row in rows:
        image, op, k = row["image"], row["kind"], row["threshold"]
        if op == 1:
            pairs["parity"].append(answers[image, 1, None] and answers[image, 2, None])
        elif op == 3 and row["digit"] != k:
            pairs["comparison"].append(answers[image, 3, k] and answers[image, 4, k])
    return {name: {"correct": sum(vals), "n": len(vals)} for name, vals in pairs.items()}


def retention_metrics(host, held, before, counts, gum, gum_before, gum_counts, docs):
    after, _ = text_nll(host, held)
    native = pair_text(after, before, counts)
    native.pop("nll_sum_by_sentence")
    gum_after, _ = text_nll(host, gum)
    return {"ewt": native, "gum": document_ratio(gum_before, gum_after, gum_counts, docs)}


def adjudicate(result, frozen):
    point = result["task_scores"]["installed"]
    checks = {
        "absolute": all(point[k]["greedy"]/point[k]["n"] >= .65 for k in FAMILIES),
        "control_gap": all(value["ci95"][0] > .10 for stats in result["intervals"].values()
                           for arm, value in stats.items() if arm in ("frozen", "shuffled", "text_only")),
        "counterfactual": all(v["correct"]/v["n"] >= .5 for v in result["counterfactual"].values()),
        "causal": all(result["intervals"][name][arm]["delta"] >= .15
                      for arm, kinds in (("relay_muted", ("identity", "comparison")),
                                         ("digits_muted", ("identity", "comparison")),
                                         ("operator_muted", ("parity", "comparison"))) for name in kinds),
        "original_tasks": all(result["original_tasks"][k]["greedy"]["correct"] >= .95*v["greedy"]["correct"]
                              for k, v in frozen.items()),
        "perplexity": all(r["ci95"][1] <= 1.05 for r in result["text_retention"].values()),
    }
    return {"passed": all(checks.values()), "checks": checks}


@torch.inference_mode()
def run(name):
    host, task, native_slots, _, calibration, held = get_state(name)
    header = {"execution": execution(), "identity": host.identity, "protocol_sha256": digest(PROTOCOL),
              "cohort_sha256": digest(COHORT), "variants": {}}
    old_reads = {i: host.blocks[i].reads.clone() for i in (4, 5)}
    native, counts = text_nll(host, held)
    documents = gum_documents()
    gum = sentence_batches(host, sum(documents.values(), []))
    native_gum, gum_counts = text_nll(host, gum)
    overlay(host, f"{name}/joint")
    host.verify_head()
    occupied = {i: native_slots[i].order[:n] for i, n in ((4, 80), (5, 74))}
    for i in occupied:
        affected = (host.blocks[i].reads != old_reads[i]).any(dim=1).nonzero().flatten()
        if set(affected.tolist()) != set(occupied[i].tolist()):
            raise ValueError(f"Frozen slot replay differs at layer {i}")
    frozen = primary(host, task)
    slots = occupied[5][-2:]
    emitter = torch.nn.functional.normalize(host.blocks[5].writes[:, slots].double().T)

    dev_pixels, dev_labels = images("development")
    dev_pack = task.pack_visual(dev_pixels, task.digit_marker)
    dev_rows = case_grid(dev_labels, "development")
    test_pixels, test_labels = images("heldout")
    test_pack = task.pack_visual(test_pixels, task.digit_marker)
    test_rows = case_grid(test_labels, "heldout")
    lexical_rows = case_grid(test_labels, "lexical")
    permutation = read(COHORT)["shuffled_class_blocks"]
    reordered = test_pack[torch.cat([torch.arange(12*c, 12*(c+1)) for c in permutation])]
    frozen_predictions = predict(host, task, test_rows, test_pack)
    header["frozen_primary"] = frozen
    header["frozen_raster_only"] = {
        "n": len(test_labels),
        "correct": int((host.head(host.forward(inputs_embeds=test_pack)[:, -1]).argmax(1)
                        == torch.tensor(task.vocab["digit"])[test_labels]).sum())}

    norm, attn = attention_modules(host)
    text = text_entries(host, calibration)
    clean = collect(host, attn[2], text[0], text[1])
    source, destination = private_axes(clean, task.port, norm)
    head, head_id, energies = head_choice(host, attn, text)
    original_qk = [projection.weight[head].clone() for projection in attn[:2]]
    recovery, plan = free_slots(host, 5, text, occupied[5], 54)
    refs = reference_indices(task.source.labels, 40)
    selected, gate = build_writers(host, task, task.source.training[refs], task.source.labels[refs], text,
                                    source, occupied[4], dev_pack)
    relay_scale = install_relay(attn, norm, head, source, destination, clean, uniform=True)
    lowering = compile_reader(host, task, text, destination, dev_rows, dev_pack, plan, recovery, emitter)
    header["realization"] = {"attention_head": head_id, "head_clean_output_energies": energies,
                             "relay_scales": relay_scale.tolist(), "extra_slots": [selected.tolist(), plan[0].tolist()],
                             "visual_gate": gate, "compiled_reader": lowering}
    print(name, "two MLP stages and relay installed; beginning frozen evaluation", flush=True)

    for arm in ("uniform", "native_qk"):
        if arm == "native_qk":
            for projection, original in zip(attn[:2], original_qk, strict=True):
                projection.weight[head] = original
        host.verify_head()
        fingerprint = hashlib.sha256()
        for tensor in (*host.blocks[4].mlp.state_dict().values(), *host.blocks[5].mlp.state_dict().values(),
                       *(projection.weight for projection in attn)):
            fingerprint.update(tensor.contiguous().numpy().tobytes())
        predictions = {"frozen": frozen_predictions, "installed": predict(host, task, test_rows, test_pack),
                       "shuffled": predict(host, task, test_rows, reordered),
                       "text_only": predict(host, task, test_rows, None)}
        for label, weights, indices in (
                ("relay_muted", attn[-1].weight, head),
                ("digits_muted", host.blocks[4].writes, selected[:40]),
                ("operator_muted", host.blocks[4].writes, selected[40:]),
                ("comparison_sign_muted", host.blocks[5].writes, plan[0][10:]),
                ("legacy_arithmetic_muted", host.blocks[5].writes, slots)):
            with mute(weights, indices):
                predictions[label] = predict(host, task, test_rows, test_pack)
        lexical = predict(host, task, lexical_rows, test_pack)
        boot = read(PROTOCOL)["seeds"]["bootstrap"]
        summary = {"weight_fingerprint": fingerprint.hexdigest(), "task_scores": {key: scores(test_rows, value)
                  for key, value in predictions.items()}, "counterfactual": counterfactual(test_rows, predictions["installed"]),
                   "lexical_transfer": scores(lexical_rows, lexical),
                   "intervals": {kind: {key: difference(test_rows, predictions["installed"], value, kind, boot)
                                       for key, value in predictions.items() if key != "installed"} for kind in FAMILIES},
                   "original_tasks": primary(host, task),
                   "text_retention": retention_metrics(host, held, native, counts, gum, native_gum, gum_counts, documents),
                   "predictions": predictions}
        summary["decision"] = adjudicate(summary, frozen)
        header["variants"][arm] = summary
        print(name, arm, summary["task_scores"]["installed"], summary["text_retention"], summary["decision"], flush=True)
    write_once(HERE / f"{name}_results.json", header)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", choices=("babyllama", "tinystories"))
    run(parser.parse_args().host)
