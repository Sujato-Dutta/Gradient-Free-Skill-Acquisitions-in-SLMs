"""Constrained final-layer reconstruction of a frozen joint installation."""

import json
import random
from pathlib import Path

from inference import CPU_IDS, AutoModelForCausalLM, Experiment, torch

from capacity_data import fresh_scope, fresh_text
from capacity_pilot import ROOT, save, snapshot, stats_ratio
from fetch_assets import ASSETS
from geometric_vision import GeometricVision
from interference_data import scope_splits, text_splits
from packed_scope import PackedScope
from pilot import write
from preservation import compensate_residual, image_batches, sentence_losses, sequence_batches, text_result, trace
from scope_circuit import carrier_basis
from scope_data import Query
from visual_pilot import load_digits, sample


def extra_text():
    rows = [line[9:] for line in (ASSETS / "retention/en_ewt-ud-test.conllu").read_text(encoding="utf-8").splitlines()
            if line.startswith("# text = ")]
    occupied = {i * len(rows) // 120 for i in range(120)}
    occupied.update(random.Random(861).sample([i for i in range(len(rows)) if i not in occupied], 120))
    occupied.update(text_splits()["test_indices"])
    occupied.update(fresh_text()[1])
    chosen = random.Random(84065).sample([i for i in range(len(rows)) if i not in occupied], 500)
    return [rows[i] for i in chosen], chosen


def extra_scope():
    return [Query(f"On page {page}, a clerk wrote {'not ' * n}True as a separate entry.",
                  "not " * depth + ("False" if atom else "True"), (depth + atom) % 2 == 0,
                  f"correction:{page}:{depth}", depth, n, atom)
            for page in (23, 39, 52, 67, 119, 176, 308, 415) for depth in range(8) for n in (3, 4) for atom in (0, 1)]


def training_replay():
    path = ASSETS / "scope/en_ewt-ud-train.conllu"
    sentences = [line[9:] for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("# text = ")]
    used = set(text_splits()["train_indices"])
    return [sentences[i] for i in random.Random(21645).sample([i for i in range(len(sentences)) if i not in used], 440)]


@torch.inference_mode()
def main():
    exp = Experiment()
    model = exp.model
    basis, _ = carrier_basis(exp)
    video, scope = GeometricVision(exp, basis), PackedScope(exp, basis)
    reading = json.loads((ROOT / "joint.json").read_text(encoding="utf-8"))
    source = reading["coallocated"]
    spec = json.loads((ROOT / "design.json").read_text(encoding="utf-8"))
    amplitude = spec["scope_selected"]["amplitude"]
    vision, labels = load_digits("optdigits.tes")
    train, truth = load_digits("optdigits.tra")
    proto = torch.tensor(json.loads(Path("results/vision/pilot.json").read_text(encoding="utf-8"))["gallery_indices"])
    dev_img = sample(truth, 9, 178913, torch.cat((proto, sample(truth, 5, 252, proto))))
    protected = sample(truth, 13, 31014, torch.cat((proto, dev_img)))
    sets = scope_splits()
    carrier_rows = sets["carrier"]
    corpus = sequence_batches(exp, training_replay())
    test_corpus, corpus_indices = extra_text()
    dev_text = text_splits()["development"][40:96]
    dev_original = sentence_losses(exp, dev_text)
    test_original = sentence_losses(exp, test_corpus)
    previous_cohort = fresh_text()[0]
    old_original = sentence_losses(exp, previous_cohort)
    desired = trace(exp, corpus, 5)[1]
    state = AutoModelForCausalLM.from_pretrained(source["checkpoint"], local_files_only=True,
                                                 dtype=torch.float32, attn_implementation="eager").eval()
    model.load_state_dict(state.state_dict())
    initial = snapshot(exp)
    native_output = model.embed_out.weight.clone()
    block = model.gpt_neox.layers[5].mlp.dense_4h_to_h
    keep = torch.ones(block.weight.shape[1], dtype=torch.bool)
    for program in source["installation"]["5"]["programs"]:
        keep[program["slots"]] = False
    text_features, text_residual, _ = trace(exp, corpus, 5)
    modal_inputs = image_batches(scope.pack(carrier_rows, amplitude)) + image_batches(video.pack(train[protected]))
    task_features, _, _ = trace(exp, modal_inputs, 5)
    H = torch.cat((text_features[:, keep], torch.ones_like(text_features[:, :1])), dim=1)
    G = torch.cat((task_features[:, keep], torch.ones_like(task_features[:, :1])), dim=1)
    reference = {"scope": scope.evaluate(sets["development"], amplitude)["greedy_correct"],
                 "vision": video.evaluate(train[dev_img], truth[dev_img])["correct"]}
    candidates = []
    solutions = {}
    for kind, mode, pressure, share in (("raw", "exact", 1, 0.25), ("raw", "soft", 35, 1),
                                        ("angular", "exact", 1, 0.25), ("angular", "spectral", 15, 0.60)):
        X, Y = H, desired - text_residual
        if kind == "angular":
            target = desired - desired.mean(dim=1, keepdim=True)
            current = text_residual - text_residual.mean(dim=1, keepdim=True)
            ms_t = target.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-4)
            ms_c = current.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-4)
            X, Y = H / ms_c, target / ms_t - current / ms_c
        delta, diagnostics = compensate_residual(X, Y, G, mode, pressure, share)
        solutions[f"{kind}_{mode}"] = delta
        for scale in (0.4, 0.8, 1.0):
            model.load_state_dict(initial)
            block.weight[:, keep] += (delta[:, :-1] * scale).float()
            block.bias.add_((delta[:, -1] * scale).float())
            test = text_result(sentence_losses(exp, dev_text), dev_original)
            scopes = scope.evaluate(sets["development"], amplitude)["greedy_correct"]
            visual = video.evaluate(train[dev_img], truth[dev_img])["correct"]
            candidates.append({"key": f"{kind}_{mode}", "step": scale, "text_ppl_ratio": test["ppl_ratio"],
                               "scope": scopes, "vision": visual, "geometry": diagnostics})
            print(kind, mode, scale, test["ppl_ratio"], scopes, visual, flush=True)
    model.load_state_dict(initial)
    original_dev = text_result(sentence_losses(exp, dev_text), dev_original)["ppl_ratio"]
    candidates.append({"key": None, "step": 0, "text_ppl_ratio": original_dev, **reference})
    eligible = [row for row in candidates if all(row[key] >= 0.95 * reference[key] for key in reference)]
    chosen = min(eligible, key=lambda row: row["text_ppl_ratio"])
    if chosen["key"] is not None:
        delta = solutions[chosen["key"]]
        block.weight[:, keep] += (delta[:, :-1] * chosen["step"]).float()
        block.bias.add_((delta[:, -1] * chosen["step"]).float())
    assert torch.equal(model.embed_out.weight, native_output)
    ids = torch.tensor(reading["optdigits_indices"])
    measured = video.evaluate(vision[ids], labels[ids])
    result = {"cpu_ids": CPU_IDS, "extra_text_indices": corpus_indices, "development": candidates,
              "selected": chosen, "source_development": reference,
              "text_confirm": text_result(sentence_losses(exp, test_corpus), test_original),
              "text_original_600": text_result(sentence_losses(exp, previous_cohort), old_original),
              "digit": measured,
              "digit_vs_coallocated": stats_ratio(measured["predictions"], source["visual"]["predictions"], labels[ids]),
              "scope": scope.evaluate(fresh_scope(), amplitude), "scope_extra": scope.evaluate(extra_scope(), amplitude),
              "checkpoint": save(exp, "joint_final_reconstruction")}
    write(ROOT / "repair.json", result)
    print("confirmed repair", chosen, result["text_confirm"]["ppl_ratio"], result["scope"]["greedy_correct"], measured["correct"], flush=True)


if __name__ == "__main__":
    main()
