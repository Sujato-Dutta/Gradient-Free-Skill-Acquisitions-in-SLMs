"""Measure and tighten final scope gating without changing its intended active function."""

import json
import random
from pathlib import Path

from inference import CPU_IDS, AutoModelForCausalLM, Experiment, torch

from capacity_data import fresh_scope, fresh_text
from capacity_pilot import ROOT, save, snapshot, stats_ratio
from capacity_repair import extra_text, training_replay
from fetch_assets import ASSETS
from geometric_vision import GeometricVision
from interference_data import scope_splits, text_splits
from packed_scope import PackedScope
from pilot import write
from preservation import sentence_losses, sequence_batches, text_result, trace
from scope_circuit import carrier_basis
from visual_pilot import load_digits, sample


def third_text_split():
    rows = [line[9:] for line in (ASSETS / "retention/en_ewt-ud-test.conllu").read_text(encoding="utf-8").splitlines()
            if line.startswith("# text = ")]
    seen = {i * len(rows) // 120 for i in range(120)}
    seen.update(random.Random(861).sample([i for i in range(len(rows)) if i not in seen], 120))
    seen.update(text_splits()["test_indices"])
    seen.update(fresh_text()[1])
    seen.update(extra_text()[1])
    new = random.Random(778956).sample([i for i in range(len(rows)) if i not in seen], 300)
    return [rows[i] for i in new], new


@torch.inference_mode()
def main():
    exp = Experiment()
    model = exp.model
    basis, _ = carrier_basis(exp)
    scope = PackedScope(exp, basis)
    video = GeometricVision(exp, basis)
    original = exp.model.embed_out.weight.clone()
    joint = json.loads((ROOT / "joint.json").read_text(encoding="utf-8"))
    source = joint["coallocated"]
    spec = json.loads((ROOT / "design.json").read_text(encoding="utf-8"))["scope_selected"]
    amplitude = spec["amplitude"]
    block_layout = source["installation"]["5"]["programs"][0]
    slots = block_layout["slots"]
    expected = block_layout["expected_marker"]
    host = sequence_batches(exp, training_replay())
    dev_sentences = text_splits()["development"][40:96]
    test_sentences, ids = third_text_split()
    dev_native = sentence_losses(exp, dev_sentences)
    confirm_native = sentence_losses(exp, test_sentences)
    old_native = (torch.tensor(joint["base_text"]["sentence_nll_sum"], dtype=torch.float64),
                  torch.tensor(joint["base_text"]["sentence_tokens"]))
    source_model = AutoModelForCausalLM.from_pretrained(source["checkpoint"], local_files_only=True,
                                                        dtype=torch.float32, attn_implementation="eager").eval()
    model.load_state_dict(source_model.state_dict())
    original_joint = snapshot(exp)
    block = model.gpt_neox.layers[5]
    entry, ln = block.mlp.dense_h_to_4h, block.post_attention_layernorm
    _, _, x = trace(exp, host, 5, read=True)
    row = scope.mode / ln.weight.double()
    mode = x @ row - ln.bias.double() @ row
    preactivation = x @ entry.weight.double()[slots].T + entry.bias.double()[slots]
    separation = expected - mode
    train, y_train = load_digits("optdigits.tra")
    ref = torch.tensor(json.loads(Path("results/vision/pilot.json").read_text(encoding="utf-8"))["gallery_indices"])
    vdev = sample(y_train, 9, 178913, torch.cat((ref, sample(y_train, 5, 252, ref))))
    scdev = scope_splits()["development"]
    def apply(change):
        model.load_state_dict(original_joint)
        entry.weight[slots] += (change[:, None] * row[None, :]).float()
        entry.bias[slots] -= (change * (expected + ln.bias.double() @ row)).float()

    reference = {"scope": scope.evaluate(scdev, amplitude)["greedy_correct"],
                 "digits": video.evaluate(train[vdev], y_train[vdev])["correct"]}
    arms, deltas = [], []
    for target in (0, 20, 120, 360, 900):
        if target == 0:
            change = torch.zeros(len(slots), dtype=torch.float64)
        elif float(separation.min()) <= 0:
            continue
        else:
            change = ((preactivation + target) / separation[:, None]).max(dim=0).values.clamp_min(0)
        apply(change)
        text = text_result(sentence_losses(exp, dev_sentences), dev_native)
        result = {"margin": target, "ppl_ratio": text["ppl_ratio"],
                  "scope": scope.evaluate(scdev, amplitude)["greedy_correct"],
                  "digits": video.evaluate(train[vdev], y_train[vdev])["correct"],
                  "changed_gate_rows": int((change > 0).sum())}
        arms.append(result)
        deltas.append(change)
        print("guard screen", result, flush=True)
    feasible = [i for i, r in enumerate(arms) if all(r[key] >= 0.95 * value for key, value in reference.items())]
    best = min(feasible, key=lambda i: arms[i]["ppl_ratio"])
    model.load_state_dict(original_joint)
    source_confirm = text_result(sentence_losses(exp, test_sentences), confirm_native)
    block.mlp.dense_4h_to_h.weight[:, slots] = 0
    disabled = text_result(sentence_losses(exp, fresh_text()[0]), old_native)
    apply(deltas[best])
    test, y_test = load_digits("optdigits.tes")
    optical = torch.tensor(joint["optdigits_indices"])
    digits = video.evaluate(test[optical], y_test[optical])
    assert torch.equal(model.embed_out.weight, original)
    result = {"cpu_ids": CPU_IDS, "selected": arms[best], "development": arms,
              "host_calibration_positive_rows": int((preactivation > 0).any(dim=1).sum()),
              "min_host_marker_gap": float(separation.min()), "confirm_text_indices": ids,
              "source_confirm": source_confirm, "factual_scope_emitter_off_text": disabled,
              "confirm": text_result(sentence_losses(exp, test_sentences), confirm_native),
              "prior_600_text": text_result(sentence_losses(exp, fresh_text()[0]), old_native),
              "digits": digits, "scope": scope.evaluate(fresh_scope(), amplitude),
              "optical_retention": stats_ratio(digits["predictions"], source["visual"]["predictions"], y_test[optical]),
              "checkpoint": save(exp, "joint_gate_audit")}
    write(ROOT / "guard.json", result)
    print("gate result", result["selected"], result["confirm"]["ppl_ratio"], result["scope"]["greedy_correct"],
          digits["correct"], "emitter off", disabled["ppl_ratio"], flush=True)


if __name__ == "__main__":
    main()
