"""Stress fixed MLP capacity without changing the selected visual mechanism."""

import json
from pathlib import Path

from inference import CPU_IDS, Experiment, torch

from autonomous_vision import Autonomous
from interference_data import text_splits
from interference_pilot import snapshot
from pilot import write
from preservation import sentence_losses, sequence_batches, text_result, trace
from scope_circuit import carrier_basis
from visual_pilot import load_digits, sample


@torch.inference_mode()
def main():
    exp = Experiment()
    original = snapshot(exp)
    template = json.loads(Path("results/interference/vision.json").read_text(encoding="utf-8"))
    previous = json.loads(Path("results/vision/pilot.json").read_text(encoding="utf-8"))
    spec = template["selected"]["spec"]
    train, y_train = load_digits("optdigits.tra")
    test, y_test = load_digits("optdigits.tes")
    gallery = torch.tensor(previous["gallery_indices"])
    vdev = sample(y_train, 5, 252, gallery)
    extra = sample(y_train, 8, 97131, torch.cat((gallery, vdev)))
    held = torch.tensor(template["fresh_vision_indices"])
    basis, _ = carrier_basis(exp)
    visual = Autonomous(exp, basis)
    visual.lexical = visual.lexical_directions()
    data = text_splits()
    hosts = sequence_batches(exp, data["carrier"])
    features, _, normalized = trace(exp, hosts, spec["layer"], read=True)
    base = (torch.tensor(template["base"]["text"]["sentence_nll_sum"], dtype=torch.float64),
            torch.tensor(template["base"]["text"]["sentence_tokens"]))
    result = {"cpu_ids": CPU_IDS, "fixed_spec": spec, "arms": {}}
    for size in (20, 40, 80, 160):
        if size < 80:
            indices = torch.cat([gallery[(y_train[gallery] == digit).nonzero(as_tuple=True)[0]][:size // 10]
                                 for digit in range(10)])
        else:
            indices = gallery if size == 80 else torch.cat((gallery, extra))
        exp.model.load_state_dict(original)
        geometry = visual.install(train[indices], y_train[indices], hosts, spec, precomputed=(features, normalized))
        evidence = visual.evaluate(test[held], y_test[held])
        text = text_result(sentence_losses(exp, data["test"]), base)
        result["arms"][str(size)] = {"geometry": geometry, "vision": evidence, "text": text,
                                    "prototype_source_indices": indices.tolist()}
        print(size, evidence["correct"], evidence["greedy_correct"], text["ppl_ratio"], flush=True)
    write(Path("results/interference/capacity.json"), result)


if __name__ == "__main__":
    main()
