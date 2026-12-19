"""Match the visual transform and reconstruction controls at fixed inputs and slots."""

import json
from pathlib import Path

from inference import CPU_IDS, Experiment, torch

from capacity_data import fresh_text
from capacity_pilot import ROOT, snapshot, stats_ratio
from geometric_vision import GeometricVision, shift
from interference_data import text_splits
from pilot import write
from preservation import sentence_losses, sequence_batches, text_result
from scope_circuit import carrier_basis
from visual_pilot import load_digits


@torch.inference_mode()
def main():
    exp = Experiment()
    original = snapshot(exp)
    visual = json.loads((ROOT / "vision.json").read_text(encoding="utf-8"))
    recipe = json.loads((ROOT / "design.json").read_text(encoding="utf-8"))["feature_only_selected"]["spec"]
    basis, _ = carrier_basis(exp)
    operator = GeometricVision(exp, basis)
    train, y_train = load_digits("optdigits.tra")
    test, y_test = load_digits("optdigits.tes")
    gallery = torch.tensor(json.loads(Path("results/vision/pilot.json").read_text(encoding="utf-8"))["gallery_indices"])
    selected = torch.tensor(visual["optdigits_indices"])
    pixels, digits = test[selected], y_test[selected]
    sentences = fresh_text()[0]
    native = sentence_losses(exp, sentences)
    host = sequence_batches(exp, text_splits()["carrier"])
    output = {"cpu_ids": CPU_IDS, "arms": {}}
    for name, modify in (("no_edge_transform", {"strength": 0}), ("no_reconstruction", {"compensate": False})):
        exp.model.load_state_dict(original)
        operator.install_geometry(train[gallery], y_train[gallery], host, recipe | modify)
        clean = operator.evaluate(pixels, digits)
        moved = operator.evaluate(shift(pixels, 0, 1), digits)
        text = text_result(sentence_losses(exp, sentences), native)
        output["arms"][name] = {"clean": clean, "shifted": moved, "text": text,
                                 "full_vs_ablation": stats_ratio(visual["joint"]["clean"]["predictions"], clean["predictions"], digits),
                                 "full_shifted_vs_ablation": stats_ratio(visual["joint"]["shift"]["predictions"], moved["predictions"], digits)}
        print(name, clean["correct"], moved["correct"], text["ppl_ratio"], flush=True)
    write(ROOT / "ablation.json", output)


if __name__ == "__main__":
    main()
