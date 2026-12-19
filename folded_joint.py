"""Check whether algebraic scope folding frees capacity in the joint checkpoint."""

import argparse
import json
from pathlib import Path

from inference import CPU_IDS, Experiment, torch

from capacity_data import fresh_scope, fresh_text
from capacity_pilot import ROOT, save, snapshot, stats_ratio
from capacity_repair import extra_scope, extra_text, training_replay
from capacity_guard import third_text_split
from fixed_capacity import bind_joint
from geometric_vision import GeometricVision
from interference_data import scope_splits, text_splits
from packed_scope import PackedScope
from pilot import write
from preservation import image_batches, sentence_losses, sequence_batches, text_result
from scope_circuit import carrier_basis
from visual_pilot import load_digits, sample


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wide-calibration", action="store_true")
    args = parser.parse_args()
    exp = Experiment()
    model = exp.model
    basis, _ = carrier_basis(exp)
    base = snapshot(exp)
    scope, video = PackedScope(exp, basis), GeometricVision(exp, basis)
    refs = json.loads((ROOT / "joint.json").read_text(encoding="utf-8"))
    design = json.loads((ROOT / "design.json").read_text(encoding="utf-8"))
    train, labels = load_digits("optdigits.tra")
    images, truth = load_digits("optdigits.tes")
    prototypes = torch.tensor(json.loads(Path("results/vision/pilot.json").read_text(encoding="utf-8"))["gallery_indices"])
    dev_idx = sample(labels, 9, 178913, torch.cat((prototypes, sample(labels, 5, 252, prototypes))))
    protected_idx = sample(labels, 8, 24812, torch.cat((prototypes, dev_idx)))
    sets = scope_splits()
    calibration = text_splits()
    host_text = training_replay() if args.wide_calibration else calibration["carrier"]
    host = sequence_batches(exp, host_text)
    dev_text = calibration["development"][:40]
    native_dev = sentence_losses(exp, dev_text)
    heldout, text_ids = fresh_text()
    extra, extra_ids = extra_text()
    base_heldout = sentence_losses(exp, heldout)
    base_extra = sentence_losses(exp, extra)
    if args.wide_calibration:
        third, third_ids = third_text_split()
        base_third = sentence_losses(exp, third)
    visual_spec = design["feature_only_selected"]["spec"]
    visual_programs = dict(zip((4, 5), video.programs(train[prototypes], labels[prototypes], visual_spec), strict=True))
    protected_visual = image_batches(video.pack(train[protected_idx]))
    metrics = []

    def install(amplitude, first, fold, last):
        model.load_state_dict(base)
        programs = scope.folded_programs(first, fold, last)
        protected_scope = image_batches(scope.pack(sets["carrier"], amplitude))
        install_results = {}
        for layer, program in programs.items():
            bundle = [program | {"also_protect": protected_visual}]
            if layer in visual_programs:
                bundle.append(visual_programs[layer] | {"also_protect": protected_scope})
            install_results[str(layer)] = bind_joint(exp, layer, bundle, host)
        return install_results

    if args.wide_calibration:
        frozen = json.loads((ROOT / "folded.json").read_text(encoding="utf-8"))["selected"]["params"]
        configurations = (frozen,)
    else:
        configurations = ((4096, 3, 440, 350000), (4096, 3, 700, 350000),
                          (8192, 4.5, 850, 700000), (8192, 6, 650, 700000))
    for amplitude, first, fold, last in configurations:
        geometry = install(amplitude, first, fold, last)
        text = text_result(sentence_losses(exp, dev_text), native_dev)
        ending = scope.evaluate(sets["development"], amplitude)
        pixels = video.evaluate(train[dev_idx], labels[dev_idx])
        metrics.append({"params": [amplitude, first, fold, last], "text_ratio": text["ppl_ratio"],
                        "scope": ending["greedy_correct"], "visual": pixels["correct"], "geometry": geometry})
        print("fold screen", amplitude, first, fold, text["ppl_ratio"], ending["greedy_correct"], pixels["correct"], flush=True)
    winner = max(metrics, key=lambda row: (row["scope"] >= 46 and row["text_ratio"] <= 1.05, row["scope"],
                                           row["visual"], -row["text_ratio"]))
    install(*winner["params"])
    amplitude = winner["params"][0]
    ids = torch.tensor(refs["optdigits_indices"])
    vis = video.evaluate(images[ids], truth[ids])
    measured_host = sentence_losses(exp, heldout)
    measured_extra = sentence_losses(exp, extra)
    output = {"cpu_ids": CPU_IDS, "development": metrics, "selected": winner, "text_indices": text_ids,
              "calibration_sentences": len(host_text), "extra_text_indices": extra_ids,
              "text": text_result(measured_host, base_heldout), "extra_text": text_result(measured_extra, base_extra),
              "scope": scope.evaluate(fresh_scope(), amplitude),
              "extra_scope": scope.evaluate(extra_scope(), amplitude), "visual": vis,
              "visual_vs_joint": stats_ratio(vis["predictions"], refs["coallocated"]["visual"]["predictions"], truth[ids]),
              "checkpoint": save(exp, "joint_folded_wide" if args.wide_calibration else "joint_folded")}
    if args.wide_calibration:
        measured_third = sentence_losses(exp, third)
        output["third_text_indices"] = third_ids
        output["third_text"] = text_result(measured_third, base_third)
        combined_host = tuple(torch.cat(group) for group in zip(measured_host, measured_extra, measured_third, strict=True))
        combined_base = tuple(torch.cat(group) for group in zip(base_heldout, base_extra, base_third, strict=True))
        output["pooled_text"] = text_result(combined_host, combined_base)
    from capacity_audit import write_layouts

    write_layouts(output["checkpoint"], video, scope, amplitude)
    write(ROOT / ("folded_wide.json" if args.wide_calibration else "folded.json"), output)
    print("folded", output["scope"]["greedy_correct"], vis["correct"], output["text"]["ppl_ratio"], output["extra_text"]["ppl_ratio"], flush=True)


if __name__ == "__main__":
    main()
