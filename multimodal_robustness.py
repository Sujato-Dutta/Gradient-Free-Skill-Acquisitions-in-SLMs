"""Evaluate translation and matched prototype controls with the frozen multimodal weights."""

import argparse
import math
from pathlib import Path

from inference import CPU_IDS, torch
from validation_data import digit_cohorts, mnist_source, reduced
from validation_tangent import remaining_digits
from visual_pilot import frequency_rows, load_digits, sample

from autonomous_vision import pack_pixels
from capacity_pilot import mnist
from geometric_vision import localized_filters
from multimodal_data import GARMENTS, fashion, garment_cohorts, retention_data
from multimodal_freeze import MANIFEST, SUCCESSFUL, freeze
from multimodal_hosts import OUT, StudyHost, read
from multimodal_study import Experiments, fit, trace
from multimodal_verify import apply_overlay
from pilot import write
from replication_core import Reconstruction, sentence_batches, text_nll
from replication_data import image_sets, reference_indices
from replication_export import changed_tensors, same_tensors
from replication_inventory import digest
from replication_study import accuracy, active_apply, pair_text
from safetensors.torch import load_file


ROOT = OUT / "robustness"
PROTOCOL = ROOT / "visual_protocol.json"
SHIFT = {"left1": (0, -1), "right1": (0, 1), "up1": (-1, 0), "down1": (1, 0),
         "left2": (0, -2), "right2": (0, 2)}
SMALL_PANEL = ("clean", "left1", "right1", "up1", "down1", "padded_clean", "padded_right1", "padded_down1")


def study_cohorts():
    previous = read(OUT / "protocol_v2.json")["fashion_test_ids"]
    extra = read(OUT / "gptbert/centered_lowering_protocol.json")["fashion_test_ids"]
    images, labels = fashion("t10k")
    excluded = torch.tensor(sum(previous, []) + extra)
    permitted = torch.ones(len(labels), dtype=torch.bool)
    permitted[excluded] = False
    rng = torch.Generator().manual_seed(26231)
    apparel_ids = []
    for label in GARMENTS:
        choices = ((labels == label) & permitted).nonzero().flatten()
        apparel_ids.append(choices[torch.randperm(len(choices), generator=rng)[:96]])
    apparel = torch.cat(apparel_ids)
    digits, targets = mnist_source()
    seen = torch.cat((mnist(40)[2], digit_cohorts()["mnist"][2], remaining_digits()["mnist_new"][2],
                      image_sets()["mnist"][2], torch.tensor(read(Path("results/validation/predicate_followup.json"))["image_ids"])))
    digit_ids = sample(targets, 24, 26233, seen)
    return {"apparel": (images[apparel], torch.arange(4).repeat_interleave(96), apparel),
            "digit": (digits[digit_ids], targets[digit_ids], digit_ids)}


def shift(images, y, x):
    y_source = slice(max(0, -y), min(8, 8 - y))
    x_source = slice(max(0, -x), min(8, 8 - x))
    result = torch.zeros_like(images)
    result[:, max(0, y):min(8, 8 + y), max(0, x):min(8, 8 + x)] = images[:, y_source, x_source]
    return result


def center(images):
    axis = torch.arange(8, dtype=images.dtype)
    mass = images.sum((1, 2)).clamp_min(1e-8)
    cy = (images.sum(dim=2) @ axis) / mass
    cx = (images.sum(dim=1) @ axis) / mass
    offsets = (3.5 - torch.stack((cy, cx), dim=1)).round().int().clamp(-3, 3)
    result = torch.empty_like(images)
    for y, x in offsets.unique(dim=0).tolist():
        selected = (offsets[:, 0] == y) & (offsets[:, 1] == x)
        result[selected] = shift(images[selected], y, x)
    return result


def transformations(data):
    base = reduced(data).reshape(-1, 8, 8)
    inner = torch.nn.functional.adaptive_avg_pool2d(data.float(), (6, 6)).squeeze(1) / 255
    padded = torch.nn.functional.pad(inner, (1, 1, 1, 1))
    result = {"clean": base} | {name: shift(base, y, x) for name, (y, x) in SHIFT.items()}
    result.update(padded_clean=padded, padded_right1=shift(padded, 0, 1), padded_down1=shift(padded, 1, 0))
    for name in ("clean", "left1", "up1", "padded_clean", "padded_right1", "padded_down1"):
        result[f"centered_{name}"] = center(result[name])
    for name in ("padded_right1", "padded_down1"):
        torch.testing.assert_close(padded.sum((1, 2)), result[name].sum((1, 2)))
    return {key: pixels.flatten(1) for key, pixels in result.items()}


def matched_banks():
    digits, truth = load_digits("optdigits.tra")
    idx = reference_indices(truth, 40)
    return {"digit": (digits[idx], truth[idx]),
            "apparel": (garment_cohorts()[0], torch.arange(4).repeat_interleave(8))}


def protocol(cohorts):
    return {"cpu_ids": CPU_IDS, "code_sha256": digest(Path(__file__)), "freeze_sha256": digest(MANIFEST),
            "models": list(SUCCESSFUL), "ids": {mode: rows[-1].tolist() for mode, rows in cohorts.items()},
            "clipped_shifts": {key: list(value) for key, value in SHIFT.items()},
            "isolated_and_installed_controls": list(SMALL_PANEL),
            "lossless_border_panel": "6x6 downsample padded to 8x8, before and after one right or down shift",
            "centered_input": "Label-free intensity-centroid shift toward 3.5,3.5 at inference, same bank and weights",
            "matched_installations": "Isolated visual overlays, shared feature-output mute, and raw-frequency replay with original slots and readout"}


def conventional(panels, labels, refs, ref_labels, strength, threshold):
    a, f = frequency_rows(23).float(), localized_filters().float()
    projector = torch.nn.functional.one_hot(ref_labels, num_classes=int(ref_labels.max()) + 1).float()
    scale = math.sqrt(128 / (1.0 + 0.65**2))

    def features(pixels):
        normalized = torch.nn.functional.normalize(pixels.float())
        raw = normalized @ a.T
        return normalized, raw, torch.cat((raw, strength * (normalized @ f.T).abs()), dim=1)

    options = ("pixel_cosine_1nn", "frequency_cosine_1nn", "geometric_cosine_1nn", "geometric_threshold_vote")
    references = [torch.nn.functional.normalize(v) for v in features(refs)]
    metrics = {option: {} for option in options}
    for key, pixels in panels.items():
        query = features(pixels)
        for i, option in enumerate(options[:3]):
            similarities = query[i] @ references[i].T
            metrics[option][key] = accuracy(ref_labels[similarities.argmax(dim=1)], labels, choices=True)
        votes = (scale * (query[2] @ references[2].T) - threshold).clamp_min(0) @ projector
        metrics[options[-1]][key] = accuracy(votes.argmax(dim=1), labels, choices=True) | {
            "no_active_vote": int((votes.amax(dim=1) == 0).sum())}
    return metrics


def pack(host_layout, mode, pixels):
    mapper = torch.tensor(host_layout["map"], dtype=torch.float64)
    coords = torch.tensor(host_layout["pixels"], dtype=torch.float64)
    marker = torch.tensor(host_layout["garment_marker" if mode == "apparel" else "digit_marker"], dtype=torch.float64)
    embedded = pack_pixels(pixels, coords, marker).double() @ mapper.T
    if host_layout["homogeneous_axis"] is not None:
        axis = torch.tensor(host_layout["homogeneous_axis"], dtype=torch.float64)
        embedded += host_layout["homogeneous_scale"] * embedded.norm(dim=-1, keepdim=True) * axis
    return (host_layout["input_scale"] * embedded).float()


def modal_metrics(host, panels, targets, layout, mode, names):
    selected = torch.tensor(layout["vocab"][mode])
    result = {}
    for name in names:
        raw = pack(layout, mode, panels[name])
        unrestricted, restricted = [], []
        for group in raw.split(48):
            logits = host.head(host.forward(inputs_embeds=group)[:, -1])
            unrestricted.append(logits.argmax(dim=1))
            restricted.append(logits[:, selected].argmax(dim=1))
        result[name] = {"greedy": accuracy(torch.cat(unrestricted), selected[targets]),
                        "choice": accuracy(torch.cat(restricted), targets, choices=True)}
    return result


def matched_frequency(host, task, calibration, current, banks):
    for i, mode in enumerate(("digit", "apparel")):
        gallery, labels = banks[mode]
        original = task.modal[mode]
        _, program = task.source.vision.programs(gallery, labels, task.source.spec | {"strength": 0.0})
        program = program | {"writes": original["writes"], "marker": original["marker"]}
        foreign = [value[5][1] for group, value in task.protect.items() if group != mode]
        native = torch.cat([calibration[5][1], *foreign])
        readout, bias, weights, multiplier = task.port.lift(5, program, native)[0]
        start = 0 if i == 0 else len(banks["digit"][1])
        selected = current[5][0][start:start + len(labels)]
        block = host.blocks[5]
        block.reads[selected] = readout.float()
        if block.entry.bias is None:
            block.updates[selected] = multiplier.float()
        else:
            block.entry.bias[selected] = bias.float()
        block.writes[:, selected] = weights.float()
    host.verify_head()


@torch.inference_mode()
def run(name, cohorts):
    folder = ROOT / name
    if (folder / "visual.json").exists():
        return
    host = StudyHost(name)
    prior = read(OUT / name / "results.json")
    layout = read(OUT / name / "layout.json")
    overlay = Path(prior["arms"]["joint"]["overlay"]["path"])
    dataset = {mode: (transformations(images), truth) for mode, (images, truth, _) in cohorts.items()}
    measured = {}

    def score(arm, modes, selection):
        measured[arm] = {mode: modal_metrics(host, *dataset[mode], layout, mode, selection) for mode in modes}

    score("native", dataset, SMALL_PANEL)
    for mode in dataset:
        host.reset()
        apply_overlay(host, Path(prior["arms"][mode]["overlay"]["path"]))
        score(f"isolated_{mode}", (mode,), SMALL_PANEL)
    host.reset()
    apply_overlay(host, overlay)
    score("joint", dataset, list(dataset["apparel"][0]))
    host.reset()
    train, held, _ = retention_data()
    calibration = trace(host, sentence_batches(host, train))
    task = Experiments(host, calibration, garment_cohorts())
    rebuild = {i: Reconstruction(host.blocks[i], row[0]) for i, row in calibration.items()}
    native, counts = text_nll(host, sentence_batches(host, held))
    choices, bindings, _, _, _, grouping = fit(host, task, "joint", calibration, rebuild)
    active_apply(rebuild, choices, bindings)
    if not same_tensors(changed_tensors(host), load_file(overlay)):
        raise ValueError(f"Could not replay identical allocated slots for {name}")
    early_geometry = choices[4][0][:len(bindings[4][grouping[4].index("visual")][0])]
    host.blocks[4].writes[:, early_geometry] = 0
    host.verify_head()
    score("shared_features_muted", dataset, SMALL_PANEL)
    lesion_text, _ = text_nll(host, sentence_batches(host, held))
    matched_frequency(host, task, calibration, choices, matched_banks())
    score("frequency_only_same_slots", dataset, SMALL_PANEL)
    frequency_text, _ = text_nll(host, sentence_batches(host, held))
    write(folder / "visual.json", {"scores": measured, "joint_sha256": digest(overlay),
          "matched_slots": {str(layer): row[0].tolist() for layer, row in choices.items()},
          "ewt_matched_controls": {"shared_features_muted": pair_text(lesion_text, native, counts),
                                   "frequency_only_same_slots": pair_text(frequency_text, native, counts)},
          "protocol_sha256": digest(PROTOCOL)})
    print(name, "translation and matched visual installations complete", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "run"))
    parser.add_argument("--model", choices=SUCCESSFUL)
    args = parser.parse_args()
    freeze()
    if torch.get_num_threads() != 2:
        raise ValueError("Run on two logical CPU cores")
    cohorts = study_cohorts()
    config = protocol(cohorts)
    if args.stage == "plan":
        if PROTOCOL.exists():
            raise FileExistsError(PROTOCOL)
        write(PROTOCOL, config)
        PROTOCOL.chmod(0o444)
        print("Frozen translation protocol", {mode: len(rows[-1]) for mode, rows in cohorts.items()}, flush=True)
        return
    if read(PROTOCOL) != config:
        raise ValueError("Frozen visual protocol changed")
    output = ROOT / "conventional.json"
    if not output.exists():
        banks = matched_banks()
        design = read(Path("results/fixed_capacity/design.json"))["feature_only_selected"]["spec"]
        scores = {mode: conventional(transformations(images), labels, *banks[mode], design["strength"], design["cutoff"])
                  for mode, (images, labels, _) in cohorts.items()}
        write(output, scores)
        print("Matched conventional classifiers complete", flush=True)
    for name in ([args.model] if args.model else SUCCESSFUL):
        run(name, cohorts)


if __name__ == "__main__":
    main()
