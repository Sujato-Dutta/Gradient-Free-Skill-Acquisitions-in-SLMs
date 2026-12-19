"""Prospectively test a tangent-projected, OptDigits-only visual circuit."""

import argparse
import bz2
import math
from pathlib import Path

from inference import CPU_IDS, Experiment, torch
from capacity_pilot import mnist
from capacity_repair import training_replay
from fixed_capacity import bind_joint, host_trace
from pilot import write
from preservation import sequence_batches
from scope_circuit import carrier_basis
from scope_pilot import hash_file
from validation import ROOT, paired_delta, read, training_bundle, verify_archive
from validation_data import DATA, digit_cohorts, mnist_source, reduced, verify_data
from visual_pilot import load_digits, sample


def transform(images, x=0, y=0, scale=1):
    raster = images.reshape(-1, 1, 8, 8)
    matrix = torch.tensor([[[scale, 0, x], [0, scale, y]]], dtype=raster.dtype).expand(len(images), -1, -1)
    grid = torch.nn.functional.affine_grid(matrix, raster.shape, align_corners=False)
    return torch.nn.functional.grid_sample(raster, grid, align_corners=False).flatten(1)


def projected_program(vision, gallery, truth, design):
    early, late = vision.programs(gallery, truth, design)
    strength = design["strength"]
    def features(x):
        x = torch.nn.functional.normalize(x.double(), dim=1)
        return torch.cat((x @ vision.literal.T, strength * (x @ vision.haar.T).abs()), dim=1)
    native = features(gallery)
    normal = torch.nn.functional.normalize(native, dim=1)
    differences = torch.stack([
        features(transform(gallery, x=0.16)) - features(transform(gallery, x=-0.16)),
        features(transform(gallery, y=0.16)) - features(transform(gallery, y=-0.16)),
        features(transform(gallery, scale=1.14)) - features(transform(gallery, scale=0.86)),
    ], dim=2)
    basis, _, _ = torch.linalg.svd(differences, full_matrices=False)
    revised = normal - 0.75 * (basis @ (basis.transpose(1, 2) @ normal[:, :, None])).squeeze(-1)
    read_axes = torch.cat((vision.literal @ vision.pixels.T, strength * vision.sigma / 4 * vision.edge_wires.T))
    normalization = math.sqrt(128 / (1 + 0.65 ** 2))
    offset = ((normal - revised) * native).sum(dim=1) * normalization
    return early, late | {"rows": revised @ read_axes, "thresholds": late["thresholds"] + offset}


def remaining_digits():
    previous = digit_cohorts()
    arrays, y = mnist_source()
    _, _, older = mnist(40)
    ids = sample(y, 50, 27608, torch.cat((older, previous["mnist"][2])))
    tests = {"mnist_new": (reduced(arrays[ids]), y[ids], ids)}
    rows = bz2.decompress((DATA / "usps.t.bz2").read_bytes()).decode("ascii").splitlines()
    fields = [row.split() for row in rows]
    truth = torch.tensor([int(row[0]) - 1 for row in fields])
    ids = sample(truth, 50, 811091, previous["usps"][2])
    pixels = torch.tensor([[float(part.split(":", 1)[1]) for part in fields[i][1:]] for i in ids.tolist()])
    tests["usps_new"] = reduced((pixels.reshape(-1, 1, 16, 16) + 1) * 127.5), truth[ids], ids
    return tests


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "run"))
    args = parser.parse_args()
    verify_archive()
    verify_data()
    tests = remaining_digits()
    forecast = ROOT / "tangent_forecast.json"
    setup = {"validation_code_sha256": hash_file(Path(__file__)), "cpu_ids": CPU_IDS,
             "holdout": {name: ids.tolist() for name, (_, _, ids) in tests.items()},
             "hypothesis": "Suppress nuisance tangent components with the original template count; compare positive paired accuracy gains",
             "basis": "Central differences with horizontal/vertical shift 0.16 and zoom 0.14",
             "projection_fraction": 0.75, "reference": "original OptDigits gallery; identical slot indices and reconstruction",
             "status": "follow-up frozen after first vision extension, before inference on these disjoint examples"}
    if args.stage == "plan":
        if forecast.exists():
            raise FileExistsError("Refusing to overwrite the tangent forecast")
        write(forecast, setup)
        print("Frozen tangent forecast", hash_file(forecast), flush=True)
        return
    if read(forecast) != setup:
        raise ValueError("Tangent protocol changed")
    exp = Experiment()
    native = {name: value.clone() for name, value in exp.model.state_dict().items()}
    basis, _ = carrier_basis(exp)
    _, vision, _, spec, bundles = training_bundle(exp, basis)
    host = sequence_batches(exp, training_replay())
    activation = {layer: host_trace(exp, host, layer)[0] for layer in (4, 5)}
    indices = read(ROOT / "forecast.json")["arms"]["vision"]["joint"]["layers"]
    images, labels = load_digits("optdigits.tra")
    bank = torch.tensor(read(Path("results/vision/pilot.json"))["gallery_indices"])
    programs = dict(zip((4, 5), projected_program(vision, images[bank], labels[bank], spec), strict=True))
    results = {}
    for mode in ("original", "tangent"):
        exp.model.load_state_dict(native)
        for layer in (4, 5):
            control = bundles["vision"][layer][0]
            candidate = [programs[layer] | {"also_protect": control["also_protect"]}] if mode == "tangent" else [control]
            bind_joint(exp, layer, candidate, host, host_activity=activation[layer], planned_slots=indices[str(layer)]["indices"])
        results[mode] = {}
        for name, (pixels, truth, _) in tests.items():
            scored = vision.evaluate(pixels, truth)
            results[mode][name] = (torch.tensor(scored["predictions"]) == truth).tolist()
    tests = {name: {"n": len(results["original"][name]), "original_correct": sum(results["original"][name]),
                    "tangent_correct": sum(results["tangent"][name]),
                    "paired": paired_delta(results["tangent"][name], results["original"][name])} for name in tests}
    write(ROOT / "tangent_followup.json", {"forecast": hash_file(forecast), "comparisons": tests, "correct_by_arm": results})
    print("OptDigits-only tangent arm", tests, flush=True)


if __name__ == "__main__":
    main()
