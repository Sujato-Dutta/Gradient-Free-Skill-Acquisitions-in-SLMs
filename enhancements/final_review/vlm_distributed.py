"""One repeat of the native VLM pilot with aligned states at every image token."""

import argparse
import json
from pathlib import Path
import time

import torch

from vlm_pilot import EXPECTED_TEXT, PROMPTS, Probe, cohort, hooks, report, score


class DistributedProbe(Probe):
    def encode(self, raw, row_id, question):
        inputs, _ = super().encode(raw, row_id, question)
        positions = torch.nonzero(inputs["input_ids"][0] == self.image_token).flatten()
        grid = tuple(inputs["image_grid_thw"][0].tolist())
        if not hasattr(self, "image_grid"):
            self.image_grid = grid
        if grid != self.image_grid:
            raise ValueError("Image grids must align across all recipients and donors")
        return inputs, positions

    @torch.inference_mode()
    def forward(self, encoded, perturbation=None):
        inputs, positions = encoded
        if perturbation is not None:
            layer, flattened = perturbation
            perturbation = (layer, flattened.reshape(len(positions), -1))
        with hooks(self.layers, self.indexes, positions, perturbation) as states:
            result = self.model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float().cpu()
        return result, {layer: state.flatten() for layer, state in states.items()}


def fit_subspaces(probe, raw, labels, ids):
    states = {int(i): probe.forward(probe.encode(raw[i], i, PROMPTS["fit"][0]))[1] for i in ids}
    basis = {}
    for layer in probe.indexes:
        centroids = torch.stack([
            torch.stack([value[layer] for i, value in states.items() if labels[i] == digit]).mean(0)
            for digit in range(10)
        ]).double()
        centered = centroids - centroids.mean(0)
        # The nonzero right singular vectors follow from a 10-by-10 Gram solve.
        eigenvalues, vectors = torch.linalg.eigh(centered @ centered.T)
        kept = eigenvalues[-9:]
        if kept[0] <= 1e-10 * kept[-1]:
            raise ValueError("Distributed class contrasts have rank below nine")
        basis[layer] = ((centered.T @ vectors[:, -9:]) / kept.sqrt()).float()
    return basis


def specificity(result):
    scores = result["controls"]
    return scores["different"]["relevant_donor_follow"] - max(
        scores[key]["relevant_donor_follow"] for key in ("same", "random")
    )


def main(args):
    started = time.perf_counter()
    raw, labels, split = cohort(args.mnist)
    probe = DistributedProbe(args.checkpoint, "cuda")
    basis = fit_subspaces(probe, raw, labels, split["fit"])
    dev = score(probe, raw, labels, split["development"], basis, PROMPTS["development"], probe.indexes)
    reports = {layer: report(dev, layer, 1, EXPECTED_TEXT["development"]) for layer in probe.indexes}
    selected = max(probe.indexes, key=lambda layer: (specificity(reports[layer]), -layer))
    eligible = reports[selected]["native_relevant_correct"] >= 0.75 and specificity(reports[selected]) >= 0.20
    result = {
        "checkpoint": str(args.checkpoint), "intervention": "aligned_distributed_rank_9",
        "image_grid_thw": probe.image_grid, "prompts": PROMPTS, "seed": 41031,
        "split_ids": {key: value.tolist() for key, value in split.items()},
        "development": reports, "selected_layer": selected, "development_rows": dev, "eligible": eligible,
    }
    if eligible:
        with args.output.with_suffix(".development.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
        rows = score(probe, raw, labels, split["test"], basis, PROMPTS["test"], [selected])
        result.update(test=report(rows, selected, 2, EXPECTED_TEXT["test"]), test_rows=rows)
    result["runtime_sec"] = time.perf_counter() - started
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("mnist", type=Path)
    parser.add_argument("output", type=Path)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    main(parser.parse_args())
