"""Install a gallery-matching operation over packed raw pixels in one stock attention head."""

import argparse
import json
import math
import time
from pathlib import Path

from inference import CPU_IDS, Experiment, torch

from agreement_data import blimp_prefix
from fetch_assets import ASSETS, BLIMP, MODEL_REVISION
from pilot import write
from scope_circuit import carrier_basis, single_token
from scope_data import corpus
from scope_pilot import measure_retention


def load_digits(filename):
    path = ASSETS / "vision" / filename
    matrix = torch.tensor([[int(field) for field in row.split(",")] for row in path.read_text(encoding="ascii").splitlines()])
    if matrix.shape[1] != 65 or matrix[:, :-1].min() < 0 or matrix[:, :-1].max() > 16:
        raise ValueError(f"Unexpected OptDigits schema in {path}")
    return matrix[:, :-1].float() / 16, matrix[:, -1]


def sample(labels, each, seed, excluded=None):
    rng = torch.Generator().manual_seed(seed)
    groups = []
    for digit in range(10):
        members = torch.where(labels == digit)[0]
        if excluded is not None:
            members = members[~torch.isin(members, excluded)]
        groups.extend(members[torch.randperm(len(members), generator=rng)[:each]].tolist())
    selected = torch.tensor(groups)
    return selected[torch.randperm(len(groups), generator=rng)]


def frequency_rows(n):
    grid = torch.arange(8, dtype=torch.float64) + 0.5
    basis = torch.stack([(grid * math.pi * k / 8).cos() for k in range(8)])
    basis /= basis.norm(dim=1, keepdim=True)
    pairs = sorted(((a, b) for a in range(8) for b in range(8) if a or b), key=lambda pair: (sum(pair), max(pair), pair))
    return torch.stack([torch.outer(basis[a], basis[b]).reshape(-1) for a, b in pairs[:n]])


class Visual:
    def __init__(self, exp, quiet):
        self.exp = exp
        self.labels = quiet[:, :10]
        self.query_marker = quiet[:, 10]
        mean = torch.ones((128, 1), dtype=torch.float64) / math.sqrt(128)
        left, _, _ = torch.linalg.svd(torch.cat((mean, quiet), dim=1), full_matrices=True)
        self.pixels = left[:, 12:76]
        self.token_ids = [single_token(exp, f" {digit}") for digit in range(10)]
        network = exp.model.gpt_neox
        self.layer = len(network.layers) - 1
        block = network.layers[self.layer]
        self.qkv = block.attention.query_key_value
        self.dense = block.attention.dense
        self.norm = block.input_layernorm
        self.weight = self.qkv.weight.view(4, 3, 32, 128)
        self.bias = self.qkv.bias.view(4, 3, 32)
        importance = [(self.dense.weight[:, h * 32:(h + 1) * 32] @ self.weight[h, 2]).norm().item() for h in range(4)]
        self.head = min(range(4), key=importance.__getitem__)
        self.importance = importance
        self.rotary = len(network.rotary_emb.inv_freq) * 2
        language_map = exp.model.embed_out.weight[self.token_ids].double() * network.final_layer_norm.weight.double()
        language_map -= language_map.mean(dim=1, keepdim=True)
        # A dictionary dual, computed from the existing token rows with no image data.
        self.write_directions = torch.linalg.solve(language_map @ language_map.T, language_map).T

    def input(self, images, gallery_images, labels):
        """Pack one raw 8x8 array per residual input slot. No image feature extraction here."""
        local = torch.cat((gallery_images[None].expand(len(images), -1, -1), images[:, None]), dim=1)
        raw = local @ self.pixels.float().T
        raw[:, :-1] += torch.nn.functional.one_hot(labels, 10).float()[None] @ self.labels.float().T * 0.5
        raw[:, -1] += self.query_marker.float() * 0.75
        return raw * 48

    def affines(self, rows):
        weight = rows / self.norm.weight.double()
        return weight, -(weight @ self.norm.bias.double())

    @torch.inference_mode()
    def install(self, temperature, output_gain, remove_metric=False, preserve_native_values=False):
        h = self.head
        weight, bias = self.weight[h], self.bias[h]
        weight[:2].zero_()
        bias[:2].zero_()
        slots = slice(self.rotary, 31)
        if not remove_metric:
            filters = frequency_rows(31 - self.rotary) @ self.pixels.T
            scale = math.sqrt(temperature * math.sqrt(32) / 23)
            qk, center = self.affines(filters * scale)
            weight[:2, slots].copy_(qk)
            bias[:2, slots].copy_(center)
        bias[0, 31] = math.sqrt(32)
        row, center = self.affines(-850 * self.query_marker[None, :])
        weight[1, 31].copy_(row[0])
        bias[1, 31].copy_(center[0])
        if preserve_native_values:
            # Keep the strongest 22 modes of the native OV map in the remaining value slots.
            native_w, native_b = weight[2].clone().double(), bias[2].clone().double()
            columns = self.dense.weight[:, h * 32:(h + 1) * 32]
            u, s, vh = torch.linalg.svd(columns.double() @ torch.cat((native_w, native_b[:, None]), dim=1), full_matrices=False)
            root = s[:22].sqrt()
            retained = root[:, None] * vh[:22]
            weight[2, 10:].copy_(retained[:, :-1])
            bias[2, 10:].copy_(retained[:, -1])
            columns[:, 10:].copy_(u[:, :22] * root)
        else:
            weight[2].zero_()
            bias[2].zero_()
            self.dense.weight[:, h * 32:(h + 1) * 32].zero_()
        label_rows, label_center = self.affines(self.labels.T)
        weight[2, :10].copy_(label_rows)
        bias[2, :10].copy_(label_center)
        self.dense.weight[:, h * 32:h * 32 + 10].copy_(self.write_directions * output_gain)

    @torch.inference_mode()
    def score(self, images, truth, gallery_images, gallery_labels):
        model = self.exp.model
        predictions, open_predictions, attention_votes, query_self = [], [], [], []
        label_table = torch.nn.functional.one_hot(gallery_labels, 10).float()
        for start in range(0, len(images), 8):
            batch = self.input(images[start:start + 8], gallery_images, gallery_labels)
            state = model.gpt_neox(inputs_embeds=batch, output_attentions=True, use_cache=False)
            logits = model.embed_out(state.last_hidden_state[:, -1, :])
            predictions.extend(logits[:, self.token_ids].argmax(dim=1).tolist())
            open_predictions.extend(logits.argmax(dim=1).tolist())
            probabilities = state.attentions[self.layer][:, self.head, -1, :]
            attention_votes.extend((probabilities[:, :-1] @ label_table).argmax(dim=1).tolist())
            query_self.extend(probabilities[:, -1].tolist())
        pred = torch.tensor(predictions)
        full = torch.tensor(open_predictions)
        latent = torch.tensor(attention_votes)
        return {"correct": int((pred == truth).sum()), "open_vocab_correct": int((full == torch.tensor(self.token_ids)[truth]).sum()),
                "attention_vote_correct_diagnostic": int((latent == truth).sum()), "n": len(truth),
                "mean_query_self_attention": float(torch.tensor(query_self).mean()),
                "prediction": predictions, "open_token_prediction": open_predictions, "attention_vote": attention_votes}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-per-class", type=int, default=40)
    parser.add_argument("--output", type=Path, default=Path("results/vision/pilot.json"))
    args = parser.parse_args()
    started = time.perf_counter()
    exp = Experiment()
    quiet, _ = carrier_basis(exp)
    vision = Visual(exp, quiet)
    saved = {name: value.clone() for name, value in exp.model.state_dict().items()}
    train, train_labels = load_digits("optdigits.tra")
    test, test_labels = load_digits("optdigits.tes")
    gallery_idx = sample(train_labels, 8, 251)
    dev_idx = sample(train_labels, 5, 252, gallery_idx)
    test_idx = sample(test_labels, args.test_per_class, 253)
    reference, ref_labels = train[gallery_idx], train_labels[gallery_idx]
    held, labels = test[test_idx], test_labels[test_idx]
    result = {"model_revision": MODEL_REVISION, "cpu_ids": CPU_IDS, "layer": vision.layer, "head": vision.head,
              "head_native_ov_norms": vision.importance, "gallery_indices": gallery_idx.tolist(), "official_test_indices": test_idx.tolist(),
              "assets": json.loads((ASSETS / "vision/manifest.json").read_text(encoding="utf-8")), "development": [], "variants": {}}
    for native_values in (False, True):
        for temperature, gain in ((20, 100), (40, 200), (80, 200), (80, 600)):
            exp.model.load_state_dict(saved)
            vision.install(temperature, gain, preserve_native_values=native_values)
            report = vision.score(train[dev_idx], train_labels[dev_idx], reference, ref_labels)
            result["development"].append({"temperature": temperature, "gain": gain, "native_values": native_values,
                                           **{key: report[key] for key in ("correct", "open_vocab_correct", "n")}})
    selected = max(result["development"], key=lambda row: (row["correct"], row["open_vocab_correct"], -row["gain"]))
    result["selected"] = selected
    print("vision development", result["development"], flush=True)
    agree = exp.encode(blimp_prefix(BLIMP[0])[700:850] + blimp_prefix(BLIMP[1])[700:850])
    text = corpus(train=False)
    for kind in ("native", "installed", "no_spatial_metric"):
        exp.model.load_state_dict(saved)
        if kind != "native":
            vision.install(selected["temperature"], selected["gain"], remove_metric=kind == "no_spatial_metric",
                           preserve_native_values=selected["native_values"])
        record = {"writer_independent": vision.score(held, labels, reference, ref_labels),
                  "language_retention": measure_retention(exp, text, agree)}
        if kind == "installed":
            permutation = torch.tensor([6, 8, 3, 5, 7, 4, 0, 9, 1, 2])
            record["gallery_labels_permuted"] = vision.score(held[:100], permutation[labels[:100]], reference, permutation[ref_labels])
            record["gallery_labels_permuted"]["agrees_with_permuted_clean_prediction"] = int((
                torch.tensor(record["gallery_labels_permuted"]["prediction"]) == permutation[torch.tensor(record["writer_independent"]["prediction"][:100])]
            ).sum())
            pixel_perm = torch.randperm(64, generator=torch.Generator().manual_seed(995))
            record["query_pixels_scrambled"] = vision.score(held[:100, pixel_perm], labels[:100], reference, ref_labels)
            translated = torch.zeros_like(held[:100].reshape(-1, 8, 8))
            translated[:, :, 1:] = held[:100].reshape(-1, 8, 8)[:, :, :-1]
            record["unseen_horizontal_translation"] = vision.score(translated.flatten(1), labels[:100], reference, ref_labels)
        result["variants"][kind] = record
        write(args.output, result)
        print(kind, {key: (value["correct"], value["n"], value["open_vocab_correct"])
                     for key, value in record.items() if "correct" in value}, flush=True)
    result["seconds"] = round(time.perf_counter() - started, 2)
    write(args.output, result)


if __name__ == "__main__":
    main()
