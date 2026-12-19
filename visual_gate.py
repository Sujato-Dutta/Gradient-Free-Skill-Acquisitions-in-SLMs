"""Keep large visual readout updates behind an internal modality threshold."""

import json
import argparse
from pathlib import Path

from inference import CPU_IDS, Experiment, torch

from agreement_data import blimp_prefix
from fetch_assets import BLIMP
from pilot import retention, write
from scope_circuit import carrier_basis
from scope_data import corpus
from scope_pilot import measure_retention
from visual_pilot import Visual, load_digits, sample


class GatedVisual(Visual):
    def __init__(self, exp, quiet):
        super().__init__(exp, quiet)
        self.layer = 4
        block = exp.model.gpt_neox.layers[self.layer]
        self.qkv = block.attention.query_key_value
        self.dense = block.attention.dense
        self.norm = block.input_layernorm
        self.weight = self.qkv.weight.view(4, 3, 32, 128)
        self.bias = self.qkv.bias.view(4, 3, 32)
        self.importance = [(self.dense.weight[:, h * 32:(h + 1) * 32] @ self.weight[h, 2]).norm().item() for h in range(4)]
        self.head = min(range(4), key=self.importance.__getitem__)

    def input(self, images, gallery_images, labels):
        raw = super().input(images, gallery_images, labels)
        raw[:, -1] += 48 * 1.5 * self.query_marker.float()
        return raw

    def retrieval(self, write_scale=20):
        self.install(80, 0, preserve_native_values=True)
        self.dense.weight[:, self.head * 32:self.head * 32 + 10].copy_(self.labels * write_scale)

    def projection_measurements(self, gallery, labels, images):
        exp = self.exp
        norm = exp.model.gpt_neox.layers[5].post_attention_layernorm

        def examine(output):
            state = output.hidden_states[5]
            sigma = (state.var(dim=-1, unbiased=False) + norm.eps).sqrt()
            return (state @ self.query_marker.float()) / sigma

        tokenized = exp.tokenizer(corpus(train=True)[:96], add_special_tokens=False).input_ids
        host = []
        for i in range(0, len(tokenized), 12):
            rows = [row[:96] for row in tokenized[i:i + 12]]
            batch = exp.padded(rows)
            active = torch.arange(batch.shape[1])[None] < torch.tensor(list(map(len, rows)))[:, None]
            host.extend(examine(exp.forward(batch, output_hidden_states=True))[active].tolist())
        modality = []
        for i in range(0, len(images), 8):
            embedded = self.input(images[i:i + 8], gallery, labels)
            output = exp.model.gpt_neox(inputs_embeds=embedded, output_hidden_states=True, use_cache=False)
            modality.extend(examine(output)[:, -1].tolist())
        return max(host), min(modality)

    def lexical_directions(self):
        model = self.exp.model
        if hasattr(self, "directions"):
            return self.directions
        native_output = model.gpt_neox.final_layer_norm
        vocab = model.embed_out.weight.double()
        dictionary = vocab * native_output.weight.double()
        dictionary -= dictionary.mean(dim=1, keepdim=True)
        covariance = dictionary.T @ dictionary / len(vocab)
        covariance += covariance.trace() / 1280 * torch.eye(128, dtype=dictionary.dtype)
        directions = torch.linalg.solve(covariance, dictionary[self.token_ids].T).T
        directions /= directions.norm(dim=1, keepdim=True)
        offsets = vocab @ native_output.bias.double()
        # Improve lexical exposure using only the frozen dictionary geometry.
        for i, token in enumerate(self.token_ids):
            state = directions[i].clone() * (128 ** 0.5)
            for _ in range(50):
                logits = dictionary @ state + offsets
                target = logits[token].clone()
                logits[token] = -torch.inf
                competitor = logits.argmax()
                deficiency = float(logits[competitor] - target + 2)
                if deficiency <= 1e-4:
                    break
                delta = dictionary[token] - dictionary[competitor]
                state += deficiency * delta / delta.square().sum()
                state -= state.mean()
                state *= (128 ** 0.5) / state.norm()
            directions[i] = state / state.norm()
        self.directions = directions
        return directions

    def emit(self, threshold, gain):
        block = self.exp.model.gpt_neox.layers[5]
        norm = block.post_attention_layernorm
        directions = self.lexical_directions()
        entry, exit = block.mlp.dense_h_to_4h, block.mlp.dense_4h_to_h
        slots = torch.argsort(entry.weight.norm(dim=1) * exit.weight.norm(dim=0), stable=True)[:20]
        lane = self.labels.T - self.labels.T.mean(dim=0, keepdim=True)
        gate = 18 * self.query_marker
        sharpness = 30
        for digit in range(10):
            for branch in (0, 1):
                row = (gate + lane[digit] * (1 - branch)) / norm.weight.double()
                index = slots[2 * digit + branch]
                entry.weight[index].copy_(row * sharpness)
                entry.bias[index].copy_((-row @ norm.bias.double() - 18 * threshold) * sharpness)
                exit.weight[:, index].copy_(directions[digit] * (gain / sharpness) * (-1 if branch else 1))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small-writes", action="store_true")
    args = parser.parse_args()
    exp = Experiment()
    quiet, _ = carrier_basis(exp)
    vision = GatedVisual(exp, quiet)
    model = exp.model
    train, y_train = load_digits("optdigits.tra")
    test, y_test = load_digits("optdigits.tes")
    config = json.loads(Path("results/vision/pilot.json").read_text(encoding="utf-8"))
    reference = torch.tensor(config["gallery_indices"])
    held = torch.tensor(config["official_test_indices"])
    dev = sample(y_train, 5, 252, reference)
    gallery_images, gallery_labels = train[reference], y_train[reference]
    native = {name: weight.clone() for name, weight in model.state_dict().items()}
    agreement = exp.encode(blimp_prefix(BLIMP[0])[700:850] + blimp_prefix(BLIMP[1])[700:850])
    report = {"cpu_ids": CPU_IDS, "head": vision.head, "layer": vision.layer, "development": []}
    settings = (0.08, 0.25, 0.75) if args.small_writes else (20,)
    gains = (3000, 10000, 30000) if args.small_writes else (30, 120, 480)
    for scale in settings:
        model.load_state_dict(native)
        vision.retrieval(scale)
        high_text, low_visual = vision.projection_measurements(gallery_images, gallery_labels, train[dev])
        threshold = (high_text + low_visual) / 2 if high_text < low_visual else high_text + 0.12
        backbone = {name: weight.clone() for name, weight in model.state_dict().items()}
        for gain in gains:
            model.load_state_dict(backbone)
            vision.emit(threshold, gain)
            r = vision.score(train[dev], y_train[dev], gallery_images, gallery_labels)
            if args.small_writes:
                validation = exp.tokenizer(corpus(train=True)[120:144], add_special_tokens=False).input_ids
                validation_nll = retention(exp, [(0, *row) for row in validation])["nll_per_token"]
            else:
                validation_nll = None
            report["development"].append({"gain": gain, "write_scale": scale, "threshold": threshold,
                                          "max_calibration_text_tag": high_text, "min_development_image_tag": low_visual,
                                          "correct": r["correct"], "open_vocab_correct": r["open_vocab_correct"],
                                          "validation_text_nll": validation_nll})
    pool = report["development"]
    if args.small_writes:
        best_correct = max(row["correct"] for row in pool)
        pool = [row for row in pool if row["correct"] >= best_correct - 2]
        selected = min(pool, key=lambda row: (round(row["validation_text_nll"], 2), -row["open_vocab_correct"], -row["correct"]))
    else:
        selected = max(pool, key=lambda row: (row["correct"], row["open_vocab_correct"], -row["gain"]))
    model.load_state_dict(native)
    vision.retrieval(selected["write_scale"])
    vision.emit(selected["threshold"], selected["gain"])
    report["selected"] = selected
    report["heldout"] = vision.score(test[held], y_test[held], gallery_images, gallery_labels)
    permutation = torch.tensor([6, 8, 3, 5, 7, 4, 0, 9, 1, 2])
    report["permuted_gallery"] = vision.score(test[held[:100]], permutation[y_test[held[:100]]], gallery_images, permutation[gallery_labels])
    report["language_retention"] = measure_retention(exp, corpus(train=False), agreement)
    assert torch.equal(model.embed_out.weight, native["embed_out.weight"])
    path = Path("results/vision/small_writes.json" if args.small_writes else "results/vision/gated.json")
    write(path, report)
    print(selected, report["heldout"]["correct"], report["heldout"]["open_vocab_correct"],
          report["language_retention"], flush=True)


if __name__ == "__main__":
    main()
