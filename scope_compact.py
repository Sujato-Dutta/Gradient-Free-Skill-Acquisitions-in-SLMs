"""A seven-coordinate variant with register reuse and a fixed lexical output interface."""

import argparse
import json
from pathlib import Path

from inference import CPU_IDS, AutoModelForCausalLM, Experiment, torch

from agreement_data import blimp_prefix
from fetch_assets import BLIMP
from pilot import write
from scope_circuit import (COUNT, END, EVENT, FIRST, LENGTH, RESULT, SECOND, START,
                           WITNESS, Circuit, carrier_basis, single_token)
from scope_data import benchmark, corpus, generated
from scope_pilot import Scorer, measure_retention, summarize


class Compact(Circuit):
    live = (START, END, EVENT, WITNESS, FIRST, SECOND, RESULT)

    def __init__(self, exp, basis):
        super().__init__(exp, basis)
        self.projector = self.projection(self.live)
        self.coords[COUNT].copy_(self.coords[EVENT])
        self.coords[LENGTH].copy_(self.coords[WITNESS])

    def projection(self, live):
        selection = self.u[:, list(live)]
        return torch.eye(self.width, dtype=self.u.dtype) - selection @ selection.T

    def packed_isolation(self, guard_reads, stage_liveness):
        embeddings = self.network.embed_in.weight
        packed = embeddings.double() @ self.projector
        tags = {self.ids[key]: slot for key, slot in (("start", START), ("end", END), ("witness", WITNESS))}
        tags.update({single_token(self.exp, text): EVENT for text in (" not", " False", " false")})
        for token, slot in tags.items():
            raw = packed[token]
            sigma = torch.sqrt((raw.var(unbiased=False) + self.network.layers[0].input_layernorm.eps) / (1 - 1 / self.width))
            packed[token] += self.u[:, slot] * sigma
        embeddings.copy_(packed)
        liveness = (self.live, (START, END, FIRST, SECOND, RESULT), (END, FIRST, SECOND, RESULT),
                    (END, RESULT), (END, RESULT), ())
        for i, block in enumerate(self.network.layers):
            if guard_reads:
                active = self.live if i == 0 or not stage_liveness else liveness[i - 1]
                for linear, norm in ((block.attention.query_key_value, block.input_layernorm),
                                     (block.mlp.dense_h_to_4h, block.post_attention_layernorm)):
                    selected = self.u[:, list(active)]
                    weights = linear.weight.double()
                    gamma = norm.weight.double()
                    delta = ((weights * gamma) @ selected) @ (selected.T / gamma)
                    linear.weight.copy_(weights - delta)
                    linear.bias.add_(delta @ norm.bias.double())
            rotated = self.projection(liveness[i]) if stage_liveness else self.projector
            for linear in (block.attention.dense, block.mlp.dense_4h_to_h):
                linear.weight.copy_(rotated @ linear.weight.double())
                linear.bias.copy_(rotated @ linear.bias.double())

    def lexical_directions(self):
        norm = self.network.final_layer_norm
        vocab = self.model.embed_out.weight.double()
        dictionary = (vocab * norm.weight.double()) @ self.projector
        dictionary -= dictionary.mean(dim=1, keepdim=True)
        affine = vocab @ norm.bias.double()
        covariance = dictionary.T @ dictionary / len(vocab)
        mean = dictionary.mean(dim=0)
        directions = []
        diagnostic = []
        for token in (self.ids["true"], self.ids["false"]):
            row = dictionary[token] - mean
            candidates = [row, dictionary[token]]
            for shrink in (0.01, 0.1, 1.0):
                metric = covariance + shrink * covariance.trace() / self.width * torch.eye(self.width, dtype=self.u.dtype)
                candidates.append(torch.linalg.solve(metric, row))
            candidates = [self.projector @ vector for vector in candidates]
            candidates = [vector - vector.mean() for vector in candidates]
            normed = [vector / vector.norm() for vector in candidates]
            margins = []
            for direction in normed:
                logits = dictionary @ (direction * self.width ** 0.5) + affine
                reference = logits[token].clone()
                logits[token] = -torch.inf
                margins.append(float(reference - logits.max()))
            best = max(range(len(margins)), key=margins.__getitem__)
            directions.append(normed[best])
            diagnostic.append({"token": token, "selected_direction": best, "asymptotic_target_margins": margins})
        return directions, diagnostic

    def emit_lexical(self, gain):
        directions, diagnostic = self.lexical_directions()
        block = self.network.layers[5]
        entry, exit = block.mlp.dense_h_to_4h, block.mlp.dense_4h_to_h
        importance = entry.weight.norm(dim=1) * exit.weight.norm(dim=0)
        slots = torch.argsort(importance, stable=True)[:4]
        marker, state = 40 * self.coords[END], self.coords[RESULT]
        sharpness = 3500
        features = (state, state - marker, -state, -state - marker)
        for i, (slot, feature) in enumerate(zip(slots, features, strict=True)):
            row, offset = self.reader(block.post_attention_layernorm, feature * sharpness)
            entry.weight[slot].copy_(row)
            entry.bias[slot].copy_(offset)
            exit.weight[:, slot].copy_(directions[i // 2] * (gain / sharpness) * (-1 if i % 2 else 1))
        self.slots["mlp_5"] = slots.tolist()
        self.slots["lexical_interface"] = diagnostic

    @torch.inference_mode()
    def install_compact(self, gain, variant):
        self.packed_isolation(guard_reads=variant == "guarded", stage_liveness=variant != "whole_lifetime")
        self.head(0, (EVENT, WITNESS), (EVENT, WITNESS))
        self.spline(1, COUNT, LENGTH, FIRST, gain=0.6, sharpness=1800)
        self.head(2, (FIRST,), (SECOND,), is_selector=True)
        self.odd_product()
        if gain > 0:
            self.emit_lexical(gain)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/scope/compact.json"))
    parser.add_argument("--export-only", type=Path, help="Export and verify the previously measured compact variant")
    args = parser.parse_args()
    exp = Experiment()
    scorer = Scorer(exp)
    basis, _ = carrier_basis(exp)
    original = {name: value.clone() for name, value in exp.model.state_dict().items()}
    data = generated()
    dev = data.pop("dev")
    data.update(benchmark())
    if args.export_only:
        result = json.loads(args.output.read_text(encoding="utf-8"))
        gain = result["variants"]["unguarded"]["selected_gain"]
        Compact(exp, basis).install_compact(gain, "unguarded")
        location = args.export_only
        if location.exists():
            raise FileExistsError(location)
        exp.model.save_pretrained(location)
        exp.tokenizer.save_pretrained(location)
        reloaded = AutoModelForCausalLM.from_pretrained(location, local_files_only=True, dtype=torch.float32,
                                                       attn_implementation="eager").eval()
        checks = []
        rows = [next(row for row in data["new_depths"] if row.truth == sign) for sign in (False, True)]
        for row in rows:
            tokens = exp.tokenizer(row.text(), add_special_tokens=False, return_tensors="pt")
            direct = exp.model(**tokens, use_cache=False).logits
            loaded = reloaded(**tokens, use_cache=False).logits
            torch.testing.assert_close(direct, loaded, rtol=0, atol=0)
            answer = reloaded.generate(**tokens, max_new_tokens=1, do_sample=False, pad_token_id=0)[0, -1]
            expected = scorer.positive if row.truth else scorer.negative
            if int(answer) != expected:
                raise AssertionError(f"Generated token {int(answer)} instead of {expected}")
            checks.append(exp.tokenizer.decode(int(answer)).strip())
        export = {"checkpoint": str(location), "stock_greedy_checks": checks, "reload_logits_exact": True,
                  "unchanged_unembedding": torch.equal(reloaded.embed_out.weight, original["embed_out.weight"])}
        write(location / "verification.json", export)
        print(export, flush=True)
        return
    corpus_rows = corpus(train=False)
    agree = exp.encode(blimp_prefix(BLIMP[0])[700:850] + blimp_prefix(BLIMP[1])[700:850])
    result = {"cpu_ids": CPU_IDS, "variants": {}}
    for variant in ("unguarded", "guarded", "whole_lifetime"):
        screen = []
        for gain in (25, 100, 400, 1600):
            exp.model.load_state_dict(original)
            circuit = Compact(exp, basis)
            circuit.install_compact(gain, variant)
            odds, top, _ = scorer.score(dev)
            stats = summarize(dev, odds, top)
            screen.append({"gain": gain, "correct": stats["correct"], "open_vocab_correct": stats["open_vocab_correct"]})
        gain = max(screen, key=lambda row: (row["correct"], row["open_vocab_correct"], -row["gain"]))["gain"]
        exp.model.load_state_dict(original)
        circuit = Compact(exp, basis)
        circuit.install_compact(gain, variant)
        variant_report = {"selected_gain": gain, "development": screen, "parameters": circuit.slots,
                          "retention": measure_retention(exp, corpus_rows, agree), "datasets": {}}
        for name, rows in data.items():
            odds, top, states = scorer.score(rows, basis=basis)
            row = summarize(rows, odds, top)
            right = torch.tensor([query.truth for query in rows])
            row["computed_state_sign_correct"] = int(((states[5][:, RESULT] > 0) == right).sum())
            variant_report["datasets"][name] = row
        result["variants"][variant] = variant_report
        write(args.output, result)
        print(variant, gain, variant_report["retention"], {name: (r["correct"], r["open_vocab_correct"])
                                                            for name, r in variant_report["datasets"].items()}, flush=True)


if __name__ == "__main__":
    main()
