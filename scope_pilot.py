"""Measure baseline failure, construct bounded scope logic, and test its causal state."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from inference import CPU_IDS, AutoModelForCausalLM, Experiment, torch

from agreement_data import blimp_prefix
from fetch_assets import ASSETS, BLIMP, MODEL_REVISION
from pilot import retention, write
from scope_circuit import COUNT, FIRST, LENGTH, RESULT, SCALE, SECOND, VALUE, Circuit, carrier_basis, single_token
from scope_data import benchmark, corpus, examples, generated


def summarize(rows, odds, top=None):
    expected = torch.tensor([row.truth for row in rows])
    signed = odds * (2 * expected - 1)
    correct = signed > 0
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(row.group, []).append(i)
    summary = {"correct": int(correct.sum()), "n": len(rows), "accuracy": float(correct.float().mean()),
               "mean_correct_margin": float(signed.mean()), "all_correct_groups": sum(bool(correct[g].all()) for g in groups.values()),
               "n_groups": len(groups), "true_correct": int(correct[expected].sum()), "true_n": int(expected.sum()),
               "false_correct": int(correct[~expected].sum()), "false_n": int((~expected).sum()),
               "log_odds_true": odds.tolist()}
    if top is not None:
        summary["open_vocab_correct"] = int((top == expected.long()).sum())
    return summary


def hash_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Scorer:
    def __init__(self, exp):
        self.exp = exp
        self.positive, self.negative = (single_token(exp, word) for word in (" True", " False"))
        self.atoms = {single_token(exp, word) for word in (" True", " False", " true", " false")}

    def encoded(self, rows, setting):
        prompt = examples() if setting == "eight_shot" else None
        if setting == "instruction":
            prompt = "Evaluate just the expression after the last @@. Every not reverses its truth value. Answer True or False after ::."
        if setting == "four_shot":
            prompt = "@@ True :: True @@ not True :: False @@ False :: False @@ not False :: True"
        return self.exp.tokenizer([row.text(prompt) for row in rows], add_special_tokens=False).input_ids

    @torch.inference_mode()
    def score(self, rows, setting="bare", basis=None, oracle=None, patch=None):
        exp = self.exp
        sequences = self.encoded(rows, setting)
        scores = torch.zeros(len(rows))
        top = torch.zeros(len(rows), dtype=torch.long)
        hidden_states = []
        order = sorted(range(len(rows)), key=lambda index: len(sequences[index]))
        for start in range(0, len(order), 16):
            indices = order[start:start + 16]
            ids = [sequences[i] for i in indices]
            tokens = exp.padded(ids)
            pos = torch.tensor(list(map(len, ids))) - 1
            handles = []
            if oracle:
                layer, head = oracle
                pseudo = [type("Coordinates", (), {"subject": max(k for k, tok in enumerate(row) if tok in self.atoms),
                                                   "common": len(row)}) for row in ids]
                handles.append(exp.oracle_hook(pseudo, tokens, layer, head, "subject"))
            if patch:
                layer, coordinate, replacement = patch
                direction = basis[:, coordinate].float()

                def replace(_block, args):
                    residual = args[0].clone()
                    old = residual[torch.arange(len(pos)), pos] @ direction
                    residual[torch.arange(len(pos)), pos] += (replacement[indices] - old)[:, None] * direction
                    return (residual, *args[1:])

                handles.append(exp.model.gpt_neox.layers[layer].register_forward_pre_hook(replace))
            try:
                output = exp.forward(tokens, output_hidden_states=basis is not None)
            finally:
                for handle in handles:
                    handle.remove()
            state = output.last_hidden_state[torch.arange(len(pos)), pos]
            logits = exp.model.embed_out(state)
            scores[indices] = logits[:, self.positive] - logits[:, self.negative]
            best = logits.argmax(dim=1)
            top[indices] = torch.where(best == self.positive, 1, torch.where(best == self.negative, 0, -1))
            if basis is not None:
                if not len(hidden_states):
                    hidden_states = [torch.zeros((len(rows), basis.shape[1])) for _ in range(6)]
                for store, layer in zip(hidden_states, output.hidden_states[:6], strict=True):
                    store[indices] = layer[torch.arange(len(pos)), pos] @ basis.float()
        return scores, top, hidden_states


def measure_retention(exp, texts, agreement_rows):
    ids = exp.tokenizer(texts, add_special_tokens=False).input_ids
    readout = retention(exp, [(0, *row) for row in ids])
    margins, _ = exp.score(agreement_rows)
    readout["agreement_on_300_frozen_pairs"] = {"n": len(margins), "correct": int((margins > 0).sum())}
    return readout


def check_interface(scorer, suites):
    circuit_ids = (single_token(scorer.exp, " <<"), single_token(scorer.exp, " @@"), single_token(scorer.exp, " ::"))
    event = {single_token(scorer.exp, word) for word in (" not", " False", " false")}
    evidence = {}
    for name, rows in suites.items():
        if name.startswith("bbh"):
            continue
        for row, ids in zip(rows, scorer.encoded(rows, "bare"), strict=True):
            witness, start, end = circuit_ids
            assert ids[0] == witness and ids[-1] == end and ids.count(start) == 1
            split = ids.index(start)
            assert sum(t in event for t in ids[:split]) == row.outside_events
            assert sum(t in event for t in ids[split:]) == row.depth + row.false_atom, row
        evidence[name] = len(rows)
    return evidence


def state_evidence(rows, states, architecture):
    end_total = torch.tensor([row.depth + row.false_atom + row.outside_events for row in rows])
    start_total = torch.tensor([row.outside_events for row in rows])
    true = torch.tensor([row.truth for row in rows])
    divisor = states[1][:, LENGTH]
    end_count = states[1][:, COUNT] / divisor
    out = {"prefix_count_max_error": float((end_count - end_total).abs().max()),
           "result_sign_correct": int(((states[5][:, RESULT] > 0) == true).sum()), "n": len(rows)}
    if architecture == "parity_then_scope":
        out["end_parity_correct"] = int(((states[2][:, FIRST] > 0) == (end_total % 2 == 0)).sum())
        out["reference_parity_correct"] = int(((states[3][:, SECOND] > 0) == (start_total % 2 == 0)).sum())
    else:
        estimate = states[3][:, VALUE] / states[3][:, SCALE]
        out["interval_count_max_error"] = float((estimate - (end_total - start_total)).abs().max())
        out["interval_count_median_error"] = float((estimate - (end_total - start_total)).abs().median())
    return out


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/scope/pilot.json"))
    parser.add_argument("--screen-only", action="store_true")
    args = parser.parse_args()
    started = time.perf_counter()
    prior_weights = Path("results/checkpoints/rotary_gate/model.safetensors")
    prior_report = Path("results/pilot.json")
    prior_hashes = {str(path): hash_file(path) for path in (prior_weights, prior_report)}
    suites = generated() | benchmark()
    dev = suites.pop("dev")
    exp = Experiment()
    scorer = Scorer(exp)
    result = {"model_revision": MODEL_REVISION, "cpu_ids": CPU_IDS, "agreement_baseline_hashes": prior_hashes,
              "assets": json.loads((ASSETS / "scope" / "manifest.json").read_text(encoding="utf-8")),
              "interface_checks": check_interface(scorer, {"dev": dev} | suites), "native": {}, "edits": {}}
    head_screen = []
    for layer in range(6):
        for head in range(4):
            odds, _, _ = scorer.score(dev, oracle=(layer, head))
            head_screen.append((int(summarize(dev, odds)["correct"]), layer, head))
    best = max(head_screen, key=lambda row: row[0])
    result["native_atom_oracle_screen"] = head_screen
    result["native_atom_oracle_selected"] = best
    retention_rows = corpus(train=False)
    early = blimp_prefix(BLIMP[0])[700:850] + blimp_prefix(BLIMP[1])[700:850]
    agree_base = exp.encode(early)
    result["native_retention"] = measure_retention(exp, retention_rows, agree_base)
    for name, rows in suites.items():
        conditions = ("bare", "instruction", "four_shot", "eight_shot", "atom_oracle") if not name.startswith("bbh") else ("bare",)
        result["native"][name] = {}
        for condition in conditions:
            oracle = best[1:] if condition == "atom_oracle" else None
            odds, top, _ = scorer.score(rows, condition, oracle=oracle)
            result["native"][name][condition] = summarize(rows, odds, top)
        print("native", name, {cond: row["correct"] for cond, row in result["native"][name].items()}, len(rows), flush=True)
    basis, spectrum = carrier_basis(exp)
    result["carrier_spectrum"] = spectrum
    checkpoint = {name: weight.clone() for name, weight in exp.model.state_dict().items()}
    write(args.output, result)
    if args.screen_only:
        return

    for variant in ("projection_only", "parity_then_scope", "scope_then_parity", "no_scope"):
        result["edits"][variant] = {"development": []}
        record = result["edits"][variant]
        gains = (0,) if variant == "projection_only" else (12, 48, 150, 500)
        for gain in gains:
            exp.model.load_state_dict(checkpoint)
            circuit = Circuit(exp, basis)
            circuit.install(variant, gain)
            scores, top, states = scorer.score(dev, basis=basis)
            summary = summarize(dev, scores, top)
            record["development"].append({"gain": gain, "correct": summary["correct"], "open_vocab_correct": summary["open_vocab_correct"],
                                            "state": state_evidence(dev, states, variant) if variant in ("parity_then_scope", "scope_then_parity") else {}})
        selected = max(record["development"], key=lambda row: (row["correct"], row["open_vocab_correct"], -row["gain"]))["gain"]
        exp.model.load_state_dict(checkpoint)
        circuit = Circuit(exp, basis)
        circuit.install(variant, selected)
        record["gain"], record["slots"] = selected, circuit.slots
        record["retention"] = measure_retention(exp, retention_rows, agree_base)
        record["datasets"] = {}
        for name, rows in suites.items():
            scores, top, states = scorer.score(rows, basis=basis)
            record["datasets"][name] = summarize(rows, scores, top)
            if not name.startswith("bbh") and variant in ("parity_then_scope", "scope_then_parity"):
                record["datasets"][name]["state"] = state_evidence(rows, states, variant)
        if variant == "parity_then_scope":
            rows = suites["outside_flip"]
            scores, _, states = scorer.score(rows, basis=basis)
            partners = torch.arange(len(rows)) ^ 1
            assert all(rows[i].truth == rows[j].truth and rows[i].outside_events != rows[j].outside_events
                       for i, j in enumerate(partners.tolist()))
            address = states[3][:, SECOND]
            swapped, _, _ = scorer.score(rows, basis=basis, patch=(3, SECOND, address[partners]))
            erased, _, _ = scorer.score(rows, basis=basis, patch=(3, SECOND, torch.zeros_like(address)))
            internal_oracle = {"interchange_inverted_verdict": int(((swapped > 0) != torch.tensor([r.truth for r in rows])).sum()),
                               "interchange_flipped_base_decision": int(((swapped > 0) != (scores > 0)).sum()),
                               "zero_reference": summarize(rows, erased), "n": len(rows)}
            record["causal_test"] = internal_oracle
            if args.output.parent.name == "scope" and not (args.output.parent / "parity_checkpoint").exists():
                native_output_exact = torch.equal(exp.model.embed_out.weight, checkpoint["embed_out.weight"])
                assert native_output_exact
                location = args.output.parent / "parity_checkpoint"
                exp.model.save_pretrained(location)
                exp.tokenizer.save_pretrained(location)
                sample = torch.tensor([scorer.encoded(rows[:1], "bare")[0]])
                expected = exp.model(sample, use_cache=False).logits
                reloaded = AutoModelForCausalLM.from_pretrained(location, local_files_only=True, dtype=torch.float32,
                                                               attn_implementation="eager").eval()
                actual = reloaded(sample, use_cache=False).logits
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                record["export"] = {"reload_logit_max_error": float((actual - expected).abs().max()),
                                    "unchanged_unembedding": native_output_exact}
        print(variant, selected, {name: row["correct"] for name, row in record["datasets"].items()}, flush=True)
        write(args.output, result)
    assert {str(path): hash_file(path) for path in (prior_weights, prior_report)} == prior_hashes
    result["preserved_prior_hashes"] = True
    result["seconds"] = round(time.perf_counter() - started, 2)
    write(args.output, result)


if __name__ == "__main__":
    main()
