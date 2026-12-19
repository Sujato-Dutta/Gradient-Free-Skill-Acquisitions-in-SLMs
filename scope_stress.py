"""Test interval algorithms where total count and in-scope count have different ranges."""

import json
from pathlib import Path

from inference import CPU_IDS, Experiment, torch

from agreement_data import blimp_prefix
from fetch_assets import BLIMP
from pilot import write
from scope_circuit import Circuit, carrier_basis
from scope_data import Query, corpus
from scope_pilot import Scorer, measure_retention, state_evidence, summarize


def stress_examples():
    outside = []
    repeatedly_marked = []
    for prefix_count in (16, 17, 22, 23, 28, 29):
        for active in range(8):
            for atom in (0, 1):
                noise = "Archived record " + "not " * prefix_count + "True."
                inner = "not " * active + ("False" if atom else "True")
                outside.append(Query(noise, inner, (active + atom) % 2 == 0,
                                     f"overflow:{prefix_count}:{active}", active, prefix_count, atom))
    for first in range(4):
        for second in range(8):
            for atom in (0, 1):
                noise = "Previous entry @@ " + "not " * first + "True :: historical."
                inner = "not " * second + ("False" if atom else "True")
                repeatedly_marked.append(Query(noise, inner, (second + atom) % 2 == 0,
                                               f"repeat:{first}:{second}", second, first, atom))
    relocation = []
    names = ("the monthly audit", "a separate hearing", "the sealed file", "an earlier interview",
             "another recording", "the control panel")
    for name in names:
        for count in range(6):
            for false in (0, 1):
                atom = "False" if false else "True"
                for inside in (0, 1):
                    outer_word = "now" if inside else "not"
                    inner_word = "not" if inside else "now"
                    prefix = f"A remark about {name}: {outer_word} True."
                    active = count + inside
                    inner = "not " * count + f"{inner_word} {atom}"
                    relocation.append(Query(prefix, inner, (active + false) % 2 == 0, f"{name}:{count}:{false}",
                                            active, 1 - inside, false))
    return {"outside_overflow": outside, "two_start_markers": repeatedly_marked,
            "same_global_count_operator_moves": relocation}


def native_swap(exp, scorer, rows, layer):
    sequences = scorer.encoded(rows, "bare")
    start_id = exp.tokenizer.encode(" @@", add_special_tokens=False)[0]
    truth_odds = []
    for begin in range(0, len(rows), 16):
        tokens = exp.padded(sequences[begin:begin + 16])
        ids = sequences[begin:begin + 16]
        indices = torch.arange(len(ids))
        starts = torch.tensor([row.index(start_id) for row in ids])
        stops = torch.tensor(list(map(len, ids))) - 1
        base = exp.forward(tokens, output_hidden_states=True).hidden_states[layer]
        source = base[indices ^ 1, starts[indices ^ 1]]

        def swap(_block, args):
            changed = args[0].clone()
            changed[indices, starts] = source
            return (changed, *args[1:])

        handle = exp.model.gpt_neox.layers[layer].register_forward_pre_hook(swap)
        try:
            hidden = exp.forward(tokens).last_hidden_state[indices, stops]
        finally:
            handle.remove()
        logits = exp.model.embed_out(hidden)
        truth_odds.extend((logits[:, scorer.positive] - logits[:, scorer.negative]).tolist())
    return summarize(rows, torch.tensor(truth_odds))


@torch.inference_mode()
def main():
    source = Path("results/scope/pilot.json")
    pilot = json.loads(source.read_text(encoding="utf-8"))
    exp = Experiment()
    scorer = Scorer(exp)
    basis, _ = carrier_basis(exp)
    saved = {name: tensor.clone() for name, tensor in exp.model.state_dict().items()}
    stress = stress_examples()
    result = {"cpu_ids": CPU_IDS, "pairs": {}}
    matched = stress["same_global_count_operator_moves"]
    ids = scorer.encoded(matched, "bare")
    for i in range(0, len(matched), 2):
        if len(ids[i]) != len(ids[i + 1]) or matched[i].truth == matched[i + 1].truth:
            raise AssertionError("Expected opposite verdicts at matched token length")
    result["native_scope_boundary_swap"] = {str(layer): native_swap(exp, scorer, matched, layer) for layer in (1, 3, 5)}
    for kind in ("base", "parity_then_scope", "scope_then_parity"):
        exp.model.load_state_dict(saved)
        if kind != "base":
            Circuit(exp, basis).install(kind, pilot["edits"][kind]["gain"])
        result["pairs"][kind] = {}
        for name, rows in stress.items():
            scores, top, states = scorer.score(rows, basis=basis)
            summary = summarize(rows, scores, top)
            if kind != "base":
                summary["state"] = state_evidence(rows, states, kind)
            result["pairs"][kind][name] = summary
        print(kind, {name: report["correct"] for name, report in result["pairs"][kind].items()}, flush=True)
    exp.model = type(exp.model).from_pretrained("results/checkpoints/rotary_gate", dtype=torch.float32,
                                                  attn_implementation="eager", local_files_only=True).eval()
    natural = corpus(train=False)
    pairs = exp.encode(blimp_prefix(BLIMP[0])[700:850] + blimp_prefix(BLIMP[1])[700:850])
    result["preserved_agreement_checkpoint_reference"] = measure_retention(exp, natural, pairs)
    write(Path("results/scope/stress.json"), result)


if __name__ == "__main__":
    main()
