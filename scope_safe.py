"""Add left-null lifetime constraints and a LayerNorm-aware repair objective."""

import json
from pathlib import Path

from inference import CPU_IDS, AutoModelForCausalLM, Experiment, torch

from interference_data import scope_splits, text_splits
from interference_pilot import choose, save_model, scope_score, snapshot
from pilot import write
from preservation import repair, sentence_losses, sequence_batches, text_result, trace
from scope_circuit import END, EVENT, FIRST, RESULT, SECOND, START, WITNESS, carrier_basis
from scope_pilot import Scorer


@torch.inference_mode()
def main():
    exp = Experiment()
    scorer = Scorer(exp)
    basis, _ = carrier_basis(exp)
    data, scope = text_splits(), scope_splits()
    dev_text = data["development"][:48]
    native_dev = sentence_losses(exp, dev_text)
    native_test = sentence_losses(exp, data["test"])
    hosts = sequence_batches(exp, data["carrier"])
    active = sequence_batches(exp, [row.text() for row in scope["carrier"]])
    teacher = {layer: trace(exp, hosts, layer)[1] for layer in range(6)}
    past = AutoModelForCausalLM.from_pretrained("results/scope/compact_checkpoint", local_files_only=True,
                                                dtype=torch.float32, attn_implementation="eager").eval()
    exp.model.load_state_dict(past.state_dict())
    edited = snapshot(exp)
    reference = scope_score(scorer, scope["development"])["open_vocab_correct"]
    packed = json.loads(Path("results/scope/compact.json").read_text(encoding="utf-8"))["variants"]["unguarded"]["parameters"]
    exclusions = {int(key.split("_")[1]): val for key, val in packed.items() if key.startswith("mlp_")}
    liveness = ((START, END, EVENT, WITNESS, FIRST, SECOND, RESULT), (START, END, FIRST, SECOND, RESULT),
                (END, FIRST, SECOND, RESULT), (END, RESULT), (END, RESULT))
    wires = {layer: basis[:, registers] for layer, registers in enumerate(liveness)}
    screens = []
    settings = [("soft", 40, 1, 0, ()), ("soft", 40, 1, 0.5, (5,)), ("soft", 40, 1, 1.0, (5,)),
                ("soft", 40, 1, 0.3, tuple(range(6))), ("soft", 40, 1, 0.8, tuple(range(6))),
                ("spectral", 10, 0.55, 0.8, tuple(range(6)))]
    for mode, penalty, fraction, step, layers in settings:
        exp.model.load_state_dict(edited)
        geometry = repair(exp, layers, teacher, hosts, active, mode, penalty, fraction, exclusions,
                          step=step, angular=True, protected_writes=wires)
        task = scope_score(scorer, scope["development"])
        text = text_result(sentence_losses(exp, dev_text), native_dev)
        screens.append({"mode": mode, "penalty": penalty, "fraction": fraction, "step": step, "layers": layers,
                        "text_ratio": text["ppl_ratio"], "greedy": task["open_vocab_correct"], "correct": task["correct"],
                        "geometry": geometry})
        print("two sided", mode, step, layers, task["open_vocab_correct"], text["ppl_ratio"], flush=True)
    best = choose(screens, "greedy", reference)
    exp.model.load_state_dict(edited)
    repair(exp, best["layers"], teacher, hosts, active, best["mode"], best["penalty"], best["fraction"], exclusions,
           step=best["step"], angular=True, protected_writes=wires)
    report = {"cpu_ids": CPU_IDS, "reference_dev_greedy": reference, "screen": screens, "selected": best,
              "scope": scope_score(scorer, scope["test"]),
              "text": text_result(sentence_losses(exp, data["test"]), native_test),
              "checkpoint": save_model(exp, "scoped_negation_two_sided")}
    write(Path("results/interference/scope_safe.json"), report)
    print("two-sided scope heldout", report["scope"]["open_vocab_correct"], report["text"]["ppl_ratio"], flush=True)


if __name__ == "__main__":
    main()
