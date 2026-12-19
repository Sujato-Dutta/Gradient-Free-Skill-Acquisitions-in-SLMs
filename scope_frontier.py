"""Locate the retention/accuracy frontier of the existing scope circuit."""

import json
from pathlib import Path

from inference import CPU_IDS, AutoModelForCausalLM, Experiment, torch

from interference_data import scope_splits, text_splits
from interference_pilot import choose, save_model, scope_score, snapshot
from pilot import write
from preservation import repair, sentence_losses, sequence_batches, text_result, trace
from scope_circuit import single_token
from scope_pilot import Scorer


def restore_non_circuit(exp, native, installed, slots, portion, tensors):
    model = exp.model
    model.load_state_dict(installed)
    protected = [single_token(exp, word) for word in (" <<", " @@", " ::", " not", " False", " false")]
    if "embedding" in tensors:
        previous = installed["gpt_neox.embed_in.weight"]
        original = native["gpt_neox.embed_in.weight"]
        embeddings = model.gpt_neox.embed_in.weight
        embeddings.copy_(previous.lerp(original, portion))
        embeddings[protected] = previous[protected]
    if "writers" in tensors:
        for i, block in enumerate(model.gpt_neox.layers):
            prefix = f"gpt_neox.layers.{i}."
            for role, linear, name in (("head", block.attention.dense, "attention.dense"),
                                       ("mlp", block.mlp.dense_4h_to_h, "mlp.dense_4h_to_h")):
                used = slots.get(f"{role}_{i}", [])
                if role == "head" and used:
                    head = used["head"]
                    used = list(range(head * 32, (head + 1) * 32))
                old = installed[prefix + name + ".weight"]
                base = native[prefix + name + ".weight"]
                mask = torch.ones(old.shape[1], dtype=torch.bool)
                mask[used] = False
                linear.weight[:, mask] = old[:, mask].lerp(base[:, mask], portion)
                linear.bias.copy_(installed[prefix + name + ".bias"].lerp(native[prefix + name + ".bias"], portion))


@torch.inference_mode()
def main():
    exp = Experiment()
    scorer = Scorer(exp)
    native = snapshot(exp)
    reading = json.loads(Path("results/scope/compact.json").read_text(encoding="utf-8"))
    slots = reading["variants"]["unguarded"]["parameters"]
    text = text_splits()
    questions = scope_splits()
    debug_text = text["development"][:48]
    native_val = sentence_losses(exp, debug_text)
    native_test = sentence_losses(exp, text["test"])
    host = sequence_batches(exp, text["carrier"])
    active = sequence_batches(exp, [row.text() for row in questions["carrier"]])
    teacher = {layer: trace(exp, host, layer)[1] for layer in range(6)}
    edited = AutoModelForCausalLM.from_pretrained("results/scope/compact_checkpoint", local_files_only=True,
                                                  dtype=torch.float32, attn_implementation="eager").eval()
    exp.model.load_state_dict(edited.state_dict())
    installed = snapshot(exp)
    previous = scope_score(scorer, questions["development"])["open_vocab_correct"]
    trial = []
    for tensors in (("embedding",), ("writers",), ("embedding", "writers")):
        for amount in (0.1, 0.3, 0.6, 1.0):
            restore_non_circuit(exp, native, installed, slots, amount, tensors)
            task = scope_score(scorer, questions["development"])
            val = text_result(sentence_losses(exp, debug_text), native_val)
            trial.append({"greedy": task["open_vocab_correct"], "correct": task["correct"], "text_ratio": val["ppl_ratio"],
                          "tensors": tensors, "portion": amount})
            print("frontier", tensors, amount, task["open_vocab_correct"], round(val["ppl_ratio"], 4), flush=True)
    selected = choose(trial, "greedy", previous)
    restore_non_circuit(exp, native, installed, slots, selected["portion"], selected["tensors"])
    anchor = snapshot(exp)
    guarded = {int(name.split("_")[1]): ids for name, ids in slots.items() if name.startswith("mlp_")}
    trial_repair = []
    for step in (0.0, 0.025, 0.075, 0.15):
        exp.model.load_state_dict(anchor)
        if step:
            geometry = repair(exp, range(6), teacher, host, active, "soft", 40, 1, guarded, step=step)
        else:
            geometry = None
        task = scope_score(scorer, questions["development"])
        val = text_result(sentence_losses(exp, debug_text), native_val)
        trial_repair.append({"step": step, "greedy": task["open_vocab_correct"], "correct": task["correct"],
                             "text_ratio": val["ppl_ratio"], "geometry": geometry})
        print("trust correction", step, task["open_vocab_correct"], round(val["ppl_ratio"], 4), flush=True)
    correction = choose(trial_repair, "greedy", previous)
    exp.model.load_state_dict(anchor)
    if correction["step"]:
        repair(exp, range(6), teacher, host, active, "soft", 40, 1, guarded, step=correction["step"])
    result = {"cpu_ids": CPU_IDS, "previous_dev_correct": previous, "trial": trial, "selected": selected,
              "trust_trial": trial_repair, "trust_selected": correction,
              "scope": scope_score(scorer, questions["test"]),
              "text": text_result(sentence_losses(exp, text["test"]), native_test),
              "checkpoint": save_model(exp, "scoped_negation_frontier")}
    write(Path("results/interference/scope_frontier.json"), result)
    print("scope frontier held-out", result["scope"]["open_vocab_correct"], result["text"]["ppl_ratio"], flush=True)


if __name__ == "__main__":
    main()
