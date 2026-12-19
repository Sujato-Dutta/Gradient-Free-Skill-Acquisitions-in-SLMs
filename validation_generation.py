"""Open-ended discourse completion by unchanged stock greedy generation."""

import json
import random

from inference import CPU_IDS, AutoModelForCausalLM, Experiment, torch
from pilot import write
from scope_pilot import hash_file
from validation import ROOT, paired_delta, read, verify_archive
from validation_data import DATA


def generate(exp, cases):
    tokenizer = exp.tokenizer
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    outcomes = []
    for start in range(0, len(cases), 16):
        prompts, answers = zip(*cases[start:start + 16], strict=True)
        inputs = tokenizer(list(prompts), add_special_tokens=False, padding=True, truncation=True,
                           max_length=256, return_tensors="pt")
        generated = exp.model.generate(**inputs, pad_token_id=tokenizer.eos_token_id,
                                       max_new_tokens=10, do_sample=False)
        completions = tokenizer.batch_decode(generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        for response, expected in zip(completions, answers, strict=True):
            words = response.strip().split(maxsplit=1)
            answer = words[0] if words else ""
            outcomes.append({"predicted": answer, "expected": expected, "correct": answer == expected})
    return outcomes


@torch.inference_mode()
def main():
    archive = verify_archive()
    source = DATA / "lambada_test.jsonl"
    digest = "4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226"
    if hash_file(source) != digest:
        raise ValueError("LAMBADA data hash changed")
    rows = [json.loads(line)["text"].strip() for line in source.read_text(encoding="utf-8").splitlines()]
    sample = random.Random(85403).sample(range(len(rows)), 400)
    protocol = ROOT / "generation_protocol.json"
    configuration = {"cpu_ids": CPU_IDS, "data_sha256": digest, "indices": sample,
                     "criterion": "Exact first whitespace-delimited word, stock greedy 10 tokens; -3pp retention margin"}
    if protocol.exists():
        if read(protocol) != configuration:
            raise ValueError("Generation evaluation no longer matches the locked protocol")
    else:
        write(protocol, configuration)
    cases = [tuple(rows[i].rsplit(maxsplit=1)) for i in sample]
    exp = Experiment()
    native = generate(exp, cases)
    exp.model = AutoModelForCausalLM.from_pretrained(archive, local_files_only=True, dtype=torch.float32,
                                                     attn_implementation="eager").eval().requires_grad_(False)
    frozen = generate(exp, cases)
    first, second = ([example["correct"] for example in examples] for examples in (native, frozen))
    outcome = {"n": len(cases), "native_correct": sum(first), "frozen_correct": sum(second),
               "paired_delta": paired_delta(second, first), "native": native, "frozen": frozen}
    write(ROOT / "generation.json", outcome)
    print("LAMBADA", {key: outcome[key] for key in ("native_correct", "frozen_correct", "n", "paired_delta")}, flush=True)


if __name__ == "__main__":
    main()
