"""Test question answering through the installed model's own visual token output."""

import argparse
from pathlib import Path

from inference import CPU_IDS, torch
from safetensors.torch import load_file

from pilot import write
from replication_core import Host
from replication_data import image_sets, reference_indices
from replication_inventory import MODELS, OUTPUT, digest
from replication_programs import Programs
from replication_study import accuracy, boot_accuracy, token_logits
from validation import read
from visual_pilot import load_digits, sample


PROTOCOL = OUTPUT / "vision_reasoning_protocol.json"
EXAMPLES = (
    "The digit in the image is 1. Is the pictured number greater than 3? Answer: no.\n"
    "The digit in the image is 7. Is the pictured number greater than 2? Answer: yes.\n"
    "The digit in the image is 2. Is the pictured number below 5? Answer: yes.\n"
    "The digit in the image is 8. Is the pictured number below 2? Answer: no.\n"
)
QUESTIONS = ("Is the pictured number greater than {cut}?", "Is the pictured number below {cut}?")


def cohort():
    source, labels = load_digits("optdigits.tra")
    previous = image_sets()["optdigits_writer_pool"][2]
    bank = reference_indices(labels, 160)
    ids = sample(labels, 8, 957181, torch.cat((previous, bank)))
    valid = (labels[ids] >= 1) & (labels[ids] <= 8)
    ids = ids[valid]
    truth = labels[ids]
    rng = torch.Generator().manual_seed(957183)
    above = torch.tensor([int(torch.randint(int(i) + 1, 10, (), generator=rng)) for i in truth])
    below = torch.tensor([int(torch.randint(0, int(i), (), generator=rng)) for i in truth])
    relation = torch.arange(len(truth)).remainder(2)
    cutoff = torch.cat((above, below))
    kind = relation.repeat(2)
    target = torch.where(kind == 0, truth.repeat(2) > cutoff, truth.repeat(2) < cutoff).long()
    return source[ids], truth, ids, [QUESTIONS[int(r)].format(cut=int(c)) for r, c in zip(kind, cutoff, strict=True)], target


def scores(host, cases, labels, choices, packed=None):
    all_tokens = []
    query = host.tokenizer(cases, add_special_tokens=False).input_ids
    for start in range(0, len(query), 16):
        rows = query[start:start + 16]
        ids = host.padded(rows)
        positions = torch.tensor(list(map(len, rows))) - 1
        if packed is None:
            activation = host.forward(input_ids=ids)
        else:
            joined = torch.cat((packed[start:start + 16], host.input(ids)), dim=1)
            activation = host.forward(inputs_embeds=joined)
            positions += 1
        all_tokens.append(host.head(activation[torch.arange(len(rows)), positions]))
    logits = torch.cat(all_tokens)
    ids = torch.tensor(choices)
    return {"greedy": accuracy(logits.argmax(dim=1), ids[labels]),
            "choice": accuracy(logits[:, ids].argmax(dim=1), labels, choices=True)}


def matching_protocol():
    _, _, indices, questions, target = cohort()
    return {"code_sha256": digest(Path(__file__)), "cpu_ids": CPU_IDS, "ids": indices.tolist(),
            "questions": questions, "expected": target.tolist(),
            "purpose": "A separate, shared, frozen evaluation of image-to-generated-word then text reasoning. Include direct visual conditioning, shuffled images, and oracle language controls."}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "run"))
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    conf = matching_protocol()
    if args.stage == "plan":
        if PROTOCOL.exists():
            raise FileExistsError(PROTOCOL)
        write(PROTOCOL, conf)
        PROTOCOL.chmod(0o444)
        print("Frozen visual reasoning protocol", digest(PROTOCOL), flush=True)
        return
    if read(PROTOCOL) != conf or args.model is None:
        raise ValueError("Expected the frozen protocol and a named model")
    name = args.model
    folder = OUTPUT / name
    artifact = folder / "vision_reasoning.json"
    if artifact.exists():
        print(name, "visual reasoning already evaluated", flush=True)
        return
    result = read(folder / "results.json")
    expected = read(OUTPUT / "header_inventory.json")["checkpoints"][name]
    host = Host(name, expected["parameters"])
    overlay = result["installations"]["joint80"]["archived_overlay"]
    overlay_path = Path(overlay["file"])
    if digest(overlay_path) != overlay["sha256"]:
        raise ValueError("Recorded joint80 weights changed")
    tensors = load_file(overlay_path)
    for index, block in host.blocks.items():
        prefix = f"suffix.{index}."
        state = {k.removeprefix(prefix): v for k, v in tensors.items() if k.startswith(prefix)}
        block.mlp.load_state_dict(state, strict=False)
    host.verify_head()
    layout = read(folder / "joint80_layout.json")
    port_map = torch.tensor(layout["port"], dtype=torch.float64)
    objects = Programs()
    images, labels, indices, questions, target = cohort()
    pixels = objects.vision.pack(images).double() @ port_map.T
    if layout["homogeneous_axis"] is not None:
        pixels += layout["homogeneous_scale"] * pixels.norm(dim=-1, keepdim=True) * torch.tensor(layout["homogeneous_axis"])
    packed = (pixels * layout["input_scale"]).float()
    answers = token_logits(host, packed).argmax(dim=1)
    lexical_accuracy = int((answers == torch.tensor(layout["vocab"]["digits"])[labels]).sum())
    emitted = [host.tokenizer.decode([int(token)], skip_special_tokens=True).strip() for token in answers]
    shuffle = torch.randperm(len(labels), generator=torch.Generator().manual_seed(957185))
    shuffled = [emitted[i] for i in shuffle.tolist()]
    tokens = [host.single((" no", " No", "no", "No")), host.single((" yes", " Yes", "yes", "Yes"))]

    def prompt(words):
        return [EXAMPLES + f"The digit in the image is {word}. {question} Answer:"
                for word, question in zip(words * 2, questions, strict=True)]

    direct = [EXAMPLES + f"{question} Answer:" for question in questions]
    controls = {"oracle_digit": scores(host, prompt(labels.tolist()), target, tokens),
                "self_emitted_vision_token": scores(host, prompt(emitted), target, tokens),
                "shuffled_vision_tokens": scores(host, prompt(shuffled), target, tokens),
                "no_digit": scores(host, prompt(["unknown"] * len(labels)), target, tokens),
                "direct_pixels": scores(host, direct, target, tokens, packed.repeat(2, 1, 1)),
                "direct_shuffled_pixels": scores(host, direct, target, tokens, packed[shuffle].repeat(2, 1, 1))}
    image_correctness = [torch.tensor(controls[key]["choice"]["per_item"], dtype=torch.float64).reshape(2, -1).mean(dim=0)
                         for key in ("self_emitted_vision_token", "shuffled_vision_tokens")]
    effect = boot_accuracy(*image_correctness)
    outcome = {"protocol_sha256": digest(PROTOCOL), "image_count": len(labels),
               "visual_greedy_correct": lexical_accuracy, "results": controls, "paired_vision_token_effect": effect}
    write(artifact, outcome)
    print(name, "visual lexical reasoning", {k: v["choice"]["correct"] for k, v in controls.items()}, flush=True)


if __name__ == "__main__":
    main()
