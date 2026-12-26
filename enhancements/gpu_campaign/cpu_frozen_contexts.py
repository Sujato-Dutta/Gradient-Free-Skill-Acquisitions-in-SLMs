"""Measure selectivity and mixed-context interference with the frozen value edit."""

import argparse
from contextlib import nullcontext
from pathlib import Path

from arr_followup import execution
from cpu_frozen_followup import PROTOCOL, FrozenRecipient, load_bank, require_cpu, write
from inference import torch
from multimodal_hosts import StudyHost, read
from replication_inventory import digest


def encode(host, text):
    return host.tokenizer.encode(text, add_special_tokens=False)


def plans(host, spec):
    stems = {k: [encode(host, text) for text in group] for k, group in spec["conditions"].items()}
    tails = {k: [encode(host, text) for text in group] for k, group in spec["continuations"].items()}
    period = encode(host, " .")
    if len(period) != 1:
        raise ValueError("Expected the campaign's single-token period")
    widths = [max(map(len, group)) for group in zip(*stems.values(), strict=True)]
    for name, families in stems.items():
        for family, stem in enumerate(families):
            tail = tails.get(name, [[], []])[family]
            for delay in spec["delays"]:
                pad = widths[family] - len(stem) + delay
                yield name, family, delay, period * pad, stem, tail


def digit_aliases(host):
    out = []
    for token in sorted(set(host.tokenizer.get_vocab().values())):
        value = host.tokenizer.decode([token], clean_up_tokenization_spaces=False).strip()
        if len(value) == 1 and value in "0123456789":
            out.append(token)
    return torch.tensor(out)


def context_score(host, payload, pads, prompt, tail, any_digit, intended=None):
    base = int(payload is not None)
    prefix_start = base + len(pads)
    answer = prefix_start + len(prompt) - 1
    token_ids = torch.tensor(pads + prompt + tail)
    embeddings = host.input(token_ids)[None, :, :]
    # Predicting the prompt's first real token is kept separate; both main NLL
    # comparisons share every later prompt target even without the image.
    stem_pred = torch.arange(prefix_start, answer)
    tail_pred = torch.arange(answer, answer + len(tail))
    first_pred = prefix_start - 1
    wanted = sorted(set(stem_pred.tolist() + tail_pred.tolist() + [answer] +
                        list(range(base, answer)) + ([first_pred] if first_pred >= 0 else [])))
    if not wanted or not len(stem_pred):
        raise ValueError("Need a real prompt and answer position")
    location = {pos: i for i, pos in enumerate(wanted)}
    outputs = {k: [] for k in ("answer_ids", "stem_nll", "tail_nll", "first_real_nll", "premature_rate",
                               "premature_any", "real_prefix_digit_rate", "premature_intended_rate",
                               "answer_teacher_margin", "intermediate_teacher_margin")}
    early_counts = torch.zeros(answer - base, dtype=torch.int64)
    rows = 1 if payload is None else len(payload)
    for begin in range(0, rows, 16):
        block = None if payload is None else payload[begin:begin+16]
        size = 1 if block is None else len(block)
        text = embeddings.expand(size, -1, -1)
        inputs = text if block is None else torch.cat((block, text), dim=1)
        hidden = host.forward(inputs_embeds=inputs)[:, wanted]
        flat = hidden.reshape(-1, hidden.shape[-1])
        tops, losses, gaps, target_tops = [], [], [], []
        target_for_position = torch.tensor([max(0, min(len(token_ids) - 1, pos + 1 - base)) for pos in wanted])
        labels = token_ids[target_for_position].repeat(size)
        expected = None if intended is None else intended[begin:begin+size].repeat_interleave(len(wanted))
        for start in range(0, len(flat), 128):
            stop = start + 128
            logits = host.head(flat[start:stop])
            winner = logits.argmax(dim=1)
            tops.append(winner)
            losses.append(torch.nn.functional.cross_entropy(logits, labels[start:stop], reduction="none"))
            if expected is not None:
                target = expected[start:stop]
                values, _ = logits.topk(2, dim=1)
                alternative = torch.where(winner == target, values[:, 1], values[:, 0])
                gaps.append(logits.gather(1, target[:, None]).squeeze(1) - alternative)
                target_tops.append(winner == target)
        tops = torch.cat(tops).reshape(size, -1)
        losses = torch.cat(losses).reshape(size, -1)
        answer_at = location[answer]
        early = [location[i] for i in range(base, answer)]
        real = [location[i] for i in range(prefix_start, answer)]
        early_digits = torch.isin(tops[:, early], any_digit)
        outputs["answer_ids"].extend(tops[:, answer_at].tolist())
        outputs["stem_nll"].extend(losses[:, real].mean(dim=1).tolist())
        if len(tail_pred):
            outputs["tail_nll"].extend(losses[:, [location[i] for i in tail_pred.tolist()]].mean(dim=1).tolist())
        if first_pred >= 0:
            outputs["first_real_nll"].extend(losses[:, location[first_pred]].tolist())
        outputs["premature_rate"].extend(early_digits.float().mean(dim=1).tolist())
        outputs["premature_any"].extend(early_digits.any(dim=1).tolist())
        outputs["real_prefix_digit_rate"].extend(torch.isin(tops[:, real], any_digit).float().mean(dim=1).tolist())
        early_counts += early_digits.long().sum(dim=0)
        if expected is not None:
            margin = torch.cat(gaps).reshape(size, -1)
            wins = torch.cat(target_tops).reshape(size, -1)
            outputs["answer_teacher_margin"].extend(margin[:, answer_at].tolist())
            outputs["intermediate_teacher_margin"].extend(margin[:, early].mean(dim=1).tolist())
            outputs["premature_intended_rate"].extend(wins[:, early].float().mean(dim=1).tolist())
    return outputs | {"n": rows, "prefix_tokens": len(prompt), "pad_tokens": len(pads), "tail_tokens": len(tail),
                      "intermediate_digit_count_by_position": early_counts.tolist()}


@torch.inference_mode()
def evaluate(bank, inputs, output):
    require_cpu()
    bundle = load_bank(inputs, bank)
    c = FrozenRecipient(bundle, retention=False)
    native = StudyHost(c.host.name)
    aliases = digit_aliases(c.host)
    if not torch.isin(c.digits, aliases).all():
        raise ValueError("Digit alias inventory must include the ten canonical IDs")
    p = read(PROTOCOL)["f2"]
    planned = list(plans(c.host, p))
    report = {}
    configs = (("stock", "none", native, None), *(
        (arm, condition, c.host, payload)
        for arm in ("placed", "active")
        for condition, payload in (("raster", c.raster), ("empty", bundle["marker"]), ("none", None))
    ))
    for arm, condition, host, payload in configs:
        with c.value_edit(bundle["deltas"]["D2"]) if arm == "active" else nullcontext():
            rows = {}
            for key, family, delay, pads, prompt, tail in planned:
                intended = c.digits[bundle["teacher"]] if condition == "raster" else None
                rows[f"{key}/{family}/{delay}"] = context_score(host, payload, pads, prompt, tail, aliases, intended)
        report[f"{arm}/{condition}"] = rows
        print(bank, arm, condition, "complete", flush=True)
    c.host.verify_head()
    native.verify_head()
    write(output, {"bank": bank, "protocol_sha256": digest(PROTOCOL), "execution": execution(),
                   "image_ids": bundle["image_ids"], "labels": c.truth.tolist(), "teacher": bundle["teacher"].tolist(),
                   "digits": c.digits.tolist(), "digit_aliases": aliases.tolist(), "conditions": report})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank")
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(args.bank, args.inputs, args.output)
