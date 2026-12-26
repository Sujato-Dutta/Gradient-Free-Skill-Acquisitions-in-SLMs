"""Pair the two fixed transport edits on the same text tokens, item by item."""

import argparse
from pathlib import Path

from arr_followup import execution
from cpu_frozen_followup import PROTOCOL, FrozenRecipient, load_bank, panel_inputs, require_cpu, write
from inference import torch
from multimodal_hosts import read
from multimodal_retention import document_ratio
from replication_core import sentence_batches, text_nll
from replication_inventory import digest
from replication_study import pair_text


@torch.inference_mode()
def evaluate(recipient, inputs, output):
    require_cpu()
    p = read(PROTOCOL)
    bundle = load_bank(inputs, recipient)
    model = FrozenRecipient(bundle, retention=False)
    panel, story = panel_inputs()
    docs = {"gum": panel["gum"], "wiki": panel["wiki"]}
    text = {"ewt": panel["ewt"], "domain": panel["domain"][model.host.name], "domain_reserved": story["texts"]}
    text.update({name: [row for group in document.values() for row in group] for name, document in docs.items()})
    batches = {name: sentence_batches(model.host, rows) for name, rows in text.items()}
    donors = {}
    for donor in p["banks"]:
        package = load_bank(inputs, donor)
        conditions = {}
        for arm in ("D2", "CF"):
            with model.value_edit(package["deltas"][arm]):
                conditions[arm] = {name: text_nll(model.host, tokens) for name, tokens in batches.items()}
        result = {}
        for name in batches:
            before, count = conditions["D2"][name]
            after, other = conditions["CF"][name]
            if not torch.equal(count, other):
                raise ValueError("Token count differs between matched fits")
            result[name] = (document_ratio(before, after, count, docs[name]) if name in docs
                            else pair_text(after, before, count))
            result[name].pop("nll_sum_by_sentence", None)
        donors[donor] = result
        print("paired text", donor, "->", recipient, flush=True)
    model.host.verify_head()
    write(output, {"recipient": recipient, "protocol_sha256": digest(PROTOCOL), "execution": execution(),
                   "ratio": "CF/D2", "banks": donors})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipient")
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(args.recipient, args.inputs, args.output)
