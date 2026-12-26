"""Replay the F2 context panel with the matched F3 value correction."""

import argparse
from pathlib import Path

from arr_followup import execution
from cpu_frozen_contexts import context_score, digit_aliases, plans
from cpu_frozen_followup import PROTOCOL, FrozenRecipient, load_bank, require_cpu, write
from inference import torch
from multimodal_hosts import read
from replication_inventory import digest


@torch.inference_mode()
def run(bank, inputs, reference, output):
    require_cpu()
    bundle = load_bank(inputs, bank)
    checked = read(reference)
    if (checked["protocol_sha256"] != digest(PROTOCOL) or checked["bank"] != bank
            or checked["image_ids"] != bundle["image_ids"] or checked["labels"] != bundle["truth"].tolist()
            or checked["teacher"] != bundle["teacher"].tolist() or checked["digits"] != bundle["digits"].tolist()):
        raise ValueError("F2 record and F3 install address different trials")
    c = FrozenRecipient(bundle, retention=False)
    aliases = digit_aliases(c.host)
    if aliases.tolist() != checked["digit_aliases"]:
        raise ValueError("Digit alias inventory changed")
    planned = list(plans(c.host, read(PROTOCOL)["f2"]))
    conditions = {k: v for k, v in checked["conditions"].items() if not k.startswith("active/")}
    with c.value_edit(bundle["deltas"]["CF"]):
        for name, raster in (("raster", c.raster), ("empty", bundle["marker"]), ("none", None)):
            rows = {}
            intended = c.digits[bundle["teacher"]] if name == "raster" else None
            for condition, family, delay, pads, prompt, tail in planned:
                key = f"{condition}/{family}/{delay}"
                rows[key] = context_score(c.host, raster, pads, prompt, tail, aliases, intended)
                for field in ("n", "prefix_tokens", "pad_tokens", "tail_tokens"):
                    if rows[key][field] != checked["conditions"][f"active/{name}"][key][field]:
                        raise ValueError(f"F4 scoring differs from F2 for {key}/{field}")
            conditions[f"active/{name}"] = rows
            print(bank, name, "complete", flush=True)
    c.host.verify_head()
    write(output, checked | {"arm": "CF", "f2_reference_sha256": digest(reference),
                            "execution": execution(), "conditions": conditions})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank")
    parser.add_argument("inputs", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.bank, args.inputs, args.reference, args.output)
