"""Sweep identical scalar gains on the frozen original and counterfactual edits."""

import argparse
from fractions import Fraction
from pathlib import Path
import time

import numpy as np

from arr_followup import execution
from cpu_frozen_contexts import digit_aliases, plans
from cpu_frozen_followup import FrozenRecipient, PROTOCOL as FROZEN, load_bank, panel_inputs, require_cpu, write
from cpu_transport import components
from e3_accessibility import HERE, installation
from inference import torch
from multimodal_hosts import StudyHost, read
from replication_core import sentence_batches, text_nll
from replication_inventory import digest


PROTOCOL = HERE / "review2_protocol.json"


def context(c, raster, pads, stem, tail):
    """Score only the answer and exact teacher-forced continuation positions."""
    ids = torch.tensor(pads + stem + tail)
    answer = len(pads) + len(stem)
    embeddings = c.host.input(ids).unsqueeze(0)
    top, losses = [], []
    for images in raster.split(32):
        n = len(images)
        inputs = torch.cat((images, embeddings.expand(n, -1, -1)), dim=1)
        hidden = c.host.forward(inputs_embeds=inputs)
        if tail:
            selected = hidden[:, answer:answer + len(tail)]
            flat = selected.reshape(-1, selected.shape[-1])
            expected = ids[-len(tail):].repeat(n)
            pred, loss = [], []
            for offset in range(0, len(flat), 128):
                logits = c.host.head(flat[offset:offset + 128])
                pred.append(logits.argmax(-1))
                loss.append(torch.nn.functional.cross_entropy(logits, expected[offset:offset + 128], reduction="none"))
            top.append(torch.cat(pred).reshape(n, len(tail))[:, 0])
            losses.append(torch.cat(loss).reshape(n, len(tail)).mean(1))
        else:
            top.append(c.host.head(hidden[:, answer]).argmax(-1))
    return {"answer_ids": torch.cat(top).numpy(), "tail_nll": torch.cat(losses).numpy() if losses else None,
            "tail_tokens": len(tail)}


def contexts(c, raster, plan, requested):
    return {f"{name}/{f}/{delay}": context(c, raster, pads, stem, tail) for name, f, delay, pads, stem, tail in plan
            if name in requested}


def rates(rows, aliases, labels, digits):
    out = {}
    for name in ("identity", "paraphrase", "unrelated"):
        subset = [r for key, r in rows.items() if key.startswith(name + "/")]
        tops = np.stack([r["answer_ids"] for r in subset])
        out[name] = {"accuracy": (tops == digits[labels]).mean(0), "emission": np.isin(tops, aliases).mean(0)}
        if name == "unrelated":
            out[name]["nll"] = np.average(np.stack([r["tail_nll"] for r in subset]), axis=0,
                                          weights=[r["tail_tokens"] for r in subset])
    return out


def compare_anchor(current, reference):
    nll, matches, total = [], 0, 0
    for key, rec in current.items():
        old = reference[key]
        matches += int((rec["answer_ids"] == old["answer_ids"]).sum())
        total += len(rec["answer_ids"])
        if rec["tail_nll"] is not None:
            nll.append(float(np.max(np.abs(rec["tail_nll"] - old["tail_nll"]))))
    err = max(nll, default=0)
    agree = matches / total
    if agree < .999 or err > .002:
        raise ValueError(f"Archived anchor drift: token agreement={agree:.6f}, max NLL error={err:.6g}")
    return {"top1_agreement": agree, "max_nll_error": err}


def projected_norms(c, raster, plan, deltas):
    _, attention, output, _ = components(c.host)
    head = c.span.start // attention.head_dim
    state = {}

    def record_states(_module, args):
        state["image"] = args[0][:, 0].double()

    def record_mass(_module, _args, result):
        state["mass"] = result[1][:, head, -1, 0].double()

    handles = [attention.v_proj.register_forward_pre_hook(record_states), attention.register_forward_hook(record_mass)]
    values = {k: [] for k in deltas}
    try:
        projection = output.weight[:, c.span].T.double()
        for name, _, _, pads, stem, _ in plan:
            if name not in ("identity", "paraphrase"):
                continue
            suffix = c.host.input(torch.tensor(pads + stem)).unsqueeze(0)
            for images in raster[::10].split(32):
                c.host.forward(inputs_embeds=torch.cat((images, suffix.expand(len(images), -1, -1)), dim=1))
                for k, d in deltas.items():
                    added = (state["image"] @ d.double() @ projection) * state["mass"][:, None]
                    values[k].append(added.square().sum(dim=1))
    finally:
        for handle in handles:
            handle.remove()
    return {k: float(torch.cat(v).mean().sqrt()) for k, v in values.items()}


def text_setup(host, panel, story):
    docs = {"gum": panel["gum"], "wiki": panel["wiki"]}
    texts = {"ewt": panel["ewt"], "domain": panel["domain"][host.name], "domain_reserved": story["texts"]}
    texts.update({name: [s for group in rows.values() for s in group] for name, rows in docs.items()})
    batches = {name: sentence_batches(host, rows) for name, rows in texts.items()}
    corpus = {name: text_nll(host, tokens) for name, tokens in batches.items()}
    clusters = {name: list(map(len, rows.values())) for name, rows in docs.items()}
    return batches, corpus, clusters


def language(host, batches, baseline, clusters):
    result = {}
    for name, tokens in batches.items():
        before, counts = baseline[name]
        after, count_check = text_nll(host, tokens)
        torch.testing.assert_close(count_check, counts)
        delta = after - before
        if name in clusters:
            delta = torch.stack([x.sum() for x in delta.split(clusters[name])])
            counts = torch.stack([x.sum() for x in counts.split(clusters[name])])
        result[name] = {"nll_delta": delta.tolist(), "tokens": counts.tolist()}
    return result


def switch(c, raster, plan, ordinary, aliases, shifts):
    relevant = {"identity", "paraphrase"}
    local, teacher = c.local(c.bank_labels, raster)
    sham = np.stack([r["answer_ids"] for key, r in ordinary.items() if key.split("/")[0] in relevant])
    report = {}
    for shift in shifts:
        with c.permuted(shift) as mapping:
            changed, updated = c.local(mapping, raster)
            out = contexts(c, raster, plan, relevant)
        expected = (teacher + shift) % len(c.digits)
        verified = ((updated == expected) & (local == c.digits[teacher]) & (changed == c.digits[expected])).numpy()
        top = np.stack([r["answer_ids"] for r in out.values()])
        target = c.digits[expected].numpy()
        report[str(shift)] = {"verified": verified.tolist(), "following": (top == target).mean(0).tolist(),
                              "sham": (sham == target).mean(0).tolist(),
                              "digit_emission": np.isin(top, aliases).mean(0).tolist()}
    return report


def load_checkpoint(bank, prior, panel_path):
    if prior:
        bundle = load_bank(prior, bank)
        c = FrozenRecipient(bundle, retention=False)
        return c, bundle["deltas"], bundle["image_ids"], {"bundle": digest(prior / f"{bank}.pt")}
    model, d2, rec = installation(bank, panel_path)
    return model, {"D2": d2, "CF": model.delta}, model.ids, rec


@torch.inference_mode()
def run(args):
    require_cpu()
    if digest(PROTOCOL) != PROTOCOL.with_suffix(".sha256").read_text(encoding="ascii").split()[0]:
        raise ValueError("Second-review protocol changed")
    protocol = read(PROTOCOL)
    spec = protocol["E6"]
    if args.bank not in protocol["banks"]:
        raise ValueError("Unregistered bank")
    f2, f4 = read(args.f2), read(args.f4)
    if (f4["f2_reference_sha256"] != digest(args.f2) or f4["bank"] != args.bank or f2["bank"] != args.bank
            or f2["protocol_sha256"] != digest(FROZEN)):
        raise ValueError("Archived F2 and F4 records are not matched")
    c, deltas, ids, checkpoint_receipt = load_checkpoint(args.bank, args.bundles, args.panel)
    aliases = digit_aliases(c.host).numpy()
    digits = c.digits.numpy()
    gold = c.truth.numpy()
    if ids != f2["image_ids"] or gold.tolist() != f2["labels"] or aliases.tolist() != f2["digit_aliases"]:
        raise ValueError("The frozen cohort or output digit aliases differ")
    panel, story = panel_inputs() if args.bundles else (c.panel, read(Path("enhancements/gpu_campaign/confirmation_story_panel.json")))
    stock = StudyHost(c.host.name)
    batches, baseline, clusters = text_setup(stock, panel, story)
    del stock
    raster = c.raster
    plan = list(plans(c.host, read(FROZEN)["f2"]))
    requested = set(spec["primary_contexts"])
    args.output.mkdir(parents=True, exist_ok=True)
    norms = projected_norms(c, raster, plan, deltas)
    reference = contexts(c, raster, plan, requested)
    checks = compare_anchor(reference, f2["conditions"]["placed/raster"])
    placement = rates(reference, aliases, gold, digits)
    anchor = Fraction(spec["anchor"])
    for method, d in deltas.items():
        for label in spec["gain_labels"]:
            if not Fraction(label) and method == "CF":
                continue
            gain = float(Fraction(label) / anchor)
            target = args.output / f"{args.bank}-{method}-{label.replace('/', '_')}.json"
            if target.exists():
                prior = read(target)
                if prior["bank"] != args.bank or prior["gain"] != label or prior["protocol_sha256"] != digest(PROTOCOL):
                    raise ValueError(f"A previous result does not match {target}")
                print(args.bank, method, label, "verified cached cell", flush=True)
                continue
            begin = time.perf_counter()
            with c.value_edit(d * gain):
                observed = contexts(c, raster, plan, requested) if gain else reference
                rates_current = rates(observed, aliases, gold, digits)
                checked = (compare_anchor(observed, {"D2": f2, "CF": f4}[method]["conditions"]["active/raster"])
                           if Fraction(label) == anchor else None)
                switches = switch(c, raster, plan, observed, aliases, (1, 2))
                retention = language(c.host, batches, baseline, clusters)
                retrieval = (rates_current["identity"]["accuracy"] + rates_current["paraphrase"]["accuracy"]) / 2
                emission = (rates_current["identity"]["emission"] + rates_current["paraphrase"]["emission"]) / 2
                unrelated = rates_current["unrelated"]
                c.host.verify_head()
            write(target, {"protocol_sha256": digest(PROTOCOL), "execution": execution(), "bank": args.bank,
                           "method": method, "gain": label, "elapsed_sec": time.perf_counter() - begin,
                           "checkpoint": c.host.identity, "inputs": checkpoint_receipt,
                           "F2_sha256": digest(args.f2), "F4_sha256": digest(args.f4),
                           "placement_replay": checks, "active_replay": checked,
                           "ids": ids, "labels": gold.tolist(), "retrieval": retrieval.tolist(),
                           "identity_emission": emission.tolist(), "unrelated_emission": unrelated["emission"].tolist(),
                           "continuation_nll": unrelated["nll"].tolist(),
                           "excess_nll": (unrelated["nll"] - placement["unrelated"]["nll"]).tolist(),
                           "weight_delta_frobenius": float((d * gain).norm()), "effective_projected_rms": gain * norms[method],
                           "switch": switches, "retention": retention})
            print(args.bank, method, label, float(retrieval.mean()), float(unrelated["emission"].mean()), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bank")
    cli.add_argument("f2", type=Path)
    cli.add_argument("f4", type=Path)
    cli.add_argument("output", type=Path)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--bundles", type=Path)
    source.add_argument("--panel", type=Path)
    run(cli.parse_args())
