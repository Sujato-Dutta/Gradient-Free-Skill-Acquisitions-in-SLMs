"""Test exact value suppression, then one permanent query-projection rewrite."""

import argparse
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np

from arr_followup import execution
from autonomous_vision import pack_pixels
from cpu_frozen_contexts import context_score, digit_aliases, encode
from cpu_frozen_followup import FrozenRecipient, load_bank, panel_inputs, require_cpu, write
from cpu_placement import HERE, source_programs
from cpu_repair import gram, solve
from cpu_transport import components
from inference import torch
from multimodal_hosts import StudyHost, read
from multimodal_study import trace
from replication_core import Port, sentence_batches
from replication_inventory import digest
from summarize_frozen_followup import Bootstrap, interval
from visual_pilot import load_digits


PROTOCOL = HERE / "f5_routing_protocol.json"


def plan(host, split, delays):
    period = encode(host, " .")
    if len(period) != 1:
        raise ValueError("Expected the campaign's single-token period")
    rows = zip(split["identity"], split["unrelated"], split["continuations"], strict=True)
    for family, (relevant, unrelated, continuation) in enumerate(rows):
        a, b, c = [encode(host, text) for text in (relevant, unrelated, continuation)]
        width = max(len(a), len(b))
        for delay in delays:
            yield "identity", family, delay, period * (width - len(a) + delay), a, []
            yield "unrelated", family, delay, period * (width - len(b) + delay), b, c


@contextmanager
def observation(attention, span):
    record = {}

    def q(_module, args, output):
        record.update(state=args[0], query=output[..., span])

    def k(_module, _args, output):
        record["key"] = output[..., span]

    handles = [attention.q_proj.register_forward_hook(q), attention.k_proj.register_forward_hook(k)]
    try:
        yield record
    finally:
        for handle in handles:
            handle.remove()


def learn(c, raster, calibration, p):
    _, attention, _, _ = components(c.host)
    device = c.host
    mixed = {name: [] for name in ("positive", "negative", "contrast")}
    text = []
    with observation(attention, c.span) as record:
        for sentence in calibration[:p["fit_text_count"]]:
            ids = torch.tensor([encode(device, sentence)])
            device.forward(input_ids=ids)
            text.append((record["state"].squeeze(0).double(), record["query"].squeeze(0).double(),
                         record["key"].squeeze(0).double()))
        for name, _, _, pads, stem, tail in plan(device, p["fit"], p["delays"]):
            answer = len(pads) + len(stem)
            emb = device.input(torch.tensor(pads + stem + tail))[None]
            for batch in raster.split(16):
                inputs = torch.cat((batch, emb.expand(len(batch), -1, -1)), dim=1)
                device.forward(inputs_embeds=inputs)
                state, query, key = (record[k].double() for k in ("state", "query", "key"))
                mixed["contrast"].append(key[:, 0] - key[:, 1:].mean(1))
                keep = torch.ones(state.shape[1] - 1, dtype=torch.bool)
                if name == "identity":
                    mixed["positive"].append((state[:, answer], query[:, answer]))
                    keep[answer - 1] = False
                mixed["negative"].append((state[:, 1:][:, keep].flatten(0, 1),
                                          query[:, 1:][:, keep].flatten(0, 1)))
    xp, qp = (torch.cat(v) for v in zip(*mixed["positive"], strict=True))
    xn, qn = (torch.cat(v) for v in zip(*mixed["negative"], strict=True))
    xt, qt, kt = (torch.cat(v) for v in zip(*text, strict=True))
    s = p["protection"]
    mp = qp.mean(0)
    mn = (qn.mean(0) + qt.mean(0)) / 2
    scatter = 0.5 * gram(qp - mp) + 0.25 * (gram(qn - mn) + gram(qt - mn))
    direction = solve(scatter, mp - mn, s["lda_relative_ridge"])
    center = ((mp + mn) / 2) @ direction
    separation = (mp - mn) @ direction
    if separation <= 0:
        raise ValueError("Query discriminant has zero construction separation")
    strength = (((mp @ direction) - qn @ direction) / separation).clamp(0, 1)
    target = -s["image_logit_penalty"] * strength
    contrast = torch.cat(mixed["contrast"]).mean(0)
    key_direction = solve(gram(kt), contrast, s["key_relative_ridge"])
    key_direction /= key_direction @ contrast
    normal = 0.5 * (gram(xp) + gram(xn)) + s["text_weight"] * gram(xt)
    functional = solve(normal, 0.5 * xn.T @ target / len(xn), s["query_relative_ridge"])
    edit = key_direction[:, None] @ functional[None, :]
    return {"direction": direction, "center": center, "edit": edit, "separation": float(separation),
            "counts": [len(xp), len(xn), len(xt)], "key_contrast": float(key_direction @ contrast)}


@contextmanager
def suppress_value(c, delta, allowed):
    """Subtract the existing edited V contribution while preserving native attention."""
    _, attention, projection, _ = components(c.host)
    head = c.span.start // attention.head_dim
    state = {}

    def query_hook(_module, _args, output):
        state["allow"] = allowed(output[..., c.span])

    def value_hook(_module, args):
        state["added"] = args[0] @ delta.float()

    def attention_hook(_module, _args, output):
        mass = output[1]
        if mass is None:
            raise ValueError("Native attention weights required for the diagnostic")
        added = (mass[:, head] @ state["added"]) @ projection.weight[:, c.span].T
        keep = state["allow"]
        return (output[0] - added * (~keep)[..., None], *output[1:])

    handles = [attention.q_proj.register_forward_hook(query_hook),
               attention.v_proj.register_forward_pre_hook(value_hook),
               attention.register_forward_hook(attention_hook)]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def query_edit(c, delta):
    _, attention, _, _ = components(c.host)
    weight = attention.q_proj.weight[c.span]
    original = weight.clone()
    try:
        weight.copy_(original + delta.float())
        yield
    finally:
        weight.copy_(original)


def evaluate(c, raster, p, aliases, arm, fit):
    base = {"raster": raster, "empty": c.bundle["marker"], "none": None}
    result = {}
    with (query_edit(c, fit["edit"]) if arm == "autonomous" else nullcontext()):
        for condition, payload in base.items():
            rows = {}
            for name, family, delay, pads, stem, tail in plan(c.host, p["holdout"], p["delays"]):
                answer = int(payload is not None) + len(pads) + len(stem) - 1

                def keep(query):
                    if arm == "probe":
                        return query.double() @ fit["direction"] >= fit["center"]
                    selected = torch.zeros_like(query[..., 0], dtype=torch.bool)
                    if condition == "raster" and name == "identity":
                        selected[:, answer] = True
                    return selected

                with suppress_value(c, c.bundle["deltas"]["CF"], keep) if arm in ("oracle", "probe") else nullcontext():
                    rows[f"{name}/{family}/{delay}"] = context_score(c.host, payload, pads, stem, tail, aliases)
            result[condition] = rows
    return result


def measures(records, placed, labels, digits, aliases, bootstrap):
    def emissions(kind, compare, metric, accepted=None):
        rows = [r for k, r in records["raster"].items() if k.startswith(kind + "/")]
        if compare:
            base = [r for k, r in placed["raster"].items() if k.startswith(kind + "/")]
            return np.average(np.array([r[metric] for r in rows]) - np.array([r[metric] for r in base]),
                              axis=0, weights=[r["tail_tokens"] for r in rows])
        values = np.array([r[metric] for r in rows])
        if accepted is not None:
            return accepted(values).mean(0)
        return values.mean(0)

    id_emission = emissions("identity", False, "answer_ids", lambda ids: np.isin(ids, aliases))
    other = emissions("unrelated", False, "answer_ids", lambda ids: np.isin(ids, aliases))
    correct = emissions("identity", False, "answer_ids", lambda ids: ids == digits[labels])
    nll = emissions("unrelated", True, "tail_nll")
    panels = {"identity_accuracy": correct, "identity_emission": id_emission, "unrelated_emission": other,
              "emission_gap": id_emission - other, "excess_tail_nll": nll,
              "premature_emission": emissions("unrelated", False, "premature_rate")}
    outcomes = {k: interval(bootstrap.sample(v)) for k, v in panels.items()}
    outcomes["controls"] = {arm: {kind: float(np.isin(
        [r["answer_ids"] for k, r in data.items() if k.startswith(kind + "/")], aliases).mean())
                           for kind in ("identity", "unrelated")} for arm, data in records.items() if arm != "raster"}
    return outcomes


def gates(metric, retention, p):
    limits = p["thresholds"]
    return {name: direction(metric[name]["point"], limits[name])
            for name, direction in (("identity_accuracy", float.__ge__), ("unrelated_emission", float.__le__),
                                    ("emission_gap", float.__ge__), ("excess_tail_nll", float.__le__))} | {
        "pure_text": max(panel["ci95"][1] for panel in retention.values()) <= limits["max_ppl_upper"]}


@torch.inference_mode()
def run(folder, output):
    require_cpu()
    p = read(PROTOCOL)
    bundle = load_bank(folder, p["bank"])
    c = FrozenRecipient(bundle)
    panel, _ = panel_inputs()
    stock = StudyHost(p["host"])
    source = source_programs()
    traces = trace(stock, sentence_batches(stock, panel["calibration"]))
    port = Port(stock, source.basis, {i: traces[i] for i in bundle["places"]})
    pixels, labels = load_digits("optdigits.tra")
    split = panel["cohorts"]["digit_roles"]
    fit_ids = [i for label in range(10)
               for i in [i for i in split[p["fit_image_role"]] if int(labels[i]) == label][:p["fit_images_per_digit"]]]
    eval_ids = split[p["evaluation_image_role"]]
    if len(set(fit_ids) & set(eval_ids)) or set(eval_ids) & set(bundle["image_ids"]):
        raise ValueError("F5 image splits overlap")

    def pack(ids):
        return port.pack(pack_pixels(pixels[ids], source.vision.pixels, source.vision.mode))

    fit_raster, raster = pack(fit_ids), pack(eval_ids)
    torch.testing.assert_close(pack(bundle["image_ids"][:8]), bundle["raster"][:8], rtol=1e-6, atol=1e-6)
    del stock, traces, port
    digit_ids = digit_aliases(c.host)
    aliases = digit_ids.numpy()
    held = labels[eval_ids].numpy()
    bootstrap = Bootstrap(p, held)
    fit = learn(c, fit_raster, panel["calibration"], p)
    d2 = c.bundle["deltas"]["CF"]
    placed = evaluate(c, raster, p, digit_ids, "placed", fit)
    placed_retention = c.corpus_retention()
    with c.value_edit(d2):
        active = evaluate(c, raster, p, digit_ids, "active", fit)
        oracle = evaluate(c, raster, p, digit_ids, "oracle", fit)
        probe = evaluate(c, raster, p, digit_ids, "probe", fit)
        cf_retention = c.corpus_retention()
    raw = {"placed": placed, "CF": active, "oracle": oracle, "probe": probe}
    oracle_loss_error = max(
        float(np.max(np.abs(np.array(row["tail_nll"]) - placed["raster"][key]["tail_nll"])))
        for key, row in oracle["raster"].items() if key.startswith("unrelated/"))
    if oracle_loss_error > 1e-4:
        raise ValueError(f"Diagnostic subtraction did not recover the placed text logits: {oracle_loss_error}")
    metrics = {arm: measures(rows, placed, held, c.digits.numpy(), aliases, bootstrap) for arm, rows in raw.items()}
    # The oracle applies zero added value at all positions for pure text. Its
    # pure-text output is exactly the placement-only path by construction.
    decision = gates(metrics["oracle"], placed_retention, p)
    print("oracle gate", decision, flush=True)
    result = {"protocol_sha256": digest(PROTOCOL), "bank": p["bank"], "execution": execution(),
              "fit_ids": fit_ids, "eval_ids": eval_ids, "labels": held.tolist(), "fit_state_counts": fit["counts"],
              "lda_separation": fit["separation"], "key_contrast": fit["key_contrast"], "metrics": metrics,
              "placement_retention": placed_retention, "CF_retention": cf_retention, "oracle_gate": decision,
              "max_oracle_tail_nll_replay_error": oracle_loss_error, "raw": raw}
    if all(decision.values()):
        with c.value_edit(d2):
            routed = evaluate(c, raster, p, digit_ids, "autonomous", fit)
            with query_edit(c, fit["edit"]):
                retention = c.corpus_retention()
        row = measures(routed, placed, held, c.digits.numpy(), aliases, bootstrap)
        result.update(autonomous={"metrics": row, "pure_text": retention, "gate": gates(row, retention, p),
                                  "rank": 1, "delta_norm": float(fit["edit"].norm())})
        raw["autonomous"] = routed
        if all(result["autonomous"]["gate"].values()):
            with output.with_suffix(".pt").open("xb") as stream:
                torch.save({"value_delta": d2, "query_delta": fit["edit"], "rows": c.bundle["span"]}, stream)
    c.host.verify_head()
    write(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.inputs, args.output)
