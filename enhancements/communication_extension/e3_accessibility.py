"""Compare representations with identical linear probes and diagnostic suppression."""

import argparse
from contextlib import contextmanager, nullcontext
from pathlib import Path, PureWindowsPath
import re
import time

import numpy as np

from arr_followup import execution
from cpu_class_transport import answer_scores
from cpu_confirm_transport import Confirmation
from cpu_f5_routing import measures, suppress_value
from cpu_frozen_contexts import context_score, digit_aliases, encode
from cpu_frozen_followup import require_cpu, write
from cpu_placement import HERE as PRIOR
from cpu_repair import gram, solve
from cpu_transport import components
from inference import torch
from multimodal_hosts import read
from replication_core import text_nll
from replication_inventory import digest
from replication_study import pair_text
from summarize_frozen_followup import Bootstrap, interval


HERE = Path(__file__).parent
PROTOCOL = HERE / "protocol.json"
ORIGINAL_LOCKED = HERE / "locked_inputs.json"
LOCKED = HERE / "audit_mnist_gate_replay.json"


def load_design():
    for manifest in (PROTOCOL, ORIGINAL_LOCKED, LOCKED):
        receipt = manifest.with_suffix(".sha256").read_text(encoding="ascii").split()[0]
        if receipt != digest(manifest):
            raise ValueError(f"Frozen manifest changed: {manifest}")
    locked = read(LOCKED)
    if locked["original_manifest_sha256"] != digest(ORIGINAL_LOCKED):
        raise ValueError("The corrected raster audit does not match the original locked manifest")
    for name, checksum in locked["hashes"].items():
        archive_path = PureWindowsPath(name)
        if archive_path.is_absolute():
            if archive_path.name not in {"protocol.json", "prompt_catalog.json"} or archive_path.parent.name != HERE.name:
                raise ValueError(f"Unexpected absolute manifest path: {name}")
            source = HERE / archive_path.name
        else:
            source = Path(name)
        if checksum != digest(source):
            raise ValueError(f"Frozen dependency changed: {name}")
    return read(PROTOCOL), locked


def installation(bank, panel_path):
    prior = read(PRIOR / "frozen_followup_protocol.json")
    panel = torch.load(panel_path, weights_only=True, map_location="cpu")
    if panel["cohorts"] != read(PRIOR / "placement_cohorts.json"):
        raise ValueError("Placement panel does not match the cohort manifest")
    setup = read(PRIOR / "confirmation_followup_protocol.json")
    hold = read(PRIOR / "confirmation_cohorts.json")
    story = read(PRIOR / "confirmation_story_panel.json")
    chosen = prior["f3"] | {"gain": prior["gain"]}
    model = Confirmation(setup, bank, panel, hold, story, chosen)
    archive_path = PRIOR / "runs" / str(prior["route_b_job"]) / f"{bank}.json"
    archived = read(archive_path)
    if archived["slot_ids"] != model.slot_ids:
        raise ValueError("Installation differs from the frozen slots")
    d2 = model.reference()
    # Check the local replay on the historically evaluated first prompt only.
    prompt = model.prompts[0]
    with model.value_edit(d2):
        observed = answer_scores(model.host, model.raster, prompt, model.digits)[0]
    expected = torch.tensor(archived["token_ids"]["image"][:len(prompt["delays"])])
    same = float((observed == expected).double().mean())
    if same < .999:
        raise ValueError(f"The reconstructive baseline did not replay: {same:.5%}")
    return model, d2, {"source_record_sha256": digest(archive_path), "original_token_replay": same}


def rows(host, named, delays):
    prompts = [(key, encode(host, text), encode(host, tail[0]) if tail else []) for key, text, *tail in named]
    widths = max(len(ids) for _, ids, _ in prompts)
    period = encode(host, " .")
    if len(period) != 1:
        raise ValueError("Require single-token period")
    for i, (key, ids, tail) in enumerate(prompts):
        for delay in delays:
            yield key, i, delay, period * (widths - len(ids) + delay), ids, tail


@contextmanager
def capture(c):
    state = {}

    def pre(name):
        def save(_module, args):
            state[name] = args[0]
        return save

    def query(_module, _args, output):
        state["final_query_head"] = output[..., c.span]
        state["final_query_all"] = output

    _, attention, _, _ = components(c.host)
    handles = [attention.q_proj.register_forward_pre_hook(pre("final_attention_input")),
               attention.q_proj.register_forward_hook(query)]
    handles.extend(layer.register_forward_pre_hook(pre(f"residual_block_{i}"))
                   for i, layer in enumerate(c.host.base.h))
    try:
        yield state
    finally:
        for handle in handles:
            handle.remove()


def random_views(c, seed):
    rng = torch.Generator().manual_seed(seed)
    widths = {"random_width_head": c.span.stop - c.span.start, "random_width_all": c.host.width}
    return {k: torch.linalg.qr(torch.randn(c.host.width, w, generator=rng, dtype=torch.float64)).Q
            for k, w in widths.items()}


def features(state, random, position):
    points = {k: v[:, position].double() for k, v in state.items()}
    raw = points["residual_block_" + str(max(int(k.rsplit("_", 1)[1]) for k in points if k.startswith("residual_block_")))]
    return points | {k: raw @ basis for k, basis in random.items()}


def fit(c, spec, prompts, raster, random):
    start = {"positive": {}, "unrelated": {}, "early": {}, "text": {}}

    def store(group, point):
        for name, val in point.items():
            start[group].setdefault(name, []).append(val.reshape(-1, val.shape[-1]).clone())

    with capture(c) as state:
        for name, _, _, pads, stem, tail in rows(c.host, prompts, spec["delays"]):
            answer = len(pads) + len(stem)
            suffix = c.host.input(torch.tensor(pads + stem + tail))[None]
            first, last = len(pads) + 1, answer - 1
            for image in raster.split(16):
                c.host.forward(inputs_embeds=torch.cat((image, suffix.expand(len(image), -1, -1)), dim=1))
                store("positive" if name == "identity" else "unrelated", features(state, random, answer))
                store("early", features(state, random, sorted({first, last})))
        for text in c.panel["calibration"][:32]:
            c.host.forward(input_ids=torch.tensor([encode(c.host, text)]))
            store("text", features(state, random, slice(None)))
    result = {}
    for view in tuple(start["positive"]):
        groups = {k: torch.cat(v.pop(view)) for k, v in start.items()}
        weights = {"positive": .5, "unrelated": .25, "early": .125, "text": .125}
        mp = groups["positive"].mean(0)
        mn = sum(2 * weights[k] * x.mean(0) for k, x in groups.items() if k != "positive")
        matrix = sum(weights[k] * gram(x - (mp if k == "positive" else mn)) for k, x in groups.items())
        direction = solve(matrix, mp - mn, spec["lda_relative_ridge"])
        result[view] = {"direction": direction, "offset": float((mp + mn) @ direction / 2),
                        "sample_counts": {k: len(x) for k, x in groups.items()}}
    return result


def state_tensor(c, view, state, random):
    if view in random:
        return state[f"residual_block_{len(c.host.base.h) - 1}"].double() @ random[view]
    return state[view].double()


def evaluate(c, delta, raster, spec, prompts, random, fitted, kind, aliases):
    raw, classification = {"raster": {}}, {"truth": [], "scores": [], "first": [], "pre_completion": []}
    setup = capture(c) if kind in fitted else nullcontext({})
    with setup as state:
        for label, family, delay, pads, stem, tail in rows(c.host, prompts, spec["delays"]):
            pos = len(pads) + len(stem)
            def rule(query):
                if kind == "oracle":
                    out = torch.zeros_like(query[..., 0], dtype=torch.bool)
                    out[:, pos] = label == "identity"
                    return out
                probe = fitted[kind]
                score = state_tensor(c, kind, state, random) @ probe["direction"] - probe["offset"]
                classification["truth"].extend([label == "identity"] * len(score))
                classification["scores"].extend(score[:, pos].tolist())
                classification["first"].extend(score[:, len(pads) + 1].tolist())
                classification["pre_completion"].extend(score[:, pos - 1].tolist())
                return score >= 0

            patch = suppress_value(c, delta, rule) if kind in fitted or kind == "oracle" else nullcontext()
            with patch:
                raw["raster"][f"{label}/{family}/{delay}"] = context_score(c.host, raster, pads, stem, tail, aliases)
    return raw, classification


def metric_e3(y, scores, bs):
    y, scores = np.asarray(y), np.asarray(scores)
    accuracy = ((scores >= 0) == y).mean(0)
    labels = np.broadcast_to(y, scores.shape).ravel()
    _, score_bin, counts = np.unique(scores.ravel(), return_inverse=True, return_counts=True)
    negatives = np.bincount(score_bin, weights=~labels, minlength=len(counts))
    positives = counts - negatives
    auc = (positives @ (negatives.cumsum() - .5 * negatives)) / (positives.sum() * negatives.sum())
    return {"auroc": float(auc), "balanced_accuracy": interval(bs.sample(accuracy)),
            "accuracy_by_image": accuracy.tolist()}


LEXICAL_CUES = re.compile(r"\b(?:digits?|numbers?|numerals?|image|picture|pictured|raster|visual)\b", re.I)


def completion_and_lexical_metrics(prompts, delays, predictions, scores, truth, bs):
    relevant = truth[:, 0]
    cue = np.repeat([bool(LEXICAL_CUES.search(row[1])) for row in prompts], len(delays))
    contrast = (~cue & relevant) | (cue & ~relevant)
    rec = {"lexical_adversarial": {
        "relevant_without_cue": int((~cue & relevant).sum()),
        "unrelated_with_cue": int((cue & ~relevant).sum()),
    }}
    if (~cue & relevant).any() and (cue & ~relevant).any():
        # Give the two cue-conflicting strata equal weight.
        positive = scores[~cue & relevant] >= 0
        negative = scores[cue & ~relevant] < 0
        rec["lexical_adversarial"]["balanced_accuracy"] = interval(bs.sample(
            (positive.mean(axis=0) + negative.mean(axis=0)) / 2
        ))
        rec["lexical_adversarial"]["auroc"] = metric_e3(truth[contrast, :1], scores[contrast], bs)["auroc"]
    for name in ("first", "pre_completion"):
        early = np.array(predictions[name]).reshape(scores.shape)[relevant]
        final = scores[relevant]
        target = np.concatenate((np.ones((len(final), 1), dtype=bool), np.zeros((len(early), 1), dtype=bool)))
        rec[f"relevant_answer_vs_{name}"] = metric_e3(target, np.concatenate((final, early)), bs)
    return rec


def retention_panels(c):
    result = c.text()
    after, _ = text_nll(c.host, c.story_tokens)
    result["domain_reserved"] = pair_text(after, c.story_before, c.story_counts)
    return result


@torch.inference_mode()
def run(bank, panel, output):
    require_cpu()
    start = time.perf_counter()
    protocol, design = load_design()
    p = protocol["E3"]
    c, d2, checks = installation(bank, panel)
    ids = c.panel["cohorts"]["digit_roles"]
    fit_ids = [i for k in range(10) for i in [j for j in ids[p["fit_role"]] if int(c.labels[j]) == k][:p["fit_images_per_digit"]]]
    eval_ids = ids[p["evaluation_role"]]
    registry = c.panel["cohorts"]["digit_raster_sha256"]
    if {registry[str(i)] for i in fit_ids} & {registry[str(i)] for i in eval_ids}:
        raise ValueError("Probe fit and evaluation images overlap")
    calibrate, test = (c.image(c.pixels[ix], c.source.vision.mode) for ix in (fit_ids, eval_ids))
    labels = c.labels[eval_ids].numpy()
    aliases = digit_aliases(c.host)
    random = random_views(c, protocol["bootstrap"]["seed"])
    bootstrap = Bootstrap(protocol, labels)
    hold = design["probes"]["E3_evaluation"]
    setup = (c, c.delta, test, p, hold, random)
    base, _ = evaluate(*setup, {}, "placement", aliases)
    retention = {"placement": retention_panels(c)}
    cf = {}
    classifications = {}
    with c.value_edit(c.delta):
        probes = fit(c, p, design["probes"]["E3_fit"], calibrate, random)
        retention["counterfactual"] = retention_panels(c)
        for view in ["unsuppressed", "oracle", *probes]:
            record, predictions = evaluate(*setup, probes, view, aliases)
            cf[view] = measures(record, base, labels, c.digits.numpy(), aliases.numpy(), bootstrap)
            if predictions["scores"]:
                truth = np.array(predictions["truth"]).reshape(-1, len(labels))
                scores = np.array(predictions["scores"]).reshape(-1, len(labels))
                if not np.all(truth == truth[:, :1]):
                    raise ValueError("Relevance labels are out of order")
                classifications[view] = metric_e3(truth[:, :1], scores, bootstrap)
                classifications[view]["scores"] = scores.tolist()
                classifications[view]["labels_by_prompt_delay"] = truth[:, 0].tolist()
                classifications[view]["supplemental"] = completion_and_lexical_metrics(
                    hold, p["delays"], predictions, scores, truth, bootstrap
                )
            print(bank, view, cf[view]["identity_accuracy"]["point"], cf[view]["excess_tail_nll"]["point"], flush=True)
        local = c.skills()
    reference = np.array(classifications["final_query_head"]["accuracy_by_image"])
    for row in classifications.values():
        row["accuracy_change_vs_single_head"] = interval(bootstrap.sample(np.array(row["accuracy_by_image"]) - reference))
    c.host.verify_head()
    write(output, {"bank": bank, "execution": execution(), "seconds": time.perf_counter() - start, "checkpoint": c.host.identity,
                   "hashes": {"protocol": digest(PROTOCOL), "locked_inputs": digest(LOCKED), "panel": digest(panel)},
                   "replay": checks, "fit_ids": fit_ids, "eval_ids": eval_ids, "classifications": classifications,
                   "metrics": cf, "retention": retention, "active_local_skills": local,
                   "fit_samples": {k: val["sample_counts"] for k, val in probes.items()}})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bank", choices=("60101", "60103", "60107", "60109", "60113"))
    cli.add_argument("panel", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    run(args.bank, args.panel, args.output)
