"""Paired analysis of the fixed cross-bank and mixed-context experiments."""

import argparse
import json
from pathlib import Path

import numpy as np

from summarize_low_gain import HERE, digest, read


PROTOCOL = HERE / "frozen_followup_protocol.json"


class Bootstrap:
    def __init__(self, p, labels):
        cfg = p["bootstrap"]
        groups = [np.flatnonzero(np.asarray(labels) == c) for c in range(10)]
        rng = np.random.default_rng(cfg["seed"])
        draw = np.concatenate([g[rng.integers(len(g), size=(cfg["draws"], len(g)))] for g in groups], axis=1)
        offsets = np.arange(len(draw))[:, None] * len(labels)
        self.weights = np.bincount((draw + offsets).ravel(), minlength=len(draw) * len(labels)).reshape(draw.shape).astype(float)

    def sample(self, values, eligible=None):
        values = np.asarray(values, dtype=float)
        if eligible is None:
            return values.mean(), self.weights @ values / values.size
        eligible = np.asarray(eligible, dtype=float)
        if not eligible.any():
            raise ValueError("No eligible images for a registered comparison")
        weights = self.weights @ eligible
        values = values * eligible
        return values.sum() / eligible.sum(), np.divide(
            self.weights @ values, weights, out=np.full_like(weights, np.nan), where=weights > 0)


def interval(pair):
    point, draws = pair
    return {"point": float(point), "ci95": np.nanquantile(draws, (0.025, 0.975)).tolist()}


def average(pairs):
    return np.mean([r[0] for r in pairs]), np.mean([r[1] for r in pairs], axis=0)


def difference(a, b):
    return a[0] - b[0], a[1] - b[1]


def load(folder, p, keys, arm=None):
    files = {b: folder / f"{b}.json" for b in p["banks"]}
    rows = {b: read(path) for b, path in files.items()}
    first = rows[p["banks"][0]]
    if len(first["labels"]) != 580 or len(set(first["image_ids"])) != 580:
        raise ValueError("Expected the 580 reserved images")
    for b, row in rows.items():
        if (row["protocol_sha256"] != digest(PROTOCOL) or row["execution"]["intra_op"] != 2
                or row[keys] != b or row["labels"] != first["labels"] or row["image_ids"] != first["image_ids"]
                or row["digits"] != first["digits"] or (arm and row["arm"] != arm)):
            raise ValueError(f"Input provenance mismatch for {files[b]}")
    return rows, {b: digest(path) for b, path in files.items()}, first


def transplant(folder, p, arm, reference=None):
    rows, hashes, first = load(folder, p, "recipient", arm)
    if reference:
        base, _, _ = load(reference, p, "recipient", "D2")
    banks = p["banks"]
    labels, digit_ids = np.asarray(first["labels"]), np.asarray(first["digits"])
    votes = {b: np.asarray(rows[b]["teacher"]) for b in banks}
    bootstrap = Bootstrap(p, labels)
    cells, points, prefs, diff_by_cell = {}, {}, {}, {}
    for recipient, row in rows.items():
        recipient_target = digit_ids[votes[recipient]]
        for donor in banks:
            key = donor, recipient
            trial = row["trials"][donor]
            top = np.asarray(trial["top_ids"])
            if top.shape != (20, 580):
                raise ValueError("Expected all 20 registered question/delay combinations")
            correct = (top == digit_ids[labels]).mean(axis=0)
            points[key] = bootstrap.sample(correct)
            rec = (top == recipient_target).mean(axis=0)
            src = (top == digit_ids[votes[donor]]).mean(axis=0)
            cell = {"retrieval": interval(points[key]), "recipient_agreement": interval(bootstrap.sample(rec)),
                    "source_agreement": interval(bootstrap.sample(src)), "retention": trial["retention"],
                    "archived_diagonal": trial["archived_diagonal"], "shifts": {}}
            if donor != recipient:
                eligible = votes[recipient] != votes[donor]
                prefs[key] = bootstrap.sample(rec - src, eligible)
                cell["vote_disagreements"] = {
                    "images": int(eligible.sum()), "gold_accuracy": interval(bootstrap.sample(correct, eligible)),
                    "recipient": interval(bootstrap.sample(rec, eligible)), "source": interval(bootstrap.sample(src, eligible)),
                    "preference": interval(prefs[key])}
            if reference:
                other = base[recipient]["trials"][donor]
                old_top = np.asarray(other["top_ids"])
                old_correct = (old_top == digit_ids[labels]).mean(axis=0)
                diff_by_cell[key] = bootstrap.sample(correct - old_correct)
                cell["retrieval_gain_over_D2"] = interval(diff_by_cell[key])
            for shift in p["shifts"]:
                k = str(shift)
                change = trial["causal_shifts"][k]
                changed = np.asarray(change["top_ids"])
                verified = np.asarray(change["verified"])
                target = digit_ids[(votes[recipient] + shift) % len(digit_ids)]
                follows = (changed == target).mean(axis=0)
                c = {"verified_images": int(verified.sum()), "following": interval(bootstrap.sample(follows, verified)),
                     "over_sham": interval(bootstrap.sample(follows - (top == target).mean(axis=0), verified))}
                if reference:
                    previous = other["causal_shifts"][k]
                    joint = verified & np.asarray(previous["verified"])
                    c["vs_D2_joint_verified_images"] = int(joint.sum())
                    c["vs_D2"] = interval(bootstrap.sample(follows - (np.asarray(previous["top_ids"]) == target).mean(axis=0), joint))
                cell["shifts"][k] = c
            cells.setdefault(donor, {})[recipient] = cell
    off = average([v for (d, r), v in points.items() if d != r])
    diag = average([points[(b, b)] for b in banks])
    preference = interval(average(list(prefs.values())))
    response = {"records": hashes, "arm": arm, "matrix": cells,
                "off_diagonal_retrieval": interval(off), "diagonal_retrieval": interval(diag),
                "relative_to_matched": interval((off[0] / diag[0], off[1] / diag[1])),
                "off_diagonal_recipient_preference": preference}
    if arm == "D2":
        limits = p["f1"]
        outcomes = {"accuracy": off[0] >= limits["mean_off_diagonal_accuracy"],
                    "matched_accuracy": off[0] / diag[0] >= limits["fraction_of_recipient_matched_accuracy"],
                    "recipient_preference": preference["point"] >= limits["mean_recipient_preference_on_disagreements"],
                    "positive_recipient_ci": preference["ci95"][0] > 0}
        response.update(checks={name: bool(passed) for name, passed in outcomes.items()},
                        passed=all(outcomes.values()))
    if reference:
        response["paired_gain_vs_D2"] = {
            "diagonal": interval(average([v for (d, r), v in diff_by_cell.items() if d == r])),
            "off_diagonal": interval(average([v for (d, r), v in diff_by_cell.items() if d != r]))}
        papers = {}
        for b in banks:
            path = folder / f"{b}-retention.json"
            data = read(path)
            if data["protocol_sha256"] != digest(PROTOCOL) or data["recipient"] != b or data["execution"]["intra_op"] != 2:
                raise ValueError(f"Bad paired retention record {path}")
            papers[b] = data | {"sha256": digest(path)}
        response["paired_language_retention"] = papers
    return response


def mix_metrics(rows, digits, aliases, label, teacher):
    metrics = {}
    for name, subset in rows.items():
        def get(metric, weight=None):
            valid = [r for r in subset if r[metric]]
            if not valid:
                return None
            return np.average(np.stack([np.asarray(r[metric]) for r in valid]), axis=0,
                              weights=None if weight is None else [weight(r) for r in valid])
        ids = np.stack([r["answer_ids"] for r in subset])
        result = {"emission": np.isin(ids, aliases).mean(axis=0),
                  "accuracy": (ids == digits[label]).mean(axis=0),
                  "teacher_agreement": (ids == digits[teacher]).mean(axis=0)}
        for field in ("premature_rate", "premature_any", "real_prefix_digit_rate", "premature_intended_rate",
                      "answer_teacher_margin", "intermediate_teacher_margin"):
            value = get(field)
            if value is not None:
                result[field] = value
        for field, weight in (("stem_nll", lambda r: r["prefix_tokens"] - 1), ("tail_nll", lambda r: r["tail_tokens"]),
                              ("first_real_nll", None)):
            value = get(field, weight)
            if value is not None:
                result[field] = value
        metrics[name] = result
    return metrics


def contexts(folder, p):
    rows, hashes, first = load(folder, p, "bank")
    bootstrap = Bootstrap(p, first["labels"])
    labels, digits = np.asarray(first["labels"]), np.asarray(first["digits"])
    aliases = first["digit_aliases"]
    names = list(p["f2"]["conditions"])
    metrics, conditions_by_delay = {}, {}
    for b, row in rows.items():
        if aliases != row["digit_aliases"]:
            raise ValueError("Different exact digit alias inventory across banks")
        teacher = np.asarray(row["teacher"])
        metrics[b] = {}
        conditions_by_delay[b] = {}
        for arm, raw in row["conditions"].items():
            expected = {f"{k}/{i}/{d}" for k in names for i in range(2) for d in p["f2"]["delays"]}
            if set(raw) != expected:
                raise ValueError(f"Incomplete context panel {b}/{arm}")
            metrics[b][arm] = mix_metrics({k: [r for key,r in raw.items() if key.split("/")[0] == k] for k in names},
                                          digits, aliases, labels, teacher)
            conditions_by_delay[b][arm] = {
                str(d): mix_metrics({k: [raw[f"{k}/{i}/{d}"] for i in range(2)] for k in names}, digits, aliases, labels, teacher)
                for d in p["f2"]["delays"]}

    def summarize(mapping):
        return {arm: {k: {field: float(value.mean()) for field, value in obs.items()}
                      for k, obs in contexts.items()} for arm, contexts in mapping.items()}

    def primary(b):
        active, placed = metrics[b]["active/raster"], metrics[b]["placed/raster"]
        identity, other = names[:2], names[2:]
        id_emit = np.mean([active[k]["emission"] for k in identity], axis=0)
        other_emit = np.mean([active[k]["emission"] for k in other], axis=0)
        result = {"identity_digit_emission": id_emit, "unrelated_digit_emission": other_emit,
                  "selectivity": id_emit - other_emit,
                  "identity_accuracy": np.mean([active[k]["accuracy"] for k in identity], axis=0)}
        for k in names:
            for field in ("premature_rate", "real_prefix_digit_rate", "stem_nll", "tail_nll",
                          "answer_teacher_margin", "intermediate_teacher_margin"):
                if field in active[k]:
                    result[f"{k}/{field}_active_minus_placed"] = active[k][field] - placed[k][field]
            if k in other:
                result[f"identity_vs_{k}/emission"] = id_emit - active[k]["emission"]
        return result

    bank_primary = {b: primary(b) for b in rows}
    primary_all = {field: interval(bootstrap.sample(np.mean([row[field] for row in bank_primary.values()], axis=0)))
                   for field in next(iter(bank_primary.values()))}
    return {"records": hashes, "primary_across_banks": primary_all,
            "banks": {b: {"fixed_context_means": summarize(metrics[b]),
                          "primary": {f: interval(bootstrap.sample(v)) for f,v in bank_primary[b].items()},
                          "by_delay_means": {d: summarize(m) for d,m in conditions_by_delay[b].items()}} for b in rows},
            "notes": "All banks share images. CIs cluster image and retain all fixed contexts and banks. Fixed no-image "
                     "and empty-payload contexts are evaluated once per token sequence. NLL differences are in nats per token."}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("D2", "CF", "contexts"))
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--reference", type=Path)
    args = cli.parse_args()
    protocol = read(PROTOCOL)
    summary = contexts(args.folder, protocol) if args.mode == "contexts" else transplant(
        args.folder, protocol, args.mode, args.reference)
    payload = json.dumps(summary | {"protocol_sha256": digest(PROTOCOL)}, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
