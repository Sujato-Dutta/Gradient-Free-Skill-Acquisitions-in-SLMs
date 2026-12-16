"""Measure separate native, reconstruction, muted, and active retention at each dose."""

import argparse

from arr_followup import banks, bind_bank, primary, slim_text
from inference import torch
from multimodal_data import garment_cohorts
from multimodal_robustness import conventional
from replication_core import text_nll
from replication_data import image_sets
from replication_inventory import digest
from replication_study import capacity_fit

from data import HERE, read, write_once
from reviewer import HOSTS, OUT, NestedBanks, budgets, context, report


AMENDMENT = HERE/"capacity_amendment.json"
TERMINAL_RULE = HERE/"terminal_capacity_rule.json"


def measurement(host, cohorts):
    return {name: text_nll(host, batch)[0] for name, batch in cohorts.items()}


def mark(retention):
    low, high = retention["ci95"]
    return "pass" if high <= 1.05 else "fail" if low > 1.05 else "inconclusive"


@torch.inference_mode()
def run(name, terminal=False):
    host, task, recovery, traces, _, text = context(name)
    width = host.blocks[5].writes.shape[1]
    early_width = host.blocks[4].writes.shape[1]
    digit, digit_y, _ = image_sets()["optdigits_writer_pool"]
    garment = garment_cohorts()[2]["clean"]
    garment_y = torch.arange(4).repeat_interleave(64)
    gallery = NestedBanks()
    low = read(AMENDMENT)["low_doses"]
    evaluated, status = [], {"ewt": {}, "domain": {}}
    schedule = (*map(tuple, low["prototypes_digit_garment"]), *budgets(width))
    tags = {"amendment_sha256": digest(AMENDMENT)}
    if terminal:
        prior = read(OUT/name/"boundaries_completed.json")
        rule = read(TERMINAL_RULE)["dose"]
        if (name != "tinystories" or prior["doses"][-1] != "capaxis_3112.json"
                or all(d["first_failing"] is not None for d in prior["boundaries"].values())
                or width != rule["final_slots"]):
            raise ValueError("Registered terminal condition has not been met")
        evaluated = prior["doses"].copy()
        status = {k: v["classifications"].copy() for k,v in prior["boundaries"].items()}
        schedule = ((rule["digit_prototypes"], rule["garment_prototypes"]),)
        tags["terminal_rule_sha256"] = digest(TERMINAL_RULE)
    for digits, apparel in schedule:
        total = 82 + digits + apparel
        path = OUT/name/f"capaxis_{total}.json"
        if path.exists():
            value = read(path)
        else:
            host.reset()
            if total < 154:
                a,b,inventory = banks(low["bank_seed"], (digits,apparel))
                refs = {"digit": a, "apparel": b}
            else:
                refs, inventory = gallery.sample(digits, apparel)
            selected, gates = bind_bank(host, task, recovery, traces, refs["digit"], refs["apparel"])
            counts = {i: len(fit[0]) for i, fit in selected.items()}
            host.verify_head()
            scores = primary(host, task)
            active = measurement(host, text.tokens)
            for layer, slots in selected.items():
                host.blocks[layer].writes[:, slots[0]] = 0
            mute = measurement(host, text.tokens)
            host.reset()
            matched = capacity_fit(recovery, counts)
            for layer, plan in matched.items():
                if not torch.equal(plan[0], selected[layer][0]):
                    raise ValueError("Reconstruction control selected different slots")
                recovery[layer].apply(plan)
            rebuilt = measurement(host, text.tokens)
            host.verify_head()
            retention = {}
            for corpus, (base, sizes) in text.native.items():
                f, m, r = active[corpus], mute[corpus], rebuilt[corpus]
                measures = {"active/native": slim_text(f, base, sizes),
                            "reconstruction/native": slim_text(r, base, sizes),
                            "muted/native": slim_text(m, base, sizes),
                            "muted/reconstruction": slim_text(m, r, sizes),
                            "active/muted": slim_text(f, m, sizes)}
                reconstructed = (measures["reconstruction/native"]["nll_delta"] +
                                 measures["muted/reconstruction"]["nll_delta"] + measures["active/muted"]["nll_delta"])
                if abs(reconstructed - measures["active/native"]["nll_delta"]) > 1e-9:
                    raise ArithmeticError("Paired interference decomposition did not close")
                retention[corpus] = measures
            external = {}
            for mode, raster, labels in (("digit",digit,digit_y),("apparel",garment,garment_y)):
                outside = conventional({"clean":raster}, labels, *refs[mode], task.source.spec["strength"],
                                       task.source.spec["cutoff"])
                external[mode] = {key: result["clean"] for key,result in outside.items()}
            degrees = {"early": counts[4]/early_width, "final": counts[5]/width}
            value = report(host, {**tags, "slots": {"early":counts[4],"final":counts[5]},
                                  "layer_width": {"early":early_width,"final":width}, "fractions": degrees,
                                  "reference_inventory": inventory, "gate_calibration": gates, "tasks": scores,
                                  "external": external, "retention": retention, "domain_provenance": text.provenance},
                           "capacity_axis")
            write_once(path, value)
        evaluated.append(path.name)
        for corpus in status:
            status[corpus][str(total)] = mark(value["retention"][corpus]["active/native"])
        print(name, total, value["fractions"]["final"], {k: v[str(total)] for k,v in status.items()}, flush=True)
        if total >= 254 and all("fail" in x.values() for x in status.values()):
            break
    outcomes = {}
    for corpus, labels in status.items():
        outcomes[corpus] = {"last_passing": next((int(b) for b,s in reversed(list(labels.items())) if s=="pass"), None),
                            "first_failing": next((int(b) for b,s in labels.items() if s=="fail"), None),
                            "first_not_certified": next((int(b) for b,s in labels.items() if s!="pass"), None),
                            "classifications": labels}
    summary = OUT/name/("boundaries_with_terminal.json" if terminal else "boundaries_completed.json")
    if not summary.exists():
        write_once(summary, report(host, {**tags, "doses": evaluated,
                                         "boundaries": outcomes}, "capacity_boundaries"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", choices=HOSTS)
    parser.add_argument("--terminal", action="store_true")
    args = parser.parse_args()
    run(args.host, args.terminal)
