"""Verify the closed experimental ledger and render a reproducible result summary."""

import hashlib
import json
import math
from pathlib import Path
import statistics


HERE = Path(__file__).resolve().parent
OUT = HERE / "reviewer_results"
RELAY = HERE / "archive" / "relay"
HOSTS = ("pythia", "gptbert", "tinystories", "babyllama")
NAMES = ("garment", "digit", "arithmetic")
TASKS = ("apparel", "digit", "dot")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_boundaries(folder):
    extended = folder/"boundaries_with_terminal.json"
    return read(extended if extended.exists() else folder/"boundaries_completed.json")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pct(value):
    return f"{100*value:.1f}%"


def layer_fraction(record, layer):
    return f"{record['slots'][layer]}/{record['layer_width'][layer]} ({100*record['fractions'][layer]:.2f}%)"


def cell(row, key, metric="greedy"):
    score = row["tasks"][key][metric]
    return score["correct"] / score["n"]


def ci(row):
    low, high = row["ci95"]
    return f"{row['ppl_ratio']:.4g} [{low:.4g}, {high:.4g}]"


def header(fields):
    return ["| " + " | ".join(fields) + " |", "| " + " | ".join(["---"]*len(fields)) + " |"]


def row(*fields):
    return "| " + " | ".join(map(str, fields)) + " |"


def verify_capacities(folder, summary):
    measured = {"ewt": {}, "domain": {}}
    for file in summary["doses"]:
        result = read(folder/file)
        total = sum(result["slots"].values())
        assert file == f"capaxis_{total}.json"
        for layer, count in result["slots"].items():
            assert result["fractions"][layer] == count/result["layer_width"][layer]
        for mode in ("apparel", "digit"):
            installed_n = result["tasks"][mode]["choice"]["n"]
            assert all(external["n"] == installed_n for external in result["external"][mode].values())
        for corpus, retention in result["retention"].items():
            for properties in retention.values():
                assert math.isclose(properties["edited_ppl"]/properties["native_ppl"], properties["ppl_ratio"])
            active = retention["active/native"]
            parts = (retention[k]["nll_delta"] for k in
                     ("reconstruction/native", "muted/reconstruction", "active/muted"))
            assert math.isclose(active["nll_delta"], sum(parts), rel_tol=0, abs_tol=1e-9)
            low, high = active["ci95"]
            measured[corpus][str(total)] = "pass" if high <= 1.05 else "fail" if low > 1.05 else "inconclusive"
    for corpus, observed in measured.items():
        decision = summary["boundaries"][corpus]
        assert decision["classifications"] == observed
        assert decision["last_passing"] == max((int(k) for k,v in observed.items() if v == "pass"), default=None)
        assert decision["first_failing"] == min((int(k) for k,v in observed.items() if v == "fail"), default=None)
        assert decision["first_not_certified"] == min((int(k) for k,v in observed.items() if v != "pass"), default=None)


def verify():
    hashes = {}
    protocol = digest(HERE/"reviewer_protocol.json")
    baseline = digest(HERE/"protocol.json")
    cohort = digest(HERE/"cohorts.json")
    amendment = digest(HERE/"capacity_amendment.json")
    terminal_rule = digest(HERE/"terminal_capacity_rule.json")
    for host in HOSTS:
        folder = OUT/host
        assert len(list(folder.glob("selection_*.json"))) == 5, host
        assert len(list(folder.glob("long_gradient_*.json"))) == 6, host
        summary = read(folder/"capacity_completed.json")
        assert len(summary["doses"]) >= 2
        assert set(summary["doses"]) == {p.name for p in folder.glob("dose_*.json")}
        original_boundary = read(folder/"boundaries_completed.json")
        boundary = read_boundaries(folder)
        assert len(boundary["doses"]) >= 5
        assert set(boundary["doses"]) == {p.name for p in folder.glob("capaxis_*.json")}
        if host == "tinystories":
            assert boundary["doses"] == original_boundary["doses"] + ["capaxis_3152.json"]
        else:
            assert boundary == original_boundary
        verify_capacities(folder, boundary)
        assert (folder/"detectability.json").is_file()
        for file in sorted(folder.glob("*.json")):
            d = read(file)
            assert d["protocol_sha256"] == protocol, file
            assert d["execution"]["intra_op"] == 2 and d["execution"]["slurm_job"], file
            if file.name in (*boundary["doses"], "boundaries_completed.json", "boundaries_with_terminal.json"):
                assert d["amendment_sha256"] == amendment, file
            if file.name in ("capaxis_3152.json", "boundaries_with_terminal.json"):
                assert d["terminal_rule_sha256"] == terminal_rule, file
            hashes[file.relative_to(HERE).as_posix()] = digest(file)
    assert (OUT/"gptbert"/"causal_recognition.json").is_file()
    for host in ("babyllama","tinystories"):
        for stage in ("diagnostic","results","heldout_transplant"):
            file = (RELAY if stage == "results" else HERE)/f"{host}_{stage}.json"
            result = read(file)
            assert result["cohort_sha256"] == cohort
            assert result["execution"]["intra_op"] == 2
            if stage == "results":
                assert result["protocol_sha256"] == baseline
            hashes[file.relative_to(HERE).as_posix()] = digest(file)
    for name in ("cohorts.json","protocol.json","reviewer_protocol.json","normalization_checks.json",
                 "offline_audit.json","original_sha256.json","final_preservation_verification.json",
                 "capacity_amendment.json","terminal_capacity_rule.json"):
        hashes[name] = digest(HERE/name)
    for source in sorted(HERE.glob("*.py")) + sorted(HERE.glob("*.sbatch")):
        hashes[source.name] = digest(source)
    for source in sorted(RELAY.iterdir()):
        hashes[source.relative_to(HERE).as_posix()] = digest(source)
    original_runner = HERE/"archive"/"capacity_boundaries_original.py"
    hashes[original_runner.relative_to(HERE).as_posix()] = digest(original_runner)
    for name in ("REPORT.md", "METHOD.md", "NOVELTY.md", "REPRODUCIBILITY.md", "slurm_closeout.txt"):
        hashes[name] = digest(HERE/name)
    for prefix in ("capacity_retention", "capacity_prototypes"):
        for suffix in ("pdf", "svg"):
            figure = HERE/"figures"/f"{prefix}.{suffix}"
            hashes[figure.relative_to(HERE).as_posix()] = digest(figure)
    assert digest(HERE/"causal_recognition.json") == digest(OUT/"gptbert"/"causal_recognition.json")
    assert not read(HERE/"final_preservation_verification.json")["changed_or_missing"]
    assert not read(HERE/"final_preservation_verification.json")["added_outside_enhancements"]
    return hashes


def relay():
    fields = ("Host", "Selector", "Digit", "Parity", "Compare", "Shuffled all", "Text-only all", "EWT PPL ratio", "GUM PPL ratio")
    lines = ["## Mixed contexts", "", *header(fields)]
    for host in ("babyllama","tinystories"):
        value = read(RELAY/f"{host}_results.json")
        for arm, r in value["variants"].items():
            acc = r["task_scores"]["installed"]
            values = [f"{acc[k]['greedy']}/{acc[k]['n']}" for k in ("identity","parity","comparison")]
            baselines = [f"{r['task_scores'][k]['all']['greedy']}/840" for k in ("shuffled","text_only")]
            lines.append(row(host, arm, *values, *baselines, ci(r["text_retention"]["ewt"]),
                             ci(r["text_retention"]["gum"])))
    return lines


def selection():
    fields = ("Host", "Selection", *NAMES, "EWT PPL ratio", "Domain PPL ratio")
    lines = ["## Matched 154-slot selection", "", *header(fields)]
    for host in HOSTS:
        for file in sorted((OUT/host).glob("selection_*.json")):
            result = read(file)
            lines.append(row(host, result["name"], *(pct(cell(result, k)) for k in TASKS),
                             ci(result["retention"]["ewt"]), ci(result["retention"]["domain"])))
    return lines


def capacity():
    fields = ("Host", "Slots", "Garment / external pixel 1-NN", "Digit / external pixel 1-NN",
              "Arithmetic", "EWT PPL ratio", "Domain PPL ratio")
    lines = ["## Capacity ladder", "", "The two visual pairs use forced-choice percentages. Arithmetic uses unrestricted accuracy.",
             "", *header(fields)]
    for host in HOSTS:
        summary = read(OUT/host/"capacity_completed.json")
        for filename in summary["doses"]:
            result = read(OUT/host/filename)
            visual = []
            for mode in ("apparel","digit"):
                nn = result["external"][mode]["pixel_cosine_1nn"]
                visual.append(f"{pct(cell(result, mode, 'choice'))} / {pct(nn['correct']/nn['n'])}")
            r = result["retention"]
            lines.append(row(host, sum(result["slots"].values()), *visual, pct(cell(result,"dot")),
                             ci(r["ewt"]), ci(r["domain"])))
    return lines


def boundaries():
    fields = ("Host", "Corpus", "Early MLP", "Largest tested pass", "First tested fail",
              "First dose without certified retention", "Highest dose tested")
    lines = ["## Tested retention boundaries", "",
             "A pass has upper 95% bound ≤1.05. A clear fail has lower bound >1.05. Boundaries are tested doses. "
             "Each cell gives the total slots, final-layer fraction, and active/native perplexity ratio with its interval.",
             "", *header(fields)]
    for host in HOSTS:
        folder = OUT/host
        summary = read_boundaries(folder)
        records = {int(Path(file).stem.split("_")[-1]): read(folder/file) for file in summary["doses"]}
        for corpus, outcome in summary["boundaries"].items():
            def describe(dose):
                if dose is None:
                    return "None observed"
                picked = records[dose]
                return f"{dose}, {layer_fraction(picked, 'final')}, {ci(picked['retention'][corpus]['active/native'])}"

            early = layer_fraction(next(iter(records.values())), "early")
            lines.append(row(host, corpus, early, *(describe(outcome[k]) for k in
                             ("last_passing", "first_failing", "first_not_certified")), describe(max(records))))
    return lines


def contrasts():
    fields = ("Host", "Total slots", "Final MLP", "Corpus", "Reconstruction/native", "Muted/native",
              "Active/native", "Muted/reconstruction", "Active/muted", "Decision")
    lines = ["## Matched retention decomposition", "",
             "Each ratio has a paired 95% interval. The last two ratios isolate the effects of replacing reads "
             "under muted writes and subsequently enabling the installed writes, respectively.", "", *header(fields)]
    for host in HOSTS:
        folder = OUT/host
        summary = read_boundaries(folder)
        for file in summary["doses"]:
            result = read(folder/file)
            total = sum(result["slots"].values())
            for corpus, ret in result["retention"].items():
                lines.append(row(host, total, pct(result["fractions"]["final"]), corpus,
                                 *(ci(ret[k]) for k in ("reconstruction/native", "muted/native", "active/native",
                                                        "muted/reconstruction", "active/muted")),
                                 summary["boundaries"][corpus]["classifications"][str(total)]))
    return lines


def prototype_controls():
    classifiers = ("pixel_cosine_1nn", "frequency_cosine_1nn", "geometric_cosine_1nn", "geometric_threshold_vote")
    lines = ["## Same-bank prototype comparisons", "",
             "Scores give the numbers of correct predictions. The test panels contain 256 garment and 180 digit examples. "
             "All visual comparisons use forced choice except the LM greedy column. The final column gives unrestricted arithmetic accuracy.",
             "", *header(("Host", "Total slots", "Final MLP", "Task", "LM greedy", "LM choice", "Pixel 1-NN",
                          "Frequency 1-NN", "Geometric 1-NN", "Threshold vote", "Arithmetic"))]
    for host in HOSTS:
        folder = OUT/host
        for file in read_boundaries(folder)["doses"]:
            result = read(folder/file)
            for mode in ("apparel", "digit"):
                lines.append(row(host, sum(result["slots"].values()), pct(result["fractions"]["final"]), mode,
                                 result["tasks"][mode]["greedy"]["correct"], result["tasks"][mode]["choice"]["correct"],
                                 *(result["external"][mode][name]["correct"] for name in classifiers),
                                 pct(cell(result,"dot"))))
    return lines


def gradient():
    fields = ("Host", "Start", "Garment median", "Digit median", "Arithmetic median", "EWT passes", "Domain passes", "Both")
    lines = ["## Longer gradient controls", "", *header(fields)]
    for host in HOSTS:
        for start in ("random","analytical"):
            group = [read(p) for p in (OUT/host).glob(f"long_gradient_{start}_*.json")]
            acc = [pct(statistics.median(cell(r,k) for r in group)) for k in TASKS]
            counts = [sum(r["retention"][k]["ci95"][1] <= 1.05 for r in group) for k in ("ewt","domain")]
            both = sum(all(cell["ci95"][1] <= 1.05 for cell in r["retention"].values()) for r in group)
            lines.append(row(host,start,*acc,*(f"{n}/{len(group)}" for n in (*counts,both))))
    return lines


def gradient_runs():
    fields = ("Host", "Start", "Seed", "Step", "LR", "KL weight", "Cal. passes", *NAMES,
              "EWT PPL ratio", "Domain PPL ratio")
    lines = ["## Gradient snapshots selected before held-out scoring", "", *header(fields)]
    for host in HOSTS:
        for source in sorted((OUT/host).glob("long_gradient_*.json")):
            d = read(source)
            sel = d["selection"]
            lines.append(row(host, d["initialization"], d["seed"], sel["step"], sel["lr"], sel["kl_weight"],
                             d["calibration_feasible"], *(pct(cell(d,k)) for k in TASKS),
                             ci(d["retention"]["ewt"]), ci(d["retention"]["domain"])))
    return lines


def gpt():
    lines = ["## GPT-BERT causal diagnosis", "",
             *header(("Overlay", "Group", "Frozen", "Direct normalized term", "Optical residual patch",
                       "Maximum tested head-only axis", "Maximum tested head-axis injection"))]
    data = read(OUT/"gptbert"/"causal_recognition.json")
    for arm, cohorts in data["arms"].items():
        for name, r in cohorts.items():
            cases = r["head_axis_diagnostic"].values()
            a = r["checkpoint"]
            impacts = []
            for method in ("direct_only","ideal_feature_rowspace_patch"):
                impacts.append("—" if method not in r else f"{r[method]['greedy']}/{a['n']}")
            lines.append(row(arm,name,f"{a['greedy']}/{a['n']}",*impacts,
                             f"{max(x['isolated_head_axis']['greedy'] for x in cases)}/{a['n']}",
                             f"{max(x['injected_head_axis']['greedy'] for x in cases)}/{a['n']}"))
    return lines


def detectability():
    lines = ["## Weight-norm detectability", "",
             *header(("Host","Overlay","Layer","Read-norm AUC","Write-norm AUC",
                       "Paired write-change AUC","Boolean write ranks"))]
    for host in HOSTS:
        data = read(OUT/host/"detectability.json")["overlays"]
        for arm, layers in data.items():
            for layer, result in layers.items():
                lines.append(row(host,arm,layer, f"{result['read']['absolute']['auroc']:.3f}",
                                 f"{result['write']['absolute']['auroc']:.3f}",
                                 f"{result['write']['paired_change']['auroc']:.3f}",
                                 ", ".join(map(str,result.get("boolean_write_ranks_descending",()))) or "—"))
    return lines


if __name__ == "__main__":
    ledger = verify()
    lines = ["# Isolated quantitative results",
             "",
             "Perplexity entries are edited/native ratios with paired 95% intervals. Domain panels are host-specific.",
             "",
             "Four architectures are included in the reviewer extension. The preregistered relay stops after the two primary hosts.",
             ""]
    for section in (relay,selection,boundaries,contrasts,prototype_controls,capacity,gradient,gradient_runs,gpt,detectability):
        lines.extend(section())
        lines.append("")
    with (HERE/"TABLES.md").open("x",encoding="utf-8") as handle:
        handle.write("\n".join(lines)+"\n")
    with (HERE/"result_sha256.json").open("x",encoding="utf-8") as handle:
        json.dump(ledger,handle,indent=2)
        handle.write("\n")
    print(f"Verified {len(ledger)} artifacts")
