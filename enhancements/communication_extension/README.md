# Communication extension

This directory contains the registered E1–E5 extension. The manuscript, original
checkpoints, earlier results and prior experiment code remain frozen. The
protocol, exact prompt strings and raster manifests are checked by SHA-256 before
evaluation. Analyses use the archived stock vocabulary projection.

## Runs and decisions

| Stage | Initial implementation | Progression rule |
| --- | --- | --- |
| E1 | BabyLlama and TinyStories, banks 60013 and 60017 | Report native attention, geometry, value decoding, and downstream oracle comparisons by head and delay. |
| E2 | Matched BabyLlama development screen with 1, 2, 4 and 8 heads | Apply the common gate across both banks before any five-bank confirmation or architecture expansion. |
| E3 | Five frozen TinyStories banks with disjoint fitting and evaluation rasters | Advance only if the registered relevance and mixed-context criteria pass. |
| E4 | Registered conditional experiment | Await E3 before choosing a permanent edit construction. |
| E5 | 140 locked prompt families, OptDigits and independently reserved MNIST | Save baseline-competent rows before enabling any permanent or diagnostic arm. |

OptDigits has 108 eligible training-source rasters after excluding historical
IDs and exact-raster collisions from the registered campaign and the official
test source. No eligible OptDigits example of digit 6 remains. Report its class
support with every aggregate. MNIST is an additional cross-source evaluation.
The pre-submission replay of the historical gate sampling excluded one
previously evaluated MNIST image from E5 and one from the conditional E4 reserve.
The audited manifest records their deterministic replacements and the original
manifest digest. The prompts and OptDigits panel are identical across manifests.

The E1 comparison reuses the original two development banks. The E3 probe uses
the first eight construction rasters per digit and the previous development
selection cohort, with separately authored question families. E3 estimates
diagnostic accessibility on those images. E5 uses separate image and prompt
manifests. Its OptDigits results do not establish writer-level disjointness.

## Archived evidence motivating E1

The earlier two-bank trace in `../gpu_campaign/runs/3712625` recorded mean
image-token attention of 4.21% and 4.40% for BabyLlama's selected head, compared
with 76.78% and 78.43% for TinyStories. Correct-donor value injection reached
46.4% and 46.8% on BabyLlama, compared with 75.4% and 75.6% on TinyStories.
These are historical diagnostics. They motivate a crossed comparison between
attention access, value encoding, and downstream readout on the same banks.

## Artifacts

- `protocol.json` records the campaign thresholds, order, and compute conditions.
- `prompt_catalog.json`, `locked_inputs.json` and `audit_mnist_gate_replay.json`
  record exact prompts, source data hashes and raster roles. The runners verify
  both manifests and the link between them.
- `e2_development_design.json` freezes the BabyLlama development comparison.
- `cpu_extension.sbatch` launches two-thread Slurm tasks. Use the original local
  checkpoints and a distinct output directory. Each runner opens new result
  files exclusively.
- `summarize_gates.py` checks the evidence required for E2 and E4 progression.
  `summarize_e5.py` resamples prompt families and class-stratified images in
  matched comparisons while keeping the five banks fixed.

Diagnostic interventions use hooks and are reported separately from permanent
edits. F5's rank-one control is an archived failed-gate pilot; applying the same
edit to other recipients estimates transfer of that fixed intervention.
