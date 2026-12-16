# Isolated reviewer experiments

The working directory is the frozen study checkout at the commit or snapshot identified by [the original SHA-256 manifest](original_sha256.json). The isolated scripts import the established installer and checkpoint adapters from its root. The [final preservation receipt](final_preservation_verification.json) verifies the original file set and contents. The generated [result ledger](result_sha256.json) records the new source and result hashes.

## Inputs and protocols

- [Mixed contexts](protocol.json) and [cohort manifest](cohorts.json) record the separate development and official OptDigits test images, exact question strings, donor permutation and outcome thresholds. The failed runner and its outputs were archived together.
- [Reviewer protocol](reviewer_protocol.json) and [capacity amendment](capacity_amendment.json) fix the four hosts, reference construction, slot order controls, capacity ladder, mutation and mute controls, candidate training grid, and confidence-interval decision rule. The 154-slot reference bank is the established bank. Beyond it, the larger banks are seeded and nested until the width-limited final step. At doses below 154 the existing independent low-dose bank generator is used.
- Text evaluation uses the original 160 EWT sentences and one domain panel per host. Pythia has 23 eligible Pile validation prefixes. TinyStories has 96 sampled official validation story prefixes. Both BabyLM-family models use 96 public development prefixes, with 32 each from Switchboard, BNC Spoken and Simple Wikipedia. These BabyLM panels are domain proxies. The exact rows, fixture hashes, native perplexities and scored token counts are stored in the result JSON. Paired intervals use 3,000 sequence-bootstrap draws with seed 66941 and recompute token-weighted loss.
- The recognition ladder evaluates 256 clean Fashion-MNIST held-out garment images and the established OptDigits panel with 180 training-split images excluded from all prototype banks in the ladder. External rules use the identical images, prototypes and class set within each dose. A second OptDigits panel drawn from the official test split is used for the held-out positional transplant.

## Executed configurations

The DGX jobs used Python 3.12.16, Torch 2.15.0+cpu, Transformers 4.57.6, two intra-op threads and one inter-op thread. All model execution ran under Slurm with thread binding. The staged inputs and original model overlays used the `WSP_ARR_PORTABLE=1` path and the pre-existing digit, garment and arithmetic packers. Each arm verifies the original vocabulary head. The analytical experiments use inference mode. The gradient controls use temporary indexed weight parametrizations that are folded into the original-shaped tensors for held-out scoring.

| Job | Role | Entrypoint |
| --- | --- | --- |
| 46615, 46617 | Development positional diagnostics | `diagnose.sbatch` |
| 46618 | Closed mixed-context and composition branch | `archive/relay/run.sbatch` |
| 46620 | Normalization identities and numerical check | `normalization.sbatch` |
| 46621, 46622 | Input staging, then slot selection, initial dose ladder and norm audit | `reviewer_stage.sbatch`, `reviewer.sbatch` |
| 46623 | Four hosts, two initializations, three gradient seeds | `gradient.sbatch` |
| 46645 | GPT-BERT residual and head diagnostics | `bert.sbatch` |
| 46659 | Held-out positional donor controls | `heldout_diagnostic.sbatch` |
| 46661 | Matched corpus-specific capacity sweep and external baselines | `boundaries.sbatch` |
| 46665 | Triggered 3,072-channel TinyStories terminal check | `terminal.sbatch` |

The Slurm entrypoints derive the host and arm from the array index and operate in the staged `portable_probe` tree. Use a fresh output directory for replay because records are immutable once written. The [registered sweep source](archive/capacity_boundaries_original.py) preserves the exact runner used by 46661. Job 46665 used the same code path with the single-dose extension defined by [the terminal rule](terminal_capacity_rule.json). The [full tables](TABLES.md) are regenerated from the record JSON by `summarize.py`. This script verifies that each capacity record used the amendment, each reviewer row used the registered protocol, each array arm closed, and both information-transport diagnostics used the frozen cohort. `plot_capacity.py` reads the capacity ledger and exports the PDF and SVG figures. Both reporting scripts run without model inference.

The first BabyLlama development task, 46615_0, exited before inference when the two array workers attempted to stage the same file. Job 46617 repeated the original diagnostic after staging. The [Slurm receipt](slurm_closeout.txt) includes both exits.
