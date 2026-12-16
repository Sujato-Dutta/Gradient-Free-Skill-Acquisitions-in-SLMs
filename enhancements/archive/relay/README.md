# Closed relay and composition branch

The two original DGX tasks tested uniform causal attention and restored native query/key attention with identical compiled reads, values and writes. Neither host met the registered causal or language-retention requirements. The runner, weight-construction source, submission script, logs and numerical results are preserved here. Candidate weights were evaluated in memory and were never serialized. The positional diagnostics use the frozen checkpoints and are kept with the active evidence under `enhancements/`.

The archived Python files originally ran alongside `data.py` at `enhancements/`. The closed-run protocol and cohort manifest remain there. See [the isolated report](../../REPORT.md) for the causal controls and [the derivations](../../METHOD.md) for the weight construction.
