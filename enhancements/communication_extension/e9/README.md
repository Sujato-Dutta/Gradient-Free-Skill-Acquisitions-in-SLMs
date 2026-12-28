# E9 instruction-tuned replication

E9 uses [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) at revision
`7ae557604adf67be50417f59c2c2f167def9a775`. The expected count is 494,032,768
unique parameters, including the tied embedding and vocabulary projection once.
The runner checks the count and tying after loading and verifies the vocabulary
weights and parameter count after the analytical edits. Its source receipt lists
SHA-256 hashes for all model and tokenizer files.

## Stage A

The CPU feasibility run uses a single bank of forty OptDigits training
prototypes. The analytical value fit, gain selection, and final evaluation
use separate raster roles. Final evaluation uses eighty examples from the
official OptDigits test split and two question formulations withheld from
gain selection. The QA panel contains 24 fixed multiple-choice questions.
Scores use the first unrestricted vocabulary token after the published chat
prefix. The retention panel pairs native and edited teacher-forced losses
on EWT, GUM, WikiText-2 and held-out stories. Digit, garment and dot-product
scores separately audit the installed MLP computations.

The local edit reuses the existing gated-MLP installer on layers 21 and 22
in zero-based indexing. It maps each raster into one input embedding. The
communication edit uses layer 23. Qwen has fourteen query heads and two
shared value groups, with seven query heads per group. On construction
examples, the fit measures the prototype circuit's causal residual write by
muting its output columns. It selects the group with higher mean image
attention. Given mean image attention $a_h$ and output map $O_h$ for
each query head in that group, the fit projects the residual write onto
$\bar O=(\sum_h a_h O_h)/(\sum_h a_h)$. It then fits the projected targets from
image states using the established protected ridge regression. The fitted
correction changes the existing shared V rows. Native softmax attention
controls their use across all seven associated query heads.

Selection uses the registered development gains and a development-only
question formulation. The locked Stage A gates require native QA of at
least 75%, local unrestricted digit accuracy of at least 65%, delayed
retrieval of at least 40%, and a lower paired confidence bound of at least
five points over placement, class-shuffled, text-only and muted controls.
The pure-text perplexity upper bound is 1.05. The permitted declines are
five points on native QA and three points on any installed local task.

## Stage B and C handoff

Stage B uses three independently sampled banks and the frozen E5 prompt
families. The primary distribution-shift comparison uses 100 balanced
official OptDigits test rasters and 100 balanced frozen MNIST rasters,
with 10 cases per digit in each dataset. The legacy E5 OptDigits panel
omits digit 6. The exclusion manifest checks the raster digest against
Stage A and construction images. Paired comparisons preserve the raster
order, continuation target and template across arms. Run all nine
donor–recipient assignments on each dataset. Label switches require a verified
local decision change for eligibility. Report recipient preference, switches
versus sham and shuffled controls, and muting results separately for relevant
and unrelated contexts.

Stage C uses the same shared V rows as the analytical edit and the associated
Q rows. Report their exact editable counts and maintain the tied head. Train
on the separate construction split with retrieval and distribution-preservation
objectives. Compare each seed with the analytical gain frontier at matched
retrieval. Retain bootstrap matching support, no-crossing counts and the pure-text
and local-task retention checks. Compute requirements will be measured on the
small pilot before any longer GPU submission.

## Slurm

The checkpoint download completed in job `3719076` and passed the published
weight digest. Job `3719096` verified the loaded parameter count and tying,
then stopped at the native QA gate. Qwen2.5-0.5B-Instruct scored 15/24 against
the fixed minimum of 18/24. Seven misses were wrong option letters and two
began with prose. The QA-only result is archived as `records/stage_a.json`.

The single fallback is
[Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306),
with 1,543,714,304 expected unique parameters. It retains the Qwen2 architecture
and uses the same tasks, prompts, gains, paired controls and gates. The
checkpoint and two-thread feasibility jobs are `3719117` and `3719118`.
Artifacts are isolated under `qwen25_15b_fallback`. A passing run writes
`records/stage_a.pt` with the exact existing-parameter changes and input map.
Stage B depends on the scientific gate in the feasibility record. E4 is
permanently suspended for this submission.

The fallback passed native QA with 23/24. Its first placement measurements
showed zero unrestricted digit recognition and zero prototype-vote accuracy.
All five registered value-edit gains scored zero on development retrieval.
The placement checks for text perplexity and QA passed. CPU job `3719223`
is conditional on the completed Stage A record and traces the incoming
residual and prototype gates. It compares the original route with restoring
the same raster embedding immediately before the geometry or prototype
block. These are diagnostic interventions.

CPU job `3719237` traces the post-attention residual on the 50 frozen
development rasters at every Qwen layer. It projects each residual back
through the unchanged input map and records pixel reconstruction error
with and without scalar alignment, marker activation, decoded prototype
similarities, and the positive-channel fraction under the fixed compiled
prototype read. It records the actual geometry and prototype write norms
relative to the local residual where those circuits are installed.
Hypothetical reads at other layers and residual restorations are
diagnostics. Recovery requires an ordinary forward pass with permanent
weights and the original raster embedding interface.

The completed trace found that the decoded features chose the correct
nearest prototype on 44/50 development rasters throughout all 28 layers.
At the prototype layer, the median scale-aligned pixel error was 0.0684,
the median marker gain was 1.090, and median best correct and incorrect
prototype similarities were 0.9265 and 0.8533. Zero of 2,000 prototype
preactivations were positive. The median of the per-image maxima was
−40.95, and the median prototype-write norm was (1.99	imes10^{-17})
of the residual norm. The decoded nearest-prototype result is a diagnostic
of the recovered raster coordinates.

Job `3719245` stages one permanent correction behind both diagnostics.
It fits a shared offset to the existing geometry and prototype gate rows
in the two-dimensional span of the raster marker and homogeneous
directions. The fit uses unlabeled image activations from the construction
split and protects text and unrelated task activations with ridge
regularization. An equal offset within each bank of gates preserves the
ranking of the prototype preactivations on each raster. The correction
rewrites two existing gate banks. Evaluation pairs
the original and recalibrated circuits on 80 new OptDigits test rasters
that exclude both the previous pilot and the planned Stage B evaluation.
The run measures local vocabulary and prototype-vote accuracy, auxiliary
tasks, QA and paired perplexity. A single analytical attention gain of
1/32 is evaluated only if the local feasibility and retention gates pass.

The original held-out pilot finished with 5.21% delayed retrieval and a
worst text-perplexity upper confidence bound of +0.89%. Residual restoration
before the geometry block recovered 73.75% unrestricted recognition and
76.25% internal prototype accuracy on the original 80 pilot rasters.
Restoration immediately before the prototype block reached 26.25% and
31.25%, respectively. The ordinary compiled circuit scored zero on both
measures. The earlier restoration reaches the geometry block and produces
the larger effect. Job `3719245` stopped
before applying the permanent correction because the runner omitted the
existing `fit_bindings` import. Job `3719718` retries the same correction
with the import restored.

Job `3719718` exited before model loading because the relocated script
could not import the raster-digest helper. Job `3720046` includes the
helper in the checksum-verified package and ran the same calibration.

## E9 outcome

The permanent correction finished in job `3720046`. On 80 fresh OptDigits
test rasters, unrestricted digit accuracy rose from 0/80 to 25/80
(31.25%, paired 95% interval for the gain 22.50–40.03 percentage points).
Internal prototype accuracy rose from 0/80 to 27/80 (33.75%, paired
interval 23.75–43.75 points). The corrected model used the existing input
interface and a standard forward pass.

On construction rasters, positive gate preactivations rose from 0.23%
to 49.61% for geometry and from 3.44% to 13.97% for digit prototypes.
Protected calibration inputs had zero positive preactivations for both
gate banks after the correction. QA fell from 23/24 to 22/24. The largest
perplexity upper confidence bound was +0.89% on GUM. Both measures passed
their retention criteria.

Digit recognition missed the 65% gate by 33.75 percentage points.
The permanent edit partly restored local computation. The earlier
residual-restoration diagnostic used the original pilot rasters and
measured the behavior of an activation intervention. The run ended at
the local gate, which closes E9 before Stages B and C. The verified
result is `qwen25_15b_fallback/records/gate_recovery.json`.
