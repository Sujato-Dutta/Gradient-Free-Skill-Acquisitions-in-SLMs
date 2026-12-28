# Second-review launch

The additions run in the isolated Lonestar6 CPU campaign directory recorded
in `launch_62621.md`. The fixed thread budget is two CPU threads per run.

| Stage | Slurm job | Execution |
| --- | ---: | --- |
| E1 | 3714985 | Four completed host-by-bank comparisons |
| E2 | 3715039 | Both BabyLlama V-only screens, then the matched access-repair comparison on the same banks |
| E3 | 3715001 | All five TinyStories banks, with prompt-completion and lexical diagnostics |
| E5 | 3714987 | All five TinyStories banks on both datasets |
| E5 competency and continuation KL | 3715011 | Pilot on bank 60101 and OptDigits |
| E6 gain frontier | 3715000 | All five banks, both value fits and ten gains with a shared zero control |
| E6 paired frontier analysis | 3715022 | Runs after all gain-sweep tasks complete successfully |
| E7 selective training | 3715010 | Selective V, bank 60101, seed 62721, full registered optimizer grid |
| E7 analytical and old-objective controls | 3715021 | Analytical V and all three AdamW seeds on bank 60101 |
| E8 unwanted-response attribution | 3715014 | Counterfactual value edit on bank 60101 and OptDigits, with all donor banks |

## December 27 verification and continuation

The overnight jobs completed the five-bank E6 sweep and its paired analysis,
all five E3 banks, both E2 V-only screens, the E7 pilot and controls, and
the E8 OptDigits pilot. The verified transfer archive is `snapshot_0956.tar.gz`
with SHA-256 `63bf1153ab2e77b328e324d988482658e98100f7b4d7e061d6e1476f55688ea6`.

At 34.34% and 51.51% matched retrieval, the counterfactual edit reduced
unrelated continuation loss by 0.402 [0.352, 0.453] and 0.375 [0.325, 0.440]
nats/token. At all three registered matched retrieval points, the intervals
for the change in unrelated digit emission included zero. The complete
results and plots are in `snapshot_0956`.

At the pooled retrieval targets, continuation loss declined in all five
banks at 34.34% retrieval and in four of five at 51.51%. Each observed
decline at these two targets had a bank-level paired 95% interval below
zero. At 51.51%, bank 60103 had a difference of +0.018 nats/token.
The bank-level estimates and interpolation support are recorded in
`snapshot_0956/e6_bank_consistency.json`.

On E8 bank 60101, muting the installed classifier lowered unwanted digit
emission from 80% to 0% on unrelated factual prompts, and reduced story
continuation loss by 1.249 [1.002, 1.513] nats/token. The selective V pilot
reached 53.47% development retrieval and +1.382 nats/token excess loss.
The analytical value edit reached 54.58% and +3.390 nats/token on the
same data. E3 probes recognized task relevance, but no qualified
representation reached the required retrieval floor. E4 remains on hold.

| Job | Scope |
| --- | --- |
| 3716451 | Resume the three missing MNIST arms for E5 bank 60101 |
| 3716453 | Summarize the full E5 panel after 3716451 completes |
| 3716461 | Complete the three registered E7 seeds for each selective arm on bank 60101 |
| 3716464 | Run original and counterfactual E8 across both datasets and all five banks |
| 3716469 | Run the E2 access comparison on both development banks |

E2's original wrapper contained a stray argument and its first retry hit a
missing trace import. Both fixes were staged for the access-only retry.
The completed V-only results were retained.

## Selective evaluation and shuffled controls

The E7 held-out comparison scores each method and seed on the fixed E5
prompt and raster panel. The matching analysis interpolates the analytical
gain sweep at each trained checkpoint's observed retrieval and resamples
identical images and prompt families for the analytical and trained arms.
Local digit, garment and dot-product scores and corpus perplexity are
recorded for each checkpoint.

The E8 shuffled-raster control reassigns predictions across the evaluation
images within the same prompt and delay using a fixed derangement. Each
trial has one independently scored raster, so this is equivalent to
reordering raster inputs while holding scored identities fixed. On the
OptDigits pilot, the +1 switch increased following over shuffled inputs by
64.3 percentage points [56.7, 71.6] on unrelated factual questions and
16.9 points [11.4, 23.1] on stories. E8 records both unconditional and
digit-conditional following and recipient preference on disagreements.

| Job | Scope |
| --- | --- |
| 3716563 | Select the E7 method from the three seeds on the development panel |
| 3716564 | Evaluate all selective seeds on unseen E5 prompt families and both datasets |
| 3716565 | Fit the selected method on the remaining donor banks |
| 3716566 | Repeat mute, switches and swaps with selected edits, including identity prompts |

At 11:03 IST on December 27, the first verified selective QV seed on
bank 60101 achieved 53.28% development retrieval and +0.097 nats/token
excess continuation loss. Its worst pure-text perplexity upper bound was
+2.26%. Its local digit, garment and dot-product scores were 489/580,
195/256 and 233/240, matching the analytical value edit on those panels.
This is one development seed. Method selection and causal evaluation use
the queued checks in the table.

The E7 gain-reference runner and pooled E8 analyses are staged and passed
checksum and input-pairing checks. Slurm reached the user submission limit
when the dependent analysis jobs were submitted. The running and queued
experiment jobs continued. The analysis runner is
`review2_analysis.sbatch`, staged from `review2_analysis_stage.tar.gz`
with SHA-256
`759f60ad3d92eb190f00da35b486e33eda6a2a0c4e9add7aaa91c43c836817b0`.

## December 27 midday update

All 50 E5 runs and the five-bank paired analysis are complete. The
counterfactual edit achieved 66.63% OptDigits identity retrieval
[61.83%, 71.23%] and 10.77% MNIST retrieval [7.98%, 13.41%].
It increased continuation loss on baseline-competent stories by
1.261 [0.868, 1.658] nats/token for OptDigits and 1.048 [0.588, 1.396]
for MNIST. The full aggregate is in `snapshot_1242/e5_full_summary.json`.

All three selective V and QV development seeds are available. Selective V
averaged 52.77% retrieval and +1.265 nats/token excess continuation loss.
Selective QV averaged 57.31% and +0.090 nats/token. QKV and held-out
selection remain pending. The original value edit's E8 MNIST pilot
exceeded the shuffled-raster control by 37.5 percentage points on
unrelated factual questions and 12.5 points on stories for the +1 label
switch. The causal estimate comes from one recipient bank.

| Job | Scope |
| --- | --- |
| 3716771 | Retry both E2 access banks after fixing two mismatched keyword arguments |
| 3716772 | Aggregate the original and counterfactual E8 five-bank results |
| 3716773 | Match held-out selective E7 results against the analytical gain sweep |
| 3716774 | Aggregate the selected-checkpoint E8 causal results after the donor swaps finish |

The midday result archive `snapshot_1242.tar.gz` was verified against
`00b473e0d4de89ca78e7ad11b7145b90d03d3806d45053c802a021c333f94cb9`.

The original E3 launch hit a dictionary-iteration error and was canceled.
The retry preserves the same fitted and evaluation examples. For E2 the
two-task dependency array was canceled before either task started. Its
replacement freed a submission slot for E8. The scheduler also rejected a
separate submission for the new attention-access arms. Job 3715039 replaces
the still-pending 3715015 and executes both sets of E2 comparisons.
The initially submitted E5 and E6 jobs use the complete registered arrays.
The supplemental E5, E7 and E8 jobs verify throughput and execution before
their larger follow-up cohorts are submitted.

The [access-repair comparison](e2_access_notes.md) keeps full-vocabulary
retrieval and unrelated behavior paired on the fixed E2 development inputs.
It includes forced access to the actual fitted values at both the 1/32
gain and the archived BabyLlama gain of 2. The staged archive SHA-256 is
`234bf11fe8e6be533b221684841f24e10cab73d67871650078b0a293664b5daa`.
E4 remains on hold until both E3 and E7 are reviewed.

## First E5 placement record

The checksum-verified OptDigits placement record for bank 60103 contains 108
rasters and 420 prompt-by-delay combinations. The first-reference-token
criterion found 1,381 of 9,720 story trials, zero of 9,720 factual trials,
zero of 6,480 ignore trials, and one of 6,480 lexical distractor trials.
These counts describe this one bank and the stricter teacher-forced criterion.
Story continuations provide substantially more baseline-competent support
than the factual question families in this record.

## First matched E5 edit comparison

The checksum-verified original and counterfactual edit records are complete
for OptDigits bank 60103. On the 1,381 story trials where placement predicted
the correct first reference token, the original edit emitted a digit on
23.39% of trials and increased continuation loss by 1.231 nats per token
[0.796, 1.713]. The counterfactual edit emitted a digit on 22.38% and
increased loss by 1.117 nats per token [0.741, 1.505]. The paired difference
in loss between the two edits was −0.114 nats per token [−0.226, −0.029].
Intervals resample the shared images within true digits and the 30 story
families, keeping all delays paired, with 10,000 draws and seed 62713.

On all direct and indirect identity prompts for that bank, unrestricted
retrieval was 60.52% with the original edit and 65.96% with the counterfactual
edit. These are preliminary one-bank results on the new OptDigits panel.
The all-bank comparison and its story and factual subsets remain in progress.

## Archived gain decomposition

On the previous F2 and F4 matched mixed-context records, gold identity retrieval
increased from 51.49% to 57.96%. Accuracy among emitted digits increased
from 81.50% to 84.25%. The symmetric product decomposition assigns 4.66
percentage points [3.96, 5.36] of the 6.47-point gain to increased digit
emission and 1.82 points [1.25, 2.38] to greater conditional accuracy.
The emission component accounts for 71.95% [64.02, 79.93] of the gain.
These paired 95% intervals use 10,000 class-stratified image resamples
shared across banks, with seed 62713. E6 tests the proposed gain
explanation directly, using the primary F2/F4 panel with matched operating
points and confidence intervals.

The E7 pilot uses the counterfactual analytical value correction as the
initial value weights. Selective V, QV and QKV share this initialization
and add zero-initialized query and key deltas when eligible. The old-objective
AdamW control fits the analytical target from zero. Comparisons report the
editable weight budget and the training objective for each arm.

## Final confirmation requests on December 27

Both E2 access records match their Lonestar6 SHA-256 receipts. None of the
BabyLlama permanent edits qualified. At gain 1/32, forcing access to the fitted
values increased retrieval by 48.90 percentage points [45.15, 52.50] and
43.20 points [39.25, 47.20] on banks 60013 and 60017.

On the one-bank E8 pilot, the local prototype vote was correct on 93 of
108 OptDigits rasters (86.11%, paired-panel bootstrap interval
[79.63%, 91.67%]) and 22 of 100 MNIST rasters (22.00%, [17.00%, 27.00%]).
This is the installed local classifier decision saved before applying the
communication edit. The pending local audit scores both the prototype vote
and the unrestricted vocabulary output after each communication edit on the
same rasters.

At the original E3 probe midpoint, the strongest residual probe suppressed
454 of 3,600 relevant answer trials per bank. Its unrelated false-positive
rate was 0.056%. The post hoc operating-point replay leaves the original
results and E4 gate intact. It evaluates fixed positive-score quantiles and
an answer-position rescue intervention on the previously evaluated
development panel. The new runs are exploratory diagnostics.

The development selection chose QV before inspecting the held-out results.
All three QV development checkpoints preserved the frozen local scores
of 489/580 digits, 195/256 garments and 233/240 dot products. The existing
E7 gain-frontier job retains the three-seed anchor comparison. The new
fixed-gain analysis uses the existing five-bank selective E8 diagonal
records against frozen E5 reference trials. It tests the predesignated seed
in each bank and verifies that the local audit and the causal runs used the
same checkpoint digest. Both datasets, image order, individual prompts,
delays and placement-competent rows are paired.

| Job | Scope |
| --- | --- |
| 3717440 | Donor checkpoint retry using verified file copies |
| 3716566 | Selective E8 muting, label permutations and swaps, reconnected to 3717440 |
| 3716772 and 3716774 | Original and counterfactual E8 aggregation, then selected-QV aggregation |
| 3717489 | Post-edit local recognizer, garment, dot-product and pure-text audit for all five banks |
| 3717508 | Sequential five-bank E3 exploratory threshold replay |
| 3717495 | Five-bank paired held-out analysis using frozen E5 records and E8 diagonal outputs |
| 3717507 | Three-seed anchor-bank fixed-gain analysis |

The first analysis submission (3717490) was canceled before execution when
the original E5 raw record names were verified. Its replacement reads those
files directly. The E3 array submission exceeded the user submission limit.
The first sequential replay (3717491) encountered the original E3 dictionary
iteration error. The retry imports the same checksum-verified E3 module used
for the completed midpoint records. The anchor analysis (3717496) initially
failed to import the archived E5 analysis helper. The retry and pending
five-bank analysis now use the checksum-verified copy of that helper. Those
corrections preserve the recorded trial panels and the two-thread budget.
The staged archive digests are recorded below.

| Archive | SHA-256 |
| --- | --- |
| `review3/confirmation_stage.tar.gz` | `68866bc633ad0c16cbe79a7ef1fe58e2e0f6c3dca85710bdddaae381b04d4e85` |
| `review3/e7_pairing_stage.tar.gz` | `98757bd9f407a3ccb61c037e0b0ee2f24fc6ae81c24c097427c271d6b8f5cb44` |

The instruction-tuned replication remains conditional on reviewing the
confirmation outcomes.

### First held-out QV result

Job 3717507 completed and the downloaded
`review3/e7_anchor_fixed_gain.json` matched SHA-256
`e5397e26ced1441b184697ab38f01ad3282af8b28f0b75cb9cb3bec996bf1a3e`.
Across the three frozen QV seeds on bank 60101, OptDigits retrieval averaged
52.36% against 70.10% for the frozen-gain counterfactual edit. On MNIST the
corresponding values were 11.36% and 12.92%. Competent-story excess loss
averaged +0.056 and -0.002 nats/token for QV on OptDigits and MNIST, compared
with +1.302 and +1.218 for the analytical edit. All six paired seed and
dataset intervals excluded zero for the reduction in competent-story loss.
Unrelated factual digit emission averaged 0.57% and 1.02% for QV,
compared with 80.00% and 56.13% for the analytical edit. The result
measures mitigation on the held-out anchor panel. The matched-retrieval
analysis and the five-bank causal confirmation remain outstanding.

### E3 errors by prompt and delay

Recounting the archived residual-block-1 scores at the registered threshold
localized all 454 false negatives to one of the six identity prompt
families, “What would a clerk transcribe from the box above? Reply:”.
The other five families had zero false negatives. The affected family
had 180/200, 178/200 and 96/200 false negatives at delays of 0, 2 and
8 tokens, respectively. These counts were identical across all five banks
and describe a shared prompt-level failure. At the registered threshold,
two of 3,600 unrelated answer-position trials were incorrectly kept in
each bank. These score counts measure the suppression decision. The
answer-position rescue replay measures the corresponding retrieval loss.

The analytical reference sweep launcher was staged and checksum-verified.
Lonestar6 rejected the additional two-task array under its submission
limit, then accepted the single OptDigits task (3717609). Job 3716773 waits
for that task to finish and for the held-out checkpoint evaluation (3716564)
to succeed. It reuses available OptDigits files and computes the remaining
registered gains and matched-retrieval analysis. A separate MNIST reference
task was declined by the same submission limit.

The first threshold replay (bank 60101) reproduced the registered midpoint
and the archived probe scores. Retrieval fell from 54.58% unsuppressed to
48.97% at the midpoint. Every lost correct answer occurred on a trial
with suppression at the answer position. Restoring the added value only
at valid answer positions recovered 5.61 percentage points [4.89, 6.33],
returning to 54.58% retrieval. The threshold targeting 1% false negatives
yielded 54.14% retrieval [50.53, 57.56], 2.44% unwanted digit emission and
+0.058 nats/token excess continuation loss on the same panel. This is an
exploratory operating point based on the archived development scores.
The first replay output matched SHA-256
`b2df4df1245557639f0c4c04088c24b98fdb970f69f757799de6e3c074750b2b`.

## December 28 confirmation

All outstanding E3, E7 and E8 jobs completed successfully. The thirteen
downloaded result JSON files passed SHA-256 and parsing checks and are
archived in `review3/dec28_confirmation` with `SHA256SUMS`.

- **E7 at matched retrieval.** On the held-out OptDigits anchor, each of the
  three QV seeds reduced unwanted factual digit emission by 56.64–71.90
  percentage points and placement-competent story loss by 0.312–0.709
  nats/token relative to interpolated analytical gains. All six paired
  intervals exclude zero, with at least 99.92% bootstrap matching support.
  On MNIST, the same metrics improved in all three seeds. The highest
  retrieval seed had only 60.6% bootstrap matching support on that dataset.
- **E7 across banks at the registered fixed gain.** The selected QV seeds
  reduced factual emission from 78.48% to 0.31% on OptDigits and from
  51.50% to 0.36% on MNIST. Competent-story excess loss fell from
  1.261 to 0.076 and from 1.048 to 0.019 nats/token. Retrieval fell from
  66.63% to 55.97% on OptDigits and was 10.77% versus 10.73% on MNIST.
  All five banks preserved the placement local digit, garment and
  dot-product scores. The largest pure-text upper confidence bound was
  +2.76% against the 5% margin.
- **E8 competence and causal influence.** Local prototype-vote accuracy
  fell from 83.15% [78.52, 87.41] on OptDigits to 20.40% [16.00, 24.40]
  on MNIST. At the analytical counterfactual setting, the +1 switch still
  increased MNIST label following above the shuffled control by 47.75
  points [39.38, 55.54] on unrelated factual questions and 15.82 points
  [9.99, 22.53] on stories. Muting lowered full-story loss by 0.967
  nats/token [0.736, 1.224].
- **E8 causality after QV.** On direct OptDigits prompts, muting reduced
  correct retrieval by 44.19 points [32.17, 55.73]. On classifier
  disagreements, direct answers favored recipient decisions by 39.16 points
  [27.39, 51.11]. For the +1 switch, OptDigits following above shuffled was
  46.95 points on direct prompts versus 0.23 points on unrelated factual
  prompts. The corresponding measures on MNIST were 34.07 and 0.09
  points. Small residual effects remain identifiable on OptDigits.
- **E3 exploratory replay.** Answer-position rescue restored unsuppressed
  retrieval in every bank. Gains ranged from 4.58 to 5.61 points across
  banks. These diagnostics use the previously evaluated development panel.
  The registered result and E4 suspension stand.
