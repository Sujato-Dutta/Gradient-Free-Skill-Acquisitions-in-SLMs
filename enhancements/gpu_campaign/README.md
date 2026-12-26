# Lonestar6 visual retrieval campaign

Day 1 replays the two historical digit cohorts on BabyLlama and TinyStories, checks CPU and FP32 CUDA agreement, and times batched forwards. The final-MLP intervention changes only the image position of the already installed checkpoint. Check the image-position perturbation and the answer-position logit difference against an unchanged repeat. This diagnostic provides no inference-time relay.

The campaign has a 100 allocated A100-hour ceiling. Start with the historical replay on one GPU, verify the frozen outputs and numerical tolerance, then use the measured throughput to size the held-out study. GPU use stays under Slurm. The established checkpoints and manuscript are inputs only.

Initial Lonestar6 submissions on 24 December 2026: staging job `3710446` verified both base-checkpoint SHA-256 digests. Replay job `3710448` was submitted to `gpu-a100-dev` with a 15-minute limit after `gpu-a100-small` reached the account's submission limit. The replay uses two CPU threads, one visible GPU, and the existing CUDA runtime with a Python 3.10 SHA-256 compatibility shim. Account for all GPUs reserved by the partition when reporting allocation time.

Verified on 25 December 2026. Replay job `3710448` completed in 3 minutes 52 seconds with every registered replay check passing on both hosts. The archived [BabyLlama](runs/3710448/babyllama.json) and [TinyStories](runs/3710448/tinystories.json) records match their remote SHA-256 digests. GPU replay matched the frozen unrestricted counts of 95/120 and 94/120 at the image position and 0/120 at the later answer position. Perturbing the final MLP changed image-position logits and left answer-position logits unchanged. The forward benchmark measured 845 and 4,780 sequences per second, respectively, on repeated short inputs. Full evaluation throughput, fresh-data generalization and autonomous retrieval remain separate open tests.

The historical official-test panel is a replay. The original vision, interference, and fixed-capacity experiments evaluated disjoint groups of 400, 400, and 997 OptDigits test rows. Together they cover the entire official test split. Run `python -m enhancements.gpu_campaign.audit_test_exposure` to verify the row IDs and record hashes. Before reader development and selection, crosswalk alternate rows and lock disjoint construction, pilot, selection and confirmation cohorts. A test row with prior exposure cannot be called fresh. Confirmation templates and bank seeds are locked separately from development.

## CPU decision pilot

On 25 December 2026, CPU array `3712433` queued the placement comparison on `vm-small`, with one two-thread task per host. The input archive and all staged files passed SHA-256 verification. The pilot compares two layer placements on each of two matched banks. Its frozen development manifest contains 200 pilot images. It also reserves 320 construction and 200 selection images for later phases. These pools and the two 40-image banks are disjoint by raster hash. The campaign's A100 replay is already complete. All follow-up campaign jobs use CPU.

Both placement tasks completed with exit code zero, in 8m 45s for [BabyLlama](runs/3712433/babyllama.json) and 7m 46s for [TinyStories](runs/3712433/tinystories.json). Both archived records match their remote SHA-256 digests. Moving the circuit preserved local digit, garment and arithmetic accuracy within the five-point margins on both banks. Local unrestricted digit accuracy was 78.5–81.0% for BabyLlama and 81.0–83.0% for TinyStories. The worst upper 95% text-perplexity bounds across the four development corpora were +2.79% and +1.54%, respectively. The moved circuit produced zero correct unrestricted suffix answers on every bank and host, across 200 images, two phrasings and five delays per bank. The placement-only arm failed its screening thresholds. The next diagnostic tests whether the final MLP input carries the earlier classifier's vote using a matched digit-write mute.

CPU array `3712504` runs that diagnostic with the [fixed ridge probe](cpu_vote_probe.py). It fits on the 320 construction images with one question form and tests on the separate 200-image pilot cohort with the other question form. The probe predicts the installed prototype vote in both the active and muted conditions. The 200-image selection cohort remains reserved.

Both vote-probe tasks completed. On BabyLlama the active probe scored 15.9% and 21.7%, versus 27.2% and 28.3% with the digit writes muted. On TinyStories the active probe scored 75.0% and 67.1%, versus 44.5% and 53.4% when muted. Active-minus-muted differences by bank were −11.3 [−14.8, −7.8] and −6.6 [−9.9, −3.2] percentage points for BabyLlama, and +30.5 [25.1, 35.9] and +13.7 [8.6, 18.9] for TinyStories. Intervals use 10,000 paired draws over images within true digit class, with all five delays kept together. The TinyStories comparison measures diagnostic access to the teacher vote. Autonomous suffix accuracy remains zero in the placement experiment. [Raw probe records](runs/3712504)

CPU array `3712625` measures the active-minus-muted activation difference at five sites and diagnoses three transport stages. It forces an answer head's attended value, adds an image value increment weighted by the native answer-to-image attention mass, and injects an image-derived write at the final reader's residual input. Each has correct, wrong-class, shuffled and norm-matched random donors. Head selection uses only construction images. The interventions use hooks and supply donor information, so they are diagnostic.

The transport jobs completed in 8m 06s for [BabyLlama](runs/3712625/babyllama.json) and 6m 54s for [TinyStories](runs/3712625/tinystories.json). The archived SHA-256 digests match the cluster outputs. Each row below spans the two banks. The probe was fitted on one question form and evaluated on the other.

| Diagnostic | BabyLlama | TinyStories |
|---|---:|---:|
| Difference-vector vote accuracy just after the image write | 93.0–93.5% | 91.0–93.5% |
| Difference-vector vote accuracy at final MLP input | 49.8–58.1% | 85.0–87.1% |
| Median difference norm relative to the final MLP input norm | 0.55–0.56% | 50.1–51.0% |
| Median final MLP input difference aligned with the write span | 14.7–15.0% | 10.7–11.0% |
| Selected head and mean native answer-to-image attention | Head 4, 4.2–4.4% | Head 15, 76.8–78.4% |
| Correct donor, force attention with native value | 0.0% | 0.0% |
| Correct donor, add classifier code through value contribution | 46.4–46.8% | 75.4–75.6% |
| Shuffled donor, add classifier code through value contribution | 4.3–5.9% | 6.1–7.2% |
| Wrong-class donor following through value contribution | 45.6–49.7% | 89.4–94.1% |
| Random norm-matched donor via value contribution | 0.0% | 0.0% |
| Correct donor, inject before the final MLP normalizer | 0.0% | 0.0–0.2% |

The controlled value-path gain over shuffled donors was +42.1 [37.3, 46.9] and +40.9 [35.7, 45.8] points on BabyLlama, and +68.2 [61.2, 74.7] and +69.5 [63.3, 75.5] points on TinyStories. The paired intervals use 10,000 class-stratified image draws, keeping each image's delays together. The diagnostic value increment is the least-squares projection of the paired image write into the selected head's output subspace. Adding its native-attention-weighted contribution at the answer position preserves the existing output and residual path. The pre-reader intervention perturbs the MLP's input while the residual skip receives its original state. The results identify a usable value pathway under the tested interventions. A fixed-weight value edit would still need to generate the code from a single forward pass and pass the autonomous, causal and retention controls.

The [frozen confirmation manifest](confirmation_cohorts.json) crosswalks the 3,823 OptDigits training rows against recorded reference, calibration and evaluation uses. Following exclusions, 888 unique rasters were eligible. The manifest locks 580 class-balanced confirmation images, five mutually disjoint 40-image banks and separate question forms. The smallest class had 78 eligible rasters. Reserving 20 for the banks left 58 for confirmation. The split is raster-disjoint within the UCI training source. Writer identities are unavailable in the fixture.

## Autonomous repair pilot

The [frozen repair protocol](repair_protocol.json) specifies the screen, candidate grids and matched controls. TinyStories CPU array `3712913` pairs each of the two methods with each of the two development banks. BabyLlama array `3712923` is queued behind successful completion of the TinyStories array. Each task uses two threads. Fitting uses the 320 construction images and scoring uses the separate 200-image pilot. The selection pool and the 580-image confirmation panel are excluded by construction.

D1 fits ten class scores to the installed prototype decision using the ordinary final MLP input. It lowers the scores and calibrated gates into ten reclaimed final-layer MLP channels with the existing reconstruction procedure. D1 rewrites 164 MLP slots in all, including the 154 already used by the earlier placement. D2 retains the 154 MLP slots and edits one existing value head. The diagnostic changed the selected head's merged answer vector additively by the native attention mass times the projected image-write difference. The pre-aggregation target used in fitting is that projected difference, before multiplication by attention mass. This preserves the native query, key and output projections and all other value rows. D2 obtains the correction from the ordinary image state at deployment.

D1 evaluates 18 candidate settings per bank and D2 evaluates 27. Every trial records unrestricted accuracy. Candidates reach the shuffled, local-skill and corpus checks in that order after satisfying each preceding threshold. The best attempted candidate receives matched controls even if every candidate falls short. Corpus ratios are screened as point estimates at development. The recorded paired intervals will support separate confirmation decisions. The random D2 control rotates the correction in value space, preserving its Frobenius norm and the norm of the predicted correction on any input.

At 15:51 IST on 25 December, the TinyStories D1 tasks had completed. Their best unrestricted development scores were 1/1,000 and 4/1,000 across the five delays and 200 pilot images per bank. The highest-accuracy candidate on each bank also exceeded the perplexity limit on every development corpus. The [bank 60013 record](runs/3712913/tinystories-d1-60013.json) and [bank 60017 record](runs/3712913/tinystories-d1-60017.json) match the cluster SHA-256 digests. The TinyStories D2 logs had reported interim best scores of 63.3% and 62.6%, with zero passing settings among the 14 and 13 candidates scored at the time of the check. The final D2 records will identify the failed criteria per configuration. BabyLlama was still queued behind TinyStories.

By 17:23 IST on 25 December all eight tasks had completed. The locally archived [TinyStories](runs/3712913) and [BabyLlama](runs/3712923) records match the cluster SHA-256 digests. Each row reports the highest unrestricted accuracy per bank, across 200 development images and five delays.

| Host | Method | Bank 60013 | Bank 60017 | First failed criterion for every candidate |
|---|---|---:|---:|---|
| TinyStories | D1 | 0.1% | 0.4% | Unrestricted accuracy |
| TinyStories | D2 | 66.4% | 67.4% | Text perplexity |
| BabyLlama | D1 | 0.0% | 0.0% | Unrestricted accuracy |
| BabyLlama | D2 | 22.8% | 21.3% | Unrestricted accuracy |

All 54 TinyStories D2 candidates cleared the accuracy, shuffled-image gap and local-skill screens. The smallest worst-corpus point-estimate perplexity ratios were 58.47× and 28.79× on banks 60013 and 60017, respectively, against a 1.05× limit. The two highest-accuracy candidates dropped to 1.5% and 0.1% after image shuffling and to 0.0% with the installed digit writes disabled. These results establish autonomous retrieval on the development cohort and dependence on the installed digit writes under the tested mute. The confirmation gate remains closed. The 580-image cohort remains sealed.

### Gain-only follow-up

TinyStories CPU array `3713033` tests the [prespecified lower-gain grid](low_gain_protocol.json) on the same two development banks. Every gain receives the text-retention, true-image, shuffled-image, text-only and local-skill evaluations. Gain 0 checks the earlier-placement replay and gain 0.5 checks the original fitted value edit. The classifier-permutation test requires a common gain that clears every point-estimate screen on both banks. The 580 independent confirmation images and the 200 selection images are outside the sweep.

CPU array `3713050` is gated on successful completion of the sweep and a common passing gain. The [classifier-permutation protocol](permutation_protocol.json) uses the reserved 200-image selection pool and a question absent from the repair fit, pilot screen and confirmation protocol. It tests shifts of +1 and +2 modulo ten, with the fitted value correction frozen. It compares suffix following with the unpermuted checkpoint on the same targets, verifies the local switches, measures loss under digit-write removal and checks exact restoration. The 580-image confirmation set remains sealed.

Both gain-sweep tasks completed in 12m 39s. Gains 1/64 and 1/32 passed both banks. The registered rule selected 1/32, which scored 54.4% [49.1, 59.6] and 53.9% [48.7, 58.8] unrestricted suffix accuracy, with paired leads of 53.5 and 53.9 percentage points over shuffled images. Local unrestricted digit, garment and arithmetic counts matched earlier placement at this gain. The highest point-estimate perplexity increases across EWT, GUM, WikiText-2 and TinyStories validation were +3.74% and +2.85%. The highest upper paired 95% bounds were +4.85% and +3.82%. Both anchor comparisons passed. [Verified sweep and paired intervals](runs/3713033/summary.json) · [Vector trade-off figure](runs/3713033/value_edit_tradeoff.pdf) · [Editable SVG](runs/3713033/value_edit_tradeoff.svg)

The gain figure uses the same 200 pilot images and five delays at every setting. Its accuracy ribbons resample images within digit class, keeping repeated delays together. Retention ribbons show the recorded paired intervals for each corpus. The equally spaced horizontal positions follow the prespecified gain grid, with zero shown as a separate point. The retention axes use symmetric-log scaling around the 5% threshold region.

The permutation tasks completed in 1m 22s and 1m 23s. On the separate selection images and new question, unrestricted accuracy with the original mapping was 45.4% and 47.9%. Both tasks reproduced the original suffix predictions exactly after restoring the mapping.

| Bank | Shift | Verified local switches | Suffix follows switched class | Paired gain over sham, percentage points |
|---|---:|---:|---:|---:|
| 60013 | +1 | 189/200 | 48.1% | +48.1 [43.8, 52.6] |
| 60013 | +2 | 190/200 | 44.9% | +44.9 [39.9, 49.9] |
| 60017 | +1 | 185/200 | 52.4% | +52.4 [47.7, 57.1] |
| 60017 | +2 | 183/200 | 60.9% | +60.9 [56.2, 65.5] |

Digit-write removal reduced original teacher agreement by 49.6 [44.5, 54.6] and 50.2 [45.3, 55.3] points. The positive contrasts support partial causal use of the installed vote. The four permutation-following rates fell below the registered 70% minimum. The pilot therefore does not advance to final confirmation. The archived [bank 60013](runs/3713050/tinystories-60013.json) and [bank 60017](runs/3713050/tinystories-60017.json) records match the cluster checksums. The 580-image confirmation manifest still matches its frozen SHA-256 digest.

Lonestar6 CPU array `3712400` runs the first token-delay control and timing pass on two threads per host. It scores historical rasters after zero to eight instances of one fixed punctuation token, with and without the original suffix question. This is a frozen-checkpoint control. It benchmarks 768 repeated sequences at the longest tested input length and full-vocabulary text scoring on 64 repeated EWT sentences. The historical images are excluded from the role of fresh confirmation. Keep two threads per run and parallelize independent hosts or banks through Slurm. The next placement and readout comparisons require a locked development split. The full confirmation set is selected and verified separately.

Both array tasks completed in 3m 17s. The verified [BabyLlama](runs/3712400/babyllama.json) and [TinyStories](runs/3712400/tinystories.json) records report 86.1 and 131.3 sequences/s at 21 and 18 positions, respectively, and at least 703 scored text tokens/s. Both hosts scored 0/120 after just one added punctuation token, even with the question omitted. This establishes the failure under the tested delay control. It does not measure an installed relay. An illustrative 144,000-forward development grid takes 0.46 and 0.30 hours per host at the measured rates, excluding circuit construction, retention, causal controls, analysis and queue time. Use CPU Slurm for the decision pilot. The profiled compute fits well within a one- to two-day window, with the remaining schedule driven by cohort and implementation checks.

## Follow-up on the failed permutation gate

The paired analysis of the frozen permutation records uses the installed teacher class as its target. The original 70% advancement rule remains failed. The [complete transition matrices and paired intervals](runs/3713319/causal_transitions_with_logits.json) stratify the bootstrap by true digit and pair all five delays within each image. The [4,000 paired trial rows](runs/3713319/paired_trials.csv) retain per-image eligibility, transition type and relative logit transfer. The top-1 digit criterion uses the frozen ten IDs. None of the unspaced single-digit aliases appeared in the archived original or permuted predictions.

| Bank | Shift | Following after an originally teacher-correct answer | Benchmark digit emission after the shift | Teacher agreement among emitted digits after the shift | Relative logit transfer when no benchmark digit wins |
|---|---:|---:|---:|---:|---:|
| 60013 | +1 | 53.6% [46.8, 60.5] | 48.9% | 98.5% | +13.35 [12.34, 14.38] |
| 60013 | +2 | 45.0% [37.6, 52.3] | 52.8% | 85.1% | +15.35 [14.32, 16.40] |
| 60017 | +1 | 67.0% [60.3, 73.5] | 56.0% | 93.6% | +13.08 [12.06, 14.09] |
| 60017 | +2 | 65.1% [59.1, 71.0] | 64.4% | 94.6% | +14.21 [13.14, 15.29] |

Lonestar6 CPU tasks `3713319_0` and `3713319_1` replayed the archived teacher labels, local decisions, suffix predictions, muted predictions and both permutations exactly. The class logit contrast moved toward the transferred class even when a token outside the ten digit IDs won. Bank 60013 under +2 also produced unrelated digits, so output competition explains many failures without establishing reliable value transport. The Windows replay differed from the archived local decisions and was excluded from the logit analysis. The transferred records match the cluster hashes.

The [text-only parity pilot](runs/3713319/text-parity.json) gave the pretrained TinyStories model the correct digit in ordinary text. Neither question family yielded complementary unrestricted yes/no answers for any of the ten digits. Forced yes/no evaluation was correct on both questions for 4/10 and 3/10 digits. This limits the tested reuse route to a supplied parity computation if the transport screen qualifies. The parity task wrote a complete record before a status-printing error, which was corrected in the local script.

The [E2 protocol](class_transport_protocol.json) fixes two prototype banks, three target constructions, two calibrations and three gains, yielding 36 evaluations with two CPU threads each. Counterfactual calibration changes the installed prototype writes by +3 and +4 on identical construction rasters. The identity arm repeats the same construction rows with identical weighting. Each class-mean or hybrid target is rescaled to its corresponding original target norm. The solve minimizes the mean squared value-code residual plus a quadratic penalty on the correction over protected and classifier-muted states and a relative ridge penalty. With construction state matrix X and target matrix T, the unit-gain normal equation is (XᵀX/n + 100 G + λI)B = XᵀT/n, where G is the frozen weighted protection second moment. The installed weight change is the transpose of the selected gain times B. Only the value rows of head 15 change.

The corrected E2 CPU waves `3713345` and `3713367` follow two aborted submission waves. The first E2 batch passed the already packed arithmetic operand vector through raster packing when measuring local retention. The corrected batches use the same arithmetic input path as the original sweep and retain the registered configuration. The first summary job failed because the cluster filesystem rejected a hard link. The replacement aggregation job `3713402` verified every trial.

No common configuration passed the full screen. At gain 1/32 with the individual target, counterfactual calibration reached 60.0% and 60.5% retrieval and capped the worst retention upper bounds at +3.46% and +3.40% on the two respective banks. Verified +1/+2 following was 59.3%/54.6% and 59.6%/64.6%, below the 70% threshold. The [complete decision](runs/3713402/summary.json) archives all 36 results. [Route B](route_b_registration.md) registers the narrower replication requested in the follow-up. The [gradient repair comparison](gradient_transport_protocol.json) runs under CPU job `3713403`.

Under matched gain and original targets, counterfactual calibration improved retrieval relative to identity-only calibration by 5.7 [2.6, 9.1] and 6.0 [3.5, 8.8] percentage points. The [paired comparison](runs/3713402/matched_comparisons.json) reports the corresponding contrasts for every gain and target. The highest worst-bank/worst-shift following was 67.7%, at gain 3/64. That candidate also exceeded the retention margin on both banks, with worst upper bounds of +6.24% and +6.16%. These measurements support a development improvement and a remaining causal reliability and retention trade-off. The narrower five-bank replication was submitted as `3713410`.

### Matched gradient repair

All 14 analytical and optimizer records from `3713403` match their cluster hashes. [Per-seed results](runs/3713403/summary.json) include retrieval, permutation following, the local task changes, all corpus intervals and fit times. Analytical retrieval was 54.4% and 53.9%. Across the two banks, AdamW mean retrieval ranged from 53.5% to 53.8% under both initializations. All fits met the retention margin, and every fit missed the primary permutation threshold. The closed-form fit took 0.03 s per bank after collecting states. The optimizer sweeps took roughly 10 s per seed and start, excluding shared model preparation and evaluation. The comparison fixes the objective and editable parameters. It measures the cost and behavior of solving the same protected least-squares problem by gradient updates.

### Overnight handoff

The five-bank Route B replication runs under Slurm array `3713410`. At handoff, four banks were running and the fifth was waiting for a CPU slot under the account's concurrency limit. Each run uses two CPU threads. Dependent job `3713437` will apply the frozen confirmation criteria after all five banks finish, hash the records and package the summary and available value edits. Its output will appear under `runs/3713437` in the Lonestar6 campaign directory. The established manuscript and checkpoints were left unchanged during the follow-up.

### Verified Route B results, 26 December 2026

All five Slurm tasks completed in 10m 12s to 10m 51s, and the summary job completed successfully. The local [summary](runs/3713437/summary.json) reproduces the cluster decision from all five raw records. The downloaded archive and each packaged record match the cluster SHA-256 hashes. The archive includes the four passing value edits and their slot indices.

| Prototype bank | Unrestricted retrieval, % [95% CI] | +1 / +2 following, % | Worst PPL upper 95% bound | Full bank pass |
|---|---:|---:|---:|:---:|
| 60101 | 63.4 [60.8, 66.0] | 67.9 / 73.7 | +4.40% | Yes |
| 60103 | 57.7 [55.0, 60.4] | 60.3 / 68.3 | +3.58% | Yes |
| 60107 | 50.6 [48.0, 53.1] | 63.5 / 63.4 | +3.51% | Yes |
| 60109 | 61.0 [58.3, 63.7] | 69.5 / 68.4 | +4.10% | Yes |
| 60113 | 53.3 [50.5, 56.2] | 62.9 / 63.4 | +5.77% | No |

All five banks exceeded placement-only and shuffled-image controls, lost 56.3 to 68.0 percentage points of teacher agreement after digit-write muting, and followed both permutations above their sham controls. Local digit, garment and dot-product correct counts were unchanged for every bank. The banks shared 580 raster-disjoint evaluation images, four held-out questions and five delays. Their confidence intervals treat the image as the paired unit and keep its prompt and delay trials together.

The predefined all-bank criterion was missed. For bank 60113, TinyStories perplexity increased by 4.54% [3.38, 5.77] on the earlier story panel and 4.24% [3.26, 5.34] on the reserved story panel. Both intervals cross the +5% margin, so retention is inconclusive on those panels for that bank. EWT, GUM and WikiText-2 passed in all five banks. The outcome supports independent replication of autonomous digit retrieval and partial dependence on the installed classifier, with language retention established for four banks under the specified evaluation.

## Frozen cross-bank and context follow-up

The [frozen protocol](frozen_followup_protocol.json) was staged before any new held-out scoring. It reuses the originally evaluated 580 image IDs and five banks. It makes no new independent-confirmation claim. All tasks use two CPU threads and evaluate TinyStories only.

Preparation array `3714404` rebuilds the existing prototype MLP overlays, replays the frozen D2 diagonal on the first archived prompt at all five delays and one counterfactual, and stages the unchanged output-head interface. The four archived value edits are equality checked. The fifth edit is reconstructed from the registered recipe and tested by the same replay. Two simultaneous directory creations in the first array failed before running Python. Array `3714418` resubmits only those two tasks and leaves the other three records in place.

F1 array `3714441` measures fixed D2 transfer in every source-to-recipient combination. The comparison on recipient/source vote disagreements uses the upstream classifier votes and pairs the same images and contexts throughout. F2 array `3714442` tests suffix emission under matched question, continuation, and distractor contexts, and measures interference against the placement-only model with image, empty and no-image controls. These arrays replace two startup attempts whose restricted package loader rejected PyTorch's version-string subclass. The revised reader permits that class only and loads only the checksum-verified preparation packages. The preparation bundles and numerical procedure are identical. F3 uses a single frozen counterfactual configuration and evaluates the same matrix plus paired text loss against D2. All analyses retain bank 60113. The released checkpoints, paper, and earlier numerical results are preserved.

F3 array `3714492` starts after F1 finishes, allowing it to use available slots while the remaining F2 tasks run. Summary job `3714562` checks the inputs, applies the registered statistics, and produces a SHA-256 manifest and a compact archive of all three experiments. The five preparation bundles passed their exact diagonal replay and checksum checks.

### F1 fixed cross-bank transfer

All 25 matrix cells are recorded in the [verified F1 summary](runs/3714441/F1.json). The 20 off-diagonal cells averaged 57.85% retrieval [55.88, 59.75], compared with 57.20% [55.26, 59.08] on the archived, replay-checked diagonal. The ratio was 101.14% [100.38, 101.92] of matched accuracy. On the 82 to 141 images per cell where the classifier votes differed, predictions matched the recipient in 47.00% of trials and the source in 11.06%, averaged across cells. The paired preference was 35.94 percentage points [32.33, 39.61]. All four prospective criteria passed. The intervals resample the shared images jointly across the matrix.

Every donor's text perplexity ratios were identical across the five recipient classifiers on all five panels. Sixteen of twenty off-diagonal cells met the retention criterion. The four inconclusive cells all used source edit 60113 and reproduced its two TinyStories intervals that cross +5%. This separates the observed text cost of the transport edit from the choice of recipient prototype classifier on these panels.

### F2 context selectivity and mixed-context interference

The [verified F2 summary](runs/3714442/F2.json) covers all five banks. With the frozen edit and a real raster, digit emission averaged 63.18% across identity and paraphrase prompts and 57.14% across the four nonidentity categories, a paired difference of 6.04 percentage points [5.11, 6.97]. Unrelated questions alone elicited digits 71.99% of the time, 8.82 points more than the pooled identity prompts [7.83, 9.80]. Explicit distractors still elicited digits 44.07% of the time. Both no-image and empty-payload controls emitted no single-digit tokens in these contexts.

Digits led at 46.74–56.81% of intermediate suffix positions across the six context categories. On unrelated question continuations, the edit increased loss by 4.06 [3.94, 4.18] nats per token over placement-only with the same real raster. For the story-continuation condition the increase was 3.09 [2.99, 3.20] nats per token. These controlled contexts show broad visual broadcasting, some context modulation, and substantial text interference during mixed inputs. The earlier pure-text retention result measures separate inputs and does not cover this interference.

### F3 fixed counterfactual calibration

The [verified F3 summary](runs/3714562/F3.json) covers 25 installations. Mean matched-bank retrieval rose from 57.20% to 62.99%, a paired gain of 5.78 percentage points [5.11, 6.47]. Mean off-diagonal retrieval rose from 57.85% to 63.38%, a gain of 5.53 points [4.93, 6.13]. On vote disagreements the new edits favored recipient over source predictions by 47.86 points [43.99, 51.69]. All intervals use the shared images as paired units.

| Prototype bank | Matched retrieval, % | Gain over D2, pp [95% CI] | +1 / +2 following, % | Worst corpus PPL upper bound |
|---|---:|---:|---:|---:|
| 60101 | 66.84 | +3.44 [2.47, 4.46] | 72.26 / 78.16 | +3.65% |
| 60103 | 58.93 | +1.20 [−0.07, 2.48] | 62.98 / 70.78 | +3.15% |
| 60107 | 59.90 | +9.34 [7.84, 10.89] | 68.60 / 71.72 | +3.10% |
| 60109 | 67.37 | +6.37 [5.15, 7.62] | 74.79 / 73.91 | +3.76% |
| 60113 | 61.89 | +8.58 [6.99, 10.19] | 72.43 / 73.73 | +3.67% |

On jointly verified switches, mean matched-bank following increased by 5.37 [4.60, 6.16] points under +1 and 6.18 [5.46, 6.91] under +2. Off-diagonal gains were 5.27 [4.60, 5.96] and 5.70 [5.08, 6.33] points. Both shifts cleared 70% on three of the five matched banks. This follow-up reuses the previously evaluated images and does not change the failed E2 decision.

All 25 F3 installations met the upper confidence bound criterion on every pure-text panel. For the matched 60113 edit, the TinyStories perplexity upper bounds fell from +5.77% and +5.34% to +3.67% and +3.50% on the earlier and reserved story panels, respectively. Paired comparisons against D2 gave −1.68% [−2.43, −0.97] and −1.42% [−2.07, −0.79] on those panels. F2 evaluated the original D2 edits, so the counterfactual fit's mixed-context behavior remains unmeasured.

All experiment arrays and the packaging job completed successfully after the startup retries. The downloaded archive and all 23 record hashes match TACC, and the three summaries were independently recomputed locally from the raw records. The exact preparation bundles, including both sets of value deltas and their installed MLP overlays, are preserved in the Lonestar6 campaign directory under `runs/3714404`.

## Final mixed-context experiments

F4 array `3714738` repeats the frozen F2 context trials with the matched F3 edits. It replays each active condition and copies the checksum-verified stock and placement-only control records because their weights and inputs are identical. The paired analysis keeps all images, banks, templates and delays fixed across the two fits.

F5 job `3714771` uses the first bank in the frozen order and the [bounded routing protocol](f5_routing_protocol.json). It replaces job `3714754`, which stopped before model execution because of a launcher typo. Regularized linear discriminant analysis uses query states from 80 earlier development construction rasters, the three fit question families and 32 language calibration sentences. Evaluation uses the separate 200 development-selection rasters and the three frozen unseen question pairs. The oracle subtracts the selected head's added value contribution from the attention result while retaining native attention weights and native values. The fitted diagnostic uses the discriminant to make that decision. The autonomous arm, if reached, changes only the existing query rows of the selected head. It applies one rank-one correction with frozen coefficients, with full pure-text retention evaluated against the stock host.

### F4 mixed contexts with counterfactual calibration

All five tasks completed. The [paired F4 results](runs/3714738/F4.json) show higher identity retrieval alongside more digit emission in unrelated contexts and greater text interference. The intervals pair images and retain the five banks as a fixed panel.

| Metric | F2 original | F4 counterfactual | Paired change [95% CI] |
|---|---:|---:|---:|
| Identity retrieval | 51.49% | 57.96% | +6.47 pp [5.77, 7.18] |
| Identity digit emission | 63.18% | 68.80% | +5.62 pp [4.82, 6.43] |
| Unrelated digit emission | 71.99% | 77.56% | +5.57 pp [4.57, 6.57] |
| Identity minus unrelated emission | −8.82 pp | −8.77 pp | +0.05 pp [−0.57, 0.68] |
| Premature digit emission on unrelated questions | 56.81% | 61.64% | +4.83 pp [4.14, 5.54] |
| Unrelated continuation NLL above placement alone | 4.063 | 4.278 | +0.215 [0.184, 0.247] |

NLL is in nats per token. Marker-only and no-image contexts had zero digit emission in both fits. The 4.278-nat excess corresponds to roughly 72 times the perplexity of the matched placement-only condition in this mixed-context panel.

### F5 bounded query-routing pilot

The oracle diagnostic passed the registered thresholds, preserving 64.61% identity retrieval and reducing unrelated digit emission to 0.17%. Its maximum unrelated continuation loss difference from placement alone was 0.000006 nats per token. The learned discriminant diagnostic preserved identity retrieval and reduced premature unrelated digit emission to 0.23%, with 78.00% unrelated answer-position digit emission and 1.681 nats per token of excess continuation loss.

| Pilot metric | Frozen F3 baseline | Rank-one query edit | Target | Result |
|---|---:|---:|---:|:---:|
| Identity retrieval | 64.61% | 56.00% | ≥50% | Pass |
| Unrelated digit emission | 78.28% | 51.33% | ≤15% | Miss |
| Identity minus unrelated emission | −5.17 pp | +12.50 pp | ≥35 pp | Miss |
| Unrelated continuation NLL above placement alone | 3.952 | 0.954 | ≤0.5 | Miss |
| Worst pure-text PPL upper bound | +3.65% | +4.20% | ≤5% | Pass |
| Added model parameters | 0 | 0 | 0 | Pass |

The autonomous edit lowered unrelated continuation loss by 3.00 [2.88, 3.12] nats per token and reduced premature unrelated digit emission from 55.71% to 0.84%. Identity retrieval fell by 8.61 [6.89, 10.44] percentage points. Three target metrics missed, so the registered pilot stops here. The [verified F5 record](runs/3714771/60101.json) contains all three forms of intervention and the paired text-retention panels. Both experiment runs completed on TACC with two CPU threads per task. All six downloaded raw records match TACC's SHA-256 receipts.
