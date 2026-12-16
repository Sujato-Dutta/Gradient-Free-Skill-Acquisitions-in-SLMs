# Isolated experimental closeout

## Decision

The weight-only visual relay fails its registered decision gate on BabyLlama and TinyStories. It produced no credible language-conditioned visual computation or execution of the original dot-product circuit on images. The study stopped at the two primary relay hosts. No relay overlay was serialized. The source, protocol and failed-run evidence are archived here for reproducibility and remain outside the established study.

The four-host reviewer investigation tests corpus-dependent retention boundaries, matched alternatives, and two failure mechanisms. The position intervention and GPT-BERT activation patches are candidates for appendix evidence. The previous manuscript and its checkpoints remain frozen. The full quantitative ledger is in [TABLES.md](TABLES.md), the derivations are in [METHOD.md](METHOD.md), and the primary-source comparison is in [NOVELTY.md](NOVELTY.md).

## Why the suffix question fails

Both models preserve their raster-only digit scores at the image position when a question follows. The measured maximum absolute change in the final state at the image position is zero on this development panel. The answer position scores zero unrestricted on both hosts. A transplant of just the digit-write subspace restores nearly all the raster-only accuracy. This is evidence that the original readout produces a usable digit state at the image position and survives the presence of the question. The experiment does not establish that the answer position contains no other decodable information about the image.

| Host | Raster-only | Image position in sequence | Answer position | Digit-subspace transplant |
| --- | ---: | ---: | ---: | ---: |
| BabyLlama | 32/40 | 32/40 | 0/40 | 31/40 |
| TinyStories | 34/40 | 34/40 | 0/40 | 34/40 |

The penultimate digit marker has median 11.63 at the image and −0.10 at the answer position in BabyLlama. The corresponding TinyStories values are 15.09 and −0.60. The median last-layer attention mass on the raster from the final token is 3.21% in BabyLlama and 0.080% in TinyStories. The attention numbers are descriptive because value content also determines the transmitted signal.

The intervention replicated on 120 held-out images and two previously unused identity formulations. The image state again remained identical with a following question. BabyLlama scored 95/120 at the image and 0/120 at the answer. Correct-donor and deterministic wrong-class patching gave 93/120 and 0/120. TinyStories scored 94/120 at the image and 0/120 at the answer. Its donor scores were 95/120 and 4/120. The paired correct-minus-wrong effects were +77.5 points [70.0, 84.2] and +75.8 points [67.5, 84.2]. Patching only the complementary subspace yielded 12/120 and 4/120. The donor patch is an intervention on the frozen checkpoints. Its results support sufficiency of the written digit subspace at the answer position while leaving open what information other projections might decode.

## Failed fixed-width relay and composition

The edited models see a standard tokenized query and the original packed raster. The comparison uses a uniform causal head and the same head with its pretrained query/key rows restored. The other weights are identical across alternatives. Each model has 55 additional early MLP slots and 54 final slots reassigned without increasing the number of parameters or changing the vocabulary head. The original runner verifies both invariants after the rewrite.

Across 840 held-out questions per variant, BabyLlama’s uniform relay scores 60 correct and its class-shuffled control scores 59. Muting the relay or visual writes leaves 60 correct. TinyStories’ uniform relay scores 160 correct, with 181 on the shuffled images and 222 on text alone. Restoring the old query and key rows gives the same qualitative outcome. All four variants score zero unrestricted digit identities. The largest pair counts are just 2/120 for parity and 6/216 for comparisons with both counterfactual answers correct. The new sign mechanism shares numerical output directions. Muting the original numerical readout changes no unrestricted totals. The apparent comparison answers provide no evidence of composition with the original arithmetic computation.

BabyLlama’s EWT perplexity is about 78× native. TinyStories’ is 2.46–2.79 million times native. The failures are much larger than the registered 5% margin. No intervention establishes the required image or instruction causality. The data warrant keeping the position experiment as a diagnostic.

## GPT-BERT recognition failure

The original and centered overlays each score 0/180 unrestricted and 18/180 forced choice on the OptDigits writer pool. Keeping the current LayerNorm denominator while removing the installed columns’ mean term also gives 0/180 and 18/180. Centering substantially suppresses the measured shared-mean write, while the selected direct final-layer write rises from approximately 14,145 to 1,740,634 RMS. This aggregate includes the installed readout channels and measures their magnitude. It does not establish that the glyph signal itself is amplified.

At the final reader, we patch the input residual along the row space of the prototype reads and their shared up projection. The replacement targets are the analytical optical similarities of each image to the original bank. They use no query labels. Both overlays recover 32/40 unrestricted on the development panel and 142/180 on the writer pool. The residual patch reaches the requested preactivations to below \(6\times10^{-11}\) absolute error before casting. The original nonlinear vocabulary head can read class axes in isolation on 180/180 images. Varying the class-forced injection from 0.25 to 16 times the square root of model width recovers 0/180 in the actual residual of either failed overlay. The native residual gives 180/180 from 0.5 times that scale. This head-axis control uses the true digit to select the injected vector and only measures head behavior.

Together, the experiments isolate malformed inputs to the final visual reader as a causal failure site. The host head remains capable of reading valid optical votes. Removing the shared mean offers no recognition recovery, and axis injection into the edited residual illustrates how the native head’s response can depend on its activation context. The diagnostic patch repairs the reader’s inputs for a single forward pass. It leaves the upstream source of the distortion unresolved at the individual weight level and supplies no autonomous checkpoint.

## Slot controls and domain-sensitive capacity

The slot control changes the order in which units are reclaimed. The conditional score, magnitude rank and the three prespecified random permutations all feed the same ridge reconstruction and identical circuit. At 154 slots the successful hosts’ original task counts differ by at most one example per task under these selections. The conditional order reduces Pythia’s EWT degradation to 4.13% [2.80, 5.38], compared with 8.45% for magnitude and 9.9–13.7% for the three random orders. TinyStories and BabyLlama both meet the margin under all five orders on EWT and their domain panels. All three random orders have smaller point-estimate increases on native stories than the conditional order, at 1.97–2.22% versus 3.37%. GPT-BERT fails under every order. Magnitude gives lower GPT-BERT perplexity than the conditional order, with no unrestricted task recovery.

At all five tested Pythia doses, the reconstruction, muted and active text scores are numerically identical on both panels. The 154-slot Pile perplexity increase therefore already occurs when the selected writes are removed and the remaining weights are reconstructed. In the GPT-BERT 154-slot edit, reconstruction alone changes EWT perplexity by a factor of 1.00077 and the muted edit by 1.00791. Enabling the writes multiplies the muted perplexity by 2,426× on EWT and 3,961× on the BabyLM proxy. The active-write cost persists at every tested GPT-BERT dose, including the lowest one. The later point estimates are smaller than the early estimates. This nonmonotonic result makes an interpolated capacity threshold especially unsuitable for GPT-BERT.

The trials change the final MLP budget while rewriting 80 early-layer channels in every arm. A dose passes when the upper paired 95% perplexity-ratio bound is at most 1.05 and clearly fails when the lower bound exceeds 1.05. Ratios with intervals spanning the margin are inconclusive. The reports give the largest tested pass and the first clear failure separately. These are dose-specific observations for this circuit, chosen prototypes and cohorts. They do not locate a limit between adjacent doses or at an untested configuration. Slot budget and prototype coverage vary together.

Pythia’s largest EWT pass is 128 slots, with 48/512 (9.4%) in the final MLP and a +3.2% perplexity change [2.1, 4.3]. Its first confirmed EWT failure is 254 slots, with 174/512 (34.0%) in the final MLP and +8.1% [6.0, 10.1]. The intermediate 154-slot dose is inconclusive. The smallest tested dose of 96 already fails on the 23 Pile prefixes at +10.6% [6.9, 15.0]. No audited GPT-BERT dose passes either corpus. Its first clear failure is the 96-slot dose, with 16/1,280 (1.25%) final-layer channels plus 80 early channels.

BabyLlama’s largest EWT pass is 1,022 slots (942/1,024, 92.0% final MLP) at +2.6% [1.6, 3.8]. Its largest domain-proxy pass is 718 slots (638/1,024, 62.3%) at +3.2% [1.9, 4.8]. The domain result is inconclusive at 1,022. At 1,104 total slots the last MLP uses all 1,024 channels, with 80 rewritten slots in the preceding MLP. Both corpora clearly fail there, at +6.4% [5.1, 7.8] on EWT and +8.4% [6.7, 10.4] on the BabyLM proxy. The domain-proxy increase at the final dose is already +7.6% under reconstruction alone. At each dose enabling the installed writes adds approximately 0.7–0.8% perplexity on the proxy. EWT matches reconstruction to the reported precision.

TinyStories’ largest story-corpus pass is the 154-slot dose (74/3,072, 2.41% final MLP), at +3.37% [2.56, 4.24]. The 254-slot dose is inconclusive, and the first clear failure is at 382 slots (302/3,072, 9.83%), at +6.9% [5.6, 8.2]. EWT passes at 718, is inconclusive from 1,022 through 2,442, and passes again at 3,112 (3,032/3,072, 98.70%) and 3,152 (100%). The exact-width dose uses the registered terminal rule. There is no clear EWT failure at any tested budget. At exact width, EWT perplexity falls from 16,562 to 10,395, a 37.2% reduction [30.9, 43.1]. Story perplexity rises from 4.61 to 8.58, an 86.4% increase [76.6, 97.5]. Reconstruction alone reproduces the active results at all doses on both corpora. Relative EWT retention alone is a weak measure of the language behavior this model originally learned.

Every dose has same-bank pixel, frequency and geometric nearest-neighbor controls plus a geometric threshold vote. More prototypes improve some digit results while a gap to the strongest external rule remains. For example, TinyStories at 382 slots answers 157/180 digits under forced choice and its matching pixel rule scores 168/180. BabyLlama’s whole-vocabulary digit result reaches 158/180 at 504 slots and levels off despite adding more references.

[Retention curves (PDF)](figures/capacity_retention.pdf) · [Editable SVG](figures/capacity_retention.svg) · [Prototype comparisons (PDF)](figures/capacity_prototypes.pdf) · [Editable SVG](figures/capacity_prototypes.svg)

## Longer matched gradient controls

The two starts use the same 80 early and 74 final slots, grayscale raster packer, prototype bank and arithmetic training samples. The surrounding network and vocabulary head are frozen. Within each initialization and seed we test five learning-rate/KL combinations through 256 steps and use EWT calibration retention and prototype macro accuracy for snapshot selection. All 24 runs complete their 15 scheduled snapshot evaluations. The table reports medians across three seeds on frozen held-out data. The retention count uses both corpus margins on each individual seed.

| Host | Start | Garments | Digits | Arithmetic | Both text panels pass |
| --- | --- | ---: | ---: | ---: | ---: |
| Pythia | Cold | 0.0% | 0.0% | 0.0% | 0/3 |
| Pythia | Warm | 86.3% | 50.6% | 91.2% | 0/3 |
| GPT-BERT | Cold | 93.8% | 86.7% | 54.2% | 1/3 |
| GPT-BERT | Warm | 85.2% | 46.7% | 82.5% | 0/3 |
| TinyStories | Cold | 90.6% | 70.6% | 0.0% | 0/3 |
| TinyStories | Warm | 87.1% | 85.0% | 98.3% | 3/3 |
| BabyLlama | Cold | 92.2% | 55.0% | 0.0% | 1/3 |
| BabyLlama | Warm | 85.5% | 71.7% | 77.9% | 3/3 |

The cold GPT-BERT run that meets both margins recognizes 240/256 garments and 156/180 digits, with 120/240 arithmetic answers. Its results show the same slots and vocabulary head support strong recognition with a learned readout. Warm GPT-BERT recovers more arithmetic but misses both retention margins in all three seeds. TinyStories’ warm runs improve the median of every task over the initial analytical checkpoint, from 76.6%, 81.7% and 97.5%. BabyLlama’s warm runs improve garments while reducing digit and arithmetic accuracies from 82.2% and 95.8%. Pythia’s selected cold snapshots remain at step zero, and the warm snapshots all miss the held-out margins. TinyStories’ cold snapshots meet the EWT margin while in-domain perplexity rises by 55% to 215% across seeds. The evidence establishes advantages of particular starts on particular hosts, and the TinyStories result demonstrates a benefit from analytical initialization followed by training under this budget.

## Padding and norm effects

On the 384-image apparel cohort, the clean full-minus-frequency-only forced-choice gain is +9.38 points for Pythia, +10.42 for TinyStories and +11.20 for BabyLlama. In the padded-clean condition, these differences are +0.26, 0.00 and −0.78 points. The paired interaction estimates are −9.11 points [−12.50, −5.73], −10.42 [−13.80, −7.03], and −11.98 [−16.15, −7.81]. The padding condition downsamples to 6×6 before zero-padding, so this interaction combines a scale change with the new border. It identifies which evaluation preparation removes the measured spatial-feature benefit. Interaction intervals for digit transfer cross zero.

Muting the spatial writes without recompiling the votes asks a different causal question. On padded-clean BabyLlama it still lowers accuracy by 19.27 points [14.06, 24.48]. On TinyStories the drop is 9.38 points [5.73, 13.28]. The original circuits therefore use these features under padding, even though recomputing the prototypes using frequencies alone recovers the full circuit’s accuracy. The necessity of a path in the installed circuit and its incremental value over a recomputed alternative are distinct outcomes.

Within the audited layers, absolute incoming read-row norm perfectly ranks original installed slots ahead of the surviving slots in all four models. The original Boolean output writes are the two largest output-column norms in every host. The positive direction matters for a norm-outlier screen. In Pythia’s earlier layer, absolute write norm has AUC 0.039, so its installed writes tend to be small. A paired native-reference audit of write changes gives AUC above 0.9997 for all original layers. These are targeted audits of known layers and installations.

## Sidecar and reproducibility

The byte audit counts the map, all input coordinates and the scales. Token-ID lists are evaluation metadata used to score the forced-choice condition. Whole-vocabulary inference uses the stock head. The experimental portability snapshot appears in the ledger as an experimental file and is excluded from the deployed packing layout. JSON size includes serialization overhead. The dense figures below count only numerical payload and exclude Python objects and allocator overhead.

| Host | Archive JSON bytes | Float64 packing values | Float32 packing values | Float64 plus 16 Int32 evaluation IDs |
| --- | ---: | ---: | ---: | ---: |
| Pythia | 479,090 | 206,864 | 103,432 | 206,928 |
| GPT-BERT | 1,718,677 | 472,080 | 236,040 | 472,144 |
| TinyStories | 3,152,196 | 862,224 | 431,112 | 862,288 |
| BabyLlama | 2,202,756 | 604,176 | 302,088 | 604,240 |

The protocols, cohort manifest and offline audit record the hyperparameters and raw data hashes. The original computation uses the frozen MLP layouts and gate calibration. The conditional rank is the established singleton method. [Reproducibility details](REPRODUCIBILITY.md)

## Scientific assessment for integration

The strongest new empirical result is the separation of two causes of retention loss in fixed-width installations. In Pythia, recovery of the selected channels accounts for the full measured degradation. In GPT-BERT, the matched muted intervention leaves much of the host function intact and the active writes account for the severe degradation. The two successful hosts provide direct evidence that the same installation reaches the retention margin at different tested budgets on different corpora. This supports reporting domain-conditioned, circuit-specific retention envelopes alongside the existing coexistence result.

The GPT-BERT optical residual patch and the two-host positional transplant warrant mechanistic appendix treatment. They explain how the installed computations fail in cases where the model can still read the relevant representation. The cold-start GPT-BERT gradient control limits any architectural explanation of the recognition failure. The conventional prototype rules establish a standalone accuracy reference. The relevant empirical contribution is internally installed, fixed-parameter coexistence under measured preservation, with explicit accounting for the pixel interface and evidence about its failure modes. The component methods and diagnostic tools have close precedents. The relay experiments supply diagnostic evidence about routing, and their controlled failures leave compositional vision-language reasoning unsupported. [Primary-source audit](NOVELTY.md)
