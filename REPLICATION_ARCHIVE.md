# Cross-architecture replication and recoverable capacity

This study uses four fixed pretrained decoders. Existing checkpoints remain in their original locations. All model computation uses the same two logical CPU cores. All circuit placements use the established singleton conditional score and ridge reconstruction. New runs neither optimize model parameters by gradients nor change the number of parameters, vocabulary projection, or attention heads.

The [numerical tables](results/replication/tables.md) report the task, text and timing results. The [capacity curves](results/replication/capacity_curves.png) show the host-only and matched active trends, and the [curve data](results/replication/capacity_curves.csv) include the forecasts. The [summary record](results/replication/summary.json) links the joint weight overlays, checkpoint hashes, and individual model evidence.

| Requested checkpoint | Verified distinct trainable parameters | Decoder |
|---|---:|---|
| EleutherAI/pythia-14m | 14,067,712 | GPT-NeoX, six blocks, width 128 |
| babylm/babyllama-10m-2024 | 58,343,936 | Llama, 16 blocks, width 512 |
| allenai/DataDecide-dclm-baseline-60M | 76,394,880 | Original Ai2 OLMo, 16 blocks, width 384 |
| openai-community/gpt2 | 124,439,808 | GPT-2, 12 blocks, width 768 |

Counts follow the tensor headers and model layouts. The DataDecide release name reflects the advertised scale, and the full checkpoint includes both untied 50,304×384 vocabulary matrices. GPT-2 ties token input and output weights, while the file additionally serializes reusable attention-mask buffers. Their scalars do not count as model parameters. The BabyLlama release name identifies the training-data condition. Full files are checked against the pinned public SHA-256 before model inference. [Parameter inventory](results/replication/header_inventory.json) · [BabyLlama](https://huggingface.co/babylm/babyllama-10m-2024) · [DataDecide](https://huggingface.co/allenai/DataDecide-dclm-baseline-60M) · [GPT-2](https://huggingface.co/openai-community/gpt2)

## Fixed protocols

The final three MLPs carry the source programs. An orthonormal embedding transports the original mean-free coordinates to the new residual width. It preserves inner products among the transported wires and calibrates their dimension-dependent normalization scale. Stock GELU and GPT-2 Conv1D use the same affine gate, with the appropriate matrix orientation. The two SwiGLU architectures have biasless gate projections. They use a homogeneous coordinate to supply the affine offset and the up-projection factor. Its value is near one on packed inputs. That introduces an architecture-specific approximation because the coordinate drifts with normalization and host computation. Fused OLMo channels use the release's first-half multiplier and second-half gate convention. Its published model wrapper runs with CPU attention. [Original OLMo implementation](https://github.com/allenai/OLMo/blob/main/olmo/model.py)

More precisely, the port map $P$ is an isometry on the 127-dimensional mean-free source plane. For a biasless host, the fixed input map adds $\eta\|Px\|u$ along a unit vector $u$ orthogonal to that plane, with $\eta=0.35$. In the ideal RMS-normalized state of width $D$, the projection on $u$ is $\sqrt D\eta/\sqrt{1+\eta^2}$. Denote its actual value divided by that expression by $t$. A gate that needs $w^\top h+b$ uses $w^\top h+bt$ and the second projection reads $t$, producing $t\,\operatorname{SiLU}(w^\top h+bt)$. At $t=1$ this recovers the affine SiLU feature. The native GELU and SiLU paths also differ around their thresholds regardless of $t$. Readout directions use frozen vocabulary rows to assign the compiled results to tokens. Text can still activate incoming gates, and the protocol measures the effect with identical slots and muted installed writes.

Every active installation has a matched inactive baseline that overwrites the same slots and applies the same survivor reconstruction while writing no installed contribution. A separate sweep recovers 8%, 24%, 48%, and 72% of each suffix MLP by this inactive procedure. This measures text sensitivity to reclaiming those slots. The useful-program curves use simultaneous scope, dot product and vision with 40, 80, and 160 embedded references. Host recoverability at a slot count is a different measurement from active program success at that count.

Let $\delta_\ell(S)$ be the calibration-derived local residual write lost after overwriting and compensating a set $S$ of MLP slots. On a separate pre-edit probe split the study computes

$$q(S)=\sum_\ell \frac{\mathbb{E}\|\delta_\ell(S)\|_2^2}{\mathbb{E}\|r_\ell\|_2^2}$$

and uses $\widehat{\Delta \mathrm{NLL}}=c\,q(S)$. The scalar $c$ is fit once against no-op interventions replayed on the pretrained Pythia graph. Temporary hooks expose those interventions without changing the checkpoint. The other three architectures apply the same coefficient prospectively. Competing forecasts use equal fractional width and no host change. Activation effective rank and residual scale are also recorded as descriptors. This tests an empirical transfer prediction on four fixed checkpoints. It does not identify a parameter-size law, since architecture, tokenizer, pretraining curriculum and size vary together. The existing closed-form reconstruction and importance score have pruning precedents. [Transformer redundancy](https://aclanthology.org/2020.emnlp-main.398/) · [ZipLM](https://arxiv.org/abs/2302.04089)

Text uses a fresh EWT cohort and separate untouched BLiMP and PIQA items. Scope uses new carrier families and deeper cases at the compiled boundary. Vision includes fresh OptDigits from previously unscored samples in the original training writer pool, and disjoint test images from MNIST and USPS. The OptDigits pool is held out from the reference selection. It is not a new writer-independent split. Dot product uses distinct uniform and corner-delimited operands. Language retention uses paired text intervals and matched grammatical/continuation choices. One-token open-vocabulary outcomes are recorded alongside restricted answers.

The question experiment asks whether the input image matches a numeral named in a natural phrase. A fixed linear map of pooled frozen word embeddings supplies a reference cue. It cannot compute whether the image matches. The decoder computes internal image-class evidence and reads that cue to select the comparison. Shuffled images and an internal vote knockout test dependence on visual evidence. The cue read tests lexical selection, and success alone would not establish free-form or compositional language understanding. 

[Frozen protocol](results/replication/protocol_v2.json) · [First protocol](results/replication/protocol.json)

The first invocation stopped at an unimported covariance function in the descriptive activation-rank diagnostic. The correction kept cohorts, slot sets, prediction formula, and scoring rules fixed. The failure preceded the per-model forecast write and all parameter assignments.

## What the capacity forecast measures

Consider centered pretrained MLP feature matrices $A_K,A_S$ for survivor and reclaimed slots on the same inputs. Let $W_S$ map the reclaimed features to their native residual writes, with examples stored as rows. With an unconstrained compensating write and no ridge penalty, the least possible local squared error is

$$\min_B\|A_SW_S^\top-A_KB\|_F^2=\|(I-P_{A_K})A_SW_S^\top\|_F^2,$$

where $P_{A_K}=A_K A_K^+$ is the orthogonal projector onto the survivor span. For a biasless projection, use uncentered features. This condition applies to the fit distribution. Exact recovery of every removed feature is sufficient for zero local error, and exact recovery of their aggregate write is necessary and sufficient. Effective activation rank alone does not identify this write or the span retained by an allowed slot choice. The experiment uses the incumbent ridge fit and observes its held-out residual directly.

The local residual energy and next-token loss differ for two mathematical reasons. Write $z$ for native logits, $p=\operatorname{softmax}(z)$, and $d$ for the edited logit displacement. The exact loss difference on token $y$ is

$$\Delta\operatorname{NLL}_y=(p-e_y)^\top d + D_{\mathrm{KL}}(p\|\operatorname{softmax}(z+d)).$$

The signed first-order alignment can vary with the architecture and token. The KL term is bounded above by $\|d-\bar d\mathbf 1\|_2^2/4$, since the log-sum-exp Hessian is a categorical covariance with spectral norm at most $1/2$. This bound concerns logits. A residual perturbation must still propagate through the decoder suffix and fixed vocabulary head to produce those logits. A telescoping sequence of hybrid models that adds layer edits in forward order gives $\|d\|_2\le\sum_\ell L_\ell\|\delta_\ell(h_\ell^{\rm hybrid})\|_2$ if the unedited suffix from each layer has Lipschitz bound $L_\ell$ on the relevant segments. The virtual-reconstruction probe supplies pretrained inputs and feature-space energy. It does not certify hybrid states, suffix sensitivity, or alignment with next-token errors.

For identical replaced slots, let $L_0,L_m,L_a$ be the native, write-muted, and active corpus mean NLL. Then $L_a-L_0=(L_m-L_0)+(L_a-L_m)$ exactly. The second term measures the causal effect of enabling installed writes at the chosen slots, including downstream interactions. It does not separately estimate individual gates. Perplexity ratios multiply across the same decomposition.

## Capacity and prospective prediction results

The largest sampled host-only dose whose paired 95% perplexity interval stayed within the +5% budget was 48% for BabyLlama and 8% for GPT-2. Pythia's 8% point was +4.15% with an upper bound of +5.65%. DataDecide's 8% point was +5.85% with a lower bound of +3.98%. Neither Pythia nor DataDecide had a tested positive dose whose upper bound cleared the budget. The larger doses are discrete tests of the last three MLPs and cannot locate the exact capacity boundary or extend it to other depths.

At 72%, BabyLlama's +3.95% point estimate had an upper bound of +5.75%. The corresponding ratios increased by 140.66% on Pythia, 51.43% on DataDecide, and 41.28% on GPT-2. The total decoder size gives no monotonic ordering for these four curves. DataDecide has the lowest descriptive effective activation rank in the final MLP among these families, yet its 8% dose already exceeds the retention budget as a point estimate. Low effective rank alone is insufficient evidence of recoverable capacity under this intervention.

Across the 12 prospective points on the three unseen hosts, the Pythia-calibrated energy forecast had mean absolute error of 0.214 nats per token, compared with 0.283 for the width-only baseline and 0.144 for predicting no change. The single-dose forecast improved the mean error on its four high-dose tests to 0.145 nats, compared with 0.174 for the source energy forecast evaluated on the same points. On DataDecide it predicted +29.14% and +43.98% at the two higher doses, with observed changes of +32.83% and +51.43%. On GPT-2 it predicted +6.44% and +7.28%, with observed changes of +33.39% and +41.28%. These data give no reliable architecture-level forecast of a safe installation budget. [Measured and forecast curves](results/replication/capacity_curves.csv)

The original frozen Pythia joint checkpoint passed the new text budget at +1.75% [0.56%, 2.96%]. It gave 150/180, 17/120, and 32/100 unrestricted digit scores on the OptDigits writer pool, MNIST, and USPS. Its fresh typed and deeper scope scores were 168/192 and 68/192. This is a separately archived two-computation installation. The cross-family protocol's simultaneous arm adds a third computation and uses a common lowering and placement procedure. [Frozen Pythia reevaluation](results/replication/pythia_frozen_anchor.json)

## Active installation and language retention

| Host | Joint80 active PPL change [95%] | Same slots and muted writes | OptDigits | Typed scope | Uniform dot product |
|---|---:|---:|---:|---:|---:|
| Pythia | +21.00% [13.55%, 30.38%] | +6.78% | 149/180 | 183/192 | 215/240 |
| BabyLlama | +23.07% [17.62%, 29.11%] | +0.32% | 154/180 | 192/192 | 233/240 |
| DataDecide | +23.22% [15.97%, 31.30%] | +3.68% | 0/180 | 0/192 | 94/240 |
| GPT-2 | +2.87% [0.57%, 6.02%] | +0.35% | 0/180 | 91/192 | 231/240 |

The joint comparisons reuse 201 slots at identical layer-relative positions in the program. Each host selects native slots by its own calibration. On the two hosts that retain the three designed outputs, enabling the writes multiplies held-out text perplexity by 1.133 on Pythia and 1.227 on BabyLlama relative to the matched muted arm. The isolated scope program accounts for much of this pattern. It uses 39 neurons and costs +15.36%, +22.48%, and +19.74% text perplexity in Pythia, BabyLlama, and DataDecide, respectively. The same muted scope slots cost +1.74%, +0.09%, and +0.21%. DataDecide's additional loss occurred despite zero correct unrestricted scope answers. This comparison identifies spillover from the active writes and their downstream interactions. The host-only curve cannot predict how much useful active computation will fit.

Autonomous OptDigits recognition transferred to BabyLlama at 154/180 with isolated perplexity +0.30%. Pythia gave 149/180 at +3.25%. In these isolated arms MNIST and USPS rates were 18/120 and 30/100 for Pythia, and 24/120 and 36/100 for BabyLlama. BabyLlama fell to 4/120 on MNIST in the 201-slot joint arm while maintaining its OptDigits score. Neither DataDecide nor GPT-2 gave a correct unrestricted digit in the fresh sets, and their restricted OptDigits scores were near the balanced ten-class chance rate. The vision installation uses only a packed query raster at inference, with the labeled reference features encoded in the replaced MLP channels. These results support a bounded replication on BabyLlama and weak cross-dataset visual generalization.

The isolated dot-product arm produces 215/240, 233/240, and 231/240 unrestricted uniform predictions on Pythia, BabyLlama, and GPT-2. Each of these three scores 120/120 on corner inputs. DataDecide achieves 81/240 unrestricted on uniform inputs and 164/240 under the two-token restriction, with 98/120 and 111/120 respectively on corner inputs. GPT-2's isolated typed scope score is near chance at 91/192, with 123/192 on deeper cases. BabyLlama's successful scoped negation uses the same biasless SwiGLU lowering as DataDecide, so the gate type alone cannot explain the latter's failure. The tests did not identify a single cause of the architectural failures.

All digit and Boolean tokens had positive top-token margins in the isolated lexical-direction probe on every host. This establishes that the frozen heads can emit the chosen tokens from the constructed test states. It leaves open which combinations of gate response, intermediate state scale, and competing native writes prevented the complete visual pipeline from producing those states in DataDecide and GPT-2.

The joint Pythia, DataDecide, and GPT-2 arms show little movement on the two 48-item BLiMP subsets and 48-item PIQA cohort. BabyLlama fell from 47/48 to 42/48 on existential quantifiers, a paired change of −10.4 percentage points [−20.8, −2.1]. These small raw continuation-score probes test language retention beyond perplexity and cannot certify broad language noninferiority. The output heads were bitwise verified unchanged. Dense layer shapes are fixed, and the measured CPU latencies use five warm forwards in each condition. At the 201-slot dose, setup took 22.91–153.48 seconds and the slot fit and binding preparation took 0.061–14.971 seconds, across Pythia through GPT-2. These timings omit raster packing and the second reasoning pass. The sequential latency runs show sizable timing variation, particularly on BabyLlama. [Language and timing tables](results/replication/tables.md)

## Image-conditioned questions

The same-digit answer circuit produced 0, 4, 0, and 0 unrestricted correct answers out of 120 on Pythia, BabyLlama, DataDecide, and GPT-2, respectively. The lexical reference probe scored 107/120 in Pythia and 120/120 on the other three hosts. Under forced choice, each installed circuit scored at or near the native control. DataDecide's vote knockout gave the same overall score as its active circuit. These paired controls provide no evidence of successful image-conditioned language in this format. [Visual question controls](results/replication/tables.md)

A separate cohort posed two numerical comparison questions per image. Pythia and BabyLlama read 56/64 and 58/64 digits unrestricted, then answered 63/128 and 64/128 comparison questions using those tokens. The shuffled-token controls gave 62/128 and 64/128. DataDecide and GPT-2 both scored 64/128 using their emitted tokens, compared with 64/128 and 69/128 after shuffling. Direct image prefixes also failed to improve over the shuffled-pixel prefixes. The correct digit supplied as text yielded 63/128 on Pythia and 64/128 on all other models. Under this prompt the text comparison stage is itself a bottleneck. The tests distinguish reliable digit recognition on the source domain from image-conditioned linguistic reasoning. [Numerical questions and all controls](results/replication/tables.md)

## Relation to prior work

ZipLM already uses reconstruction-aware structured removal, and pruning work has found disagreements between calibration objectives and downstream retention. WeightCode shows that gradient-free weight programs can transfer across independently pretrained vision models. The empirical question here is whether a fixed decoder's recoverability under a controlled removal experiment predicts useful installation under the same slot choices, and whether that relationship transfers between text decoder families. The mathematical identities above are standard projection and likelihood results. They specify the scope of the prospective test. [ZipLM](https://arxiv.org/abs/2302.04089) · [Rethinking Layer Redundancy](https://arxiv.org/abs/2604.24938) · [WeightCode](https://arxiv.org/abs/2611.25476)

## Reproduction

The replication requires the original workspace assets and frozen checkpoints. [Source revisions and tensor digests](results/replication/header_inventory.json) identify the exact decoder files and vocabularies. The additional BLiMP files are `determiner_noun_agreement_1.jsonl` and `existential_there_quantifiers_1.jsonl` from the benchmark's `data` directory. The frozen protocol records selected case IDs. [BLiMP source data](https://github.com/alexwarstadt/blimp/tree/master/data)

For DataDecide, place the original `olmo`, `hf_olmo` and `olmo_data` packages from the pinned Ai2 revision in `assets/replication/runtime` with their dependencies. The optional local launcher imports the published decoder, configuration and tokenizer code and loads the checked Hugging Face weights. Its utility import uses the original `StrEnum` definition and omits the training-data and cloud I/O utilities. A smoke check compares the wrapper's logits with the native causal LM and compares ID inputs with equivalent embedding inputs. [Pinned Ai2 implementation](https://github.com/allenai/OLMo/tree/090253dac6688f2532509daa7aa2eb5fae50e956)

```powershell
.\.venv\Scripts\python.exe replication_inventory.py
.\.venv\Scripts\python.exe replication_study.py run --model pythia
.\.venv\Scripts\python.exe replication_study.py run --model babyllama
.\.venv\Scripts\python.exe replication_olmo_local.py check
.\.venv\Scripts\python.exe replication_olmo_local.py sensitivity
.\.venv\Scripts\python.exe replication_olmo_local.py study
.\.venv\Scripts\python.exe replication_sensitivity.py gpt2
.\.venv\Scripts\python.exe replication_study.py run --model gpt2
.\.venv\Scripts\python.exe replication_anchor.py
.\.venv\Scripts\python.exe replication_vision_reasoning.py run --model pythia
.\.venv\Scripts\python.exe replication_vision_reasoning.py run --model babyllama
.\.venv\Scripts\python.exe replication_olmo_local.py reasoning
.\.venv\Scripts\python.exe replication_reasoning_cached.py gpt2
.\.venv\Scripts\python.exe replication_summary.py
.\.venv\Scripts\python.exe replication_plot.py
.\.venv\Scripts\python.exe replication_export.py
```

The supplementary single-dose forecast must be written before the respective host's outcome table. It calibrates a single coefficient from a virtual intervention at 24% on the pre-edit probe and evaluates forecasts at 48% and 72%. Its rule was chosen after the Pythia and BabyLlama observations. Its prospective scope covers DataDecide and GPT-2 only. Existing per-model checkpoints and results should be kept when running a fresh copy.

The optional cached evaluator reuses the decoder's stock prefix keys and values across repeated prompts. It evaluates the same frozen numerical questions and verifies its logits and unrestricted and restricted decisions against uncached forwards on four text rows and four image rows. The cached evaluator's hash and observed parity checks are saved separately. The primary capacity, installation and language measurements use the frozen study runner.

The overlay export replays the measured assignments and verifies their slot counts and gate calibration fields. It compares each replayed joint80 tensor bitwise with the originally recorded overlay before saving the other arms. Each manifest identifies the required pretrained checkpoint, fixed input layout, and SHA-256 for each weight overlay. A plotting environment with Matplotlib renders the capacity curves from the saved summary without running a decoder.

The final hash check verified all 31 original checkpoint directories, the original native source, and all 28 replication overlays. The original checkpoints are recorded in the [pre-replication archive manifest](results/consolidated_checkpoint_manifest.json). The replication overlays have separate manifests for [Pythia](results/replication/pythia/overlay_manifest.json), [BabyLlama](results/replication/babyllama/overlay_manifest.json), [DataDecide](results/replication/datadecide/overlay_manifest.json), and [GPT-2](results/replication/gpt2/overlay_manifest.json).
