# Fixed-capacity validation

The existing joint artifact remains at `results/fixed_capacity/checkpoints/joint_folded_wide`. Its eight files were copied to a read-only archive at `results/validation/frozen_joint` and checked against both the original files and the previous weight digest. The SHA-256 of each file is recorded in `results/validation/frozen_joint.json`. The model contains 14,067,712 parameters, and all model processes used affinity to the same two CPU cores.

## Matched installation protocol

The write-once `results/validation/forecast.json` records fixed neuron counts, predicted layer-local errors and candidate indices before any model edits or holdout inference. Programs and amplitudes come from the earlier joint checkpoint. Calibration uses the same 440 EWT training sentences in every arm. Reconstructing the removed contributions uses the same ridge regression across all arms. Gates use the same algorithm and thresholds, and downstream gates can react to earlier edits without changing the frozen slot sets. The scope-only, vision-only and simultaneous conditions each compare the Schur greedy selector with a fixed singleton score, activation-weighted magnitude, and weight magnitude.

The primary superiority criterion requires both statistically lower text perplexity and no more than a three-point accuracy loss relative to the singleton selector, within each isolated capability. Scope uncertainty resamples the 48 carrier frames. The primary vision statistic averages equally over 500 MNIST and 500 USPS images. MNIST indices exclude the prior 400-image test sample, and USPS is new to these evaluations. The 400 additional affine OptDigits images use fresh transformations of already used source images. Those results are descriptive. The host corpus uses 420 distinct EWT development sentences absent from the previous EWT train and test splits. The 576 scope inputs vary carrier, distractor, surface form and depth, and use the established typed serialization. [EWT](https://universaldependencies.org/treebanks/en_ewt/index.html) · [OptDigits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) · [USPS distribution](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass.html)

The frozen checkpoint is also scored against pretrained Pythia on 320 pairs from each of BLiMP intransitivity, BLiMP negative polarity items, and PIQA. PIQA compares truncated-to-divergence continuations using raw summed log probability and is a controlled retention measure. The separate LAMBADA check uses stock greedy generation and measures exact first-word completion on 400 fresh examples. These held-out claims refer to our experiment. The datasets may overlap the original pretraining corpus. [BLiMP](https://aclanthology.org/2020.tacl-1.25/) · [PIQA](https://arxiv.org/abs/1911.11641) · [LAMBADA](https://aclanthology.org/P16-1144/)

## Frozen checkpoint results

On fresh EWT development, the frozen checkpoint's perplexity increase was **1.95% [1.11%, 2.79%]** relative to pretrained Pythia. The raw results are recorded in `native_and_frozen.json`. For each downstream comparison below the lower paired 95% confidence bound clears the three-point retention margin. The low absolute LAMBADA result limits the evidence on open-ended competence.

| Language evaluation | Pretrained | Joint checkpoint | Paired change and 95% CI |
|---|---:|---:|---:|
| BLiMP intransitivity | 227/320 | 227/320 | 0.00 pp [−2.19, +2.19] |
| BLiMP negative polarity items | 193/320 | 201/320 | +2.50 pp [0.00, +5.31] |
| PIQA | 185/320 | 183/320 | −0.63 pp [−2.50, +1.25] |
| LAMBADA first-word generation | 5/400 | 4/400 | −0.25 pp [−0.75, 0.00] |

## Allocator results

The Schur greedy selector missed the primary superiority criterion in both isolated capabilities. It matched the singleton conditional selector on every scope and primary vision correctness indicator. Both confidence intervals on relative perplexity cross equality. Simultaneous installation also showed no advantage over singleton selection. The joint selector was better than magnitude selection in both isolated tasks, improving scope accuracy by about 1.6 points while maintaining vision accuracy. Activation-energy selection gave a higher scope score, and the joint selector did not clear the predefined scope accuracy margin against it. All paired estimates and per-item scores are available under `results/validation`.

| Installation | Joint / singleton perplexity ratio, paired 97.5% CI | Joint / magnitude | Joint / activation energy |
|---|---:|---:|---:|
| Scope | 0.99988 [0.99794, 1.00192] | 0.96175 [0.95000, 0.97147] | 0.97647 [0.96598, 0.98481] |
| Vision | 0.99797 [0.99514, 1.00098] | 0.94656 [0.93400, 0.95853] | 0.98407 [0.97670, 0.99130] |
| Simultaneous | 1.00306 [0.99950, 1.00652] | 0.92511 [0.90796, 0.94172] | 0.97097 [0.95840, 0.98255] |

The pre-edit local MSE forecast ranked end-to-end perplexity with Spearman correlation **1.00 for scope**, **1.00 for vision**, and **0.80 for simultaneous installation**. That rank pattern is driven partly by the naive controls. Held-out anchored MLP error including actual gates instead gave **−0.80**, **0.80**, and **−0.80**, respectively. This demonstrates a concrete failure mode in computing expected local error from deletion and reconstruction alone.

The joint comparison arm remained noninferior to the frozen checkpoint on the installed tasks. It matched all 576 scope and all 1,400 visual correctness indicators and increased EWT perplexity by 2.02% [1.17%, 2.86%] relative to the pretrained model.

## Visual transfer and visual questions

The visual extension retained the 80 reference slots and used farthest-point selection in the fixed feature coordinates to replace four OptDigits references per digit with canonical MNIST training references. On the fresh MNIST test cohort, accuracy moved from **99/500 to 210/500**, a gain of 22.20 points [18.20, 26.20]. USPS moved from 198/500 to 192/500 (−1.20 points [−3.80, +1.40]) and affine OptDigits moved from 115/400 to 89/400 (−6.50 points [−9.25, −4.24]). The positive result is source coverage within MNIST and the USPS result supplies an unseen-dataset control. The joint mixed bank gave the frozen scope and EWT scores of 519/576 and +1.95%, respectively. See `vision_extension.json`.

The initial three-block parity circuit gave 0/400 correct greedy answers. It first wrote location-sensitive image features, then emitted class votes, then combined the even-minus-odd vote with a typed question bit. Its design used the raw input marker expectation at the final gate. A preregistered follow-up reduced the early residual writes while increasing the downstream reads by the inverse factor and calibrated the final marker threshold on unlabeled training images.

On fresh examples, the separate follow-up circuit gave **391/500** correct stock greedy answers across the two complementary questions on 250 images. Shuffling images reduced accuracy to **245/500** (29.20-point difference [21.60, 36.80], with intervals resampled by image). Changing only the typed query flipped the output on 226/250 image pairs. Reflecting just the internal parity-vote coordinate caused the output to match the opposite answer on 375 of the 391 originally correct cases. Both controls preserve the model's vocabulary projection. The typed cue carries the choice of question, and the visual model computes the response internally. Free-form question understanding remains unverified. This reasoning variant **fails the text retention gate** with perplexity at 4.77× [4.36×, 5.32×] pretrained. It is a separate experimental configuration. See `predicate_followup.json`.

## Prospective predictions and their scope

For centered host activations with covariance $C$ and pretrained output weights $W$, let $K=(C+\lambda I)^{-1}$. Removing a column set $S$ incurs the optimum regularized centered cost $F(S)=\operatorname{tr}(W_S K_{SS}^{-1} W_S^\top)$. The optimal objective increases along nested removal sets because each extra deletion adds a constraint. The realized unregularized reconstruction error is recorded separately. Keeping activating gates silent at inference avoids installed writes, while the surviving-neuron fit approximates the missing host write.

For any linear host reconstitution of the remaining columns, the optimally centered ordinary MSE summed over residual coordinates is at least $\lambda_{\min}(C)\lVert W_S\rVert_F^2$. To see this, write the residual output error as $M x$. The removed columns of $M$ are fixed to $W_S$, and $\operatorname{tr}(MCM^\top)\geq\lambda_{\min}(C)\lVert M\rVert_F^2$. This floor can be weak at near-singular $C$. For centered target output $Y$ factoring solely through $k$ assigned neuron outputs, its least possible squared local reconstruction error is bounded below by the squared singular-value tail beyond rank $k$, by Eckart–Young. The rank argument concerns the specified write and its specified inputs. Skip pathways and depth can carry information outside that write.

Along each planned joint prefix, the same calibrated ridge fit produces a prospective reconstruction error at half, nominal, and double slot counts. Held-out host activations test these forecasts without gating effects. Separately, the actual modified MLP is evaluated on the native held-out input at that layer. The resulting error includes any activation of the installed gate. Ranks of the sum of the prospective layer errors are also compared with end-to-end text perplexity. The rank correlation uses four allocator arms per condition and is descriptive. End-to-end accuracy depends on propagated perturbations, thresholds and the distribution of readout margins. Finite calibration evidence here gives no useful numerical global perplexity certificate. The conditional suffix-sensitivity inequality remains stated in [the capacity derivation](CAPACITY.md).

The gate-free measurement increased with the requested slot count in each layer. All nine held-out MSEs exceeded their corresponding frozen calibration forecasts by factors from 1.24 to 1.64. This checks the direction of the capacity trade-off under the tested replay shift.

Gate leakage can overwhelm this forecast. At scope-only layer 4 with the joint selector, calibrated reconstruction MSE was $1.46\times10^{-6}$ and held-out reconstruction MSE with the gate removed was $2.34\times10^{-6}$. The actual edited MLP on the same native held-out layer inputs gave MSE $15.97$. The anchored diagnostic establishes a large installed write under off-calibration inputs. The full edited network uses its own upstream activations and normalization, so the diagnostic is separate from its mild end-to-end perplexity difference.

The independent numeric capability takes the sign of a three-coordinate dot product. Its first edited block writes a scalar using $ab=( (a+b)^2-(a-b)^2 )/4$. The even piecewise-linear interpolant to $x^2$ on $[-2,2]$ uses knots spaced by $h$ and has pointwise error in $[0,h^2/4]$. Taking the difference of two such errors yields absolute three-coordinate dot error at most $3h^2/16$. The two forecasts use $h=1$ and $h=1/2$, requiring 24 and 48 early slots respectively plus two output slots. The bound is an ideal ReLU result. GELU shape error, gate offsets, normalization and residual drift can violate it in the model. A writer knockout and paired internal-coordinate measurement expose those effects. [Yarotsky on neural multiplication](https://arxiv.org/abs/1610.01145) · [Telgarsky on depth and polynomial approximation](https://proceedings.mlr.press/v70/telgarsky17a.html)

On the 512 uniform vectors, the measured accumulator MAE fell from 0.03612 to 0.00955. On 256 vectors near the corners of the input cube it fell from 0.04708 to 0.00907. Every observed accumulator error was inside the corresponding ideal spline bound. At fine resolution, two-way sign accuracy was **758/768**, compared with **349/768** for pretrained Pythia and **326/768** after zeroing the upstream installed writes while retaining the final sign reader. Stock greedy accuracy at the original readout gain was **568/768**, with a larger gap on uniform vectors. The typed numeric interface supplies the operands and a constant-norm witness. It never supplies products or signs. See `dot_extension.json`.

On a separate 512-vector uniform holdout, a fourfold gain on the final two installed columns increased stock greedy accuracy from **329/512 to 458/512** (+25.20 points [21.48, 28.91]). The upstream accumulator values were identical in both arms. Fresh text perplexity was identical between the tested gains at +0.47% versus pretrained Pythia. The fourfold gain reached 510/512 when restricted to the two answer words. See `emission_followup.json`.

## Novelty audit

| Comparison | Common mathematical or experimental content | Scope of the contribution here |
|---|---|---|
| Optimal Brain Surgeon and ZipLM | ZipLM Algorithm 1 applies inverse-Hessian elimination, compensates surviving output columns and updates the next structure's score. For single-column structures and centered covariance it gives the same greedy recurrence and selected slots as this allocator. Centering absorbs the affine mean. | Reusing those slots for precompiled, gated computations. The allocator identity and its solvers are established. [OBS](https://papers.neurips.cc/paper_files/paper/1992/file/303ed4c69846ab36c2904d3ba8573050-Paper.pdf) · [ZipLM Algorithm 1](https://papers.neurips.cc/paper_files/paper/2023/file/ced46a50befedcb884ccf0cbe8c3ad23-Paper-Conference.pdf#page=4) |
| SparseGPT and Combinatorial Brain Surgeon | Earlier one-shot curvature reconstruction and joint importance of deletions. The latter searches exchanges using the interaction between removals. | The tested controls are structured magnitude, activation and fixed singleton scores. The comparisons do not benchmark general combinatorial optimality. [SparseGPT](https://arxiv.org/abs/2301.00774) · [Combinatorial Brain Surgeon](https://proceedings.mlr.press/v162/yu22f.html) |
| PackNet and Piggyback | Fixed-capacity learning by opening or masking weights to protect old tasks. | Direct affine GELU installation with no learned masks or backpropagation is a different operating regime. [PackNet](https://openaccess.thecvf.com/content_cvpr_2018/html/Mallya_PackNet_Adding_Multiple_CVPR_2018_paper.html) · [Piggyback](https://openaccess.thecvf.com/content_ECCV_2018/html/Arun_Mallya_Piggyback_Adapting_a_ECCV_2018_paper.html) |
| AlphaEdit | Analytic activation geometry used to constrain interference. | Reconstructing output columns on centered host replay and imposing a modality gate are the tested operations. [AlphaEdit](https://arxiv.org/abs/2410.02355) |
| Tracr, Tracr-Injection and A CPU Inside an LLM | Hand-specified computations compiled to transformer weights. Tracr-Injection uses distillation into pretrained models. The recent zero-gradient compiler also reports arithmetic and Boolean grafts and analyzes normalization, using width-extension primitives. | Current experiments test repurposed existing slots, unchanged vocabulary projection, and explicit pressure on the host in 14M parameters. [Tracr](https://arxiv.org/abs/2301.05062) · [Tracr-Injection](https://aclanthology.org/2025.findings-acl.146/) · [A CPU Inside an LLM](https://arxiv.org/abs/2611.26450) |
| Sparks of Weight-Space Programming and WeightCode | Direct weight writing and task-specific executable weight programs. WeightCode already demonstrates reuse, accumulation and causally isolated gated computations. | This study measures matched fixed-slot allocation and typed visual and symbolic circuits within a decoder. [Sparks](https://weightspaceprogramming.tech/research/sparks-weight-space-programming/) · [WeightCode](https://arxiv.org/abs/2611.25476) |
| ZeroCap and scattering | ZeroCap conditions a frozen language model by using a separate vision model. Scattering establishes fixed filtering and modulus as visual representations. | The image experiments place the features and reference-bank votes in the decoder itself. Autonomy applies to inference. Offline bank assembly uses labeled references. [ZeroCap](https://openaccess.thecvf.com/content/CVPR2022/html/Tewel_ZeroCap_Zero-Shot_Image-to-Text_Generation_for_Visual-Semantic_Arithmetic_CVPR_2022_paper.html) · [Scattering](https://arxiv.org/abs/1112.1120) |

The mathematical allocator, fixed-capacity reuse, gating, spline multiplication and local linear-algebra bounds have substantive prior art. The evidence can support an empirical result on coexistence, causal behavior and limits of prospective local forecasts. A novel general allocation theorem or a winning allocator across the installed tasks requires additional evidence.

An independent recomputation of ZipLM's singleton-structure update reproduced the first eight selected slots in each edited layer. The maximum difference between corresponding regularized marginals was below $10^{-18}$. See `confirmation_metrics.json`.

Local error and end-to-end degradation can diverge even in the pruning setting. GISP explicitly targets a global task objective with first-order gradients. The relevant empirical question here is whether a fully forward-only local estimator can rank complete installations with active gates. [GISP](https://aclanthology.org/2026.acl-long.1653/)

The OptDigits-only visual follow-up estimates finite difference tangents $U_i$ for translation and zoom of each prototype. It substitutes $m'_i=(I-0.75U_iU_i^\top)m_i$ for prototype normal $m_i$ and adjusts the bias so its score on the base prototype is unchanged. The derivative along a tangent direction shrinks to one quarter of its original value. The local claim assumes the feature map is approximately linear on that perturbation. Runtime raster packing and the number and assignments of neurons are matched. Transformation tangent methods have prior art on handwritten digits. [Simard, LeCun and Denker](https://proceedings.neurips.cc/paper_files/paper/1992/hash/26408ffa703a72e8ac0117e74ad46f33-Abstract.html)

On a second disjoint set of 500 examples per dataset, the tangent projection reduced MNIST accuracy from 101 to 60 correct (−8.20 points [−11.20, −5.60]) and USPS accuracy from 209 to 189 (−4.00 points [−7.00, −1.00]). The first-order invariance has an algebraic guarantee. The recognition hypothesis failed empirically. See `tangent_followup.json`.

## Artifacts and reproduction

The original and corrected extension protocols are both preserved. The first extension run evaluated the frozen recognition reference, then stopped while decoding a truncated public MNIST training archive, before any extension weights were edited. The revised protocol pins the canonical MNIST train archive and adds an image-shuffle control and internal accumulator probe. It preserves the candidate thresholds and holdouts. Later tangent, readout and parity follow-ups use separate write-once configurations and disjoint evaluation samples chosen after the preceding results.

```powershell
.\.venv\Scripts\python.exe validation.py run
.\.venv\Scripts\python.exe validation_extensions.py run
.\.venv\Scripts\python.exe validation_generation.py
.\.venv\Scripts\python.exe validation_tangent.py run
.\.venv\Scripts\python.exe validation_emission.py run
.\.venv\Scripts\python.exe validation_predicate.py run
.\.venv\Scripts\python.exe validation_analysis.py
```

The run commands load the existing frozen forecasts. `validation.py` saves each matched arm separately and resumes from validated results with the same forecast hash. For a new experiment directory, the scripts' `plan` stages write new forecasts before evaluation and refuse to replace existing ones.

`validation_assets.py` retrieves the public additions and verifies SHA-256 digests. The original workspace assets and frozen prototype selection remain prerequisites. It reconstructs the original transport record from the canonical MNIST gzip for hash reproduction. Only the complete canonical file supplies training images to the experiment.
