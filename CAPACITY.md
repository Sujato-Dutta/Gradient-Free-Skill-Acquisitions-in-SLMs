# Capacity and retention in fixed-width Pythia-14M

The successful autonomous checkpoint from the preceding study is preserved byte-for-byte. All experiments use the original 14,067,712 model parameters and two CPU cores. The new scope and vision operations are compiled into existing GELU MLPs. Input layouts supply pixels or a bounded lexical stream. Inference uses the original GPT-NeoX forward and vocabulary projection.

## Group overwrite cost

Let $W\in\mathbb{R}^{d\times n}$ be the down projection of a host MLP and $C=\mathbb{E}[(h-\mu)(h-\mu)^\top]+\lambda I$ the regularized covariance of its centered activations. Write $S$ for slots overwritten by a new computation, $R$ for retained slots, and $K=C^{-1}$. Constrain the host correction $D$ to satisfy $D_{:S}=-W_{:S}$. The cheapest quadratic host reconstruction has cost

$$F(S)=\min_{D:D_{:S}=-W_{:S}}\operatorname{tr}(DCD^\top)
      =\operatorname{tr}(W_{:S}(K_{SS})^{-1} W_{:S}^\top).$$

The unconstrained block of the normal equations gives $D_{:R}=W_{:S}C_{SR}C_{RR}^{-1}$. Substituting gives the Schur complement of $C_{RR}$, which is $(K_{SS})^{-1}$. An affine bias restores the host activation mean. The allocator uses a common ridge to compare subsets. The implemented reconstruction damps the surviving block separately and also reports its actual calibration residual. These quantities should not be conflated.

For a given current set $S$, the cost of adding $j$ is exactly

$$F(S\cup\{j\})-F(S)=\frac{\|W_{:j}-W_{:S}K_{SS}^{-1}K_{Sj}\|_2^2}{K_{jj}-K_{jS}K_{SS}^{-1}K_{Sj}}.$$

The numerator subtracts the component explained by the slots already selected, and the denominator is a Schur pivot. The implementation updates both by rank-one elimination. Each greedy step is optimal conditional on its prefix. The algorithm supplies no guarantee of the globally optimal subset. Joint compilation allocates the combined slots in a layer before reconstructing the host write once. On the same host and task cohorts, sequential installation provides a composition control.

## Capacity bounds and their scope

**Lower bound on required slots.** For a specified local computation with target write matrix $Y$ on a set of task inputs, $k$ existing units can produce a matrix of rank at most $k$. Its squared Frobenius error is at least $\sum_{i>k}\sigma_i(Y)^2$. This applies to the specified write interface. It is not a transformer circuit-complexity lower bound on a different schedule or representation. Maintaining live intermediate values and implementing nonlinear gates can require more slots than the output rank.

**Host deletion lower bound.** Because $C\succeq\lambda_{\min}(C)I$, $F(S)\geq \lambda_{\min}(C)\sum_{j\in S}\|W_{:j}\|_2^2$. The sum of the $k$ smallest eligible column norms gives a lower bound for any $k$-slot allocation. Conversely the greedy construction gives an attainable upper bound for this regularized local objective. Small individual conditional costs need not imply that a large group is recoverable. The off-diagonal term in the marginal cost captures this distinction.

**Host transfer and network loss.** If the centered second moment on a host test distribution satisfies $C_\text{test}\preceq\kappa C+\delta I$, the mean squared local reconstruction error from the chosen correction is at most $\kappa F(S)+\delta\|D\|_F^2$ when the same centering is used. The calibration bias is part of the residual when the mean also shifts, or equivalently the analysis can use augmented affine features. A new row whose GELU preactivation stays below $-m$ contributes at most $\|v\|_2\phi(m)$ in residual norm, by Mills' ratio. Let $L_\ell$ be a valid suffix Lipschitz constant on the interpolated hidden states, including the original vocabulary projection, and let $\epsilon_\ell$ be a bound on the RMS local error including the new write. Telescoping across edits, using Minkowski's inequality, and using $\|\nabla_z[-z_y+\log\sum_i e^{z_i}]\|_2\leq\sqrt{2}$ gives

$$\Delta\overline{\mathrm{NLL}}\leq\sqrt{2}\sum_\ell L_\ell\epsilon_\ell,
\qquad \frac{\mathrm{PPL}_{\mathrm{edit}}}{\mathrm{PPL}_{\mathrm{host}}}
\leq \exp\!\left(\sqrt{2}\sum_\ell L_\ell\epsilon_\ell\right).$$

The bound needs a valid domain-specific suffix constant and activation margin. A global LayerNorm bound using only its numerical epsilon can be much too loose. The 5% decision in this study uses paired held-out data. The circuit proof and local bounds do not certify it by themselves.

## Two programs in the same allocator

**Packed scoped negation.** A fixed lexical input layout records the positions of the opening marker and occurrences of `not` and false literals. It discards neutral words without testing which side of the marker they occur on. With event $e_i$, delimiter bit $b_j$, and witness $r=1$, the first block constructs

$$c=\sum_j\left[\sum_{i>j}e_i-M(r-b_j)\right]_+$$

using one gated row per candidate position. For a single opening marker and bounded counts, exactly one term supplies the inside count. The second block applies a flat-top parity spline with knots at $k+0.25$ and $k+0.75$. It emits the corresponding original vocabulary token. The compact program occupies 25 rows in layer 4 and 33 in layer 5. Comparisons of typed inputs preserve the formal scoping problem and leave stock text-token parsing outside this installation.

A follow-up inserts an even-width reflection before decoding parity. With the count stored as $p/r$, the fold is $p-2[p-4r]_++2[p-8r]_+-2[p-12r]_+$. On counts from 0 through 16, it maps to $[0,4r]$ and preserves parity on the integer lattice. It uses five middle-layer rows and nine final rows after the same 25-row count stage. This saves 19 total scope rows and 24 final-layer rows. Compositions of triangle maps are established depth-width constructions. Here the comparison measures the retention benefit of a lower slot demand. [Telgarsky](https://proceedings.mlr.press/v49/telgarsky16)

**Geometric vision.** The model computes 16 local directional contrast filters and their absolute responses in layer 4. Layer 5 combines these nonlinear responses with low-frequency spatial features before the internal exemplar comparisons. The filters operate on four local cells and capture horizontal, vertical and diagonal variation. A magnitude transform is 1-Lipschitz elementwise, so the feature-distance change is bounded by the corresponding linear filter change. Fixed cell boundaries leave substantial translation sensitivity. The feature circuit still uses 80 internal reference records and receives only one query image at inference. This tests a feature-stage improvement over the previous exemplar bank, keeping the same source gallery. It does not establish template-free recognition.

## Evaluation protocol

The primary held-out cohorts contain 997 writer-independent OptDigits images excluded from both earlier test cohorts, 512 fresh scoped expressions, and 600 EWT sentences disjoint from all earlier text cohorts. On paired per-item bootstrap intervals, the noninferiority margins are 0.95 for relative installed accuracy and 1.05 for relative text perplexity. One-pixel shifts are a deterministic perturbation of the same digit cohort. A further 400 MNIST test images are downsampled to 8×8 with fixed area pooling and evaluated without fitting on MNIST. This is cross-dataset transfer from higher-resolution source images, with inference still at the compiled 8×8 resolution. Magnitude, activation-energy and singleton conditional scores receive the same compiled visual computation and surviving-neuron reconstruction. The activation baseline is analogous to activation-aware structured pruning and is not a replication of per-weight Wanda. [UCI OptDigits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) · [MNIST](http://yann.lecun.com/exdb/mnist/) · [English Web Treebank](https://universaldependencies.org/treebanks/en_ewt/index.html)

## Prior art

Optimal Brain Surgeon, Optimal Brain Compression and SparseGPT already derive inverse-curvature deletion and compensation updates. AlphaEdit uses preserved activation null spaces. The group objective here is a structured application of related identities. Tracr, Tracr-Injection, WeightCode and prior zero-gradient circuit grafts establish adjacent compiler or installation settings. Local directional filtering followed by absolute value has direct precedent in scattering methods. None of these components or their assembly establishes novelty on its own. The empirical question here is what can coexist in a pretrained decoder at measured capacity and retention budgets. [Optimal Brain Surgeon](https://papers.neurips.cc/paper_files/paper/1992/file/303ed4c69846ab36c2904d3ba8573050-Paper.pdf) · [Optimal Brain Compression](https://arxiv.org/abs/2208.11580) · [SparseGPT](https://arxiv.org/abs/2301.00774) · [Wanda](https://arxiv.org/abs/2306.11695) · [AlphaEdit](https://arxiv.org/abs/2410.02355) · [Tracr](https://arxiv.org/abs/2301.05062) · [Tracr-Injection](https://aclanthology.org/2025.findings-acl.146/) · [WeightCode](https://arxiv.org/abs/2611.25476) · [Zero-gradient circuit grafting](https://arxiv.org/abs/2611.26450) · [Scattering representations](https://arxiv.org/abs/1112.1120)

## Held-out results

| Checkpoint | Scoped greedy answers | Digit choices | Text perplexity increase on 600 fresh sentences |
| --- | ---: | ---: | ---: |
| Packed scope alone, joint-margin selector | 496/512 | — | 3.43% [2.14%, 4.91%] |
| Geometric vision alone, joint-margin selector | — | 779/997 | 2.42% [1.74%, 3.09%] |
| Simultaneous allocation before folding | 496/512 | 779/997 | 7.51% [5.58%, 9.52%] |
| Folded joint, 96 calibration sentences | 512/512 | 780/997 | 4.41% [3.46%, 5.37%] |
| Folded joint, 440 calibration sentences | 512/512 | 779/997 | 2.17% [1.06%, 3.33%] |

The scope reference checkpoint gave 512/512 on the same expressions using its prior stock-text interface. Packed scope retained 96.88% with a paired bootstrap interval of 95.31% to 98.24%. The joint decoder gave 60/128 forced choices through the stock-text protocol and retained 512/512 only under the packed interface after folding. Reversing the lexical event stream before the packed scope-only model yielded 64/128. On a separate new set with three or four outside negations, the folded joint variant gave 232/256. These are bounded scoping results.

On the 997 OptDigits images, the preserved autonomous checkpoint got 735 correct and the geometric installer got 779, including 778 top-vocabulary digits. The paired gain was 4.41 points [2.51, 6.42]. Under the same allocator, gallery, output gain, and calibration, omitting the edge feature stage gave 745 clean and 339 shifted correct. The full program gave 779 and 385. The corresponding paired gains were 3.41 points [1.60, 5.32] and 4.61 points [3.31, 6.02]. Omitting surviving-neuron reconstruction retained 779 clean correct and increased text perplexity by 15.45%. This control tests the effect of reconstruction as a whole. It does not compare different regression estimators.

On this visual program, the joint-margin allocator reduced text perplexity relative to singleton conditional, activation-energy, and magnitude variants by 0.32%, 0.81%, and 6.92%, respectively. Paired ratios were 0.9968 [0.9937, 0.9999], 0.9919 [0.9857, 0.9976], and 0.9308 [0.9193, 0.9421]. The conditional comparison narrowly excludes equality before correction for multiple comparisons. All visual selection methods reached 779 or 780 correct. The scope singleton allocator had a lower text penalty than the joint allocator (2.75% versus 3.43%) at the same 496/512. The paired interval there crossed equality. Joint allocation versus sequential composition also crossed equality. The evidence supports local visual retention gains over magnitude and activation-energy selection, with no general claim of superiority across both programs.

The higher-resolution MNIST source check gave 79/400 after conversion to the compiled 8×8 interface, versus 65/400 for the preserved autonomous checkpoint. On the two-image same-digit question, raw image conditioning, supplying the model's emitted digits, and supplying the correct digits in text each gave 60/120 on balanced pairs. The single-image even-or-odd question gave 76/150, with every selected answer `no`. Prefixing a natural request for a digit produced 106/150 exact top-vocabulary digits. Recognition and prompt-compatible digit emission are supported. Broader visual reasoning and high-resolution operation remain unestablished.

The nonfolded joint checkpoint had seven EWT tokens with positive final scope preactivations. Disabling only the scope emitter for the text probe reduced the perplexity increase from 7.51% to 4.71%. That is a causal interference diagnostic, since the ablation also disables the intended scope answer. Tightening the gate from a larger sample of unlabeled training text produced no additional margin update. The rare test triggers did not occur in that calibration sample. Final-layer constrained reconstruction did not beat the uncorrected model on development. It retained the original 7.51% penalty on the 600-sentence cohort and gave 6.80% [5.15%, 8.61%] on a disjoint 500-sentence cohort. The folded model gave 4.71% [3.66%, 5.78%] on those 500 sentences. Both folded point estimates clear the text budget, while their individual confidence intervals cross 5%.

Rebuilding the same folded programs using 440 unlabeled training sentences changed the allocation, gate calibration, and surviving-neuron reconstruction. It preserved 512/512 scope and 779/997 digit choices (778 top-vocabulary digits), matching the geometric vision installation on per-image correctness. Text perplexity rose 0.64% [−0.35%, 1.56%] on the second 500-sentence cohort and 1.86% [0.78%, 2.92%] on a third disjoint 300-sentence cohort. Across 1,400 disjoint sentences and 19,913 tokens, the paired increase was **1.57% [0.96%, 2.25%]**. The choice to increase calibration followed the initial joint results, with the symbolic programs and modal payloads frozen. The third cohort was fresh to all folded-checkpoint evaluations. The packed scope won 232/256 on the separate higher-distractor cohort even after widening calibration. The retention criteria pass on the measured host and primary task cohorts, while the typed input boundary and cross-dataset accuracy limits still apply.

## Reproduce

Use the existing CPU-only environment and upstream checkpoints. The three `capacity_pilot.py` evaluation commands use the frozen development selections. The later repair, folding, and gate checks are exploratory follow-ups and preserve the earlier artifacts.

```powershell
.\.venv\Scripts\python.exe capacity_data.py
.\.venv\Scripts\python.exe capacity_pilot.py screen
.\.venv\Scripts\python.exe capacity_pilot.py rescreen
.\.venv\Scripts\python.exe capacity_pilot.py vision
.\.venv\Scripts\python.exe capacity_pilot.py scope
.\.venv\Scripts\python.exe capacity_pilot.py joint
.\.venv\Scripts\python.exe capacity_audit.py
.\.venv\Scripts\python.exe capacity_ablation.py
.\.venv\Scripts\python.exe capacity_repair.py
.\.venv\Scripts\python.exe capacity_guard.py
.\.venv\Scripts\python.exe folded_joint.py
.\.venv\Scripts\python.exe folded_joint.py --wide-calibration
.\.venv\Scripts\python.exe folded_verify.py
```

`raw_digit.py CHECKPOINT RASTER.json` accepts an 8×8 JSON array of raw pixel values. `raw_scope.py CHECKPOINT "<< outside text @@ not False ::"` encodes the declared lexical stream and leaves counting and parity to stock generation. The checkpoints include the required fixed layouts. Item scores, split indices, reconstruction costs and bootstrap intervals are in `results/fixed_capacity`.
