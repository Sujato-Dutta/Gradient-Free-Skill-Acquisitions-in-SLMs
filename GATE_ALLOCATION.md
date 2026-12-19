# A pre-edit gate interference experiment

This round tests whether a fixed-capacity allocator benefits from forecasting the behavior of the incoming circuit as well as the removed host computation. It uses pretrained Pythia-14M, the existing typed vision, scope, and dot-product programs, and one CPU core for model computation. A manifest records the weights and auxiliary files of every existing checkpoint before the run. The experiment writes new artifacts to `results/gate_round`.

## Mathematical distinction

Let $Z$ be the pretrained MLP output activations, $W$ the following linear write matrix, and $S$ a set of slots removed for an incoming program. If $D_S h$ and $c_S$ denote the common ridge compensation fitted on surviving activations $h$, the local replacement written to the residual stream is

$$
r_{S,P}(h,x)=D_Sh+c_S-W_S h_S+G_P(x).
$$

Here $G_P(x)$ is the sum of the proposed program's gated writes at that layer on normalized residual $x$. The old local reconstruction objective has no $G_P$ term. Adding $G_P$ to an ordinary squared-error teacher regression alone provides a weak distinction. If the regression has a common covariance and the incoming write is linear in the original activations, the objective can collapse to an OBS problem with an effective write matrix. A nonlinear crossing cost or full decoder readout on changing activations avoids that reduction.

The candidate generator uses the conditional singleton innovation $e_j=(Z_cK)_{:j}/K_{jj}$, with $K$ the common damped precision, to estimate residual displacement $d_j=-e_jw_j$. Starting from a shortlist of up to three times the required slot count, it ranks choices using their host reconstruction score and two signed activation terms:

- **Current gate write.** It estimates cancellation or reinforcement by averaging $d_j^\top G_P/\max(1,\lVert G_P\rVert)$. The sign differentiates residuals of equal reconstruction energy.
- **Next gate margin.** At every token, choose the next edited block's largest gate preactivation $g$. Its LayerNorm derivative supplies a local gate normal $v_g$. The nominated score is the mean change in $\operatorname{softplus}(g/\tau)$ when $g$ is shifted by $v_g^\top d_j$, with $\tau=0.20$. This proposal models the skip path as the identity between the two blocks. It is a nomination heuristic with an analytical, one-sided crossing cost.

For example, equal-energy residual displacements of $+0.02$ and $-0.02$ along a gate normal have different effects when the original margin is $-0.01$. The former crosses the threshold and the latter moves away. The choice can reverse if the incoming gate normal reverses, while the pretrained activations and write matrix stay fixed. ZipLM's OBS cost uses those same host quantities in both cases and keeps the same ordering.

The final candidate score uses full-network replay instead of the identity transport approximation. A temporary forward hook computes the MLP using virtual parameter tensors. Each edited layer sees the changed upstream states, so downstream attention, LayerNorm, gate activations and text logits respond to the proposed edit. For the same inputs and numerical operations, the replay and the materialized model represent the same recurrence. A separate same-input check tests this implementation identity. Generalizing the screen estimates to an unseen corpus is the forecast test.

The host score is mean next-token loss relative to the pretrained decoder, with an extra penalty equal to the mean positive gate-attributable loss in the worst tenth of screen sentences. To measure gate attribution, a second forward pass zeros installed outgoing writes and leaves compensation and displaced slots in place. Its difference from full replay includes downstream effects and interactions among the enabled gates. Positive gate preactivation is recorded separately. GELU can emit a small value even at negative preactivation, and a positive preactivation need not damage the final logits.

## One-round protocol

Each capability has one Schur greedy ZipLM-style arm, a singleton conditional arm, and one gate-aware arm chosen between two frozen candidate weights. Model architecture, layer budgets, payloads, preactivation affine weights, gate parameters and host reconstruction rule are matched for a capability. The vision and scope gates come from the prior folded joint run. The dot product uses the previous fine spline and fourfold readout gain. No gain, threshold, layer budget, or payload is tuned during this round.

A read-only prospective record contains the selected indices and screen estimates of gate-positive counts, gate-attributable loss, task accuracy and downstream text perplexity before any parameter assignment. The untouched language holdout contains 220 EWT development sentences and the selection screen contains 140 different sentences. The holdout scope examples use 32 new carrier families and the numeric task uses fresh operands. The visual test combines 320 deterministic affine transformations of previously seen OptDigits source images with 100 MNIST images excluded from prior evaluation cohorts. Both arms are evaluated on the same items in each comparison. The host comparison uses paired bootstrap intervals with a Bonferroni correction for six tests. Scope task accuracy intervals resample carrier families.

The primary criterion requires a lower 95% bound of at least 0.95 on relative installed accuracy and an upper simultaneous bound below 1.0 on relative host perplexity. The prior absolute host constraint of at most 5% perplexity growth is used when archiving successful models. All analysis hooks are removed for the materialized model's normal inference path.

## Results

No capability met the matched superiority criterion against either control. On vision and dot product the gate-aware proposal selected the same slot sets as singleton conditional allocation in every edited layer. Scope selected a different layer-3 set. It restored the same 369 correct answers as ZipLM and 13 more than the singleton control. Scope text perplexity was 0.98% higher than ZipLM [0.38%, 1.56%] and 1.04% higher than singleton allocation [0.51%, 1.57%], using the simultaneous paired confidence intervals.

| Capability | ZipLM-style slots | Singleton conditional slots | Gate-aware slots |
|---|---:|---:|---:|
| Vision | 242/420, +2.28% PPL | 242/420, +1.98% PPL | 242/420, +1.98% PPL |
| Scope | 369/384, +0.06% PPL | 356/384, −0.01% PPL | 369/384, +1.04% PPL |
| Dot product | 374/420, +0.88% PPL | 374/420, +0.76% PPL | 374/420, +0.76% PPL |

The pre-edit screen forecasts agreed with the direction of all four non-tied perplexity comparisons between the gate-aware arm and the controls. The two singleton equivalences were forecast as ties. Across nine arms, the mean absolute held-out error in log perplexity ratio was 0.00488, compared with 0.01073 for a zero-change forecast. This is a descriptive result on one cohort shared by all arms. It includes the constant-program and duplicate-slot cases. The same-input virtual replay and materialized states matched exactly on four screen inputs in all nine arms.

The screen predicted zero positive installed gates for every arm. The real holdout also produced zero positive gate events in every arm, and muting the installed writes made no measurable difference to text loss. This leaves prospective prediction of harmful leakage untested in the active regime. The observed allocation trade-offs therefore reflect slot displacement and reconstruction. This round does not establish that the proposed criterion prevents rare gate activation.

The original 22 checkpoints and all 146 inventoried files retained their pre-round SHA-256 digests. The nine materialized checkpoints cleared the absolute archive criterion and were recorded as read-only with their own digests. The archive criterion is separate from allocator superiority. No additional model round was run.

## Prior art audit

| Prior result | Material overlap and boundary |
|---|---|
| ZipLM and OBS | The current arm reuses a host-only compensation rule for fair comparison. The signed current-write and gate-crossing terms are payload dependent, which the ZipLM deletion score is unable to express. [ZipLM, Algorithm 1](https://papers.neurips.cc/paper_files/paper/2023/file/ced46a50befedcb884ccf0cbe8c3ad23-Paper-Conference.pdf#page=4) |
| GISP and NISP | Global downstream damage in pruning is established. GISP uses first-order end-task sensitivities, and NISP propagates importance through a network. The proposed screening uses full forward replay and accounts for a new circuit's positive gate events and causal write effects. [GISP](https://aclanthology.org/2026.acl-long.1653/) · [NISP](https://openaccess.thecvf.com/content_cvpr_2018/html/Yu_NISP_Pruning_Networks_CVPR_2018_paper.html) |
| EvoPress | Forward scoring of whole-network compression candidates is prior art. The experimental distinction is the intervention being scored, the incoming circuit's signed local crossing term, and the installed-write knockout. [EvoPress](https://proceedings.mlr.press/v267/sieberling25a.html) |
| Weight-space programming, WeightCode and exact circuit grafting | Executable weight updates, selective gates, causal interventions and low-interference circuit compilation are established. WeightCode also uses retention rules for selection. The present experiment fixes the payload and compares candidate placements with forecasts made before materialization. [Sparks](https://weightspaceprogramming.tech/research/sparks-weight-space-programming/) · [WeightCode](https://arxiv.org/abs/2611.25476) · [A CPU Inside an LLM](https://arxiv.org/abs/2611.26450) |
| Activation patching and conditional gating | Runtime interventions and gated networks are well established. The forward hook is an offline intervention for estimating fixed-capacity placement. Replaying a modified graph is a way to test its response. [Optimal ablation](https://openreview.net/pdf/2575d807ee7d657841c4bdd5cfdaed85cb895f09.pdf) · [Channel Gating](https://www.csl.cornell.edu/~zhiruz/pdfs/cg-neurips2019.pdf) |

The derivation establishes non-equivalence to ZipLM. It does not establish that the ingredients or their combination are a publication-worthy contribution.

## Reproduction

```powershell
.\.venv\Scripts\python.exe gate_round.py plan
.\.venv\Scripts\python.exe gate_round.py run
```

These commands require the existing workspace assets and frozen validation artifacts. The recorded protocol and prospective forecast are write-once. A new run requires a new study directory and protocol. The one round reported here uses the files already in `results/gate_round`.
