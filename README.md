# Gradient-free attention edits in Pythia-14M

The [final research report](FINAL_REPORT.md) consolidates the completed results, mathematical derivations, and negative findings. The [multimodal literature audit](MULTIMODAL_AUDIT.md) assesses the fixed-parameter coexistence claim. The [checkpoint manifest](results/consolidated_checkpoint_manifest.json) records the preserved model and input files.

The [active four-SLM study](REPLICATION.md) covers gradient-free installation of digit and apparel recognition, coexistence with a numerical circuit, and pretrained language preservation. The [earlier replication](REPLICATION_ARCHIVE.md) is retained as an archive.

The [frozen-checkpoint follow-up](ROBUSTNESS.md) measures translation sensitivity, matched prototype and installation controls, and broader language retention. The [coexistence audit](COEXISTENCE_AUDIT.md) states the supported empirical claim and its relationship to prior work.

The [acquisition study](ACQUISITION.md) covers bounded negation and raw-image gallery matching. The [interference study](INTERFERENCE.md) covers autonomous visual recognition and the initial joint installation. The [capacity study](CAPACITY.md) covers group allocation, capacity bounds, visual features, and larger held-out tests. The [validation study](VALIDATION.md) records the frozen joint checkpoint, prospective matched tests, language retention and novelty audit. The [gate interference round](GATE_ALLOCATION.md) tests pre-edit forecasts that include the behavior of the incoming circuit. This document records the original agreement repair.

This feasibility study asks whether an internal weight edit can improve subject–verb agreement across intervening nouns by changing where Pythia-14M obtains evidence. The checkpoint stays in the stock GPT-NeoX architecture. All interventions edit one attention head's affine query or key projections. The value map, attention output projection, MLPs, embedding and language-model head use their pretrained weights. Calibration uses forward passes on noun inflection and relocation pairs with no verb target or next-token supervision. Development scores select a candidate within each family. There is no optimizer.

## Reproduce

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe fetch_assets.py
.\.venv\Scripts\python.exe pilot.py --quick --output results/smoke.json
.\.venv\Scripts\python.exe pilot.py --output results/pilot.json
.\.venv\Scripts\python.exe transfer.py
.\.venv\Scripts\python.exe routing_control.py
.\.venv\Scripts\python.exe matched_key.py
.\.venv\Scripts\python.exe export_edit.py --output results/checkpoints/rotary_gate
```

Inference pins the process to two permitted logical CPUs before loading PyTorch. The experiments used float32 from the published checkpoint. The asset manifest records immutable source revisions and SHA-256 digests. The runner saves trial-level margins, paired bootstrap intervals, candidate choices, matrix spectra and attention diagnostics. Layer and head numbers are zero-based.

## Methods

Let $x$ be a centered, layer-normalized residual vector. Write $C$ for its regularized calibration covariance, $U$ for the leading right singular vectors of paired noun-inflection displacements, and $B$ for two directions from paired noun-relocation displacements averaged by template. Moving the same noun between the main noun phrase and the intervening phrase also changes its preceding context. These are operational structural contrasts and may encode surface cues.

**Constrained routing projection.** For the selected affine key map $W$ and optionally the query map, set $A=[U,B]$ and $T=[WU,0]$. The minimum expected squared perturbation under the calibration covariance is

$$D=T(A^\top C^{-1} A)^{-1} A^\top C^{-1},\qquad W'=W-D.$$

The constraints are $(W-D)U=0$ and $DB=0$. To derive the result, minimize $\operatorname{tr}(DCD^\top)$ subject to $DA=T$. The stationary point obeys $DC=\Lambda A^\top$, and the constraint solves for $\Lambda$. Positive definiteness of $C$ gives uniqueness. The affine bias compensates for centering so the calibration mean projection stays fixed. For a key change by $U\alpha$ with all other states held fixed, the edited head's relative log-odds are invariant at every rotary offset. The unchanged value map can still carry number information. Global invariance would also require controlling tokenization and states at other positions.

**Rotary phase shift.** Pre-rotate the query's rotary coordinates, including the bias, by $R(-\ell)$ inside the affine map. For lag $d=i-j$, the rotary part of the score becomes $q_i^\top R(\ell-d)k_j$. The unrotated coordinates stay the same. This changes the alignment between the existing content vectors and relative distance without introducing a structural signal. Reversing the phase is the positional control.

**Structural cue × distance in a rotary plane.** For a representative relocation displacement $b$, find the unit-variance covector $v$ parallel to the $C^{-1}$-dual of the component of $b$ orthogonal to $U$ in the $C^{-1}$ metric. Equivalently, it maximizes $v^\top b$ subject to $v^\top U=0$ and $v^\top C v=1$. This is geometric contrast calibration, with no verb targets or fitted classifier. In one plane of rotary frequency $\omega$, set the unrotated query to $a(\cos\omega\ell,-\sin\omega\ell)$ and key to $(b_0v^\top x_j,0)$, with $ab_0/\sqrt{d_h}=g$. The new contribution to the attention score is exactly

$$g(v^\top x_j)\cos[\omega(i-j-\ell)].$$

The other score components stay intact at this head for fixed inputs. The two replaced coordinates may remove useful pretrained signal, so the plane-zeroed control measures that loss directly. A constant key tests the positional term alone, a variance-standardized random covector tests nonspecific perturbations, and a sign reversal tests whether the direction matters. The content-only control cancels rotation in the selected plane during a diagnostic forward pass and sets $\ell=0$, retaining the structural covector and the same displaced native plane.

**Query-matched additive key edit.** The rotor experiment used a constant query in the selected plane. The follow-up keeps the native query and adds $\sqrt{d_h}g\, t v^\top$ to the key map, with a compensating bias. At fixed input states the complete original score remains as one summand, with the additional score

$$ g\left[(R(d)q_i)^\top t\right](v^\top x_j).$$

Let $h$ be the mean native query on verb-free calibration prefixes, rotated to the chosen lag. Let $S$ be the regularized second moment of rotated queries from all calibration positions across lags 0 through 12. Minimizing $t^\top S t$ subject to $h^\top t=1$ yields $t=S^{-1}h/(h^\top S^{-1}h)$. This minimizes a calibration proxy for interference at unit mean response. It leaves the native attention logits as an exact additive component and uses contextual query changes to modulate the new term. The constrained filter has the same algebra as minimum-variance distortionless response. The follow-up was designed after inspecting first-round results, and only development performance selected its gain and coordinate support. Its comparison on reused held-out suites is exploratory. [Capon (1969)](https://doi.org/10.1109/PROC.1969.7278)

## Evidence standard

- Baseline diagnosis combines all 24 heads' singular spectra, subject and distractor attention, and an oracle that substitutes either native value vector at the prediction position. Oracle information enters diagnostic runs only. An oracle gain is evidence of usable pretrained transport under forced routing.
- The development choice maximizes all-four accuracy within balanced subject × distractor quartets, then conflict accuracy and mean grammatical margin. Calibration, development and test rotate lexical sets and templates. Test verbs are held out from development. OOD suites stress relative clauses, fronted attractors, increased distance and irregular plurals.
- BLiMP uses full-sentence and publisher-specified prefix alternatives. SyntaxGym reports both pair accuracy and the conjunction over the two number conditions per item. General retention uses a systematic 120-sentence English Web Treebank sample. These public datasets provide external evaluation, with unknown overlap with Pile training. Generated held-out rows control calibration overlap and surface cues, with no access to original pretraining records.
- The subject and attractor flip effects are differences in signed plural-versus-singular log odds with the alternative verb tokens held fixed. A context-independent logit bias for either alternative cancels. Strong acquisition evidence would require a consistent gain across these effects, lexical and structural transfer, mechanism ablations, and general retention. An input-dependent retrieval edit can still expose a latent ability.

## Closest work

- WSP includes broad definitions covering direct task-informed weight modifications. This experiment derives and tests a specific attention mechanism in a pretrained decoder. [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) · [WeightCode](https://arxiv.org/abs/2611.25476) · [Tracr](https://proceedings.neurips.cc/paper_files/paper/2023/hash/771155abaae744e08576f1f3b4b7ac0d-Abstract-Conference.html)
- The covariance projection is closely related to LEACE and the constrained least-squares algebra is standard. The experiment uses counterfactual displacement bases, preserves specified displacement directions and confines the projection to routing maps. [LEACE](https://arxiv.org/abs/2306.03819) · [The Routing and Filtering Structure of Attention](https://arxiv.org/abs/2605.18826)
- Finite RoPE displacements and the separation of positional and content behaviors already have direct precedents. The candidate here is the combination of a calibrated structural covector and an explicit rotary kernel in a transplanted plane of an existing head. This comparison is a literature screen and establishes no priority. [RoFormer](https://arxiv.org/abs/2104.09864) · [RoPE frequency analysis](https://arxiv.org/abs/2410.06205) · [Finite RoPE attention responses](https://arxiv.org/abs/2609.14127) · [Decoupling positional and symbolic attention](https://arxiv.org/abs/2511.11579)
- Prior papers localize agreement in Transformer language models, including Pythia-410M and Pythia-1B. The 14M pilot tests whether routing and transport come apart at smaller scale and whether a fixed intervention repairs the failure. [Causal Analysis of Syntactic Agreement](https://aclanthology.org/2021.acl-long.144/) · [Emergence and Sparsification](https://arxiv.org/abs/2610.33299) · [Different types of syntactic agreement](https://aclanthology.org/2026.acl-long.7/)
- Evaluation sources include Gulordava's original and nonce items and a stratified sample of up to 320 Linzen items per attractor count. The Linzen parser uses the provided tokenized prefixes and matches target casing to the sentence where the two source files differ only in capitalization. [Pythia-14M checkpoint](https://huggingface.co/EleutherAI/pythia-14m) · [BLiMP](https://aclanthology.org/2020.tacl-1.25/) · [SyntaxGym](https://aclanthology.org/2020.acl-demos.10/) · [Gulordava et al.](https://aclanthology.org/N18-1108/) · [Linzen et al.](https://aclanthology.org/Q16-1037/) · [English Web Treebank](https://universaldependencies.org/treebanks/en_ewt/index.html)

## First-round results

The three families independently selected layer 5, head 0 on the 192 development examples. The pretrained model handled ordinary subject changes but struggled with attractors. Development conflict accuracy was 62.5% and it got all four members right in 15 of 48 subject × attractor quartets. Across the 1,000 BLiMP relative-clause distractor pairs, its full-sentence accuracy was 31.9%.

| Held-out measure | Pretrained | Routing projection | Phase shift | Rotary gate |
| --- | ---: | ---: | ---: | ---: |
| New PP families, pairs (192) | 82.8% | 83.9% | 88.0% | 94.8% |
| Longer distance, pairs (192) | 66.1% | 66.1% | 71.9% | 80.7% |
| BLiMP relational noun, full sentence (1,000) | 59.6% | 59.6% | 63.1% | 65.9% |
| BLiMP relative clause, full sentence (1,000) | 31.9% | 32.2% | 37.1% | 40.7% |
| SyntaxGym PP, both number conditions correct (19) | 21.1% | 21.1% | 21.1% | 63.2% |
| English Web Treebank sample perplexity (1,878 tokens) | 201.94 | 202.91 | 211.14 | 232.94 |

The gate changed mean subject and attractor attention on the new PP items from 14.6% and 31.8% to 68.7% and 2.9%. The intervention increased the subject flip effect from 2.92 to 4.27 log-odds units and decreased the attractor flip effect from 1.93 to 0.93. Long-distance accuracy increased by 14.6 points (paired quartet-bootstrap 95% interval 10.4 to 18.8 points). The full-sentence BLiMP relative-clause gain was 8.8 points (6.5 to 11.2 points). The intervals are descriptive across multiple outcomes.

The content-only gate made identical pairwise decisions on all 960 controlled items and all 114 SyntaxGym contrasts. Its BLiMP distractor prefix accuracies were within 0.4 points of the original gate. The structural term accounts for the measured improvement under this ablation. The cosine term lacks independent support in this experiment.

The pretrained head's native values already support agreement. On the 192 new PP items, forcing its value to come from the subject gave 183 correct and forcing it to come from the attractor gave 133. Reversing the structural cue reduced the edited model to 148 correct. The random, constant and zeroed-plane controls scored 170, 169 and 169. The gap between the zeroed plane and the original checkpoint shows that removing a native plane itself contributed to some gains. Likewise, phase shifts in both directions improved several suites, and the Euclidean projection matched or exceeded the constrained projection on several measures. These controls limit claims for the preferred phase and covariance geometry.

The pretrained model scored 184/192 on the new PPs with a two-demonstration prompt, compared with 182/192 for the unprompted gate. The same prompt scored 124/192 on the longer-distance examples, compared with 155/192 for the gate. Prompting and the internal edit exposed different portions of the model's latent agreement behavior in this pilot.

The gate reduced full-sentence BLiMP anaphor agreement from 83.2% to 77.9%, raised retention perplexity by 15.4%, and left the relative-clause distractor set below chance. On natural Linzen samples with one and two attractors it improved from 199 to 217 and 190 to 204 correct out of 320. On Gulordava's nonce items it declined from 244 to 239 out of 369. This pattern supports a repair to how an existing head retrieves subject evidence in some constructions. Broad syntactic acquisition and research priority remain unestablished.

The query-matched key edit scored 156/192 on long-distance held-out examples, one more than the rotary gate. It improved the BLiMP relational-noun prefix set from 60.5% to 67.1% and the relative-clause prefix set from 28.8% to 32.6%. Perplexity was 213.88, compared with 201.94 pretrained and 232.94 for the gate. Accuracy declined on the fronted-attractor items from 189/192 to 183/192. The follow-up trades some target gain for a smaller retention cost. Its native-query dependence and the chosen lag have yet to be isolated by this follow-up.

The exported rotary checkpoint changes 512 entries in the query/key/value weight tensor and four bias entries, all within the selected query and key rows. The installed rotary-plane score matched the derived expression to $1.31\times10^{-6}$ maximum absolute error on the verification input. Stock reload reproduced the edited logits exactly. Cached decoding on the check prompt retained the top five tokens, with maximum logit discrepancies of $5.42\times10^{-4}$ pretrained and $5.54\times10^{-4}$ edited.
