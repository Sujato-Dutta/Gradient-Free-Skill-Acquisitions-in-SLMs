# Gradient-free computation in Pythia-14M

The agreement repair is preserved as a reference. The new experiments began from the original pretrained checkpoint and did not modify the agreement checkpoint or its report. All model runs used logical CPUs 0 and 1. Model width, depth, vocabulary size, and unembedding stayed fixed. The evidence supports a bounded internal scope computation and gallery-conditioned pixel matching. General natural-language negation, language retention after installation, and robust multimodal generation remain open.

## Scoped negation

The input interface uses ` <<` as a start-of-record witness, ` @@` to mark the start of the active span, and ` ::` to request its verdict. The active scope contains a Boolean literal and any number of unary `not` operators. Neutral text, formatting, and earlier Boolean statements can also appear. The task deliberately supplies the scope boundary and lexes specific tokens. It tests scoped composition once those operands are given.

With $a_t$ the cumulative number of `not` and false-literal events and $t$ the token count, a uniform causal head writes $(a_t/t,1/t)$. The embedding tags compensate the first GPT-NeoX LayerNorm exactly for the marked tokens used by that head. The decoder's LayerNorm later multiplies two mean-free register reads by a common factor. A homogeneous spline can therefore extract the parity of the ratio. If $f_0,\ldots,f_K$ are the desired values at integer counts and $s_j=f_{j+1}-f_j$, the ideal register computation is

$$r f_0+s_0p+\sum_{j=1}^{K-1}(s_j-s_{j-1})[p-jr]_+-s_{K-1}[p-Kr]_+,\qquad (p,r)=(a_t/t,1/t).$$

The existing GELUs approximate the hinges and implement the linear terms through $G(x)-G(-x)=x$. The constructed function is bounded in count with $K=16$. Two approaches compute the active span. **Parity first** computes both prefix parities and removes the prefix with the signed comparator $(|x+y|-|x-y|)/2$. Its sign multiplies the two parity signs. **Count first** transports the pair $(p_s,r_s)$ from the opening delimiter and forms $(p_t r_s-p_s r_t,r_t r_s)$ before applying the spline. Products are approximated by symmetric finite differences of GELU, using $G(z)+G(-z)=\sqrt{2/\pi}z^2+O(z^4)$ near zero. A selector head retrieves the start register, and a final local gate uses the query marker to activate the pretrained token interface.

| Test | Pretrained | Parity first | Count first |
| --- | ---: | ---: | ---: |
| New negation depths | 101/192 | 192/192 | 192/192 |
| Distractor negation outside the span | 89/160 | 160/160 | 160/160 |
| Nested phrasing and longer inputs | 98/192 | 192/192 | 192/192 |
| Move `not` across the boundary at equal length and global count | 73/144 | 144/144 | 144/144 |
| Beyond integer support | 39/96 | 48/96 | 48/96 |
| Long distractor prefix with the active span still short | 48/96 | 48/96 | 55/96 |

Four-shot and eight-shot prompting each scored 272/544 on the three main held-out splits. Forcing the best development-selected pretrained attention head to read the atom gave 281/544. Swapping pretrained boundary activations on the matched operator-relocation set gave 74, 72 and 73 correct out of 144 at layers 1, 3 and 5. In the installed model, copying just the reference parity register from the paired outside-negation donor inverted 160/160 final verdicts. Erasing that register gave 77/160. Removing scope cancellation gave 272/544. With the operands held constant, this intervention evidence identifies an actual internal scope operation.

The first implementation had zero open-vocabulary verdicts on the 544 main items. A compact version reused the lexical count and witness lanes once the prefix head had read them. It reserved seven coordinates instead of eleven and replaced the antipodal readout with two gated directions derived from the frozen unembedding. This version got all 544 top-token verdicts right. A stock reload reproduced logits exactly, and greedy generation produced both target tokens on two checked prompts.

The compact version retained neither the pretrained language score nor the agreement performance on the corresponding holdouts. English Web Treebank perplexity rose from 252.14 to 676.01, and an agreement sample dropped from 148/300 to 88/300. The separate, unchanged agreement repair scored 174/300 on that agreement sample. The compact scope model and pretrained model both scored 600/1,200 on natural ScoNe-NLI with a fixed entailment prompt. The Boolean Expressions check had only five unary items. With the marker wrapper the compact model got 5/5 and, on the 245 binary-operator items, 126/245 against 132/245 for the wrapped pretrained model. [ScoNe](https://aclanthology.org/2023.acl-short.154/) · [BIG-Bench Hard](https://arxiv.org/abs/2210.09261)

The finite-difference spline mechanism can compile a new bounded predicate from its values without changing the architecture or hand-writing a new circuit. Substituting a modulo-three truth table gave 32/32 versus 14/32 pretrained on the low-count stratum (at most seven active and three outside operators). On all 128 inputs it scored 81/128, one above the always-false baseline of 80/128. Internal signs were correct on 87/128. The small stratum is a descriptive diagnostic. The broader failure, and median active-count error of 5.52 in the count-first overflow stress test, limit reuse of the mechanism under accumulation and imperfect normalization. Known neighboring results include trained symbolic distillation, formal-language compilation, and prior direct weight compilation of Boolean and parity circuits. [Tracr](https://arxiv.org/abs/2301.05062) · [Tracr-Injection](https://aclanthology.org/2025.findings-acl.146/) · [A CPU Inside an LLM](https://arxiv.org/abs/2611.26450)

## Raw-image gallery matching

The external input adapter packs each raw 8×8 image into a single `inputs_embeds` slot using one fixed, full-rank choice of pixel coordinates. The gallery label is a separate one-hot input. The query image has no label. The adapter performs neither feature selection nor metric comparison. A modified decoder attention head computes 23 two-dimensional low-frequency cosine projections in its nonrotary Q/K rows. A query tag suppresses attending to the unlabeled query itself. The unmodified softmax computes similarity weights over 80 labeled gallery images. Values transport their labels and the LM emits through the original vocabulary projection. All image-dependent computations, including the selection of what to read from the gallery, occur in the LM forward pass. No fitted image classifier, vision encoder, or captioner is used. The external OptDigits files themselves are the published 8×8 counts derived from scanned characters. [UCI OptDigits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)

On a fixed stratified sample of 400 images from the official writer-independent test split, digit-choice accuracy went from 40/400 to 284/400. Removing the spatial Q/K term restored 40/400 with the same input and output maps. Permuting the gallery's label mapping remapped 95/100 model decisions. Scrambling only the query pixel positions gave 18/100 and a one-pixel horizontal translation gave 40/100. Open-vocabulary output was correct on 33/400. The mechanism performs internal, gallery-conditioned visual matching. The sensitivity to coordinate changes and dependence on reference examples limit its visual scope. Attention as associative retrieval is established prior work. [Modern Hopfield attention](https://arxiv.org/abs/2008.02217)

The visual edit severely damaged ordinary text. A final-layer gated follow-up used a threshold on a query modality coordinate and kept 22 singular modes of the native value/output map. Large intermediate writes still raised text negative log-likelihood from 5.53 to 17.03 nats/token. Screening smaller writes brought this to 8.25 nats/token (perplexity 3,843.07) while giving 223/400 digit choices and 73/400 open-vocabulary answers. There is still a large retention cost. The gating experiments isolate why protecting only the final emission is insufficient when the intermediate attention changes the native residual.

## Reproduce

Use the existing CPU-only environment and assets from the agreement study. The download script records source revisions and hashes for the new benchmarks. The earlier checkpoint is read for comparison only.

```powershell
.\.venv\Scripts\python.exe scope_data.py
.\.venv\Scripts\python.exe scope_pilot.py
.\.venv\Scripts\python.exe scope_stress.py
.\.venv\Scripts\python.exe scope_compact.py
.\.venv\Scripts\python.exe scope_transfer.py
.\.venv\Scripts\python.exe scope_compact.py --export-only results/scope/compact_checkpoint
.\.venv\Scripts\python.exe visual_pilot.py
.\.venv\Scripts\python.exe visual_gate.py
.\.venv\Scripts\python.exe visual_gate.py --small-writes
```

Item-level margins, vocabulary outputs, indices, model revision, calibration choices and causal controls are in `results/scope` and `results/vision`. The experiments provide local algorithmic feasibility evidence at 14M parameters. They give no empirical basis for scaling up while general language retention remains this weak.
