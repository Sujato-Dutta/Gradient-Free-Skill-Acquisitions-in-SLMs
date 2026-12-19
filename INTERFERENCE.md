# Fixed-capacity capability installation in Pythia-14M

This round isolates interference using the existing scope and digit tasks. It uses 14,067,712 parameters, two logical CPU cores, and the original GPT-NeoX forward path. The prior agreement and scope checkpoints are kept separately. The main visual result clears both feasibility targets in isolation. Scope and joint installations still miss the text-retention target.

## Method

Consider a pretrained MLP with GELU activities $h(x)$ and residual write $Wh(x)+b$. Let $S$ denote the slots allocated to the new computation and $R$ the remaining slots. On unlabeled host text, use the regularized covariance $C_\epsilon$ of centered activities to score

$$J_j=\|W_{:j}\|_2^2\big[(C_\epsilon^{-1})_{jj}\big]^{-1}.$$

The inverse diagonal is the regularized conditional variance of neuron $j$ given the other neurons. It measures activity that cannot be linearly recovered from the others. The score also accounts for the neuron's write strength. Rank the slots by $J_j$, excluding live slots already assigned to a protected computation. For a fixed choice of $S$, the retained weights regain part of the removed write through

$$\Delta W_R=W_S C_{SR}(C_{RR}+\lambda I)^{-1}.$$

The fitted bias preserves the calibration mean. This solves a regularized least-squares reconstruction of the removed residual contribution before putting the new computation in $S$. The target is a pretrained internal write from unlabeled activations. No task prediction or external classifier is fitted with this solve.

When repairing an existing graft, let $X$ be the surviving feature matrix on actual host replay and $T$ the corresponding matrix on protected task replay. Let $N$ contain permitted feature directions from a low-energy band or numerical null subspace of $T^\top T$, and let $P=I-UU^\top$ protect the output directions of any live registers $U$. For the desired host residual correction $Y$, solve

$$\min_A \|XN A^\top - YP\|_F^2 + \eta\|TN A^\top\|_F^2 + \lambda\|A\|_F^2,\qquad \Delta W=P A N^\top.$$

The ridge normal equations give a unique solution on the permitted coordinates. Every update is orthogonal to $U$ on write, and it is zero on protected activations in the exact-null ideal when $TN=0$. The computation uses float64 for the solve and float32 for the stored model. Numerical rank decisions only apply to the observed activations. In raw replay a few large residuals can dominate squared error. The LayerNorm-aware variant uses a centered, unit-RMS native target and divides each candidate input feature row by the current residual RMS. At the final norm this targets the direction used by the frozen vocabulary projection. Earlier in the network it is a local approximation, since relative residual scale can affect subsequent layers.

Visual templates use gated GELUs in the reserved slots. The affine input to a template unit includes its spatial similarity, a threshold, and a local modality coordinate. Calibrate the gate gain to bound the maximum preactivation on natural inputs. For exact GELU $G$, if $z\leq -m<0$, Mills' ratio gives $|G(z)|\leq \phi(m)$. The new write therefore has an exponentially small bound on inputs satisfying the measured margin. The bound is conditional on the activation inequality. It is not a global assurance about every text the model could see.

## Autonomous raw-pixel recognition

The earlier image experiment required an 80-image labeled gallery on every forward pass. Here the 80 fixed reference records become 80 affine template vectors inside the decoder MLP. They were selected from the published training split in the previous round. Each record contributes its normalized low-frequency spatial vector and a write for its digit. This is a fixed exemplar bank, without optimization of a classifier on labeled input-output examples. The input format supplies only the query's 64 scalar pixels. The adapter performs fixed radiometric normalization and coordinate packing into `inputs_embeds`. The model evaluates all similarities and produces a vocabulary token using its unchanged language-model head. There is no inference-time gallery, captioner, vision encoder, hook, trainable adapter, or additional parameter.

On 400 writer-held-out OptDigits test images excluded from the previous writer-independent evaluation, the earlier gallery model scored **292/400** and autonomous recognition scored **289/400**. This retains **99.0%** of the reference point estimate. The paired image-bootstrap 95% interval for retention was **93.3% to 105.2%**, so the data do not establish a 95% statistical noninferiority bound. **286/400** were correct as the top token over the full vocabulary. Fresh EWT perplexity was **234.43** versus **229.42** pretrained, an increase of **2.18%** with paired sentence-bootstrap 95% interval **1.38% to 3.05%**. The 300 EWT sentences are disjoint from the earlier agreement and acquisition samples. The installed checkpoint retains the unembedding bit-for-bit. Stock `.generate()` matched the recorded greedy outputs on 100 checked images, including 73 correct. [UCI OptDigits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) · [English Web Treebank](https://universaldependencies.org/treebanks/en_ewt/index.html)

Without compensation the same visual accuracy cost **10.16%** in text perplexity. The conditional-innovation allocation cost **2.18%**, versus **2.26%** using activation energy for slot selection. The latter comparison was effectively a tie. The new units never had positive preactivations on 4,373 fresh EWT tokens in the verification pass. Removing the explicit marker coefficient still retained text on this cohort, because the spatial thresholds themselves rejected those tokens. The explicit gate was causal under controlled modality changes. Moving only the marker to an orthogonal coordinate at fixed image norm reduced open-vocabulary hits from 73/100 to 0/100. Zeroing the installed template writes also produced 0/100. Scrambling query pixels gave 11/100 digit choices.

With a natural text prefix, the image still produced 73/100 correct top-token digits. The small reasoning test gave 45/100 on an even/odd question with the model's emitted answer in the context, 45/100 with the image and the question alone, and 44/100 when the correct digit was supplied in text. The experiment demonstrates a pixel-dependent textual answer within the digit interface. It provides no evidence of transferable visual reasoning.

The calibrated host MLP activations in layers 4 and 5 both had rank 512 at a relative singular-value threshold of $10^{-6}$. The top 87 and 29 singular directions respectively accounted for 90% of the second moment. There was no measured exact null space for ordinary-text MLP features at this tolerance. The useful capacity came from low conditional innovation plus nonlinear separation of the visual input, rather than globally unused coordinates.

The fixed-settings capacity sweep used 20, 40, 80 and 160 existing MLP slots. The runs scored 219, 244, 289 and 314 correct out of 400, with fresh text perplexity increases of 0.96%, 1.45%, 2.18% and 5.72%. Doubling the selected bank to 160 increased accuracy but went over the text budget. The sweep reused the main held-out cohort after the main configuration was frozen and is descriptive.

## Scope and joint interference

The original compact scope checkpoint got 192/192 fresh greedy answers correct and raised text perplexity to 625.00 (2.72× pretrained). Single-sided exact numerical-null, spectral and soft replay corrections all failed. Raw residual fitting and even small reversions of the original broad projections could produce huge false writes. Protecting the live output registers with the left projector and matching LayerNorm directions reduced perplexity to **398.81** (1.74×) while keeping **192/192**. This compares two packages of changes and leaves their individual contributions unresolved. It falls short of the 1.05× text threshold.

Placing the autonomous bank on the original scope checkpoint kept **192/192** scope answers, produced **295/400** digit choices and **287/400** open-vocabulary digits, and raised perplexity to **841.88** (3.67×). Starting from the two-sided scope repair and allocating and reconstructing vision slots on only natural text retained **302/400** digit choices while losing every open-vocabulary scope answer. This failure exposes interference in the retained-neuron compensation, even when the visual template units are designed to be inactive on scope inputs. Replaying scope activations during visual slot reuse restored **192/192** scope answers and kept **302/400** digits, including **301/400** open-vocabulary outputs in the best text-retention arm. That checkpoint still cost **2.14×** pretrained perplexity and passed separate stock-generation smoke checks for images and scope. These repairs were exploratory and reused the same held-out cohorts.

## Novelty audit

- Closed-form compensation for pruned columns and inverse-covariance importance have direct predecessors in Optimal Brain Surgeon and SparseGPT. The use here is tied to neurons being overwritten with a new analytic operation that activates conditionally. [SparseGPT](https://proceedings.mlr.press/v202/frantar23a)
- AlphaEdit projects factual edits away from protected key activations, and orthogonal continual learning protects historical response directions. The two-sided lifetime constraint here combines input activity protection with a left null constraint for specified live circuit registers. The matrix projection and ridge regression algebra are established. [AlphaEdit](https://arxiv.org/abs/2410.02355) · [Orthogonal Gradient Descent](https://proceedings.mlr.press/v108/farajtabar20a.html)
- WeightCode installs computations into existing weights and tests visual robustness in pretrained vision models. Tracr and Tracr-Injection compile or transfer formal circuits. A CPU Inside an LLM already reports zero-gradient gated circuit grafting and natural-language retention through width extension. Direct editing, input activation gates, and conditional template matching cannot be claimed as new in general. [WeightCode](https://arxiv.org/abs/2611.25476) · [Tracr](https://arxiv.org/abs/2301.05062) · [Tracr-Injection](https://aclanthology.org/2025.findings-acl.146/) · [A CPU Inside an LLM](https://arxiv.org/abs/2611.26450)
- Frozen multimodal few-shot systems use trained vision representations. Training-free ZeroCap uses a separate CLIP model and optimizes the generation cache at inference. Image transformers that consume pixels directly are also established. This result is narrower and empirical. Inside fixed-width pretrained Pythia-14M, a gated internal exemplar bank can replace inference-time gallery matching at 99.0% point-estimate accuracy retention while holding fresh-text perplexity within the stated band. This screen establishes no research priority for that specific combination. [Frozen](https://arxiv.org/abs/2106.13884) · [ZeroCap](https://arxiv.org/abs/2111.14447) · [Transformers on individual pixels](https://arxiv.org/abs/2406.09415) · [Unbundling Multimodal Vision Encoding](https://arxiv.org/abs/2611.17334)

## Reproduce

Run from the workspace with the existing CPU-only environment and the assets from the prior studies. The scripts use stock Transformers for inference and remove any diagnostic hooks after forward passes. The new checkpoints are written beneath `results/interference/checkpoints` and the paired results remain beneath `results/interference`.

```powershell
.\.venv\Scripts\python.exe interference_pilot.py vision
.\.venv\Scripts\python.exe interference_pilot.py scope
.\.venv\Scripts\python.exe scope_frontier.py
.\.venv\Scripts\python.exe scope_safe.py
.\.venv\Scripts\python.exe interference_pilot.py joint
.\.venv\Scripts\python.exe interference_pilot.py joint --two-sided-scope
.\.venv\Scripts\python.exe interference_pilot.py joint --two-sided-scope --joint-replay
.\.venv\Scripts\python.exe audit_interference.py
.\.venv\Scripts\python.exe visual_capacity.py
```

For image inference after export, run `python raw_digit.py CHECKPOINT RASTER.json`, where `RASTER.json` contains an 8×8 array of pixel intensities. The checkpoint stores the fixed pixel input layout alongside its standard model files, so inference needs neither calibration text nor reference images. The joint checkpoint accepts the earlier `<< ... @@ ... ::` scope syntax through its stock tokenizer and decoder.
