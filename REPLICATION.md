# Gradient-free multimodal installation in four pretrained SLMs

This is the active study. It covers multimodal capability installation, coexistence with a separately installed computation under a fixed parameter budget, and preservation of pretrained language competence. The [superseded replication](REPLICATION_ARCHIVE.md) and its checkpoint files remain archived.

The [frozen-checkpoint follow-up](ROBUSTNESS.md) completes the translation, matched-baseline, and broader retention comparisons. The [final coexistence audit](COEXISTENCE_AUDIT.md) places the empirical result in the literature.

## Checkpoints

| Checkpoint | Architecture | Exact parameters |
|---|---|---:|
| EleutherAI/pythia-14m | GPT-NeoX with GELU | 14,067,712 |
| BabyLM-community/babylm-baseline-10m-gpt-bert-causal-focus | Causal GPT-BERT with GeGLU and dense layer averaging | 33,046,084 |
| roneneldan/TinyStories-33M | GPT-Neo with alternating global and local causal attention | 68,514,048 |
| babylm/babyllama-10m-2024 | Llama with SwiGLU | 58,343,936 |

Counts refer to distinct stored parameter elements, including token and position embeddings and counting tied storage once. The inventory checks the full publisher digest, loads the pinned local weights, checks that prefix logits are independent of changed future tokens, and compares eight stock greedy steps with a full-prefix reference. GPT-BERT uses a thin uncached generation adapter for the current Transformers API and a fixed embedding substitution at its native embedding boundary. The adapter keeps the publisher's causal forward computation, layer averaging, nonlinear vocabulary head, and relative positions. [Checkpoint inventory](results/multimodal/inventory.json) · [GPT-BERT release](https://huggingface.co/BabyLM-community/babylm-baseline-10m-gpt-bert-causal-focus) · [TinyStories release](https://huggingface.co/roneneldan/TinyStories-33M)

## Installation and controls

The installer reuses the existing singleton conditional slot score, ridge reconstruction, and internal gated writes. For a removed MLP contribution $A_S W_S^\top$, it fits a compensating survivor write $A_K B$ on a calibration corpus. The regularized closed form solves $(A_K^\top A_K+\lambda I)B=A_K^\top A_S W_S^\top$, with centering and a compensating bias where the stock projection supports one. Prefixed numerical inputs use a fixed linear coordinate map. The only learned tensors used in inference are the pretrained model's original tensors and their installed replacements.

The visual circuit consumes an 8×8 raster, computes localized oriented contrasts in the penultimate MLP, and uses those activations and low-frequency pixel coordinates for recognition in the final MLP. A single early extractor serves both visual tasks in the joint arm. Separate visual mode coordinates select digit or garment votes. The apparel bank stores 32 averaged training prototypes for trousers, coats, sneakers labeled `shoe`, and bags. Each prototype uses eight fixed Fashion-MNIST training images. Inference receives one query raster without an external vision encoder or reference gallery. The isolated dot-product circuit uses polarization and piecewise-linear square features to decide the sign of a three-dimensional dot product. [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)

In the ideal gated calculation, let $F$ denote the oriented spatial filters and $A$ the fixed low-frequency projections. Opposite reads of each $f_j^\top x$ write to the same feature coordinate, approximating $|f_j^\top x|$ through $[z]_+ + [-z]_+ = |z|$. A prototype vote reads $\langle r_i,[Ax,\lambda|Fx|]\rangle$ with $r_i$ the normalized feature vector of a training prototype. Thresholded votes write the corresponding class direction into the residual stream. The stock vocabulary head reads the resulting state. This construction exposes the spatial computation and class evidence inside existing MLP tensors. It still uses fixed exemplar information, and its implemented margins depend on host normalization and native residual writes.

An orthogonal port maps the fixed visual and numeric coordinates into the target residual stream. Biasless gated blocks use a homogeneous input coordinate to supply the affine offset and multiplier. Causal GPT-BERT keeps its post-GeGLU normalization and uses its entire frozen nonlinear vocabulary head. Its fixed readout directions approximate the inverse of the head's dense stage and are checked directly on the frozen head and token identities.

Fashion-MNIST test data include 256 held-out images, with paired one-cell translations and spatial shuffles. Native scores, forced-choice and unrestricted outputs, and a garment vote-writer knockout test whether the installed computation contributes to the observed outputs. Every active edit also has a control that retains its incoming weight edits and survivor reconstruction and mutes the candidate output columns. Language uses a separate 160-sentence EWT sample, BLiMP and PIQA continuation pairs, and free continuations of six fixed prompts. A paired 95% upper bound of +5% perplexity is the text noninferiority criterion. Each active edit is archived as an overlay of existing tensors, and the entire output head is checked bitwise after edits.

The [revised frozen protocol](results/multimodal/protocol_v2.json) adds a one-token digit-word fallback for GPT-BERT. Its tokenizer prepends a standalone space to numeral strings. The first run stopped at that token boundary before applying any GPT-BERT edits. The completed Pythia arms use the [original protocol](results/multimodal/protocol.json) and the same numeric token IDs under either version. [Numerical tables](results/multimodal/tables.md)

## GPT-BERT post-GeGLU normalization

The initial GPT-BERT joint edit raised EWT perplexity to 2,445.34 times the baseline. The matched muted edit was 1.008 times baseline. GPT-BERT applies LayerNorm across the activations of each GeGLU MLP before its down projection. Even a candidate channel with zero activation contributes $-w_j\mu/\sigma$ when its down-projection column is $w_j$. The term can activate a whole installed circuit on text inputs when the incoming gates are silent.

The supplemental lowering gives each edited MLP one extra reused channel with zero pre-normalization activity and write $w_0=-\sum_jw_j$. For the installed writes, the shared mean cancels exactly in real arithmetic,

$$w_0\frac{-\mu}{\sigma} + \sum_j w_j\frac{a_j-\mu}{\sigma} = \frac{\sum_j w_j a_j}{\sigma}.$$

The implementation shrinks incoming multiplier activity to limit its effect on the shared standard deviation and rescales the writes using the native standard deviation on the calibration corpus. The mean cancellation is exact under the formula. The variance compensation is approximate and can change when earlier layers are edited. Slot ranking, survivor reconstruction, and output head are unchanged. The diagnostic pairs the original and centered lowering on a fresh Fashion-MNIST sample.

Using 156 existing slots, the centered edit reduced the GUM perplexity increase to +0.92% [+0.41%, +1.43%]. It preserved the tested causal continuation. The fresh garment score remained 0/256 unrestricted and 64/256 forced-choice, and muting the garment votes left those scores unchanged. Unrestricted digit and dot-product scores also remained zero. The experiment isolates a normalization-sensitive language failure and demonstrates a retention repair. It provides no evidence of successful GPT-BERT capability transfer. The large compensated float32 writes also leave a measured residual in the zero-sum condition, especially in the last MLP. [Centered lowering protocol](results/multimodal/gptbert/centered_lowering_protocol.json) · [Full diagnostic](results/multimodal/gptbert/centered_lowering.json)

A separate GUM test split tests language retention on the archived joint weights. It resamples documents for the paired interval. The GUM cohort was selected after the first EWT outcome and scored independently of it. [UD English GUM](https://universaldependencies.org/treebanks/en_gum/)

The 300 GUM sentences came from 30 documents. BabyLlama reproduced noninferiority at +0.14% [−0.02%, +0.31%], as did TinyStories at +0.60% [−0.19%, +1.33%]. Pythia's perplexity increase was +5.45% [+4.23%, +6.66%], leaving its retention criterion unconfirmed on both corpora. The original GPT-BERT lowering also failed on GUM at 3,321.17 times native perplexity. [Document-cluster protocol](results/multimodal/gum_protocol.json) · [Full retention results](results/multimodal/tables.md)

## Evidence from the fixed joint arms

BabyLlama gave the strongest joint retention result on EWT. Its 154-slot overlay scored 202/256 on garments, 148/180 on OptDigits, and 230/240 on the uniform dot-product examples. Perplexity rose +0.20% [−0.04%, +0.44%]. All three BLiMP and PIQA counts were identical to the native model, and 65/72 greedy continuation tokens matched. The garment score fell to 111/256 under one-cell translation and to zero when the garment votes were muted or spatial coordinates were shuffled.

TinyStories retained its isolated scores of 196/256 for garments, 147/180 for OptDigits, and 234/240 for uniform dot products in one 154-slot overlay. It reached 120/120 on the corner inputs. Muting the garment votes or shuffling the pixels yielded zero unrestricted correct garment answers. The EWT perplexity change was +0.64% [−0.64%, +1.93%]. The two BLiMP scores changed from 36 to 38 and from 44 to 45 correct out of 48. PIQA remained 23/48. Greedy token agreement was 28/72 on six prompts, so the edits changed individual continuations despite the retained corpus and pair scores.

The Pythia joint overlay scored 198/256 for garments, 136/180 for OptDigits, and 212/240 on uniform dot products. It cleared +5% perplexity as a point estimate at +4.13%. The paired upper bound of +5.38% left the EWT retention criterion unconfirmed. Muting the garment votes gave zero correct unrestricted answers. One-cell translation reduced the Pythia and TinyStories joint scores to 89/256 and 90/256. Those shifts delimit visual generalization under the tested geometry.

All 16 primary overlays have verified SHA-256 digests. The four joint overlays reproduced their sampled garment decisions and their causal generation checks after independent reload. The separate centered GPT-BERT overlay also passed its digest and reload checks. [Reload verification](results/multimodal/verification.json) · [All primary scores](results/multimodal/tables.md)

## Reproduction

With the pinned source files and dataset assets listed in the inventory, run the following commands sequentially on two logical CPU cores.

```powershell
.\.venv\Scripts\python.exe multimodal_hosts.py
.\.venv\Scripts\python.exe multimodal_study.py plan
.\.venv\Scripts\python.exe multimodal_study.py run
.\.venv\Scripts\python.exe multimodal_summary.py
.\.venv\Scripts\python.exe multimodal_verify.py
.\.venv\Scripts\python.exe multimodal_retention.py plan
.\.venv\Scripts\python.exe multimodal_retention.py run
.\.venv\Scripts\python.exe multimodal_gptbert_lowering.py plan
.\.venv\Scripts\python.exe multimodal_gptbert_lowering.py run
.\.venv\Scripts\python.exe multimodal_summary.py
```
