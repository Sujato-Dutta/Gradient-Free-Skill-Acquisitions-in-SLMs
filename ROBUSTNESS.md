# Frozen-checkpoint robustness and retention

The follow-up uses the four active SLMs from the [primary study](REPLICATION.md). Visual evaluation uses the three checkpoints with successful unrestricted garment recognition. Broader language evaluation uses their frozen joint checkpoints and GPT-BERT's centered retention repair. The overlay weights and input layouts are read-only and checked against their SHA-256 hashes. Existing checkpoints and their stored parameter counts remain fixed. [Frozen manifest](results/multimodal/frozen_checkpoints.json)

## Visual protocols

The Fashion-MNIST follow-up uses 384 previously unscored images, balanced across the four original classes. The MNIST follow-up uses 240 images from the published test split. A provenance check found six images from an older gate audit, and the tables include a 234-image sensitivity analysis after removing them. Its recognizer still uses the original OptDigits references, so it tests transfer across datasets. Each image uses the original fixed numeric packing and either a digit or garment task marker.

There are three paired interventions.

1. Shift the standard 8×8 raster by one cell in each cardinal direction and by two cells horizontally. Fill the vacated cells with zeros. Edge content can leave the field of view.
2. Downsample to 6×6 and surround the raster with a one-cell zero border. Translate that fixed padded image right or down by one cell. Every original raster value remains inside the field of view. We use the padded clean input as the paired control.
3. Apply a deterministic integer shift that moves the intensity centroid toward (3.5, 3.5). The centered and uncentered versions use the same references and model weights. The preprocessing runs once per raster and uses no class label.

The same references and transformations are used for full-pixel cosine nearest neighbor, low-frequency cosine nearest neighbor, geometric cosine nearest neighbor, and equal-width thresholded votes in the geometric feature space. The last baseline reconstructs the idealized vote with the original frequency basis, localized contrast filters, geometric strength, and cutoff. It uses the ideal input-normalization scale and omits native model residuals and vocabulary competition. All external methods return a label. Forced-choice results are the directly comparable installed metric.

The installed baselines are the native host with the identical pixel interface, the original isolated visual overlays, a shared-feature writer knockout, and a frequency-only readout on the exact same chosen slots. The last two retain the joint reconstruction, visual class write directions, and the original arithmetic weights. The frequency-only arm reruns the existing gate lowering on the raw-frequency rows, keeps the same threshold, then mutes the shared feature columns. The runner verifies a bitwise replay of the original frozen installation before making those in-memory controls. It records EWT text perplexity for the controls. [Visual protocol](results/multimodal/robustness/visual_protocol.json)

## Visual findings

On clean apparel, the three frozen joint overlays score 78.1%, 78.6%, and 84.4% forced-choice for Pythia, TinyStories, and BabyLlama. The raw pixel nearest-prototype classifier scores 95.3% with the same references. The idealized threshold-vote baseline scores 80.2%. The installed recognizers are therefore competitive with the compiled rule's idealized vote on this cohort and below the best conventional nearest-prototype rule. MNIST transfer is weak for both families of methods. The joint overlays achieve 21.2–22.1% forced choice, and the matched pixel nearest-prototype classifier achieves 24.2%.

The feature circuit matters at fixed slots. On clean apparel the frequency-only replay achieves 68.8%, 68.2%, and 73.2% in the same model order, and muting shared feature writes yields 59.9%, 54.4%, and 61.7%. Comparison to the isolated overlays differs by at most 0.8 points. The two in-memory matched controls give the same EWT perplexity changes as the corresponding frozen joint overlays. This result attributes part of the visual score to the internal feature circuit under a fixed slot placement.

One-cell, lossless shifts of the padded apparel raster reduce forced-choice accuracy by 42.4–44.7 percentage points across the three hosts. The external pixel classifier also loses 38.5 points on those images. Centroid centering recovers 29.4–32.7 points for the frozen hosts and leaves a 12.0–13.0 point gap to the unshifted padded scores. Clean centered inputs score 74.5–76.0%, below the uncentered clean inputs. The intervention trades a clean alignment cost for improved shifted accuracy. Translation sensitivity is visible with no clipped pixels and is shared by the external position-dependent rules. [Paired tables](results/multimodal/robustness/tables.md) · [Translation figure](results/multimodal/robustness/translation.png) · [Prior work on shift sensitivity](https://arxiv.org/abs/1805.12177)

For a raster shift $T$, the response of a fixed spatial filter changes from $f^\top x$ to $(T^\top f)^\top x$. Taking magnitudes removes orientation-sign dependence but retains the filter's absolute location. Both the localized feature basis and the prototype vectors use those fixed coordinates. The matched prototype results and the clipped and lossless panels show that this dependence is present before the decoder's vocabulary readout. The ablation quantifies the contribution of the installed feature computation without treating it as an invariance mechanism.

## Broader language protocols

The independent WikiText-2 test draws fixed short text spans from separate articles and bootstraps articles for paired perplexity intervals. The LAMBADA evaluation tests the final published word with up to 32 or 96 preceding tokens and uses a paired passage bootstrap for target-word likelihood and exact greedy word recovery. The strict greedy match requires every target token to match and uses identical positions for native and edited weights. These sources were held out from the installation. Their original training-set exposure is unverified. [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) · [LAMBADA paper](https://aclanthology.org/P16-1144/) · [Language protocol](results/multimodal/robustness/language_protocol.json)

The WikiText-2 panel contains 366 text spans from 61 articles. Pythia's joint WikiText perplexity increased 8.07% [+7.06%, +9.12%]. Its 96-token LAMBADA exact score stayed at 16/160 while target-word perplexity increased 6.90% [+1.00%, +13.35%]. The centered GPT-BERT overlay increased WikiText perplexity by 1.50% [+1.03%, +1.98%] and kept 29/160 exact on the longer LAMBADA window. This is evidence for the GPT-BERT retention repair in a third corpus condition. Its visual task remains unsuccessful, so it contributes no positive coexistence result.

TinyStories stays inside the corpus-perplexity margin on WikiText-2 at +1.85% [+1.15%, +2.62%]. Its 96-token LAMBADA score moves from 23/160 to 21/160, with a paired accuracy interval spanning zero. Target-word perplexity increases 7.97% [+1.11%, +15.28%]. The corpus and target-word metrics expose different degrees of retention.

BabyLlama has the smallest WikiText perplexity change at +0.41% [+0.27%, +0.56%]. Its final-word perplexity change at 96 context tokens is −1.18% [−2.79%, +0.28%]. Its native exact scores are 0/160 and 1/160 in the two windows and remain identical after installation. Those counts provide little leverage for assessing preservation of successful discourse-level prediction. BabyLlama and TinyStories meet the corpus perplexity criterion across EWT, GUM, and WikiText-2. The exact and likelihood results characterize a narrower behavioral test. [Full language table](results/multimodal/robustness/tables.md#broader-language-retention)

## Reproduction

```powershell
.\.venv\Scripts\python.exe multimodal_freeze.py
.\.venv\Scripts\python.exe multimodal_robustness.py plan
.\.venv\Scripts\python.exe multimodal_robustness.py run
.\.venv\Scripts\python.exe multimodal_broad_language.py plan
.\.venv\Scripts\python.exe multimodal_broad_language.py run
.\.venv\Scripts\python.exe multimodal_robustness_summary.py
.\.venv\Scripts\python.exe multimodal_robustness_plot.py
```

The runners use two logical CPU cores. The protocols pin the exact public data, cohorts, code, and frozen overlay manifest. [Tables and paired intervals](results/multimodal/robustness/tables.md) · [Final coexistence novelty audit](COEXISTENCE_AUDIT.md)
