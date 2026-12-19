# Frozen multimodal follow-up

Fashion-MNIST contributes 384 images and MNIST contributes 240. The classifiers within each task use the identical reference images or averaged reference prototypes. External classifiers always choose a class. The comparable installed-model column is choice accuracy. Greedy accuracy uses the complete pretrained vocabulary.

The lossless panel downsamples to 6×6 before padding to 8×8. Its two translated views preserve every raster value. The ordinary panel translates the 8×8 raster with zeros and can clip edge pixels.

## Fashion-MNIST apparel

| Host | Method | Metric | Clean | Clipped ±1 mean | Padded clean | Lossless +1 mean |
|---|---|---|---:|---:|---:|---:|
| External | pixel_cosine_1nn | Choice | 95.3% | 80.8% | 90.6% | 52.1% |
| External | frequency_cosine_1nn | Choice | 94.3% | 81.4% | 90.1% | 47.5% |
| External | geometric_cosine_1nn | Choice | 94.5% | 81.7% | 90.6% | 46.2% |
| External | geometric_threshold_vote | Choice | 80.2% | 59.6% | 88.0% | 51.6% |
| pythia | native | choice | 12.2% | 20.4% | 27.1% | 24.0% |
| pythia | native | greedy | 0.0% | 0.0% | 0.0% | 0.0% |
| pythia | isolated_apparel | choice | 77.3% | 57.7% | 89.8% | 44.9% |
| pythia | isolated_apparel | greedy | 75.0% | 44.7% | 89.3% | 43.5% |
| pythia | shared_features_muted | choice | 59.9% | 42.7% | 88.3% | 32.3% |
| pythia | shared_features_muted | greedy | 49.5% | 22.4% | 76.8% | 22.5% |
| pythia | frequency_only_same_slots | choice | 68.8% | 51.6% | 89.6% | 42.8% |
| pythia | frequency_only_same_slots | greedy | 64.6% | 34.8% | 88.5% | 39.8% |
| pythia | joint | choice | 78.1% | 58.5% | 89.8% | 45.2% |
| pythia | joint | greedy | 75.8% | 45.4% | 89.3% | 43.8% |
| tinystories | native | choice | 32.6% | 25.7% | 37.8% | 36.1% |
| tinystories | native | greedy | 0.0% | 0.0% | 0.0% | 0.0% |
| tinystories | isolated_apparel | choice | 78.6% | 54.6% | 88.8% | 45.1% |
| tinystories | isolated_apparel | greedy | 74.0% | 45.2% | 88.3% | 43.5% |
| tinystories | shared_features_muted | choice | 54.4% | 37.2% | 79.4% | 35.2% |
| tinystories | shared_features_muted | greedy | 49.0% | 23.0% | 75.0% | 22.5% |
| tinystories | frequency_only_same_slots | choice | 68.2% | 45.2% | 88.8% | 41.8% |
| tinystories | frequency_only_same_slots | greedy | 64.1% | 35.8% | 88.0% | 39.8% |
| tinystories | joint | choice | 78.6% | 54.8% | 88.8% | 45.2% |
| tinystories | joint | greedy | 74.0% | 45.4% | 88.3% | 43.5% |
| babyllama | native | choice | 19.8% | 25.2% | 34.6% | 34.6% |
| babyllama | native | greedy | 0.0% | 0.0% | 0.0% | 0.0% |
| babyllama | isolated_apparel | choice | 84.4% | 65.2% | 88.5% | 46.4% |
| babyllama | isolated_apparel | greedy | 76.6% | 49.3% | 88.3% | 45.4% |
| babyllama | shared_features_muted | choice | 61.7% | 42.6% | 69.3% | 41.8% |
| babyllama | shared_features_muted | greedy | 47.4% | 19.4% | 59.1% | 21.9% |
| babyllama | frequency_only_same_slots | choice | 73.2% | 52.5% | 89.3% | 47.1% |
| babyllama | frequency_only_same_slots | greedy | 62.0% | 33.1% | 89.1% | 38.3% |
| babyllama | joint | choice | 84.4% | 65.0% | 88.5% | 46.1% |
| babyllama | joint | greedy | 76.3% | 48.8% | 88.3% | 44.8% |

## MNIST transfer

| Host | Method | Metric | Clean | Clipped ±1 mean | Padded clean | Lossless +1 mean |
|---|---|---|---:|---:|---:|---:|
| External | pixel_cosine_1nn | Choice | 24.2% | 20.2% | 13.8% | 12.3% |
| External | frequency_cosine_1nn | Choice | 24.6% | 21.5% | 17.5% | 14.4% |
| External | geometric_cosine_1nn | Choice | 25.4% | 22.1% | 15.8% | 13.3% |
| External | geometric_threshold_vote | Choice | 25.8% | 24.0% | 15.8% | 13.8% |
| pythia | native | choice | 10.0% | 9.1% | 10.0% | 10.0% |
| pythia | native | greedy | 0.0% | 0.0% | 0.0% | 0.0% |
| pythia | isolated_digit | choice | 22.5% | 17.3% | 10.0% | 14.2% |
| pythia | isolated_digit | greedy | 15.0% | 9.5% | 5.0% | 6.2% |
| pythia | shared_features_muted | choice | 10.0% | 9.7% | 10.0% | 10.0% |
| pythia | shared_features_muted | greedy | 0.0% | 0.5% | 0.0% | 0.0% |
| pythia | frequency_only_same_slots | choice | 19.6% | 14.8% | 10.0% | 12.7% |
| pythia | frequency_only_same_slots | greedy | 9.2% | 5.6% | 0.8% | 2.7% |
| pythia | joint | choice | 22.1% | 17.2% | 10.0% | 14.4% |
| pythia | joint | greedy | 15.0% | 9.5% | 5.0% | 6.0% |
| tinystories | native | choice | 9.2% | 7.3% | 11.7% | 11.0% |
| tinystories | native | greedy | 0.0% | 0.0% | 0.0% | 0.0% |
| tinystories | isolated_digit | choice | 21.2% | 16.5% | 15.4% | 17.7% |
| tinystories | isolated_digit | greedy | 18.3% | 12.6% | 9.6% | 7.5% |
| tinystories | shared_features_muted | choice | 8.8% | 8.2% | 11.7% | 11.0% |
| tinystories | shared_features_muted | greedy | 0.0% | 0.8% | 0.0% | 0.0% |
| tinystories | frequency_only_same_slots | choice | 17.5% | 13.6% | 15.0% | 15.2% |
| tinystories | frequency_only_same_slots | greedy | 11.7% | 7.9% | 4.6% | 4.4% |
| tinystories | joint | choice | 21.2% | 16.8% | 15.4% | 18.1% |
| tinystories | joint | greedy | 18.3% | 12.6% | 9.6% | 7.5% |
| babyllama | native | choice | 12.5% | 12.5% | 12.5% | 11.2% |
| babyllama | native | greedy | 0.0% | 0.0% | 0.0% | 0.0% |
| babyllama | isolated_digit | choice | 22.5% | 20.3% | 12.9% | 10.8% |
| babyllama | isolated_digit | greedy | 20.4% | 15.7% | 12.5% | 7.3% |
| babyllama | shared_features_muted | choice | 12.9% | 12.5% | 12.5% | 11.2% |
| babyllama | shared_features_muted | greedy | 0.0% | 0.3% | 0.0% | 0.0% |
| babyllama | frequency_only_same_slots | choice | 16.2% | 15.7% | 12.9% | 10.6% |
| babyllama | frequency_only_same_slots | greedy | 7.1% | 5.3% | 1.2% | 1.5% |
| babyllama | joint | choice | 22.1% | 20.5% | 14.2% | 10.8% |
| babyllama | joint | greedy | 20.4% | 15.9% | 12.5% | 7.3% |

## Translation and centering on the frozen joint weights

| Host | Task | Metric | Clipped horizontal ±2 | Lossless accuracy change [95%] | Lossless centered accuracy | Centering gain [95%] |
|---|---|---|---:|---:|---:|---:|
| pythia | apparel | choice | 50.9% | -44.7 [-48.6, -40.5] | 77.9% | +32.7 [+26.7, +38.3] |
| pythia | apparel | greedy | 21.1% | -45.6 [-49.6, -41.4] | 77.6% | +33.9 [+27.9, +39.5] |
| pythia | digit | choice | 9.4% | +4.4 [+1.0, +7.7] | 10.0% | -4.4 [-7.7, -1.0] |
| pythia | digit | greedy | 0.0% | +1.0 [-1.5, +3.5] | 5.0% | -1.0 [-3.5, +1.5] |
| tinystories | apparel | choice | 36.2% | -43.6 [-47.7, -39.3] | 76.0% | +30.9 [+24.7, +36.7] |
| tinystories | apparel | greedy | 22.1% | -44.8 [-48.8, -40.5] | 76.0% | +32.6 [+26.6, +38.4] |
| tinystories | digit | choice | 14.6% | +2.7 [-1.7, +6.9] | 15.4% | -2.7 [-6.9, +1.7] |
| tinystories | digit | greedy | 0.0% | -2.1 [-5.2, +0.8] | 9.6% | +2.1 [-0.8, +5.2] |
| babyllama | apparel | choice | 45.8% | -42.4 [-46.5, -38.3] | 75.5% | +29.4 [+23.4, +35.3] |
| babyllama | apparel | greedy | 24.0% | -43.5 [-47.5, -39.2] | 75.3% | +30.5 [+24.5, +36.3] |
| babyllama | digit | choice | 13.1% | -3.3 [-6.9, +0.2] | 14.2% | +3.3 [-0.2, +6.9] |
| babyllama | digit | greedy | 0.0% | -5.2 [-8.8, -1.9] | 12.5% | +5.2 [+1.9, +8.8] |

Intervals are paired image bootstraps in percentage points. Each image contributes both lossless views.

## Effect of input centering on ordinary, potentially clipped apparel

| Host | Metric | Clean | Centered clean | Left/up shifted | Centered left/up | Paired gain [95%] |
|---|---|---:|---:|---:|---:|---:|
| pythia | choice | 78.1% | 74.5% | 57.9% | 74.0% | +16.0 [+12.4, +19.5] |
| pythia | greedy | 75.8% | 71.4% | 46.2% | 70.1% | +23.8 [+20.4, +27.0] |
| tinystories | choice | 78.6% | 76.0% | 55.2% | 75.0% | +19.8 [+16.3, +23.2] |
| tinystories | greedy | 74.0% | 69.5% | 47.0% | 70.1% | +23.0 [+19.8, +26.2] |
| babyllama | choice | 84.4% | 75.8% | 69.7% | 76.7% | +7.0 [+3.4, +10.7] |
| babyllama | greedy | 76.3% | 72.7% | 52.2% | 72.1% | +19.9 [+16.5, +23.0] |

## Matched clean-image comparison with conventional prototypes

| Host | Task | Choice difference vs pixel 1-NN [95%] | Choice difference vs matched threshold votes [95%] |
|---|---|---:|---:|
| pythia | apparel | -17.2 [-21.1, -13.3] | -2.1 [-4.7, +0.5] |
| pythia | digit | -2.1 [-6.7, +2.5] | -3.8 [-7.5, +0.0] |
| tinystories | apparel | -16.7 [-20.3, -12.8] | -1.6 [-4.7, +1.6] |
| tinystories | digit | -2.9 [-8.3, +2.5] | -4.6 [-9.2, +0.0] |
| babyllama | apparel | -10.9 [-14.6, -7.6] | +4.2 [+1.0, +7.6] |
| babyllama | digit | -2.1 [-7.5, +3.3] | -3.8 [-7.5, -0.4] |

## MNIST overlap sensitivity

The locked panel includes 6 images previously scored in an archived gate audit. The sensitivity calculation excludes those positions from the frozen joint results below.

| Host | Clean choice on all 240 | Clean choice on 234 disjoint images | Clipped ±1 on all 240 | Clipped ±1 on 234 disjoint images |
|---|---:|---:|---:|---:|
| pythia | 22.1% | 21.8% | 17.2% | 17.3% |
| tinystories | 21.2% | 20.9% | 16.8% | 16.5% |
| babyllama | 22.1% | 21.4% | 20.5% | 20.1% |

## Language cost of the same-slot installation controls

| Host | EWT PPL after muting shared visual features | EWT PPL with a frequency-only readout |
|---|---:|---:|
| pythia | +4.13% [+2.80%, +5.38%] | +4.13% [+2.80%, +5.38%] |
| tinystories | +0.64% [-0.64%, +1.93%] | +0.64% [-0.64%, +1.93%] |
| babyllama | +0.20% [-0.04%, +0.44%] | +0.20% [-0.04%, +0.44%] |

## Broader language retention

| Host | Overlay | WikiText-2 PPL change [95%] | LAMBADA exact 32 context tokens | LAMBADA exact 96 context tokens | Final-word PPL 96 context tokens [95%] |
|---|---|---:|---:|---:|---:|
| pythia | Joint | +8.07% [+7.06%, +9.12%] | 7 → 5/160 | 16 → 16/160 | +6.90% [+1.00%, +13.35%] |
| gptbert | Centered joint | +1.50% [+1.03%, +1.98%] | 14 → 14/160 | 29 → 29/160 | +5.77% [-2.70%, +23.65%] |
| tinystories | Joint | +1.85% [+1.15%, +2.62%] | 10 → 7/160 | 23 → 21/160 | +7.97% [+1.11%, +15.28%] |
| babyllama | Joint | +0.41% [+0.27%, +0.56%] | 0 → 0/160 | 1 → 1/160 | -1.18% [-2.79%, +0.28%] |

WikiText-2 intervals resample articles. The LAMBADA intervals resample passages. The LAMBADA target uses the final published word and strict tokenizer-level greedy matching. Each window uses up to the stated number of context tokens.
