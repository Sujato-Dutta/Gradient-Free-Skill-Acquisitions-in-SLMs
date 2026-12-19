# Active four-SLM multimodal study

All text perplexity changes are relative to the same unedited host, with paired 95% sentence-bootstrap intervals.

| Host | Exact parameters | Greedy steps equal to full-prefix decoding | Generation interface |
|---|---:|---:|---|
| pythia | 14,067,712 | 8 | Stock |
| gptbert | 33,046,084 | 8 | Uncached native-forward adapter |
| tinystories | 68,514,048 | 8 | Stock |
| babyllama | 58,343,936 | 8 | Stock |

## Non-digit vision and causal controls

| Host | Arm | Clean unrestricted / forced | Translated unrestricted / forced | Shuffled unrestricted / forced | Vote muted unrestricted / forced |
|---|---|---:|---:|---:|---:|
| pythia | native | 0/256 / 38/256 | 0/256 / 76/256 | 0/256 / 65/256 | — |
| pythia | apparel | 195/256 / 201/256 | 86/256 / 143/256 | 0/256 / 69/256 | 0/256 / 34/256 |
| pythia | joint | 198/256 / 201/256 | 89/256 / 144/256 | 0/256 / 68/256 | 0/256 / 34/256 |
| gptbert | native | 0/256 / 50/256 | 0/256 / 52/256 | 0/256 / 121/256 | — |
| gptbert | apparel | 0/256 / 142/256 | 0/256 / 89/256 | 0/256 / 64/256 | 0/256 / 63/256 |
| gptbert | joint | 0/256 / 64/256 | 0/256 / 64/256 | 0/256 / 64/256 | 0/256 / 64/256 |
| tinystories | native | 0/256 / 82/256 | 0/256 / 79/256 | 0/256 / 61/256 | — |
| tinystories | apparel | 196/256 / 202/256 | 91/256 / 114/256 | 0/256 / 61/256 | 0/256 / 88/256 |
| tinystories | joint | 196/256 / 201/256 | 90/256 / 114/256 | 0/256 / 61/256 | 0/256 / 87/256 |
| babyllama | native | 0/256 / 56/256 | 0/256 / 66/256 | 0/256 / 62/256 | — |
| babyllama | apparel | 203/256 / 217/256 | 113/256 / 166/256 | 0/256 / 66/256 | 0/256 / 58/256 |
| babyllama | joint | 202/256 / 216/256 | 111/256 / 163/256 | 0/256 / 66/256 | 0/256 / 57/256 |

## Fixed-parameter coexistence and retention

| Host | Arm | Reused slots | OptDigits unrestricted | Fashion unrestricted | Uniform dot product unrestricted | Active PPL | Matched muted PPL |
|---|---|---:|---:|---:|---:|---:|---:|
| pythia | digit | 72 | 136/180 | — | — | +1.50% [+0.75%, +2.24%] | +1.50% [+0.75%, +2.24%] |
| pythia | apparel | 64 | — | 195/256 | — | +1.53% [+0.86%, +2.23%] | +1.53% [+0.86%, +2.23%] |
| pythia | dot | 50 | — | — | 212/240 | +1.54% [+0.90%, +2.21%] | +1.54% [+0.90%, +2.21%] |
| pythia | joint | 154 | 136/180 | 198/256 | 212/240 | +4.13% [+2.80%, +5.38%] | +4.13% [+2.80%, +5.38%] |
| gptbert | digit | 72 | 0/180 | — | — | +17549.74% [+14335.57%, +21699.79%] | +0.46% [-0.27%, +1.22%] |
| gptbert | apparel | 64 | — | 0/256 | — | +1890.19% [+1644.05%, +2178.52%] | +0.47% [-0.25%, +1.22%] |
| gptbert | dot | 50 | — | — | 41/240 | +943010.35% [+738804.94%, +1215895.88%] | +0.84% [+0.09%, +1.59%] |
| gptbert | joint | 154 | 0/180 | 0/256 | 0/240 | +244434.50% [+201833.05%, +297420.04%] | +0.79% [-0.12%, +1.74%] |
| tinystories | digit | 72 | 147/180 | — | — | +0.04% [-0.68%, +0.73%] | +0.04% [-0.68%, +0.73%] |
| tinystories | apparel | 64 | — | 196/256 | — | 0.00% [-0.71%, +0.67%] | 0.00% [-0.71%, +0.67%] |
| tinystories | dot | 50 | — | — | 234/240 | -0.29% [-0.78%, +0.21%] | -0.29% [-0.78%, +0.21%] |
| tinystories | joint | 154 | 147/180 | 196/256 | 234/240 | +0.64% [-0.64%, +1.93%] | +0.64% [-0.64%, +1.93%] |
| babyllama | digit | 72 | 148/180 | — | — | +0.15% [+0.01%, +0.28%] | +0.15% [+0.01%, +0.28%] |
| babyllama | apparel | 64 | — | 203/256 | — | +0.11% [-0.03%, +0.25%] | +0.11% [-0.03%, +0.25%] |
| babyllama | dot | 50 | — | — | 230/240 | +0.05% [-0.07%, +0.17%] | +0.05% [-0.07%, +0.17%] |
| babyllama | joint | 154 | 148/180 | 202/256 | 230/240 | +0.20% [-0.04%, +0.44%] | +0.20% [-0.04%, +0.44%] |

## Language competence beyond perplexity

| Host | Determiner agreement | Existential quantifiers | PIQA | Greedy token agreement | Joint fit time |
|---|---:|---:|---:|---:|---:|
| pythia | 45 → 46/48 | 48 → 48/48 | 24 → 23/48 | 20/72 | 0.049s |
| gptbert | 44 → 31/48 | 48 → 30/48 | 21 → 21/48 | 0/72 | 0.421s |
| tinystories | 36 → 38/48 | 44 → 45/48 | 23 → 23/48 | 28/72 | 13.135s |
| babyllama | 45 → 45/48 | 47 → 47/48 | 21 → 21/48 | 65/72 | 0.427s |

Fixed-prompt token agreement measures preservation of greedy continuations. Complete continuations, native task scores, digit transfer cohorts, and individual paired language intervals are saved with each model.

## Paired garment effects in the joint arm

Accuracy differences are absolute percentage points. Intervals use a paired image bootstrap.

| Host | Metric | Improvement over native [95%] | Loss when muting garment writes [95%] |
|---|---|---:|---:|
| pythia | greedy | +77.3 [+72.3, +82.4] | +77.3 [+72.3, +82.4] |
| pythia | choice | +63.7 [+57.0, +70.3] | +65.2 [+59.0, +71.5] |
| gptbert | greedy | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| gptbert | choice | +5.5 [+2.3, +8.6] | +0.0 [+0.0, +0.0] |
| tinystories | greedy | +76.6 [+71.1, +81.6] | +76.6 [+71.1, +81.6] |
| tinystories | choice | +46.5 [+40.6, +52.7] | +44.5 [+38.7, +50.8] |
| babyllama | greedy | +78.9 [+73.8, +83.6] | +78.9 [+73.8, +83.6] |
| babyllama | choice | +62.5 [+55.5, +69.5] | +62.1 [+55.5, +68.8] |

## Independent GUM text retention

The archived joint overlays were scored on a separate corpus. Intervals resample documents.

| Host | Sentences | Documents | Text PPL change [95%] |
|---|---:|---:|---:|
| pythia | 300 | 30 | +5.45% [+4.23%, +6.66%] |
| gptbert | 300 | 30 | +332016.82% [+261183.80%, +428175.68%] |
| tinystories | 300 | 30 | +0.60% [-0.19%, +1.33%] |
| babyllama | 300 | 30 | +0.14% [-0.02%, +0.31%] |

## Supplemental centered GPT-BERT lowering

| Condition | Fresh garment unrestricted | Fresh garment forced choice |
|---|---:|---:|
| Native | 0/256 | 46/256 |
| Initial lowering | 0/256 | 64/256 |
| Centered lowering | 0/256 | 64/256 |
| Centered lowering with garment votes muted | 0/256 | 64/256 |

The centered joint overlay changes GUM perplexity by +0.92% [+0.41%, +1.43%].
