# Four-family replication results

These historical runs precede the [active four-SLM study](../../REPLICATION.md). They remain available for reproducibility.

All percentages are changes against the same pretrained host unless stated otherwise. Text intervals are paired sentence bootstrap intervals.

## Host-only capacity

| Host | Reclaimed per suffix MLP | Total slots | PPL change [95%] | PPL change forecast | Width-only forecast |
|---|---:|---:|---:|---:|---:|
| pythia | 8% | 123 | +4.15% [+2.84%, +5.65%] | +3.97% | +4.06% |
| pythia | 24% | 369 | +15.80% [+12.33%, +19.39%] | +17.29% | +18.58% |
| pythia | 48% | 738 | +45.94% [+38.89%, +53.62%] | +55.49% | +59.18% |
| pythia | 72% | 1107 | +140.66% [+124.32%, +157.63%] | +177.11% | +173.82% |
| babyllama | 8% | 246 | +0.38% [+0.03%, +0.73%] | +6.96% | +4.06% |
| babyllama | 24% | 738 | +0.81% [+0.04%, +1.59%] | +28.24% | +18.58% |
| babyllama | 48% | 1476 | +1.75% [+0.58%, +2.98%] | +70.69% | +59.18% |
| babyllama | 72% | 2211 | +3.95% [+2.13%, +5.75%] | +144.74% | +173.82% |
| datadecide | 8% | 369 | +5.85% [+3.98%, +7.83%] | +8.48% | +4.06% |
| datadecide | 24% | 1107 | +20.87% [+16.55%, +25.87%] | +37.21% | +18.58% |
| datadecide | 48% | 2211 | +32.83% [+25.98%, +40.09%] | +70.44% | +59.18% |
| datadecide | 72% | 3318 | +51.43% [+42.90%, +60.53%] | +113.86% | +173.82% |
| gpt2 | 8% | 738 | +1.24% [+0.35%, +2.07%] | +2.56% | +4.06% |
| gpt2 | 24% | 2211 | +6.62% [+4.61%, +8.64%] | +10.12% | +18.58% |
| gpt2 | 48% | 4425 | +33.39% [+27.34%, +39.90%] | +41.25% | +59.18% |
| gpt2 | 72% | 6636 | +41.28% [+33.60%, +49.61%] | +47.55% | +173.82% |

## Prospective prediction errors

Mean absolute errors are in per-token nats. The supplemental forecast uses one virtual 24% intervention on a separate pre-edit probe. It was frozen for DataDecide and GPT-2.

| Evaluation | Doses | Source energy | Width only | Unchanged | Host-calibrated |
|---|---:|---:|---:|---:|---:|
| All unseen hosts | 12 | 0.2141 | 0.2830 | 0.1436 | — |
| Above the single-dose anchor | 4 | 0.1738 | 0.4030 | 0.3331 | 0.1449 |

| Supplemental host | Reclaimed per suffix MLP | Observed PPL change | Host-calibrated | Source energy |
|---|---:|---:|---:|---:|
| datadecide | 48% | +32.83% | +29.14% | +70.44% |
| datadecide | 72% | +51.43% | +43.98% | +113.86% |
| gpt2 | 48% | +33.39% | +6.44% | +41.25% |
| gpt2 | 72% | +41.28% | +7.28% | +47.55% |

## Isolated and simultaneous installations

| Host | Installation | Slots | PPL change | Same slots, writes muted | Scope typed / deep | Dot uniform / corner | OptDigits / MNIST / USPS |
|---|---|---:|---:|---:|---:|---:|---:|
| pythia | scope | 39 | +15.36% | +1.74% | 190/192 / 137/192 | — | — |
| pythia | vision | 112 | +3.25% | +3.25% | — | — | 149/180 / 18/120 / 30/100 |
| pythia | dot | 50 | +1.04% | +1.04% | — | 215/240 / 120/120 | — |
| pythia | joint40 | 161 | +19.01% | +5.05% | 183/192 / 137/192 | 215/240 / 120/120 | 136/180 / 14/120 / 31/100 |
| pythia | joint80 | 201 | +21.00% | +6.78% | 183/192 / 137/192 | 215/240 / 120/120 | 149/180 / 17/120 / 31/100 |
| pythia | joint160 | 281 | +25.63% | +10.89% | 183/192 / 137/192 | 215/240 / 120/120 | 155/180 / 19/120 / 29/100 |
| pythia | qa | 132 | +4.78% | +4.78% | — | — | — |
| babyllama | scope | 39 | +22.48% | +0.09% | 192/192 / 178/192 | — | — |
| babyllama | vision | 112 | +0.30% | +0.30% | — | — | 154/180 / 24/120 / 36/100 |
| babyllama | dot | 50 | +0.00% | +0.00% | — | 233/240 / 120/120 | — |
| babyllama | joint40 | 161 | +23.00% | +0.24% | 192/192 / 178/192 | 233/240 / 120/120 | 149/180 / 2/120 / 41/100 |
| babyllama | joint80 | 201 | +23.07% | +0.32% | 192/192 / 178/192 | 233/240 / 120/120 | 154/180 / 4/120 / 37/100 |
| babyllama | joint160 | 281 | +23.09% | +0.28% | 192/192 / 178/192 | 233/240 / 120/120 | 158/180 / 3/120 / 37/100 |
| babyllama | qa | 132 | +64.97% | +0.06% | — | — | — |
| datadecide | scope | 39 | +19.74% | +0.21% | 0/192 / 0/192 | — | — |
| datadecide | vision | 112 | +2.46% | +2.46% | — | — | 0/180 / 0/120 / 0/100 |
| datadecide | dot | 50 | +0.79% | +0.79% | — | 81/240 / 98/120 | — |
| datadecide | joint40 | 161 | +22.52% | +3.07% | 0/192 / 0/192 | 94/240 / 102/120 | 0/180 / 0/120 / 0/100 |
| datadecide | joint80 | 201 | +23.22% | +3.68% | 0/192 / 0/192 | 94/240 / 102/120 | 0/180 / 0/120 / 0/100 |
| datadecide | joint160 | 281 | +24.88% | +5.17% | 0/192 / 0/192 | 94/240 / 102/120 | 0/180 / 0/120 / 0/100 |
| datadecide | qa | 132 | +333.92% | +1.49% | — | — | — |
| gpt2 | scope | 39 | +2.56% | +0.05% | 91/192 / 123/192 | — | — |
| gpt2 | vision | 112 | +0.24% | +0.24% | — | — | 0/180 / 0/120 / 0/100 |
| gpt2 | dot | 50 | +0.08% | +0.08% | — | 231/240 / 120/120 | — |
| gpt2 | joint40 | 161 | +2.74% | +0.22% | 91/192 / 131/192 | 231/240 / 120/120 | 0/180 / 0/120 / 0/100 |
| gpt2 | joint80 | 201 | +2.87% | +0.35% | 91/192 / 131/192 | 231/240 / 120/120 | 0/180 / 0/120 / 0/100 |
| gpt2 | joint160 | 281 | +3.23% | +0.68% | 91/192 / 131/192 | 231/240 / 120/120 | 0/180 / 0/120 / 0/100 |
| gpt2 | qa | 132 | +0.18% | +0.18% | — | — | — |

## Language retention and timing at 201 installed slots

| Host | Determiner agreement | Existential quantifiers | PIQA | Setup (s) | Installation preparation (s) | Entire arm (s) | Text / image forward time ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| pythia | 45 → 45/48 | 48 → 48/48 | 24 → 23/48 | 22.91 | 0.061 | 7.96 | 0.89× / 0.91× |
| babyllama | 45 → 42/48 | 47 → 42/48 | 21 → 20/48 | 64.40 | 0.562 | 54.60 | 1.38× / 2.40× |
| datadecide | 48 → 47/48 | 48 → 48/48 | 24 → 25/48 | 70.29 | 1.069 | 71.40 | 1.08× / 1.05× |
| gpt2 | 48 → 48/48 | 48 → 48/48 | 27 → 27/48 | 153.48 | 14.971 | 128.04 | 1.01× / 0.99× |

Timing uses five warmed CPU forward trials per mode. Setup includes checkpoint loading, corpus traces and prospective analysis. The arm includes writing the weights and scoring its tasks. Detailed language intervals and raw latency trials are in the per-model `results.json` files.

## Same-digit image questions

| Host | Questions | Lexical cue hits | Native | Installed | Shuffled images | Internal vote muted |
|---|---:|---:|---:|---:|---:|---:|
| pythia | 120 | 107 | 0 / 59 | 0 / 58 | 0 / 59 | 0 / 57 |
| babyllama | 120 | 120 | 0 / 56 | 4 / 56 | 2 / 59 | 0 / 53 |
| datadecide | 120 | 120 | 0 / 64 | 0 / 64 | 0 / 58 | 0 / 64 |
| gpt2 | 120 | 120 | 0 / 58 | 0 / 58 | 0 / 62 | 0 / 58 |

The four outcome columns give unrestricted / forced-choice counts.

## Numerical questions about pictured digits

| Host | Greedy digit readout | Oracle digit | Model-emitted digit | Shuffled digit | Unknown digit | Direct pixels | Shuffled pixels |
|---|---:|---:|---:|---:|---:|---:|---:|
| pythia | 56/64 | 63/128 | 63/128 | 62/128 | 64/128 | 63/128 | 66/128 |
| babyllama | 58/64 | 64/128 | 64/128 | 64/128 | 64/128 | 64/128 | 64/128 |
| datadecide | 0/64 | 64/128 | 64/128 | 64/128 | 73/128 | 64/128 | 64/128 |
| gpt2 | 0/64 | 64/128 | 64/128 | 69/128 | 64/128 | 64/128 | 64/128 |

The question columns use forced choices. Unrestricted scores and paired image-level intervals are in the per-model `vision_reasoning.json` files.
