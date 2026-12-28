# E1 communication bottleneck

Both placement banks replayed the archived unrestricted predictions exactly
on each host. All four raw records match their Lonestar6 SHA-256 receipts.
The table compares the registered value head on 200 previously held-out pilot
rasters and five delays for each bank. Accuracy uses the full vocabulary.

| Host and bank | Image attention mass | Relative output projection error | Relative value fit error | Permanent edit at 1/32 | Target value at native attention | Forced access with native value | Forced access with target value |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BabyLlama 60013 | 4.21% | 0.9434 | 0.4142 | 0.0% | 0.0% | 0.0% | 41.0% |
| BabyLlama 60017 | 4.40% | 0.9425 | 0.3537 | 0.0% | 0.0% | 0.0% | 44.3% |
| TinyStories 60013 | 76.78% | 0.9716 | 0.4126 | 54.4% | 49.7% | 0.0% | 57.6% |
| TinyStories 60017 | 78.43% | 0.9731 | 0.4006 | 53.9% | 56.7% | 0.0% | 61.5% |

BabyLlama's registered head allocates roughly 18 times less native attention
mass to the raster. Its geometric projection error is slightly smaller than
TinyStories' error, and its held-out value fit error is comparable. At the
registered low gain, forcing BabyLlama to read its native image value yielded
zero unrestricted retrieval. Supplying the reconstructed target value under
native attention also yielded zero. Jointly supplying that target and forcing
access recovered 41.0–44.3%. Weak image attention explains why the reconstructed
value alone is ineffective in this comparison. The native value itself also
requires correction for the forced-access intervention to work.

With the target value supplied, forcing access improved BabyLlama retrieval
by 41.0 percentage points [36.6, 45.1] and 44.3 points [39.7, 48.7]. The
same change improved TinyStories by 7.9 points [5.3, 10.7] and 4.8 points
[2.7, 7.1]. These paired 95% intervals use 10,000 class-stratified image
resamples with all five delays retained per image and seed 62713.

The earlier BabyLlama gain-2 fits achieved 22.8% and 21.3% on exact replay.
The table reports the matched low gain of 1/32. Both quantities concern
the original development banks. The target value and forced access are
diagnostic interventions. They provide evidence about the tested head and gain.

| Raw record | SHA-256 |
| --- | --- |
| `e1_babyllama_60013.json` | `518736e7663f9ddc5bc2748518d5803a01f78dd3951417ff6fbe939c66f5879e` |
| `e1_babyllama_60017.json` | `52d47833ba186e2620abb9e12e916c2d526915b2addbe1f4bb2aae07c64017bf` |
| `e1_tinystories_60013.json` | `52543f84a10a3ae34fd221fd8667e4d365779a234941a413b9241a59cf5f4d81` |
| `e1_tinystories_60017.json` | `ae6ad76b417804feebd82b1e8a2f7b005ff286aa2643f60f6304ae726d0651d2` |
