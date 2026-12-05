# Results Summary

Written by `scripts/11_summarize.py` from the files in `results/`. Every number in the reports should appear here.

## Data (`segments.json`, `dropped_labels.csv`)

- Comping tracks: 180
- Segments in the dataset: 1549
- Segments left out: 611 (power chords `(1,5)`: 165)
- Segments per class: 15 to 138
- Segments per player: 181 to 315

## Main results, mic audio (`baselines.json`, `svm_mic.json`, `mlp_mic.json`)

| System | Accuracy | Macro-F1 |
|:--|:--|:--|
| Template matching | 0.760 +- 0.080 | 0.673 +- 0.088 |
| SVM | 0.824 +- 0.066 | 0.736 +- 0.065 |
| MLP | 0.853 +- 0.051 | 0.783 +- 0.062 |

Macro-F1 per held-out player (0-5):

- Template: 0.708, 0.749, 0.810, 0.604, 0.570, 0.599
- SVM: 0.824, 0.728, 0.756, 0.723, 0.773, 0.610
- MLP: 0.804, 0.872, 0.775, 0.731, 0.830, 0.683
- MLP higher than SVM on 5 of 6 players

## Tuning, inner cross-validation averaged over the 6 folds (`analysis.json`)

SVM, RBF kernel, gamma = 0.01, train / validation macro-F1 vs. C:

- C = 0.1: 0.363 / 0.357
- C = 1: 0.653 / 0.570
- C = 10: 0.935 / 0.712
- C = 100: 1.000 / 0.709
- C = 1000: 1.000 / 0.705
- best linear: 0.703 validation; best RBF: 0.712 validation

MLP, train / validation macro-F1 vs. hidden size (best L2 strength for each):

- (16,): 0.973 / 0.776 (alpha 0.01)
- (32,): 0.994 / 0.757 (alpha 0.01)
- (64,): 0.997 / 0.754 (alpha 0.01)
- (128,): 1.000 / 0.756 (alpha 0.0001)
- (64, 32): 0.998 / 0.759 (alpha 0.01)

## Ablations (`ablations.json`)

One change at a time, same protocol and test segments as the main results. The last column compares each held-out player's macro-F1 with the main system.

| Change | Model | Accuracy | Macro-F1 | Players better / same / worse |
|:--|:--|:--|:--|:--|
| main system (24 values) | svm | 0.824 +- 0.066 | 0.736 +- 0.065 | - |
| main system (24 values) | mlp | 0.853 +- 0.051 | 0.783 +- 0.062 | - |
| mean12 | svm | 0.865 +- 0.039 | 0.781 +- 0.049 | 6 / 0 / 0 |
| mean12 | mlp | 0.879 +- 0.034 | 0.811 +- 0.039 | 4 / 0 / 2 |
| wider_grid | svm | 0.822 +- 0.064 | 0.734 +- 0.065 | 0 / 5 / 1 |
| wider_grid | mlp | 0.853 +- 0.051 | 0.783 +- 0.062 | 0 / 6 / 0 |
| learning_rate | mlp | 0.871 +- 0.046 | 0.802 +- 0.060 | 2 / 4 / 0 |
| no_fifth | svm | 0.824 +- 0.063 | 0.727 +- 0.069 | 2 / 0 / 4 |
| no_fifth | mlp | 0.853 +- 0.047 | 0.777 +- 0.057 | 3 / 0 / 3 |
| rotation | svm | 0.862 +- 0.051 | 0.790 +- 0.055 | 6 / 0 / 0 |
| rotation | mlp | 0.852 +- 0.054 | 0.777 +- 0.058 | 4 / 0 / 2 |

## Error types (`analysis.json`, pooled held-out predictions)

- template: 378 errors; same-root major/minor 75 (20%); relative major/minor 117 (31%)
- svm: 276 errors; same-root major/minor 69 (25%); relative major/minor 75 (27%)
- mlp: 224 errors; same-root major/minor 52 (23%); relative major/minor 56 (25%)

## Chords labeled without their root (71 of 1549 segments, pooled accuracy)

| Model | All | Rootless only | Without rootless | Errors on rootless |
|:--|:--|:--|:--|:--|
| svm | 0.822 | 0.282 | 0.848 | 51 of 276 |
| mlp | 0.855 | 0.296 | 0.882 | 50 of 224 |

## Mic vs. pickup (`robustness.json`)

| Model | Train -> test | Accuracy | Macro-F1 |
|:--|:--|:--|:--|
| svm | mic->mic | 0.824 +- 0.066 | 0.736 +- 0.065 |
| svm | mic->pickup | 0.658 +- 0.062 | 0.548 +- 0.055 |
| svm | pickup->mic | 0.639 +- 0.045 | 0.536 +- 0.059 |
| svm | pickup->pickup | 0.818 +- 0.043 | 0.742 +- 0.028 |
| mlp | mic->mic | 0.853 +- 0.051 | 0.783 +- 0.062 |
| mlp | mic->pickup | 0.752 +- 0.037 | 0.651 +- 0.034 |
| mlp | pickup->mic | 0.699 +- 0.056 | 0.613 +- 0.054 |
| mlp | pickup->pickup | 0.868 +- 0.041 | 0.813 +- 0.039 |

Template matching on pickup audio: accuracy 0.846 +- 0.097, macro-F1 0.795 +- 0.121

## "Not recognized" fallback, MLP (`fallback.json`)

Known segments 1549; unknown segments 611, of which 400 are scored (chords with only the fifth left out are ambiguous, so they are reported but not scored).
Thresholds, players 0-5: 0.62, 0.63, 0.52, 0.58, 0.60, 0.59

| | Right answer overall | Known chords named | Accuracy when named | Unknown chords rejected | Wrong chord named |
|:--|:--|:--|:--|:--|:--|
| No fallback | 68% +- 12% | 100% +- 0% | 85% +- 5% | 0% +- 0% | 32% +- 12% |
| With fallback | 69% +- 9% | 87% +- 5% | 90% +- 4% | 38% +- 15% | 20% +- 13% |

Right answer overall is higher with the fallback on 4 of 6 players.

| Unknown chord type | Segments | Answered "not recognized" |
|:--|--:|--:|
| power | 167 | 19% |
| sus | 64 | 30% |
| dim | 69 | 58% |
| aug | 8 | 12% |
| single_note | 15 | 60% |
| other | 77 | 27% |
| no_fifth | 211 | 38% |

## Reliability of each chord, MLP without fallback (`fallback.json`, pooled held-out predictions)

Reliable: F1 >= 0.80; fair: 0.60-0.80; weak: below 0.60. Recall: major 90%, minor 71%.

| Chord | Segments | Precision | Recall | F1 | Rating |
|:--|--:|--:|--:|--:|:--|
| C | 119 | 0.92 | 0.91 | 0.91 | reliable |
| Cm | 19 | 0.57 | 0.42 | 0.48 | weak |
| C# | 90 | 0.88 | 0.92 | 0.90 | reliable |
| C#m | 41 | 0.76 | 0.85 | 0.80 | reliable |
| D | 72 | 0.81 | 0.86 | 0.83 | reliable |
| Dm | 30 | 0.85 | 0.97 | 0.91 | reliable |
| D# | 115 | 0.88 | 0.90 | 0.89 | reliable |
| D#m | 15 | 0.45 | 0.33 | 0.38 | weak |
| E | 91 | 0.79 | 0.85 | 0.81 | reliable |
| Em | 46 | 0.75 | 0.72 | 0.73 | fair |
| F | 138 | 0.93 | 0.93 | 0.93 | reliable |
| Fm | 29 | 0.78 | 0.72 | 0.75 | fair |
| F# | 94 | 0.89 | 0.90 | 0.89 | reliable |
| F#m | 16 | 1.00 | 0.56 | 0.72 | fair |
| G | 100 | 0.89 | 0.92 | 0.91 | reliable |
| Gm | 49 | 0.83 | 0.80 | 0.81 | reliable |
| G# | 85 | 0.83 | 0.95 | 0.89 | reliable |
| G#m | 40 | 0.76 | 0.55 | 0.64 | fair |
| A | 96 | 0.87 | 0.96 | 0.91 | reliable |
| Am | 29 | 0.86 | 0.62 | 0.72 | fair |
| A# | 96 | 0.88 | 0.90 | 0.89 | reliable |
| A#m | 38 | 0.88 | 0.76 | 0.82 | reliable |
| B | 70 | 0.88 | 0.81 | 0.84 | reliable |
| Bm | 31 | 0.85 | 0.74 | 0.79 | fair |

## Example chords for the report figure (`analysis.json`)

Rule: the MLP's most confident held-out case of each kind.

| Kind | Track | Time (s) | Label | True | MLP | Confidence | Root left out |
|:--|:--|:--|:--|:--|:--|:--|:--|
| correct | 03_SS1-100-C#_comp | 9.6-14.4 | `F#:maj/1` | F#:maj | F#:maj | 0.998 | no |
| same root, wrong major/minor | 05_Rock2-142-D_comp | 10.1-13.5 | `D:min7/1` | D:min | D:maj | 0.984 | no |
| relative major/minor | 03_Funk3-112-C#_comp | 6.4-8.6 | `F:min7(*1)/5` | F:min | G#:maj | 0.992 | yes |
| other error | 03_Funk2-108-Eb_comp | 20.0-22.2 | `C#:9(*1)/3` | C#:maj | G#:min | 0.984 | yes |
