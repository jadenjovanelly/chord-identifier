# Guitar Chord Recognition from Audio: SVM vs. Neural Network on GuitarSet

CMPE-677 Machine Intelligence (RIT, Fall 2026) final project.
Team: Jaden Jovanelly, Jack Schaeffer, Joseph George.

## Overview

Given a short segment of acoustic guitar audio, the system names the chord: one of 24 classes (12 roots x major/minor).

- **Data:** the 180 comping (chord accompaniment) recordings in GuitarSet, cut at the annotated chord changes into 1,549 labeled segments.
- **Features:** 24 values per segment: the 12-note chroma (CQT), averaged over the segment, plus its standard deviation.
- **Version A:** soft-margin SVM (RBF or linear kernel), one-vs-one voting over the 24 classes.
- **Version B:** neural network (MLP) with sigmoid hidden units and a softmax output, trained by backpropagation on cross-entropy loss with an L2 penalty, using mini-batch gradient descent with momentum.
- **Baseline:** template matching (Fujishima, 1999): each chord's three notes are written down from music theory, and the closest match wins. No training.
- **Evaluation:** each of the 6 guitarists is held out in turn. Settings are tuned by an inner 5-fold cross-validation on the other five players only. Metrics: accuracy, macro-F1 (every chord counts equally) and a confusion matrix.

**Out of scope:** other chord types, tablature (string/fret) estimation, automatic chord segmentation, other datasets.

## Results (room-mic audio, mean +- std over the 6 held-out players)

| System | Accuracy (%) | Macro-F1 |
|:--|:--:|:--:|
| Template matching (no training) | 76.0 +- 8.0 | 0.673 +- 0.088 |
| Version A: SVM | 82.4 +- 6.6 | 0.736 +- 0.065 |
| Version B: MLP | 85.3 +- 5.1 | 0.783 +- 0.062 |

- **Mic vs. pickup:** GuitarSet also records each take with a pickup on the guitar. Training on room-mic audio and testing on pickup audio lowers macro-F1 to 0.548 (SVM) and 0.651 (MLP).
- **Ablations:** 12 values instead of 24, a wider grid, other learning rates, a stricter label rule, and transposed training copies. See `results/SUMMARY.md`.
- **"Not recognized" fallback:** below a confidence threshold the MLP declines to answer. Wrong chord names fall from 32% to 20% of all segments; right answers stay about the same (68% -> 69%).

Every number comes from a script and is stored in `results/`. `results/SUMMARY.md` lists each one next to the file it comes from.

## Label mapping

GuitarSet's performed-chord annotations (`inferred_chords` in the JAMS files) are parsed with `mir_eval.chord.encode`:

- **Major:** a major third and a perfect fifth, e.g. `C:maj`, `E:7`, `G:maj7`, `G:maj/3`. **Minor:** a minor third and a perfect fifth, e.g. `A:min7`.
- **Root:** may be left out. 71 segments are labeled without their root (e.g. `F:min7(*1)/5`); `SUMMARY.md` also gives the scores without them.
- **Left out (611 segments):** no-chord, power chords, diminished, augmented, suspended, chords with no fifth. They are not used for training; `07_fallback.py` uses them to test the "not recognized" answer. Full list: `results/dropped_labels.csv`.
- Extra notes are ignored (G7 -> G) and slash chords lose the bass note (G/B -> G). Sharps and flats name the same chord (C# = Db).

## Repository layout

```text
chord_identifier/
  run_all.py               # runs the scripts below in order
  src/                     # shared code: config, data + labels, features, models, scoring, baselines, demo
  scripts/
    01_download.py         # GuitarSet via mirdata
    02_build_segments.py   # segments + labels -> cache/segment_metadata.csv, results/segments.json, dropped_labels.csv
    03_extract_features.py # 24 values per segment -> cache/X_chroma_{mic,pickup}.npy
    04_run_baselines.py    # template matching -> results/baselines.json
    05_run_models.py       # SVM or MLP, nested leave-one-player-out -> results/{svm,mlp}_mic.json
    06_run_robustness.py   # mic vs. pickup -> results/robustness.json
    07_fallback.py         # "not recognized" threshold, chord ratings -> results/fallback.json
    08_ablations.py        # one change at a time -> results/ablations.json
    09_analysis.py         # tuning curves, error types, examples -> results/analysis.json
    10_make_figures.py     # report figures -> results/figures/*.png
    11_summarize.py        # every reported number -> results/SUMMARY.md
    12_train_demo_model.py # live-demo models -> models/demo_models.joblib
  notebooks/results.ipynb  # data, results and every figure, with how to read each
  demo/app.py              # live microphone demo
  docs/                    # assignment PDF; references/ (cited papers); reports/ (proposal, status report);
                           # report/ (final report, IEEE LaTeX project for Overleaf);
                           # planning/ (report outline, lecture mapping; internal)
  cache/  models/          # generated, not committed
  results/                 # generated results, SUMMARY.md, figures/
```

## Reproducing the results

Python 3.11. Install the packages (the versions used for the results above):

```bash
pip install -r requirements.txt
```

The dataset goes in `data/guitarset/` by default. To keep it elsewhere, put `GUITARSET_HOME=<path>` in a `.env` file in the repo root.

```bash
python run_all.py --download   # first time: downloads about 1.3 GB, then runs everything
python run_all.py              # scripts 02-07 and 09-12, about 15 minutes
python run_all.py --ablations  # also reruns every ablation (several hours)
```

Results are deterministic: rerunning reproduces every fold exactly.

## Notebook

`notebooks/results.ipynb` shows the data, the results tables and every report figure, each with a short "how to read this" note. It only reads `cache/` and `results/`. Open it in VS Code or Jupyter with the `cmpe677` environment and run all cells. The listening cells also need the GuitarSet audio.

## Live demo

```bash
python scripts/12_train_demo_model.py   # trains on all 6 players (run_all.py already does this)
python demo/app.py                      # opens http://127.0.0.1:7860
```

- **Strum and identify:** record one strum and let it ring for about 2 s. The page shows the MLP's answer (or "not recognized"), its top 3, the SVM and template answers, and the notes heard. Attempts are logged to `demo/live_log.csv`.
- **Continuous (experimental):** keeps listening and updates about twice a second.
- Demo settings: MLP with 16 hidden units and L2 0.01; SVM with RBF, C = 100, gamma = 0.01; "not recognized" below 0.595 confidence.

Live accuracy is **not** a reported result: a different guitar, room and microphone make live audio unlike the training data.

## Data source

**GuitarSet** (Xi et al., 2018): 360 recordings of about 30 s by 6 guitarists, in 5 styles, with JAMS annotations. Data: https://zenodo.org/records/3371780. Files used: `annotation.zip`, `audio_mono-mic.zip` (main experiments) and `audio_mono-pickup_mix.zip` (mic vs. pickup test). Known annotation issues are listed at https://github.com/marl/GuitarSet/issues.

## Software used

All code in `src/` and `scripts/` was written for this project; no code was copied from other repositories.

| Library | Used for |
|:--|:--|
| mirdata, jams | downloading and loading GuitarSet and its annotations |
| mir_eval | parsing chord labels (`mir_eval.chord.encode`) |
| librosa | audio loading and chroma CQT |
| scikit-learn | SVM, MLP, pipelines, cross-validation, metrics |
| NumPy, pandas, Matplotlib | arrays, tables, figures |

## References

The papers the report cites. Open-access copies are in `docs/references/`.

1. Q. Xi, R. M. Bittner, J. Pauwels, X. Ye, and J. P. Bello, "GuitarSet: A dataset for guitar transcription," *Proc. ISMIR*, 2018.
2. T. Fujishima, "Realtime chord recognition of musical sound: A system using Common Lisp Music," *Proc. ICMC*, 1999. (PDF to be saved by hand from https://quod.lib.umich.edu/i/icmc/bbp2372.1999.446/.)
3. A. Eppler et al., "A real-time system for hands-free guitar loop recording and detection of chords and rhythm styles," *ISMIR Late-Breaking Demos*, 2016.
4. C. Raffel et al., "mir_eval: A transparent implementation of common MIR metrics," *Proc. ISMIR*, 2014.
5. B. McFee et al., "librosa: Audio and music signal analysis in Python," *Proc. SciPy*, 2015.
6. C. Cortes and V. Vapnik, "Support-vector networks," *Machine Learning*, vol. 20, no. 3, pp. 273-297, 1995. (Paywalled; not in `docs/`.)
7. D. E. Rumelhart, G. E. Hinton, and R. J. Williams, "Learning representations by back-propagating errors," *Nature*, vol. 323, pp. 533-536, 1986. (Paywalled; not in `docs/`.)
8. F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *JMLR*, vol. 12, pp. 2825-2830, 2011.

## Possible future work (outside the course project)

Guitar tablature (which string and fret plays each note) is a natural next step on the same dataset. Starting points, not used here:

- A. Wiggins and Y. E. Kim, "Guitar tablature estimation with a convolutional neural network," *Proc. ISMIR*, 2019.
- H. Pedroza, W. Abreu, R. M. Corey, and I. R. Roman, "Leveraging real electric guitar tones and effects to improve robustness in guitar tablature transcription modeling," *Proc. DAFx*, 2024.

## AI assistance

Parts of the code and documentation were written with the help of a generative AI assistant (Claude Code). Per the course policy, this is acknowledged here and the session transcripts are submitted with the project. The team reviewed and verified all code and results.
