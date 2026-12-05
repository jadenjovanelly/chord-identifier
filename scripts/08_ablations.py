# Ablations for requirement (d). Same nested leave-one-player-out protocol and the same 1,549 test
# segments as 05_run_models.py; one thing changes per condition. All tuning and any added training
# data stay inside the training players.
#   usage: python 08_ablations.py <condition> svm|mlp   -> adds to results/ablations.json
#   conditions: base (check only), mean12, wider_grid, learning_rate (mlp only), no_fifth, rotation
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, ParameterGrid

from src.config import CACHE_DIR, RESULTS_DIR
from src.evaluate import fold_metrics, save_json, summarize
from src.models import pipeline_and_grid

condition, model_name = sys.argv[1], sys.argv[2]
X = np.load(CACHE_DIR / "X_chroma_mic.npy")
y = np.load(CACHE_DIR / "y_labels.npy")
groups = np.load(CACHE_DIR / "player_groups.npy")
pipe, grid = pipeline_and_grid(model_name)
grid = grid if isinstance(grid, list) else [grid]

# extra training-only rows (none unless the condition adds some)
X_extra, y_extra, g_extra = X[:0], y[:0], groups[:0]
augment = condition == "rotation"

if condition == "mean12":           # 12-D mean chroma only, no std
    X = X[:, :12]
    X_extra = X[:0]
elif condition == "wider_grid":     # lower-capacity settings added to the grid
    if model_name == "svm":
        grid[0]["clf__gamma"] = [0.0001, 0.0003] + grid[0]["clf__gamma"]
    else:
        grid[0]["clf__hidden_layer_sizes"] = [(4,), (8,)] + grid[0]["clf__hidden_layer_sizes"]
elif condition == "learning_rate":  # MLP only: learning rate tuned on training players
    grid = [{"clf__learning_rate_init": [0.01, 0.05, 0.1], "clf__hidden_layer_sizes": [(16,), (32,)],
             "clf__alpha": [1e-3, 1e-2]}]
elif condition == "no_fifth":       # label rule: also train on chords with a third but no fifth
    import mir_eval
    unk = pd.read_csv(CACHE_DIR / "unknown_segments.csv")
    keep = (unk["type"] == "no_fifth").to_numpy()
    X_extra, g_extra = np.load(CACHE_DIR / "X_chroma_unknown.npy")[keep], unk["player"].to_numpy()[keep]
    enc = [mir_eval.chord.encode(lab) for lab in unk["label"][keep]]
    y_extra = np.array([2 * root + int(bitmap[3] == 1) for root, bitmap, _ in enc])
elif condition not in ["base", "rotation"]:
    sys.exit("unknown condition " + condition)


def training_rows(rows, players):
    # training segments, plus extra rows and rotated copies from the same players only
    Xt, yt = X[rows], y[rows]
    use = np.isin(g_extra, players)
    if use.any():
        Xt, yt = np.vstack([Xt, X_extra[use]]), np.concatenate([yt, y_extra[use]])
    if augment:
        # rotating the 12 chroma bins by k semitones transposes the chord, so the root moves by k
        Xt = np.vstack([np.hstack([np.roll(Xt[:, :12], k, axis=1), np.roll(Xt[:, 12:], k, axis=1)]) for k in range(12)])
        yt = np.concatenate([(yt + 2 * k) % 24 for k in range(12)])
    return Xt, yt


def inner_score(params, fit_rows, val_rows):
    Xt, yt = training_rows(fit_rows, np.unique(groups[fit_rows]))
    m = clone(pipe).set_params(**params).fit(Xt, yt)
    return f1_score(y[val_rows], m.predict(X[val_rows]), average="macro")


settings = list(ParameterGrid(grid))
folds, y_pred_all, t0 = [], np.zeros_like(y), time.time()
for train, test in LeaveOneGroupOut().split(X, y, groups):
    splits = [(train[a], train[b]) for a, b in GroupKFold(5).split(train, groups=groups[train])]
    scores = Parallel(n_jobs=12)(delayed(inner_score)(p, a, b) for p in settings for a, b in splits)
    val = np.array(scores).reshape(len(settings), 5).mean(axis=1)
    best = settings[int(val.argmax())]
    Xt, yt = training_rows(train, np.unique(groups[train]))
    y_pred = clone(pipe).set_params(**best).fit(Xt, yt).predict(X[test])
    y_pred_all[test] = y_pred
    folds.append({"player": int(groups[test][0]), **fold_metrics(y[test], y_pred), "n_train": len(yt),
                  "best_params": {k: str(v) for k, v in best.items()}, "inner_best_f1": float(val.max())})
    print(f"{condition} {model_name} player {folds[-1]['player']}: macro-F1 {folds[-1]['macro_f1']:.3f} "
          f"{best} ({time.time() - t0:.0f} s)", flush=True)

out = {"condition": condition, "model": model_name, "folds": folds, **summarize(folds), "y_pred": y_pred_all.tolist()}
if condition == "base":
    # check: must reproduce 05_run_models.py exactly
    saved = json.load(open(RESULTS_DIR / f"{model_name}_mic.json"))
    print("base reproduces 05:", saved["y_pred"] == out["y_pred"])
else:
    # one file for all ablations: {condition: {model: result}}
    del out["y_pred"], out["condition"], out["model"]
    path = RESULTS_DIR / "ablations.json"
    saved = json.load(open(path)) if path.exists() else {}
    saved.setdefault(condition, {})[model_name] = out
    save_json(saved, path)
print(f"{condition} {model_name}: acc {out['acc_mean']:.3f} +- {out['acc_std']:.3f}  "
      f"macro-F1 {out['f1_mean']:.3f} +- {out['f1_std']:.3f}", flush=True)
