# Version A (SVM) and Version B (MLP): leave-one-player-out outer loop,
# hyperparameters picked by GridSearchCV with GroupKFold over the 5 training players
#   usage: python 05_run_models.py svm|mlp   (room-mic audio)
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut

from src.config import CACHE_DIR, RESULTS_DIR
from src.evaluate import fold_metrics, pooled_confusion, save_json, summarize
from src.models import pipeline_and_grid

model_name = sys.argv[1]
X = np.load(CACHE_DIR / "X_chroma_mic.npy")
y = np.load(CACHE_DIR / "y_labels.npy")
groups = np.load(CACHE_DIR / "player_groups.npy")

pipe, grid = pipeline_and_grid(model_name)

folds = []
y_pred_all = np.zeros_like(y)
t0 = time.time()

for train, test in LeaveOneGroupOut().split(X, y, groups):
    search = GridSearchCV(pipe, grid, cv=GroupKFold(n_splits=5), scoring="f1_macro",
                          n_jobs=-1, return_train_score=True)
    search.fit(X[train], y[train], groups=groups[train])

    y_pred = search.predict(X[test])
    y_pred_all[test] = y_pred
    player = int(groups[test][0])

    # inner-CV scores for every setting, kept for the ablation / tuning-curve plots
    cv = search.cv_results_
    inner = [{"params": {k: str(v) for k, v in p.items()},
              "train_f1": float(tr), "val_f1": float(va)}
             for p, tr, va in zip(cv["params"], cv["mean_train_score"], cv["mean_test_score"])]

    folds.append({"player": player, **fold_metrics(y[test], y_pred),
                  "best_params": {k: str(v) for k, v in search.best_params_.items()},
                  "inner_cv": inner})
    print(f"player {player}: acc {folds[-1]['acc']:.3f}  macro-F1 {folds[-1]['macro_f1']:.3f}  "
          f"best {search.best_params_}  ({time.time() - t0:.0f} s)", flush=True)

out = {"model": model_name, "folds": folds, **summarize(folds),
       "confusion": pooled_confusion(y, y_pred_all),
       # held-out prediction for every segment (row order of cache/segment_metadata.csv)
       "y_pred": y_pred_all.tolist()}
save_json(out, RESULTS_DIR / f"{model_name}_mic.json")

print(f"{model_name}: acc {out['acc_mean']:.3f} +- {out['acc_std']:.3f}   "
      f"macro-F1 {out['f1_mean']:.3f} +- {out['f1_std']:.3f}")
