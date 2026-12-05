# Mic vs. pickup domain shift: train on one audio source, test the held-out player on the other.
# Each outer fold reuses the hyperparameters that fold picked in the in-domain mic run (no re-tuning).
#   writes results/robustness.json
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.model_selection import LeaveOneGroupOut

from src.config import CACHE_DIR, RESULTS_DIR
from src.evaluate import fold_metrics, save_json, summarize
from src.models import build_model

X = {"mic": np.load(CACHE_DIR / "X_chroma_mic.npy"), "pickup": np.load(CACHE_DIR / "X_chroma_pickup.npy")}
y = np.load(CACHE_DIR / "y_labels.npy")
groups = np.load(CACHE_DIR / "player_groups.npy")


out = {}
for model_name in ["svm", "mlp"]:
    tuned = json.load(open(RESULTS_DIR / f"{model_name}_mic.json"))
    best = {f["player"]: f["best_params"] for f in tuned["folds"]}
    out[model_name] = {}

    for train_src in ["mic", "pickup"]:
        for test_src in ["mic", "pickup"]:
            folds = []
            t0 = time.time()
            for train, test in LeaveOneGroupOut().split(X["mic"], y, groups):
                player = int(groups[test][0])
                model = build_model(model_name, best[player])
                model.fit(X[train_src][train], y[train])
                folds.append({"player": player, **fold_metrics(y[test], model.predict(X[test_src][test]))})
            cond = f"{train_src}->{test_src}"
            out[model_name][cond] = {"folds": folds, **summarize(folds)}
            r = out[model_name][cond]
            print(f"{model_name} {cond:9s} acc {r['acc_mean']:.3f} +- {r['acc_std']:.3f}   "
                  f"macro-F1 {r['f1_mean']:.3f} +- {r['f1_std']:.3f}  ({time.time() - t0:.0f} s)", flush=True)

save_json(out, RESULTS_DIR / "robustness.json")
