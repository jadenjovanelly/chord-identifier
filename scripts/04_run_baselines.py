# Baseline: Fujishima binary triad template matching (no training), scored per held-out player,
# on room-mic audio and (if its features exist) pickup audio
#   writes results/baselines.json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.baselines import template_predict
from src.config import CACHE_DIR, RESULTS_DIR
from src.evaluate import fold_metrics, pooled_confusion, save_json, summarize

y = np.load(CACHE_DIR / "y_labels.npy")
groups = np.load(CACHE_DIR / "player_groups.npy")

out = {}
for src_name in ["mic", "pickup"]:
    path = CACHE_DIR / f"X_chroma_{src_name}.npy"
    if not path.exists():
        print(f"skipping {src_name}: no features")
        continue
    X = np.load(path)

    # template matching on the mean chroma (first 12 dims); no training
    template_pred = template_predict(X[:, :12])

    template_folds = []
    for p in np.unique(groups):
        test = groups == p
        template_folds.append({"player": int(p), **fold_metrics(y[test], template_pred[test])})

    out[src_name] = {
        "template": {"folds": template_folds, **summarize(template_folds),
                     "confusion": pooled_confusion(y, template_pred),
                     "y_pred": template_pred.tolist()},
    }
    r = out[src_name]["template"]
    print(f"{src_name} template acc {r['acc_mean']:.3f} +- {r['acc_std']:.3f}   "
          f"macro-F1 {r['f1_mean']:.3f} +- {r['f1_std']:.3f}")

save_json(out, RESULTS_DIR / "baselines.json")
