# Analysis for the report, from the saved results:
#   tuning curves (inner CV), error types, chords labeled without their root, and the example chords
#   for the figure.
#   needs: baselines.json, svm_mic.json, mlp_mic.json
#   writes results/analysis.json
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import CACHE_DIR, CLASS_NAMES, RESULTS_DIR
from src.evaluate import save_json
from src.models import build_model

X = np.load(CACHE_DIR / "X_chroma_mic.npy")
y = np.load(CACHE_DIR / "y_labels.npy")
groups = np.load(CACHE_DIR / "player_groups.npy")
meta = pd.read_csv(CACHE_DIR / "segment_metadata.csv")
svm = json.load(open(RESULTS_DIR / "svm_mic.json"))
mlp = json.load(open(RESULTS_DIR / "mlp_mic.json"))
template = json.load(open(RESULTS_DIR / "baselines.json"))["mic"]["template"]
out = {}


def inner_cv_table(res):
    # average inner train/validation macro-F1 for each setting across the 6 outer folds
    scores = defaultdict(list)
    for fold in res["folds"]:
        for row in fold["inner_cv"]:
            scores[tuple(sorted(row["params"].items()))].append((row["train_f1"], row["val_f1"]))
    return {k: np.mean(v, axis=0) for k, v in scores.items()}


# 1. tuning: SVM C sweep (RBF, gamma = 0.01) and best of each kernel; MLP size sweep (best L2 for each)
svm_tab = inner_cv_table(svm)
out["svm_C_sweep"] = {}
for k, v in sorted(svm_tab.items(), key=lambda kv: float(dict(kv[0])["clf__C"])):
    d = dict(k)
    if d["clf__kernel"] == "rbf" and d["clf__gamma"] == "0.01":
        out["svm_C_sweep"][d["clf__C"]] = {"train_f1": v[0], "val_f1": v[1]}
for kernel in ["rbf", "linear"]:
    rows = {k: v for k, v in svm_tab.items() if dict(k)["clf__kernel"] == kernel}
    best = max(rows, key=lambda k: rows[k][1])
    out[f"svm_{kernel}_best"] = {"params": dict(best), "train_f1": rows[best][0], "val_f1": rows[best][1]}
mlp_tab = inner_cv_table(mlp)
out["mlp_width_sweep"] = {}
for h in ["(16,)", "(32,)", "(64,)", "(128,)", "(64, 32)"]:
    rows = {k: v for k, v in mlp_tab.items() if dict(k)["clf__hidden_layer_sizes"] == h}
    best = max(rows, key=lambda k: rows[k][1])
    out["mlp_width_sweep"][h] = {"alpha": dict(best)["clf__alpha"], "train_f1": rows[best][0], "val_f1": rows[best][1]}

# 2. error types from the pooled confusion matrices
for name, res in [("template", template), ("svm", svm), ("mlp", mlp)]:
    off = np.array(res["confusion"])
    np.fill_diagonal(off, 0)
    same_root = sum(off[2 * r, 2 * r + 1] + off[2 * r + 1, 2 * r] for r in range(12))
    # relative pairs: X:maj <-> (X+9):min share two notes
    relative = sum(off[2 * r, 2 * ((r + 9) % 12) + 1] + off[2 * ((r + 9) % 12) + 1, 2 * r] for r in range(12))
    top = np.dstack(np.unravel_index(np.argsort(off.ravel())[::-1][:5], off.shape))[0]
    out[f"{name}_errors"] = {"total": int(off.sum()), "same_root": int(same_root), "relative": int(relative),
                             "top": [f"{CLASS_NAMES[i]}->{CLASS_NAMES[j]} ({off[i, j]})" for i, j in top]}
    print(name, out[f"{name}_errors"])

# 3. chords labeled without their root, e.g. F:min7(*1): scored apart (no retraining)
rootless = meta["label"].str.contains(r"[*]1[),]").to_numpy()    # *1, not *11
out["rootless"] = {"segments": int(rootless.sum())}
for name, res in [("svm", svm), ("mlp", mlp)]:
    right = np.array(res["y_pred"]) == y
    out["rootless"][name] = {"acc_all": float(right.mean()), "acc_rootless": float(right[rootless].mean()),
                             "acc_without_rootless": float(right[~rootless].mean()),
                             "errors_rootless": int((~right[rootless]).sum()), "errors_all": int((~right).sum())}
print("rootless", out["rootless"])

# 4. example chords from the main MLP. Rule: the most confident held-out case of each kind.
pred, conf = np.array(mlp["y_pred"]), np.zeros(len(y))
for f in mlp["folds"]:
    te = groups == f["player"]
    m = build_model("mlp", f["best_params"]).fit(X[~te], y[~te])
    conf[te] = m.predict_proba(X[te]).max(axis=1)
root, minor, p_root, p_minor = y // 2, y % 2, pred // 2, pred % 2
relative = np.where(minor == 0, (p_root == (root + 9) % 12) & (p_minor == 1),
                    (p_root == (root + 3) % 12) & (p_minor == 0))
same_root = (p_root == root) & (p_minor != minor)
kinds = {"correct": pred == y, "same root, wrong major/minor": same_root,
         "relative major/minor": relative, "other error": (pred != y) & ~same_root & ~relative}
out["examples"] = []
for kind, mask in kinds.items():
    i = int(np.where(mask)[0][conf[mask].argmax()])
    row = meta.iloc[i]
    out["examples"].append({"kind": kind, "index": i, "track": row["track_id"], "start": float(row["start"]),
                            "end": float(row["end"]), "label": row["label"], "true": CLASS_NAMES[y[i]],
                            "pred": CLASS_NAMES[pred[i]], "confidence": float(conf[i]),
                            "rootless": bool(rootless[i])})
    print(out["examples"][-1])

save_json(out, RESULTS_DIR / "analysis.json")
