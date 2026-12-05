import json

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def fold_metrics(y_true, y_pred):
    # macro-F1 over the classes that appear in this fold (true or predicted)
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def summarize(folds):
    acc = [f["acc"] for f in folds]
    f1 = [f["macro_f1"] for f in folds]
    return {
        "acc_mean": float(np.mean(acc)), "acc_std": float(np.std(acc)),
        "f1_mean": float(np.mean(f1)), "f1_std": float(np.std(f1)),
    }


def pooled_confusion(y_true, y_pred):
    return confusion_matrix(y_true, y_pred, labels=list(range(24))).tolist()


# "not recognized" fallback: the MLP names a chord only when its top softmax probability
# (confidence) is at least t. An answer is right when it names the correct chord for a known chord
# (one of the 24), or says "not recognized" for an unknown one.
THRESHOLDS = np.round(np.arange(0.0, 1.0, 0.01), 2)


def fallback_scores(t, conf_known, correct_known, conf_unknown):
    named = conf_known >= t
    n = len(conf_known) + len(conf_unknown)
    return {
        "threshold": float(t),
        "right_overall": float(((correct_known & named).sum() + (conf_unknown < t).sum()) / n),
        "known_named": float(named.mean()),
        "acc_named": float(correct_known[named].mean()) if named.any() else 0.0,
        "unknown_rejected": float((conf_unknown < t).mean()) if len(conf_unknown) else 0.0,
        "wrong_name": float(((~correct_known & named).sum() + (conf_unknown >= t).sum()) / n),
    }


def choose_threshold(conf_known, correct_known, conf_unknown):
    # most right answers overall; ties go to the lowest threshold
    scores = [fallback_scores(t, conf_known, correct_known, conf_unknown)["right_overall"] for t in THRESHOLDS]
    return float(THRESHOLDS[int(np.argmax(scores))])


def save_json(data, path):
    # indented dictionaries, but every list that holds no dictionaries stays on one line
    def dump(v, pad=""):
        inner = pad + "  "
        if isinstance(v, dict) and v:
            items = [inner + json.dumps(str(k)) + ": " + dump(x, inner) for k, x in v.items()]
            return "{\n" + ",\n".join(items) + "\n" + pad + "}"
        if isinstance(v, list) and any(isinstance(x, dict) for x in v):
            items = [inner + (json.dumps(x, default=float) if "params" in x else dump(x, inner)) for x in v]
            return "[\n" + ",\n".join(items) + "\n" + pad + "]"
        return json.dumps(v, default=float)
    with open(path, "w") as f:
        f.write(dump(data) + "\n")
