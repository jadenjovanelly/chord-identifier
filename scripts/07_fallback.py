# "Not recognized" fallback for the 24-chord MLP, and a reliability rating for every chord.
# Reuses each fold's chosen settings from results/mlp_mic.json (no new grid search). The confidence
# threshold is picked on the five training players, then scored on the held-out player.
#   writes cache/unknown_segments.csv, cache/X_chroma_unknown.npy, results/fallback.json
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import librosa
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from src.config import CACHE_DIR, CLASS_NAMES, RESULTS_DIR, SR, UNKNOWN_TYPES
from src.data import build_unknown_segments, display_name, load_comp_tracks
from src.evaluate import fallback_scores, save_json
from src.features import chroma_for_audio, pool_segment
from src.models import build_model, fallback_threshold

# unknown chords = segments the 24-class label rule drops; same features as the known ones
tracks = load_comp_tracks()
unk = pd.DataFrame(build_unknown_segments(tracks))
unk.to_csv(CACHE_DIR / "unknown_segments.csv", index=False)
X_unk = np.zeros((len(unk), 24), dtype=np.float32)
for tid, group in unk.groupby("track_id", sort=False):
    audio, _ = librosa.load(tracks[tid].audio_mic_path, sr=SR, mono=True)
    chroma = chroma_for_audio(audio)
    for i, row in group.iterrows():
        X_unk[i] = pool_segment(chroma, row["start"], row["end"])
np.save(CACHE_DIR / "X_chroma_unknown.npy", X_unk)
g_unk = unk["player"].to_numpy()
scored = unk["type"].isin(UNKNOWN_TYPES).to_numpy()    # no_fifth is reported, not scored

X = np.load(CACHE_DIR / "X_chroma_mic.npy")
y = np.load(CACHE_DIR / "y_labels.npy")
groups = np.load(CACHE_DIR / "player_groups.npy")
saved = json.load(open(RESULTS_DIR / "mlp_mic.json"))
y_pred = np.array(saved["y_pred"])
print(f"known segments {len(y)}, unknown {len(unk)} (scored {scored.sum()})")

folds = []
rejected_known = np.zeros(len(y), dtype=bool)
rejected_unk = np.zeros(len(unk), dtype=bool)
for fold in saved["folds"]:
    p = fold["player"]
    train, test = groups != p, groups == p
    model = build_model("mlp", fold["best_params"])
    others = scored & (g_unk != p)
    t = fallback_threshold(model, X[train], y[train], groups[train], X_unk[others], g_unk[others])

    model.fit(X[train], y[train])
    proba = model.predict_proba(X[test])
    pred = model.classes_[proba.argmax(axis=1)]
    # same settings and data as 05_run_models.py, so the held-out predictions must match
    assert (pred == y_pred[test]).all(), f"player {p}: predictions differ from mlp_mic.json"

    conf = proba.max(axis=1)
    conf_unk = model.predict_proba(X_unk).max(axis=1)
    held = g_unk == p
    rejected_known[test] = conf < t
    rejected_unk[held] = conf_unk[held] < t
    score = lambda thr: fallback_scores(thr, conf, pred == y[test], conf_unk[held & scored])
    folds.append({"player": p, "threshold": t, "fallback": score(t), "no_fallback": score(0.0)})
    print(f"player {p}: threshold {t:.2f}  right overall {folds[-1]['fallback']['right_overall']:.3f} "
          f"(no fallback {folds[-1]['no_fallback']['right_overall']:.3f})", flush=True)

out = {"n_known": len(y), "n_unknown": len(unk), "n_unknown_scored": int(scored.sum()), "folds": folds}
for key in ["fallback", "no_fallback"]:
    out[key] = {k: [float(np.mean([f[key][k] for f in folds])), float(np.std([f[key][k] for f in folds]))]
                for k in ["right_overall", "known_named", "acc_named", "unknown_rejected", "wrong_name"]}
out["not_recognized_by_type"] = {t: {"segments": int((unk["type"] == t).sum()),
                                     "share": float(rejected_unk[(unk["type"] == t).to_numpy()].mean())}
                                 for t in UNKNOWN_TYPES + ["no_fifth"]}

# reliability of each chord without the fallback (pooled held-out predictions of 05_run_models.py)
RELIABLE_F1, FAIR_F1 = 0.80, 0.60
prec, rec, f1, n = precision_recall_fscore_support(y, y_pred, labels=range(24), zero_division=0)
out["chords"] = [{"chord": display_name(name), "segments": int(n[c]), "precision": float(prec[c]),
                  "recall": float(rec[c]), "f1": float(f1[c]),
                  "rating": "reliable" if f1[c] >= RELIABLE_F1 else ("fair" if f1[c] >= FAIR_F1 else "weak"),
                  "not_recognized": float(rejected_known[y == c].mean())}
                 for c, name in enumerate(CLASS_NAMES)]
out["recall_major"] = float((y_pred == y)[y % 2 == 0].mean())
out["recall_minor"] = float((y_pred == y)[y % 2 == 1].mean())

save_json(out, RESULTS_DIR / "fallback.json")
