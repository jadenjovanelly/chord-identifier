# Train the live-demo models on ALL six players (room-mic features) and save them to models/.
# Uses the hyperparameters chosen most often across the six cross-validation folds, and the
# median of the six "not recognized" thresholds from 07_fallback.py (run that first).
# Demo only: every reported result comes from the cross-validation in 05_run_models.py.
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np

from src.config import CACHE_DIR, RESULTS_DIR, ROOT
from src.models import build_model

MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

X = np.load(CACHE_DIR / "X_chroma_mic.npy")
y = np.load(CACHE_DIR / "y_labels.npy")

bundle = {"trained_on": f"room-mic features, all 6 players, {len(y)} segments"}
for name in ["mlp", "svm"]:
    folds = json.load(open(RESULTS_DIR / f"{name}_mic.json"))["folds"]
    # most common setting across the 6 outer folds
    counts = Counter(json.dumps(f["best_params"], sort_keys=True) for f in folds)
    best_json, n = counts.most_common(1)[0]
    params = json.loads(best_json)

    model = build_model(name, params)
    model.fit(X, y)
    bundle[name] = model
    bundle[f"{name}_params"] = params
    print(f"{name}: {params} (chosen in {n} of 6 folds), training accuracy {(model.predict(X) == y).mean():.3f}")

thresholds = [f["threshold"] for f in json.load(open(RESULTS_DIR / "fallback.json"))["folds"]]
bundle["threshold"] = float(np.median(thresholds))
print("not-recognized threshold:", bundle["threshold"])

joblib.dump(bundle, MODEL_DIR / "demo_models.joblib")
print("saved", MODEL_DIR / "demo_models.joblib")
