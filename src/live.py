# Live-demo processing: microphone audio -> strum window -> 24-D chroma -> predictions.
# Uses exactly the same feature code as training (chroma_for_audio + mean/std pooling).
import joblib
import librosa
import numpy as np

from src.baselines import template_predict
from src.config import CLASS_NAMES, HOP, ROOT, SR
from src.data import display_name
from src.features import chroma_for_audio

WINDOW_S = 2.0      # seconds analyzed after the strum starts (training segments: median 2.2 s)
MIN_LEVEL = 0.005   # RMS below this is treated as silence


def load_models():
    return joblib.load(ROOT / "models" / "demo_models.joblib")


def to_mono_float(sr, data):
    # browser audio arrives as int16 (or float), mono or stereo, at 44.1/48 kHz
    y = np.asarray(data)
    if np.issubdtype(y.dtype, np.integer):
        y = y.astype(np.float32) / np.iinfo(y.dtype).max
    y = y.astype(np.float32)
    if y.ndim == 2:
        y = y.mean(axis=1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y


def find_strum(y):
    # first frame louder than 30% of the loudest frame = strum start; analyze WINDOW_S after it
    rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
    if len(rms) == 0 or rms.max() < MIN_LEVEL:
        return None, {"level": float(rms.max()) if len(rms) else 0.0}
    start_frame = int(np.argmax(rms > 0.3 * rms.max()))
    start = start_frame * HOP
    window = y[start:start + int(WINDOW_S * SR)]
    return window, {"level": float(rms.max()), "start_s": start / SR, "length_s": len(window) / SR}


def features(window):
    chroma = chroma_for_audio(window)
    return np.concatenate([chroma.mean(axis=1), chroma.std(axis=1)]), chroma


def predict(models, feat):
    # MLP answer with the "not recognized" fallback, plus the SVM and template answers
    names = CLASS_NAMES
    x = feat.reshape(1, -1)
    mlp = models["mlp"]
    proba = mlp.predict_proba(x)[0]
    best = int(mlp.classes_[np.argmax(proba)])
    confidence = float(proba.max())
    return {
        # None = not recognized: the MLP's top probability is below the threshold
        "mlp": display_name(names[best]) if confidence >= models["threshold"] else None,
        "mlp_guess": display_name(names[best]),
        "mlp_class": names[best],
        "confidence": confidence,
        "threshold": models["threshold"],
        "mlp_probs": {display_name(names[c]): float(p) for c, p in zip(mlp.classes_, proba)},
        "svm": display_name(names[int(models["svm"].predict(x)[0])]),
        "template": display_name(names[int(template_predict(feat[:12])[0])]),
    }


def identify(models, sr, data):
    # full pipeline for one recording; returns (result dict or None, info dict)
    y = to_mono_float(sr, data)
    window, info = find_strum(y)
    if window is None or len(window) < int(0.25 * SR):
        return None, info
    feat, chroma = features(window)
    result = predict(models, feat)
    result["mean_chroma"] = feat[:12]
    return result, info
