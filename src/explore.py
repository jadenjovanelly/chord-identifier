# Small helpers for the notebooks: load the segment table, results, and audio for one segment
import json

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import CACHE_DIR, CLASS_NAMES, HOP, PITCHES, RESULTS_DIR, SR
from src.data import load_comp_tracks
from src.features import chroma_for_audio

_tracks = None


def tracks():
    # mirdata track objects, loaded once
    global _tracks
    if _tracks is None:
        _tracks = load_comp_tracks()
    return _tracks


def segment_table():
    df = pd.read_csv(CACHE_DIR / "segment_metadata.csv")
    df["chord"] = [CLASS_NAMES[c] for c in df["class_id"]]
    df["duration"] = df["end"] - df["start"]
    return df


def load_result(name):
    with open(RESULTS_DIR / f"{name}.json") as f:
        return json.load(f)


def predictions_table():
    # segment table plus each system's held-out prediction
    df = segment_table()
    df["template"] = [CLASS_NAMES[c] for c in load_result("baselines")["mic"]["template"]["y_pred"]]
    for name in ["svm", "mlp"]:
        df[name] = [CLASS_NAMES[c] for c in load_result(f"{name}_mic")["y_pred"]]
    return df


def segment_audio(row, source="mic", pad=0.0):
    # audio for one segment row; source is "mic" or "pickup"
    track = tracks()[row["track_id"]]
    path = track.audio_mic_path if source == "mic" else track.audio_mix_path
    start = max(0.0, row["start"] - pad)
    y, _ = librosa.load(path, sr=SR, mono=True, offset=start, duration=row["end"] - start + pad)
    return y


def plot_segment_chroma(row, source="mic", ax=None):
    # chroma over time for one segment, with the true chord's triad notes marked
    y = segment_audio(row, source)
    chroma = chroma_for_audio(y)
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 2.5))
    times = librosa.frames_to_time(np.arange(chroma.shape[1] + 1), sr=SR, hop_length=HOP)
    ax.pcolormesh(times, np.arange(13) - 0.5, chroma, cmap="magma", shading="flat")
    ax.set_yticks(range(12))
    ax.set_yticklabels(PITCHES)
    root, is_min = divmod(int(row["class_id"]), 2)
    triad = [(root + k) % 12 for k in ([0, 3, 7] if is_min else [0, 4, 7])]
    for pc in triad:
        ax.axhline(pc, color="cyan", linewidth=0.6, linestyle="--")
    ax.set_xlabel("time in segment (s)")
    ax.set_title(f"{row['track_id']}  {row['start']:.1f}-{row['end']:.1f} s  "
                 f"label {row['label']} -> {CLASS_NAMES[row['class_id']]} ({source})")
    return ax
