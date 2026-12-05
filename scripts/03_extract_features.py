# Extract 24-D pooled chroma (12 mean + 12 std) per segment; compute chroma once per track
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import librosa
import numpy as np
import pandas as pd

from src.config import CACHE_DIR, SR
from src.data import load_comp_tracks
from src.features import chroma_for_audio, pool_segment, synthetic_c_major_check

# make sure chroma bin 0 really is C before caching anything
top3, _ = synthetic_c_major_check()
assert top3 == [0, 4, 7], f"chroma alignment check failed: {top3}"
print("synthetic C-major check passed:", top3)

df = pd.read_csv(CACHE_DIR / "segment_metadata.csv")
tracks = load_comp_tracks()

# "mic" is always extracted; "pickup" only if that audio was downloaded
sources = {"mic": "audio_mic_path", "pickup": "audio_mix_path"}
if len(sys.argv) > 1:
    sources = {k: v for k, v in sources.items() if k in sys.argv[1:]}

for name, attr in sources.items():
    first_path = getattr(tracks[df["track_id"].iloc[0]], attr)
    if first_path is None or not Path(first_path).exists():
        print(f"skipping {name}: audio not found")
        continue

    X = np.zeros((len(df), 24), dtype=np.float32)
    t0 = time.time()
    for i, (tid, group) in enumerate(df.groupby("track_id", sort=False)):
        y, _ = librosa.load(getattr(tracks[tid], attr), sr=SR, mono=True)
        chroma = chroma_for_audio(y)
        for row_idx, row in group.iterrows():
            X[row_idx] = pool_segment(chroma, row["start"], row["end"])
        if (i + 1) % 30 == 0:
            print(f"  {name}: {i + 1} tracks, {time.time() - t0:.0f} s", flush=True)

    np.save(CACHE_DIR / f"X_chroma_{name}.npy", X)
    print(f"{name}: X shape {X.shape}, {time.time() - t0:.0f} s")

np.save(CACHE_DIR / "y_labels.npy", df["class_id"].to_numpy())
np.save(CACHE_DIR / "player_groups.npy", df["player"].to_numpy())
print("y shape", df["class_id"].shape, "players", sorted(df["player"].unique()))
