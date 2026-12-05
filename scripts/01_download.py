# Download GuitarSet (annotations + room-mic audio, then pickup audio) via mirdata
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mirdata

from src.config import DATA_HOME

ds = mirdata.initialize("guitarset", data_home=DATA_HOME)

# annotations and mic audio are needed for the main experiments
ds.download(partial_download=["annotations", "audio_mic"])
print("annotations + audio_mic done", flush=True)

# pickup audio (GuitarSet's mono pickup mix) is only for the mic vs. pickup test
if "--with-pickup" in sys.argv:
    ds.download(partial_download=["audio_mix"])
    print("audio_mix done", flush=True)

# quick sanity check on track counts
track_ids = ds.track_ids
comp_ids = [t for t in track_ids if t.endswith("_comp")]
print("total tracks:", len(track_ids))
print("comp tracks:", len(comp_ids))

# check only the files this project uses (the per-string hexaphonic audio is not downloaded on purpose)
needed = {"annotation": "jams_path", "mic audio": "audio_mic_path"}
if "--with-pickup" in sys.argv:
    needed["pickup audio"] = "audio_mix_path"
tracks = ds.load_tracks()
for name, attr in needed.items():
    missing = [t for t in tracks.values() if not Path(getattr(t, attr)).exists()]
    print(f"{name}: {len(tracks) - len(missing)} of {len(tracks)} files present")
