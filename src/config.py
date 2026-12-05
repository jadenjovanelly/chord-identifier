import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# optional local .env file (not committed) with lines like GUITARSET_HOME=D:/data/guitarset
env_file = ROOT / ".env"
if env_file.exists():
    for line in env_file.read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())

# where GuitarSet is stored; set GUITARSET_HOME to keep the ~1.3 GB of audio outside the repo
DATA_HOME = os.environ.get("GUITARSET_HOME", str(ROOT / "data" / "guitarset"))

CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"

SR = 22050
HOP = 512
FMIN_NOTE = "C2"      # chroma floor; a C keeps chroma bin 0 aligned to pitch class C
MIN_SEG_DUR = 0.25    # seconds; shorter segments are dropped
SEED = 42

PITCHES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
CLASS_NAMES = [p + q for p in PITCHES for q in [":maj", ":min"]]

# chords outside the 24 classes that the fallback should answer "not recognized" for; "no_fifth"
# (a major/minor chord with the fifth left out) is ambiguous, so it is reported but not scored
UNKNOWN_TYPES = ["power", "sus", "dim", "aug", "single_note", "other"]
