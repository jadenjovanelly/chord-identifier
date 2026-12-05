# Parse JAMS chord annotations into labeled segments and log what gets dropped
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import CACHE_DIR, CLASS_NAMES, RESULTS_DIR
from src.data import build_segments, load_comp_tracks
from src.evaluate import save_json

CACHE_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

tracks = load_comp_tracks()
print("comp tracks:", len(tracks))

rows, dropped, dropped_labels, kept_qualities = build_segments(tracks)
df = pd.DataFrame(rows)
df.to_csv(CACHE_DIR / "segment_metadata.csv", index=False)

# every dropped raw label with its reason and count
drop_df = pd.DataFrame([{"raw_label": lab, "reason": why, "count": n}
                        for (lab, why), n in dropped_labels.items()])
drop_df.sort_values("count", ascending=False).to_csv(RESULTS_DIR / "dropped_labels.csv", index=False)
print("dropped segments total:", int(drop_df["count"].sum()))

print("kept segments:", len(df))
print("dropped:", dict(dropped))
print("kept qualities:", dict(kept_qualities))

class_counts = Counter(df["class_id"])
print("\nclass counts:")
for c in range(24):
    print(f"  {CLASS_NAMES[c]:7s} {class_counts.get(c, 0)}")

print("\nsegments per player:", df.groupby("player").size().to_dict())

summary = {
    "n_comp_tracks": len(tracks),
    "n_segments": len(df),
    "dropped": dict(dropped),
    "kept_qualities": dict(kept_qualities),
    "class_counts": {CLASS_NAMES[c]: int(class_counts.get(c, 0)) for c in range(24)},
    "segments_per_player": {int(k): int(v) for k, v in df.groupby("player").size().items()},
    "median_seg_dur": float((df["end"] - df["start"]).median()),
}
save_json(summary, RESULTS_DIR / "segments.json")
