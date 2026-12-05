import re
from collections import Counter

import mir_eval
import mirdata
import numpy as np

from src.config import DATA_HOME, MIN_SEG_DUR


def load_comp_tracks():
    ds = mirdata.initialize("guitarset", data_home=DATA_HOME)
    tracks = ds.load_tracks()
    # comping (chord accompaniment) excerpts only; solos are excluded
    return {tid: t for tid, t in tracks.items() if tid.endswith("_comp")}


def map_label(label):
    # returns (class_id, reason). class_id is None when the chord is dropped.
    try:
        root, bitmap, _ = mir_eval.chord.encode(label)
    except Exception:
        return None, "unparseable"

    # N / X (no chord, unknown) come back with root -1
    if root < 0:
        return None, "no_chord"

    # encode() gives a pitch-class number, so C# and Db both map to 1
    has_min3 = bitmap[3] == 1
    has_maj3 = bitmap[4] == 1
    has_p5 = bitmap[7] == 1

    if has_maj3 and has_p5 and not has_min3:
        return 2 * root, "maj"
    if has_min3 and has_p5 and not has_maj3:
        return 2 * root + 1, "min"

    # dim, aug, sus and anything with an ambiguous third
    quality = label.split(":")[1].split("/")[0] if ":" in label else label
    return None, "dropped_" + quality


STYLES = {"BN": "bossa nova", "Funk": "funk", "Jazz": "jazz", "Rock": "rock", "SS": "singer-songwriter"}
PROGRESSIONS = {"1": "12-bar blues", "2": "Autumn Leaves", "3": "Pachelbel"}


def parse_track_id(tid):
    # e.g. "00_BN1-129-Eb_comp" -> player 0, bossa nova, progression 1, 129 bpm, key Eb
    m = re.match(r"^(\d\d)_([A-Za-z]+)(\d)-(\d+)-([A-G][b#]?)_comp$", tid)
    return {
        "player": int(m.group(1)),
        "style": STYLES.get(m.group(2), m.group(2)),
        "progression": PROGRESSIONS.get(m.group(3), m.group(3)),
        "tempo": int(m.group(4)),
        "key": m.group(5),
    }


def build_segments(tracks):
    rows = []
    dropped = Counter()
    dropped_labels = Counter()
    kept_qualities = Counter()

    for tid, track in sorted(tracks.items()):
        info = parse_track_id(tid)
        chords = track.inferred_chords
        for (start, end), label in zip(chords.intervals, chords.labels):
            if end - start < MIN_SEG_DUR:
                dropped["too_short"] += 1
                dropped_labels[(label, "too_short")] += 1
                continue
            class_id, reason = map_label(label)
            if class_id is None:
                dropped[reason] += 1
                dropped_labels[(label, reason)] += 1
                continue
            kept_qualities[label.split(":")[1] if ":" in label else label] += 1
            rows.append({
                "track_id": tid,
                **info,
                "start": float(start),
                "end": float(end),
                "label": label,
                "class_id": class_id,
            })

    return rows, dropped, dropped_labels, kept_qualities


def unknown_type(label):
    # group for a chord that map_label drops; used only to test the "not recognized" fallback
    _, bitmap, _ = mir_eval.chord.encode(label)
    notes = set(np.where(bitmap)[0].tolist())
    min3, maj3 = 3 in notes, 4 in notes
    if notes == {0, 7}:
        return "power"
    if notes == {0}:
        return "single_note"
    if min3 and not maj3 and 6 in notes:
        return "dim"            # dim, dim7, half-diminished
    if maj3 and not min3 and 8 in notes:
        return "aug"
    if min3 != maj3:
        return "no_fifth"       # e.g. 7(*5): one third, fifth left out
    if 7 in notes and not (min3 or maj3) and (2 in notes or 5 in notes):
        return "sus"
    return "other"


def build_unknown_segments(tracks):
    # the segments (>= MIN_SEG_DUR) that build_segments drops because of their chord type
    rows = []
    for tid, track in sorted(tracks.items()):
        chords = track.inferred_chords
        for (start, end), label in zip(chords.intervals, chords.labels):
            class_id, reason = map_label(label)
            if end - start < MIN_SEG_DUR or class_id is not None or reason in ["no_chord", "unparseable"]:
                continue
            rows.append({"track_id": tid, "player": parse_track_id(tid)["player"],
                         "start": float(start), "end": float(end),
                         "label": label, "type": unknown_type(label)})
    return rows


def display_name(class_name):
    # "C#:min" -> "C#m", "G:maj" -> "G"
    root, quality = class_name.split(":")
    return root + ("m" if quality == "min" else "")
