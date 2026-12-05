import librosa
import numpy as np

from src.config import FMIN_NOTE, HOP, SR


def chroma_for_audio(y):
    # 12 x T chroma; fmin at C2 so bin 0 is pitch class C
    return librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=HOP,
                                      fmin=librosa.note_to_hz(FMIN_NOTE))


def pool_segment(chroma, start, end):
    # frames whose centers fall inside [start, end)
    times = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=SR, hop_length=HOP)
    idx = np.where((times >= start) & (times < end))[0]
    if len(idx) == 0:
        # very short segment: fall back to the nearest frame
        idx = [int(np.argmin(np.abs(times - start)))]
    frames = chroma[:, idx]
    return np.concatenate([frames.mean(axis=1), frames.std(axis=1)])


def synthetic_c_major_check():
    # C4, E4, G4 sine tones should light up chroma bins 0, 4 and 7
    t = np.arange(int(SR * 2.0)) / SR
    y = sum(np.sin(2 * np.pi * librosa.note_to_hz(n) * t) for n in ["C4", "E4", "G4"])
    chroma = chroma_for_audio(y.astype(np.float32))
    mean_chroma = chroma.mean(axis=1)
    top3 = sorted(np.argsort(mean_chroma)[-3:].tolist())
    return top3, mean_chroma
