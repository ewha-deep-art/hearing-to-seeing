"""Music and sound-effect captions (`[음악]`, `[웃음]` …) from the audio.

PANNs (`panns.py`, CPU) scores 527 AudioSet classes 100 times a second; the
rules below turn the scores into captions, which the web stores in
`clips.sounds` and draws at the top of the screen (converter/ass.py `Sound`).
No LLM calls.

Notation (Netflix Korean SDH): square brackets, music as plain `[음악]` once
where it starts, only sounds that matter (the allow-list).
"""

import csv
import os
import sys
import urllib.request
from functools import lru_cache

import numpy as np

from hearing_to_seeing import panns

MODEL = "panns-cnn14-dlm v1"
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "hearing-to-seeing")
CHECKPOINT_URL = "https://zenodo.org/record/3987831/files/Cnn14_DecisionLevelMax_mAP%3D0.385.pth?download=1"
CHECKPOINT_PATH = os.path.join(CACHE_DIR, "Cnn14_DecisionLevelMax.pth")
LABELS_URL = "http://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv"
LABELS_PATH = os.path.join(CACHE_DIR, "audioset_class_labels_indices.csv")

RATE = panns.SAMPLE_RATE
FPS = RATE // panns.HOP
# Scored a minute at a time, which keeps the memory flat.
CHUNK_SECONDS = 60

# Music: one `[음악]` where a stretch of music starts.
MUSIC = ("Music",)
MUSIC_ON, MUSIC_OFF = 0.5, 0.3
MUSIC_GAP = 10.0      # breaks this short join one stretch
MUSIC_MIN = 8.0       # shorter stretches are stings, left out
MUSIC_SHOW = 2.5

# Sound effects: AudioSet classes → caption; a family scores its classes' max.
# (label, classes, on threshold)
EFFECTS = [
    ("[웃음]", ("Laughter", "Giggle", "Snicker", "Chuckle, chortle", "Belly laugh"), 0.25),
    ("[박수]", ("Applause", "Clapping"), 0.4),
    ("[환호성]", ("Cheering",), 0.4),
    ("[비명]", ("Screaming",), 0.4),
    ("[우는 소리]", ("Crying, sobbing", "Baby cry, infant cry", "Wail, moan"), 0.4),
    ("[깨지는 소리]", ("Shatter", "Breaking"), 0.4),
    ("[폭발음]", ("Explosion",), 0.4),
    ("[총소리]", ("Gunshot, gunfire", "Machine gun"), 0.4),
    ("[문 닫히는 소리]", ("Slam",), 0.4),
    ("[노크 소리]", ("Knock",), 0.4),
    ("[전화벨]", ("Telephone bell ringing", "Ringtone"), 0.4),
    ("[초인종]", ("Doorbell", "Ding-dong"), 0.4),
    ("[사이렌]", ("Siren", "Police car (siren)", "Ambulance (siren)", "Fire engine, fire truck (siren)"), 0.4),
    ("[경적]", ("Vehicle horn, car horn, honking",), 0.4),
]
EFFECT_OFF = 0.2
EFFECT_MIN = 0.2
EFFECT_GAP = 0.3
SHOW_MIN, SHOW_MAX = 1.5, 4.0
REPEAT = 3.0          # the same caption again this soon is left out


def _fetch(url: str, path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)


@lru_cache(maxsize=1)
def _model():
    """(model, AudioSet class names in output order), downloaded the first time."""
    _fetch(LABELS_URL, LABELS_PATH)
    _fetch(CHECKPOINT_URL, CHECKPOINT_PATH)
    with open(LABELS_PATH, encoding="utf-8", newline="") as f:
        labels = [row["display_name"] for row in csv.DictReader(f)]
    return panns.load(CHECKPOINT_PATH), labels


def load() -> bool:
    """Loads the model once (the worker, at start); False when it cannot."""
    try:
        _model()
        return True
    except Exception as exc:  # no network, no torch
        print(f"… 음악·효과음 모델 없음: {exc}", file=sys.stderr, flush=True)
        return False


def frame_scores(samples: np.ndarray) -> np.ndarray:
    """(frames, 527) scores of mono float samples at RATE."""
    import torch

    model, _ = _model()
    step = CHUNK_SECONDS * RATE
    parts = []
    with torch.inference_mode():
        for i in range(0, len(samples), step):
            chunk = samples[i:i + step]
            # A tail under a second is too short for the CNN's pooling; pad it
            # with silence (the frames past its end are cut below).
            padded = np.pad(chunk, (0, max(0, RATE - len(chunk)))).astype(np.float32)
            out = model(torch.from_numpy(padded)[None])[0].numpy()
            parts.append(out[:int(np.ceil(len(chunk) / RATE * FPS))])
    return np.concatenate(parts) if parts else np.zeros((0, panns.CLASSES), np.float32)


def events(track: np.ndarray, on: float, off: float, min_s: float, gap_s: float):
    """Hysteresis segments of one score track: [(start_s, end_s, peak)]."""
    segs, start = [], None
    for t, v in enumerate(track):
        if start is None and v >= on:
            start = t
            # walk back to where it rose above `off`
            while start > 0 and track[start - 1] >= off:
                start -= 1
        elif start is not None and v < off:
            segs.append([start, t])
            start = None
    if start is not None:
        segs.append([start, len(track)])
    merged = []
    for s, e in segs:
        if merged and s - merged[-1][1] <= gap_s * FPS:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [
        (s / FPS, e / FPS, float(track[s:e].max()))
        for s, e in merged
        if (e - s) >= min_s * FPS
    ]


def captions(scores: np.ndarray, labels: list[str]) -> list[dict]:
    """Captions [{start, end, text, kind, cls, score}] in time order."""
    index = {name: i for i, name in enumerate(labels)}
    missing = {c for _, classes, _ in EFFECTS for c in classes} - set(index)
    if missing:
        raise ValueError(f"not AudioSet classes: {sorted(missing)}")

    def track(classes) -> np.ndarray:
        return scores[:, [index[c] for c in classes]].max(axis=1)

    out = []
    for start, _, peak in events(track(MUSIC), MUSIC_ON, MUSIC_OFF, MUSIC_MIN, MUSIC_GAP):
        out.append({"start": start, "end": start + MUSIC_SHOW, "text": "[음악]",
                    "kind": "music", "cls": "Music", "score": round(peak, 3)})
    for label, classes, on in EFFECTS:
        last_end = -REPEAT
        for start, end, peak in events(track(classes), on, EFFECT_OFF, EFFECT_MIN, EFFECT_GAP):
            if start - last_end < REPEAT:
                continue
            span = slice(int(start * FPS), int(end * FPS))
            top = max(classes, key=lambda c: scores[span, index[c]].max())
            out.append({"start": start, "end": start + min(max(end - start, SHOW_MIN), SHOW_MAX),
                        "text": label, "kind": "effect", "cls": top, "score": round(peak, 3)})
            last_end = end
    for c in out:
        c["start"], c["end"] = round(c["start"], 2), round(c["end"], 2)
    return sorted(out, key=lambda c: c["start"])


def read_wav(wav_path: str) -> np.ndarray:
    """Mono float samples of a RATE wav (as `media.extract_wav(..., rate=RATE)` writes)."""
    from scipy.io import wavfile

    rate, data = wavfile.read(wav_path)
    if rate != RATE:
        raise ValueError(f"{wav_path}: {rate} Hz, not {RATE}")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        return data.astype(np.float32) / -np.iinfo(data.dtype).min
    return data.astype(np.float32)


def detect(wav_path: str) -> dict | None:
    """`clips.sounds`: {"model", "captions"}; None when it fails — the
    subtitles come out without them."""
    try:
        _, labels = _model()
        return {"model": MODEL, "captions": captions(frame_scores(read_wav(wav_path)), labels)}
    except Exception as exc:
        print(f"… 음악·효과음 감지 실패: {exc}", file=sys.stderr, flush=True)
        return None
