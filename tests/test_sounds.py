import numpy as np
import pytest

from hearing_to_seeing import sounds

LABELS = ["Speech", "Music", "Laughter", "Giggle", "Snicker", "Chuckle, chortle", "Belly laugh"] + sorted(
    {c for _, classes, _ in sounds.EFFECTS for c in classes}
    - {"Laughter", "Giggle", "Snicker", "Chuckle, chortle", "Belly laugh"}
)


def _scores(seconds: float, **spans) -> np.ndarray:
    """Frame scores, 0 except `Class=[(start_s, end_s, score), ...]`."""
    scores = np.zeros((int(seconds * sounds.FPS), len(LABELS)), np.float32)
    for name, ranges in spans.items():
        for start, end, value in ranges:
            scores[int(start * sounds.FPS):int(end * sounds.FPS), LABELS.index(name)] = value
    return scores


def test_music_is_captioned_once_where_a_long_stretch_starts():
    found = sounds.captions(_scores(60, Music=[(5, 20, 0.8), (25, 40, 0.8)]), LABELS)
    # A break under MUSIC_GAP keeps one stretch, so one caption.
    assert found == [{"start": 5.0, "end": 5.0 + sounds.MUSIC_SHOW, "text": "[음악]",
                      "kind": "music", "cls": "Music", "score": 0.8}]


def test_short_music_is_a_sting_and_left_out():
    assert sounds.captions(_scores(30, Music=[(5, 5 + sounds.MUSIC_MIN - 1, 0.9)]), LABELS) == []


def test_laughter_uses_its_lower_threshold_and_the_strongest_class():
    found = sounds.captions(_scores(10, Giggle=[(2, 3, 0.26)], Laughter=[(2, 3, 0.22)]), LABELS)
    assert [(c["text"], c["cls"], c["start"], c["end"]) for c in found] == [("[웃음]", "Giggle", 2.0, 3.5)]
    assert sounds.captions(_scores(10, Giggle=[(2, 3, 0.24)]), LABELS) == []


def test_a_repeat_within_seconds_is_left_out_and_long_sounds_are_cut():
    found = sounds.captions(_scores(30, Applause=[(1, 11, 0.9), (12, 13, 0.9), (20, 21, 0.9)]), LABELS)
    assert [(c["start"], c["end"]) for c in found] == [(1.0, 1.0 + sounds.SHOW_MAX), (20.0, 21.5)]


def test_unknown_classes_are_refused():
    with pytest.raises(ValueError):
        sounds.captions(_scores(1), ["Music"])


def test_model_scores_every_frame_and_pads_a_short_tail(monkeypatch):
    from hearing_to_seeing import panns

    model = panns.Cnn14DecisionLevelMax().eval()  # random weights: shapes only
    monkeypatch.setattr(sounds, "_model", lambda: (model, LABELS))
    monkeypatch.setattr(sounds, "CHUNK_SECONDS", 2)
    # 2 s + a 0.3 s tail, too short for the CNN alone.
    scores = sounds.frame_scores(np.zeros(int(2.3 * sounds.RATE), np.float32))
    assert scores.shape == (230, panns.CLASSES)
    assert ((scores >= 0) & (scores <= 1)).all()


def test_detection_failure_gives_none(monkeypatch, tmp_path):
    def broken():
        raise OSError("offline")

    monkeypatch.setattr(sounds, "_model", broken)
    assert sounds.detect(str(tmp_path / "missing.wav")) is None
