import json
import threading

import numpy as np
import pytest

from hearing_to_seeing import pipeline
from hearing_to_seeing.pipeline import (
    MIN_HUE_GAP,
    _anchors,
    _rgb_to_oklch,
    _turns,
    assign_hues,
    assign_speaker_colors,
    hex_hue,
    hue_distance,
    hue_to_hex,
    lookup_characters,
)
from hearing_to_seeing.review import Review
from hearing_to_seeing.schema import Transcript, WordEntry


def _transcript() -> Transcript:
    return Transcript(words=[
        WordEntry(text=t, start=i * 0.4, end=i * 0.4 + 0.3, speaker=f"SPEAKER_0{i // 3}")
        for i, t in enumerate("기택아 밥 먹었니 네 먹었어요 방금".split())
    ])


@pytest.fixture(autouse=True)
def no_audio(monkeypatch):
    monkeypatch.setattr(pipeline, "decode_audio", lambda _: (16000, np.ones(16000 * 5)))


@pytest.fixture
def stt(monkeypatch):
    """STT that decodes to `_transcript()`; records what the review was given."""
    seen = {}
    monkeypatch.setattr(pipeline, "decode", lambda *_, **__: (["pass"], "ko"))
    monkeypatch.setattr(pipeline, "parse_result", lambda results, language: _transcript())

    def review(results, language, characters, media_path, uploaded):
        seen.update(results=results, characters=characters, media_path=media_path, uploaded=uploaded)
        return None

    monkeypatch.setattr(pipeline, "review_transcript", review)
    monkeypatch.setattr(pipeline, "upload_for_review", lambda path, seconds: f"uploaded {path}")
    # The voice model is tested in test_voice.py.
    monkeypatch.setattr(pipeline.voice, "available", lambda: False)
    monkeypatch.setattr(pipeline.voice, "merge_labels", lambda *_: {})
    monkeypatch.setattr(pipeline.voice, "reassign_utterances", lambda *_: 0)
    return seen


def test_lookup_runs_while_stt_is_in_flight(monkeypatch, tmp_path, stt):
    looked_up = threading.Event()
    seen = {}

    def decode(*_, **__):
        # Only returns if the lookup started without waiting for STT.
        assert looked_up.wait(timeout=5), "lookup did not run concurrently"
        return ["pass"], "ko"

    def lookup_characters(title, cache=None):
        looked_up.set()
        return [{"name": "기택"}]

    def assign_speaker_colors(transcript, characters, names):
        seen["characters"] = characters
        return {"SPEAKER_00": {"color": "#563412", "name": "기택"}}

    monkeypatch.setattr(pipeline, "decode", decode)
    monkeypatch.setattr(pipeline, "lookup_characters", lookup_characters)
    monkeypatch.setattr(pipeline, "assign_speaker_colors", assign_speaker_colors)

    transcript = pipeline.run("a.wav", str(tmp_path / "a.ass"), title="기생충 명장면")

    assert seen["characters"] == [{"name": "기택"}]
    assert transcript.speaker_profiles["SPEAKER_00"] == {
        "color": "#563412", "name": "기택", "pitch_hz": None, "gender": None,  # too little speech to hear a pitch
    }
    assert "&H00123456" in (tmp_path / "a.ass").read_text(encoding="utf-8")


def test_without_a_title_speakers_still_get_distinct_colours(tmp_path, stt):
    transcript = pipeline.run("a.wav", str(tmp_path / "a.ass"), output_json=str(tmp_path / "a.json"))

    colours = [p["color"] for p in transcript.speaker_profiles.values()]
    assert len(set(colours)) == 2
    saved = json.loads((tmp_path / "a.json").read_text(encoding="utf-8"))
    assert saved["speaker_profiles"] == transcript.speaker_profiles


def test_the_review_watches_the_video_with_the_cast(monkeypatch, tmp_path, stt):
    monkeypatch.setattr(pipeline, "lookup_characters", lambda title, cache=None: [{"name": "기택"}])

    pipeline.run("a.wav", str(tmp_path / "a.ass"), title="기생충", media_path="a.mp4")

    assert stt == {"results": ["pass"], "characters": [{"name": "기택"}], "media_path": "a.mp4",
                   "uploaded": "uploaded a.mp4"}


def test_the_review_clip_uploads_while_stt_is_in_flight(monkeypatch, tmp_path, stt):
    uploading = threading.Event()

    def decode(*_, **__):
        assert uploading.wait(timeout=5), "upload did not run concurrently"
        return ["pass"], "ko"

    def upload(path, seconds):
        uploading.set()
        assert seconds == 5.0  # the audio's length, for the review's limit
        return "early"

    monkeypatch.setattr(pipeline, "decode", decode)
    monkeypatch.setattr(pipeline, "upload_for_review", upload)

    pipeline.run("a.wav", str(tmp_path / "a.ass"), media_path="a.mp4")

    assert stt["uploaded"] == "early"


def test_without_a_video_the_review_listens_to_the_audio(tmp_path, stt):
    pipeline.run("a.wav", str(tmp_path / "a.ass"))

    assert stt["media_path"] == "a.wav"


def test_a_reviewed_transcript_is_coloured_by_the_names_it_found(monkeypatch, tmp_path, stt):
    reviewed = _transcript()
    seen = {}
    monkeypatch.setattr(pipeline, "review_transcript",
                        lambda *_: Review(reviewed, {"SPEAKER_00": "기택"}))
    monkeypatch.setattr(pipeline, "lookup_characters", lambda title, cache=None: [{"name": "기택"}])

    def assign_speaker_colors(transcript, characters, names):
        seen.update(transcript=transcript, names=names)
        return {}

    monkeypatch.setattr(pipeline, "assign_speaker_colors", assign_speaker_colors)

    pipeline.run("a.wav", str(tmp_path / "a.ass"), title="기생충")

    assert seen == {"transcript": reviewed, "names": {"SPEAKER_00": "기택"}}


# --- speaker names and colours ------------------------------------------------

def _turns_transcript(*turns: tuple[str, str]) -> Transcript:
    words, t = [], 0.0
    for label, text in turns:
        for token in text.split():
            words.append(WordEntry(text=token, start=t, end=t + 0.3, speaker=label))
            t += 0.4
    return Transcript(words=words)


def _oklch(colour: str) -> tuple[float, float, float]:
    digits = colour.removeprefix("#")
    return _rgb_to_oklch(*(int(digits[i:i + 2], 16) for i in (0, 2, 4)))


def _character(name, hue, importance="main", aliases=()):
    return {"name": name, "aliases": list(aliases), "importance": importance, "role": None,
            "personality": None, "relationships": None, "color_basis": "symbolic",
            "color_reason": "근거", "color_confidence": 0.9, "hue": hue}


class FakeLLM:
    """Stands in for `llm.ask`, answering by which schema was asked for."""

    def __init__(self, **answers):
        self.answers = answers
        self.asked: list[str] = []

    def __call__(self, system, prompt, schema):
        key = next(iter(schema["properties"]))  # title | characters | speakers
        self.asked.append(key)
        answer = self.answers[key]
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def fake_llm(monkeypatch):
    def install(**answers):
        fake = FakeLLM(**answers)
        monkeypatch.setattr(pipeline.llm, "ask", fake)
        monkeypatch.setattr(pipeline.llm, "configured", lambda: True)
        monkeypatch.setattr(pipeline, "work_in_title", lambda title: None)
        return fake
    return install


# --- colour model --------------------------------------------------------------

def test_hue_to_hex_keeps_the_hue_and_the_lightness():
    for hue in (0, 90, 200, 300):
        L, C, h = _oklch(hue_to_hex(hue))
        assert abs(L - pipeline.LIGHTNESS) < 0.01
        assert hue_distance(h, hue) < 2
        assert C > 0.1


def test_hex_hue_ignores_greys():
    assert hex_hue("#808080") is None
    assert hex_hue("#1B2233") is None  # a navy suit
    assert hue_distance(hex_hue("#C0392B"), 29) < 5
    assert hex_hue("not a colour") is None


# --- hue assignment ------------------------------------------------------------

def test_assign_hues_spreads_evenly_without_preferences():
    hues = assign_hues(["SPEAKER_01", "SPEAKER_00", "SPEAKER_02"])
    assert hues == {"SPEAKER_00": 0.0, "SPEAKER_01": 120.0, "SPEAKER_02": 240.0}


def test_assign_hues_honours_preferences_in_order_and_keeps_the_gap():
    hues = assign_hues(["A", "B", "C"], {"A": 30.0, "B": 40.0})
    assert hues["A"] == 30.0                               # first in order gets its wish
    assert hue_distance(hues["B"], 30.0) == MIN_HUE_GAP    # pushed flush against A
    assert all(hue_distance(hues[x], hues[y]) >= MIN_HUE_GAP for x, y in [("A", "C"), ("B", "C")])


def test_assign_hues_places_everyone_when_the_circle_is_crowded():
    labels = [f"S{i}" for i in range(12)]
    hues = assign_hues(labels, {label: 0.0 for label in labels})
    assert len(set(round(h, 6) for h in hues.values())) == 12


# --- lookup --------------------------------------------------------------------

def test_lookup_characters_adds_a_hue_per_character(fake_llm, monkeypatch):
    monkeypatch.setattr(pipeline, "retrieve", lambda title, hint=None: f"<document>{title}</document>")
    fake = fake_llm(
        title={"title": "기생충"},
        characters={"characters": [
            {**_character("기택", None), "color": "#C0392B"},
            {**_character("충숙", None), "color": "#222222"},
        ]},
    )
    cast = lookup_characters("[4K] 기생충 명장면 #shorts")
    assert fake.asked == ["title", "characters"]
    assert hue_distance(cast[0]["hue"], 29) < 5
    assert cast[1]["hue"] is None  # grey: no preference


def test_lookup_characters_skips_the_title_call_when_the_wiki_names_the_work(fake_llm, monkeypatch):
    monkeypatch.setattr(pipeline, "retrieve", lambda title, hint=None: f"<document>{title}</document>")
    fake = fake_llm(characters={"characters": [_character("기택", None)]})
    monkeypatch.setattr(pipeline, "work_in_title", lambda title: "기생충")
    assert lookup_characters("기생충 – 명장면 (1/5)")[0]["name"] == "기택"
    assert fake.asked == ["characters"]


class FakeCastCache:
    def __init__(self, casts=None, broken=False):
        self.casts = dict(casts or {})
        self.broken = broken

    def get_cast(self, work):
        if self.broken:
            raise ConnectionError("down")
        return self.casts.get(work)

    def put_cast(self, work, characters):
        if self.broken:
            raise ConnectionError("down")
        self.casts[work] = characters


def test_lookup_characters_reuses_a_cached_cast(fake_llm, monkeypatch):
    monkeypatch.setattr(pipeline, "retrieve", lambda title, hint=None: pytest.fail("searched"))
    fake = fake_llm(title={"title": "기생충"})
    cache = FakeCastCache({"기생충": [{**_character("기택", None), "color": "#C0392B"}]})
    cast = lookup_characters("기생충 명장면", cache)
    assert fake.asked == ["title"]
    assert cast[0]["name"] == "기택" and hue_distance(cast[0]["hue"], 29) < 5


def test_lookup_characters_stores_a_new_cast(fake_llm, monkeypatch):
    monkeypatch.setattr(pipeline, "retrieve", lambda title, hint=None: "<document/>")
    fake_llm(title={"title": "기생충"}, characters={"characters": [{**_character("기택", None), "color": "#C0392B"}]})
    cache = FakeCastCache()
    lookup_characters("기생충 명장면", cache)
    assert [c["name"] for c in cache.casts["기생충"]] == ["기택"]


def test_lookup_characters_does_not_store_an_empty_cast(fake_llm, monkeypatch):
    monkeypatch.setattr(pipeline, "retrieve", lambda title, hint=None: "<document/>")
    fake_llm(title={"title": "기생충"}, characters={"characters": []})
    cache = FakeCastCache()
    lookup_characters("기생충 명장면", cache)
    assert cache.casts == {}


def test_lookup_characters_works_without_a_reachable_cache(fake_llm, monkeypatch):
    monkeypatch.setattr(pipeline, "retrieve", lambda title, hint=None: "<document/>")
    fake_llm(title={"title": "기생충"}, characters={"characters": [_character("기택", None)]})
    assert lookup_characters("기생충 명장면", FakeCastCache(broken=True))[0]["name"] == "기택"


def test_lookup_characters_needs_a_title_and_a_key(monkeypatch):
    monkeypatch.setattr(pipeline.llm, "configured", lambda: False)
    assert lookup_characters("기생충") is None
    monkeypatch.setattr(pipeline.llm, "configured", lambda: True)
    assert lookup_characters(None) is None


def test_lookup_characters_stops_when_the_work_is_unknown(fake_llm):
    fake = fake_llm(title={"title": None})
    assert lookup_characters("브이로그") is None
    assert fake.asked == ["title"]


def test_lookup_characters_swallows_failures(fake_llm):
    fake_llm(title=RuntimeError("503"))
    assert lookup_characters("기생충") is None


# --- speaker → character -------------------------------------------------------

def test_anchors_count_who_named_whom_and_who_answered():
    turns = _turns(_turns_transcript(("SPEAKER_00", "기택아 밥 먹었니"), ("SPEAKER_01", "네 먹었어요")))
    text = _anchors(turns, [_character("기택", 30.0)])
    assert "SPEAKER_00 이(가) '기택' 을(를) 1번 부름" in text
    assert "직후 SPEAKER_01 이(가) 1번 대답함" in text


def test_matched_speakers_take_their_characters_hue(fake_llm):
    transcript = _turns_transcript(
        ("SPEAKER_00", "기택아 밥 먹었니 오늘"), ("SPEAKER_01", "네 어머니 먹었어요"),
        ("SPEAKER_02", "저도 먹었어요 방금"),
    )
    fake_llm(speakers={"speakers": [
        {"label": "SPEAKER_00", "character": "충숙", "confidence": 0.9, "reasoning": "호명"},
        {"label": "SPEAKER_01", "character": "기택", "confidence": 0.9, "reasoning": "응답"},
        {"label": "SPEAKER_02", "character": "기우", "confidence": 0.5, "reasoning": "약함"},
    ]})
    cast = [_character("기택", 30.0), _character("충숙", 250.0), _character("기우", 150.0)]
    profiles = assign_speaker_colors(transcript, cast)

    assert profiles["SPEAKER_00"]["name"] == "충숙"
    assert profiles["SPEAKER_01"]["name"] == "기택"
    assert hue_distance(_oklch(profiles["SPEAKER_01"]["color"])[2], 30.0) < 3
    assert hue_distance(_oklch(profiles["SPEAKER_00"]["color"])[2], 250.0) < 3
    # Below MIN_CONFIDENCE: no name, and muted so it reads as unidentified.
    assert profiles["SPEAKER_02"]["name"] is None
    _, chroma, hue = _oklch(profiles["SPEAKER_02"]["color"])
    assert chroma < pipeline._max_chroma(pipeline.LIGHTNESS, round(hue)) / 2


def test_speakers_named_by_the_review_need_no_inference(fake_llm):
    transcript = _turns_transcript(("SPEAKER_00", "기택아 밥 먹었니"), ("SPEAKER_02", "네 먹었어요"))
    fake = fake_llm()
    cast = [_character("기택", 30.0, aliases=["기사님"]), _character("충숙", 250.0)]

    profiles = assign_speaker_colors(transcript, cast, {"SPEAKER_00": "충숙", "SPEAKER_02": "손님1"})

    assert fake.asked == []
    assert profiles["SPEAKER_00"]["name"] == "충숙"
    assert hue_distance(_oklch(profiles["SPEAKER_00"]["color"])[2], 250.0) < 3
    # Not in the cast: the review's name is kept, the colour muted.
    assert profiles["SPEAKER_02"]["name"] == "손님1"
    _, chroma, hue = _oklch(profiles["SPEAKER_02"]["color"])
    assert chroma < pipeline._max_chroma(pipeline.LIGHTNESS, round(hue)) / 2


def test_review_names_are_kept_without_a_cast(fake_llm):
    transcript = _turns_transcript(("SPEAKER_00", "어디 가세요"), ("SPEAKER_01", "병원이요"))
    profiles = assign_speaker_colors(transcript, None, {"SPEAKER_00": "간호사1"})
    assert profiles["SPEAKER_00"]["name"] == "간호사1"
    assert profiles["SPEAKER_01"]["name"] is None


def test_failed_inference_falls_back_to_even_vivid_hues(fake_llm):
    transcript = _turns_transcript(("SPEAKER_00", "하나 둘 셋"), ("SPEAKER_01", "넷 다섯 여섯"))
    fake_llm(speakers=RuntimeError("quota"))
    profiles = assign_speaker_colors(transcript, [_character("기택", 30.0)])
    assert profiles == assign_speaker_colors(transcript)
    assert all(p["name"] is None for p in profiles.values())


def test_the_review_starts_on_the_first_pass_while_the_rest_decode(monkeypatch, tmp_path, stt):
    asked = threading.Event()
    seen = {}

    def decode(*_, on_first=None, **__):
        on_first("first", "ko")
        assert asked.wait(timeout=5), "the review waited for every pass"
        return ["first", "second"], "ko"

    def ask(results, characters, media_path, uploaded, words):
        asked.set()
        seen.update(asked=results, words=words, media_path=media_path, uploaded=uploaded)
        return "answer"

    def apply(answer, results, language):
        seen["applied"] = (answer, results)
        return Review(_transcript(), {})

    monkeypatch.setattr(pipeline, "decode", decode)
    monkeypatch.setattr(pipeline, "ask_review", ask)
    monkeypatch.setattr(pipeline, "apply_review", apply)

    pipeline.run("a.wav", str(tmp_path / "a.ass"), media_path="a.mp4")

    assert seen == {"asked": ["first"], "words": False, "media_path": "a.mp4", "uploaded": "uploaded a.mp4",
                    "applied": ("answer", ["first", "second"])}


def test_the_first_pass_is_labelled_by_voice_before_the_review_sees_it(monkeypatch, tmp_path, stt):
    order = []

    def decode(*_, on_first=None, diarize=True, **__):
        order.append(("server diarizes", diarize))
        on_first({"pass": 1}, "ko")
        return [{"pass": 1}, {"pass": 2}], "ko"

    monkeypatch.setattr(pipeline.voice, "available", lambda: True)
    monkeypatch.setattr(pipeline.voice, "diarize", lambda result, *_: order.append(("voice", result)))
    monkeypatch.setattr(pipeline, "decode", decode)
    monkeypatch.setattr(pipeline, "ask_review", lambda results, *_, **__: order.append(("review", results)))

    pipeline.run("a.wav", str(tmp_path / "a.ass"), media_path="a.mp4")

    assert order == [("server diarizes", False), ("voice", {"pass": 1}), ("review", [{"pass": 1}])]


def test_the_stt_only_transcript_skips_the_review_and_the_cast(monkeypatch, tmp_path, stt):
    reviewed = _transcript()
    for w in reviewed.words:
        w.speaker = "기택"
    monkeypatch.setattr(pipeline, "review_transcript", lambda *_: Review(reviewed, {"기택": "기택"}))
    monkeypatch.setattr(pipeline, "lookup_characters", lambda title, cache=None: [{"name": "기택"}])
    got = []

    final = pipeline.run("a.wav", None, title="기생충", on_stt=got.append)

    assert {w.speaker for w in final.words} == {"기택"}
    assert [w.speaker for w in got[0].words] == [w.speaker for w in _transcript().words]


def test_without_a_review_the_stt_only_transcript_is_a_copy(monkeypatch, tmp_path, stt):
    got = []

    final = pipeline.run("a.wav", None, on_stt=got.append)

    assert got[0] is not final
    assert got[0].speaker_profiles == {} and [w.text for w in got[0].words] == [w.text for w in final.words]


def test_voices_name_the_speakers_by_pitch(monkeypatch, tmp_path, stt):
    monkeypatch.setattr(pipeline.pitch, "speaker_pitches",
                        lambda *_: {"SPEAKER_00": 120.0, "SPEAKER_01": 230.0})

    profiles = pipeline.run("a.wav", None).speaker_profiles

    assert profiles["SPEAKER_00"]["gender"] == "male" and profiles["SPEAKER_00"]["pitch_hz"] == 120
    assert profiles["SPEAKER_01"]["gender"] == "female"

