import pytest

from hearing_to_seeing.converter.ass import (
    MAX_DURATION,
    MAX_GAP,
    MAX_WIDTH,
    ROW_WIDTH,
    Effects,
    _merge_unterminated_lines,
    _row_break_index,
    generate_ass,
    generate_plain_ass,
    split_into_lines,
    subtitle_events,
)
from hearing_to_seeing.design.layout import FONT_NAME
from hearing_to_seeing.design.speaker import HIGHLIGHT_COLOUR
from hearing_to_seeing.design.volume import QUIET_ALPHA, loud_scale, whisper_scale
from hearing_to_seeing.schema import Transcript, WordEntry


def _word(text, start, end, speaker="SPEAKER_00", volume=0.5):
    return WordEntry(text=text, start=start, end=end, speaker=speaker, volume=volume)


# Volume effects are relative to the speaker (volume.relative_volumes), and a
# speaker with too few words has no baseline, so every word stays normal. These
# ordinary words, said well after the line under test, give SPEAKER_00 one.
_BASELINE_START = 10.0
_BASELINE = [_word("음" if i < 11 else "음.", _BASELINE_START + 0.3 * i, _BASELINE_START + 0.3 * i + 0.2)
             for i in range(12)]


def _first_line(lines):
    """The Dialogue events of the line under test (before the baseline words)."""
    return [line for line in lines if not line.split(",")[1].startswith("0:00:1")]


def testsplit_into_lines_keeps_short_line_together():
    words = [_word("hi", 0.0, 0.3), _word("there", 0.3, 0.6)]
    assert split_into_lines(words) == [words]


def testsplit_into_lines_breaks_on_speaker_change():
    words = [
        _word("a", 0.0, 0.3, speaker="SPEAKER_00"),
        _word("b", 0.3, 0.6, speaker="SPEAKER_01"),
    ]
    lines = split_into_lines(words)
    assert lines == [[words[0]], [words[1]]]


def testsplit_into_lines_breaks_on_long_silence():
    words = [_word("a", 0.0, 0.3), _word("b", 0.3 + MAX_GAP + 0.1, 1.0)]
    lines = split_into_lines(words)
    assert lines == [[words[0]], [words[1]]]


def testsplit_into_lines_breaks_when_width_exceeds_max():
    words = [_word("a" * 50, 0.0, 1.0), _word("b" * 50, 1.0, 2.0)]
    lines = split_into_lines(words)
    assert lines == [[words[0]], [words[1]]]


def testsplit_into_lines_breaks_on_long_duration():
    words = [_word("a", 0.0, 1.0), _word("b", 1.0, MAX_DURATION + 1.0)]
    lines = split_into_lines(words)
    assert lines == [[words[0]], [words[1]]]


def testsplit_into_lines_breaks_after_terminator_regardless_of_line_length():
    words = [_word("a.", 0.0, 0.3), _word("next", 0.3, 0.6)]
    lines = split_into_lines(words)
    assert lines == [[words[0]], [words[1]]]


def test_merge_unterminated_lines_reattaches_fragment_that_stays_within_limits():
    # A line without a terminator only exists because some other rule (speaker
    # change, silence, width, duration) forced it apart from what follows. This
    # exercises the merge in isolation, since split_into_lines can only ever
    # produce such a fragment when one of those limits was actually crossed --
    # here the two lines are constructed directly to check the merge condition
    # on its own, independent of how the split happened.
    a = [_word("a", 0.0, 0.3)]
    b = [_word("b.", 0.3, 0.6)]
    assert _merge_unterminated_lines([a, b]) == [a + b]


def test_merge_unterminated_lines_keeps_lines_separate_when_prev_ends_a_sentence():
    a = [_word("a.", 0.0, 0.3)]
    b = [_word("b.", 0.3, 0.6)]
    assert _merge_unterminated_lines([a, b]) == [a, b]


def test_merge_unterminated_lines_keeps_lines_separate_when_next_has_no_terminator():
    a = [_word("a", 0.0, 0.3)]
    b = [_word("b", 0.3, 0.6)]
    assert _merge_unterminated_lines([a, b]) == [a, b]


def test_merge_unterminated_lines_respects_speaker_change():
    a = [_word("a", 0.0, 0.3, speaker="SPEAKER_00")]
    b = [_word("b.", 0.3, 0.6, speaker="SPEAKER_01")]
    assert _merge_unterminated_lines([a, b]) == [a, b]


def test_merge_unterminated_lines_respects_max_gap():
    a = [_word("a", 0.0, 0.3)]
    b = [_word("b.", 0.3 + MAX_GAP + 0.1, 1.0)]
    assert _merge_unterminated_lines([a, b]) == [a, b]


def test_merge_unterminated_lines_respects_max_width():
    a = [_word("a" * 50, 0.0, 0.3)]
    b = [_word("b" * 50 + ".", 0.3, 0.6)]
    assert _merge_unterminated_lines([a, b]) == [a, b]


def test_merge_unterminated_lines_respects_max_duration():
    a = [_word("a", 0.0, 0.3)]
    b = [_word("b.", 0.3, MAX_DURATION + 1.0)]
    assert _merge_unterminated_lines([a, b]) == [a, b]


def testsplit_into_lines_does_not_split_a_sentence_that_never_breaks():
    # No speaker change, no silence, fits the width/duration budget, and no
    # terminator until the very end -- one group, nothing for the merge pass
    # to do.
    words = [_word("a", 0.0, 0.3), _word("b.", 0.3, 0.6)]
    assert split_into_lines(words) == [words]


def test_row_break_index_none_when_line_fits_one_row():
    words = [_word("hi", 0.0, 0.3), _word("there", 0.3, 0.6)]
    assert _row_break_index(words) is None


def test_row_break_index_picks_most_balanced_split():
    words = [_word("a" * 15, i, i + 1) for i in range(4)]
    assert sum(len(w.text) for w in words) + len(words) - 1 > ROW_WIDTH
    assert _row_break_index(words) == 2


def _dialogues(ass: str) -> list[str]:
    return [line for line in ass.splitlines() if line.startswith("Dialogue:")]


def test_plain_ass_matches_kinetic_timing_without_effects():
    transcript = Transcript(words=[
        _word("hello", 0.0, 0.4, speaker="SPEAKER_00"),
        _word("world", 0.4, 0.8, speaker="SPEAKER_00"),
        _word("bye", 1.0, 1.3, speaker="SPEAKER_01"),
    ])
    kinetic = [line for line in _dialogues(generate_ass(transcript)) if ",Box," in line]
    plain = _dialogues(generate_plain_ass(transcript))

    assert len(plain) == len(kinetic) == 2
    for k, p in zip(kinetic, plain):
        k_fields, p_fields = k.split(",", 9), p.split(",", 9)
        assert k_fields[:3] + k_fields[4:9] == p_fields[:3] + p_fields[4:9]  # all but the style
    assert plain[0].endswith(",(인물 1) hello world")
    assert plain[1].endswith(",(인물 2) bye")
    assert "{" not in "".join(plain)


def test_generate_ass_draws_box_fill_and_pop_layers():
    transcript = Transcript(words=[
        _word("크게", 0.0, 0.4, volume=1.0),
        _word("작게", 0.4, 0.8, volume=0.0),
        _word("보통.", 0.8, 1.2, volume=0.5),
        *_BASELINE,
    ])
    lines = _first_line(_dialogues(generate_ass(transcript)))
    styles = [line.split(",")[3] for line in lines]
    assert styles[:2] == ["Box", "Fill"]
    pops = [line for line in lines if ",Pop," in line]
    assert pops[0].startswith("Dialogue: 2,") and f"\\fscx{loud_scale(1.0)}" in pops[0]  # loud
    assert f"\\fscx{whisper_scale(0.0)}" in pops[1]                                       # whisper
    assert len(pops) == 1 + 2 + 2 * len("보통")  # loud: 1, whisper: shrink + return, wave: 2 per character


def test_generate_ass_uses_colours_from_speaker_profiles():
    transcript = Transcript(
        words=[_word("hi.", 0.0, 0.4)],
        speaker_profiles={"SPEAKER_00": {"color": "#563412"}},
    )
    pops = [line for line in _dialogues(generate_ass(transcript)) if ",Pop," in line]
    assert pops and all("\\c&H00123456" in line for line in pops[1::2])  # every fall event


def test_generate_ass_draws_every_style_in_the_bundled_font():
    header = generate_ass(Transcript(words=[_word("hi.", 0.0, 0.4)])).split("[Events]")[0]
    styles = [line for line in header.splitlines() if line.startswith("Style:")]
    assert [line.split(",")[0] for line in styles] == [
        "Style: Default", "Style: Box", "Style: Fill", "Style: Pop", "Style: Sound",
    ]
    assert all(line.split(",")[1] == FONT_NAME for line in styles)


def test_whispered_word_keeps_its_full_width_and_shrinks_then_returns():
    transcript = Transcript(words=[
        _word("작게", 0.0, 0.4, volume=0.0), _word("말해.", 0.4, 0.8), *_BASELINE,
    ])
    lines = _first_line(_dialogues(generate_ass(transcript)))
    box, fill = lines[0], lines[1]
    assert box.endswith(",(인물 1) 작게{\\fscx92} {\\fscx100}말해")  # no narrowing: the box keeps its size
    assert "\\t(0,1,\\alpha&HFF&)}작게" in fill               # white until said, then handed over
    shrink, restore = [line for line in lines if ",Pop," in line][:2]  # the whisper's two events
    scale = whisper_scale(0.0)
    assert f"\\t(0,80,\\fscx{scale}\\fscy{scale})" in shrink
    assert f"\\fscx{scale}\\fscy{scale}\\t(0,80,\\fscx100\\fscy100)" in restore
    assert f"\\alpha&H{QUIET_ALPHA:02X}&" not in shrink + restore  # it shrinks without dimming
    assert shrink.split(",")[2] == restore.split(",")[1]       # the return picks up where the shrink ends


def test_subtitle_events_drop_the_full_stop_but_still_break_on_it():
    words = [
        _word("바뀌었습니다.", 0.0, 0.5),
        _word("정말요?", 0.6, 1.0),
        _word("글쎄...", 1.1, 1.5),
        _word("3.5배.", 1.6, 2.0),
    ]
    texts = [[w.text for w in g] for g, *_ in subtitle_events(Transcript(words=words))]
    assert texts == [["바뀌었습니다"], ["정말요?"], ["글쎄..."], ["3.5배"]]
    assert words[0].text == "바뀌었습니다."  # the transcript itself is untouched


def test_generate_ass_draws_no_full_stop():
    ass = generate_ass(Transcript(words=[_word("바뀌었습니다.", 0.0, 0.5)]))
    assert "바뀌었습니다." not in ass
    assert "바뀌었습니다" in ass


def _effects_line(effects):
    transcript = Transcript(
        words=[
            _word("크게", 0.0, 0.4, volume=1.0),
            _word("작게", 0.4, 0.8, volume=0.0),
            _word("보통.", 0.8, 1.2, volume=0.5),
            *_BASELINE,
        ],
        speaker_profiles={"SPEAKER_00": {"color": "#563412"}},
    )
    return _first_line(_dialogues(generate_ass(transcript, effects)))


def test_effects_from_off_turns_the_named_effects_off():
    assert Effects.from_off("") == Effects()
    assert Effects.from_off("wave, color") == Effects(wave=False, color=False)
    with pytest.raises(ValueError, match="unknown effects"):
        Effects.from_off("sparkle")


def test_sound_captions_are_drawn_at_the_top_unless_turned_off():
    transcript = Transcript(words=[_word("안녕.", 0.0, 0.5)])
    sounds = [{"start": 1.0, "end": 3.5, "text": "[음악{\\b1}]"}]
    kinetic = generate_ass(transcript, sounds=sounds)
    plain = generate_plain_ass(transcript, sounds=sounds)
    assert "Dialogue: 3,0:00:01.00,0:00:03.50,Sound,,0,0,0,,[음악b1]" in kinetic
    assert "Dialogue: 0,0:00:01.00,0:00:03.50,Sound,,0,0,0,,[음악b1]" in plain
    for content in (kinetic, plain):
        style = next(line for line in content.splitlines() if line.startswith("Style: Sound,"))
        assert style.split(",")[18] == "8"  # top centre
    assert "Sound,," not in generate_ass(transcript, Effects(sounds=False), sounds)


def test_turning_motion_off_draws_those_words_still():
    lines = _effects_line(Effects(wave=False, volume=False))
    pops = [line for line in lines if ",Pop," in line]
    assert len(pops) == 3                       # one still event per word
    text = "".join(lines)
    assert "\\move" not in text and "\\t(" not in "".join(pops)  # no motion, no growing or shrinking
    assert f"\\alpha&H{QUIET_ALPHA:02X}&" not in text  # whispers are not dimmed either
    assert all("\\pos(" in pop and "\\kf" in pop for pop in pops)  # still wiped in


def test_wave_and_volume_turn_off_on_their_own():
    no_wave = _effects_line(Effects(wave=False))
    assert len([line for line in no_wave if ",Pop," in line]) == 1 + 2 + 1  # the waved word is still
    no_volume = "".join(_effects_line(Effects(volume=False)))
    assert f"\\fscx{loud_scale(1.0)}" not in no_volume and f"\\fscx{whisper_scale(0.0)}" not in no_volume
    assert "\\move" in no_volume  # the normal word still waves


def test_a_still_word_leaves_the_fill_layer_when_its_event_starts():
    lines = _effects_line(Effects(wave=False))
    fill = lines[1]
    assert "\\t(800,801,\\alpha&HFF&)}보통" in fill  # handed over whole, at 0.8 s
    still = [line for line in lines if ",Pop," in line][-1]
    assert still.split(",")[1] == "0:00:00.80"


def test_colour_off_draws_every_speaker_in_one_highlight():
    pops = [line for line in _effects_line(Effects(color=False)) if ",Pop," in line]
    assert "\\c&H00123456" not in "".join(pops)
    assert all(f"\\c{HIGHLIGHT_COLOUR}" in pop for pop in pops[:3])  # loud, whisper x2


def test_fill_off_shows_the_colour_at_once():
    text = "".join(_effects_line(Effects(fill=False)))
    assert "\\kf" not in text and "\\k" not in text.replace("\\kf", "")
    assert "\\c&H00123456" in text


def test_fill_off_draws_the_line_in_its_colour_from_the_start():
    lines = _effects_line(Effects(fill=False))
    text = "".join(lines)
    assert "\\c&H00FFFFFF&" not in text  # no word is ever white, so none changes colour
    assert "\\c&H00123456" in lines[1]   # the Fill layer, before any word is said


def test_colour_and_fill_off_keep_words_white():
    pops = [line for line in _effects_line(Effects(color=False, fill=False)) if ",Pop," in line]
    assert HIGHLIGHT_COLOUR not in "".join(pops)


def _talk():
    return Transcript(
        words=[
            _word("hi.", 0.0, 0.4, speaker="SPEAKER_01"),
            _word("again.", 0.5, 0.9, speaker="SPEAKER_01"),
            _word("bye.", 1.0, 1.3, speaker="SPEAKER_00"),
        ],
        speaker_profiles={"SPEAKER_01": {"color": "#563412", "name": "민수"}},
    )


def test_the_name_opens_the_line_only_where_the_speaker_changes():
    boxes = [line for line in _dialogues(generate_ass(_talk())) if ",Box," in line]
    assert [b.split(",", 9)[9] for b in boxes] == ["(민수) hi", "again", "(인물 1) bye"]


def test_the_name_is_in_every_layer_so_the_words_stay_put():
    lines = _dialogues(generate_ass(_talk()))
    first = [line for line in lines if line.split(",")[1] == "0:00:00.00"]
    fill = next(line for line in first if ",Fill," in line)
    assert "{\\fs64\\c&H00123456}(민수) " in fill  # drawn in the speaker's colour
    pops = [line for line in first if ",Pop," in line]
    assert pops and all("\\alpha&HFF&}(민수) " in pop for pop in pops)  # invisible, taking up its room


def test_names_can_be_turned_off():
    for ass in (generate_ass(_talk(), Effects(names=False)), generate_plain_ass(_talk(), effects=Effects(names=False))):
        assert "(민수)" not in ass and "(인물 1)" not in ass


def test_the_name_counts_towards_the_line_width():
    long_name = "가" * 20  # 40 cells, leaving 44 of MAX_WIDTH for the words
    words = [_word("a" * 30, 0.0, 0.4), _word("b" * 30 + ".", 0.4, 0.8)]
    assert len(split_into_lines(words)) == 1
    assert len(split_into_lines(words, {"SPEAKER_00": len(long_name) * 2 + 3})) == 2
