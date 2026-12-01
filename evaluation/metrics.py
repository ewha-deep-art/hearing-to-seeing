"""Every quantitative metric: text, speaker, turn, timing, breakdowns by video
feature, and pooled CER for a benchmark. Definitions: README.md.

Pure functions over transcript dicts ({"words": [{text, start, end, speaker}]})
and result rows; reading files and choosing what to score is run.py's job.
"""

import re
import statistics
import warnings
from collections import Counter
from datetime import datetime

import jiwer
from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import JaccardErrorRate
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.metrics.cluster import contingency_matrix

from data import duration_bin

NORMALIZE = jiwer.Compose([jiwer.RemovePunctuation(), jiwer.RemoveMultipleSpaces(), jiwer.Strip()])
TO_WORDS = jiwer.Compose([NORMALIZE, jiwer.ReduceToListOfListOfWords()])
TO_CHARS = jiwer.Compose([NORMALIZE, jiwer.ReduceToListOfListOfChars()])
TO_CHARS_NOSPACE = jiwer.Compose([NORMALIZE, jiwer.RemoveWhiteSpace(replace_by_space=False),
                                  jiwer.ReduceToListOfListOfChars()])
UNMAPPED = "<unmapped>"
UNK = re.compile(r"\[unk\]")  # KsponSpeech's leftover tag
SUSPECT_WER = 0.04  # below this the gold may have been left as our output

NGRAM = 5
COLLAR = 0.25  # JER: boundary errors this close (s) are ignored
MERGE_GAP = 0.5  # JER: same-speaker words this close (s) are one turn

# JER scores the union of both transcripts' extents; pyannote warns about it every call.
warnings.filterwarnings("ignore", message="'uem' was approximated")


def words_of(data: dict) -> list[dict]:
    """Words whose text survives normalization, in time order."""
    words = [w for w in data["words"] if NORMALIZE(w["text"])]
    return sorted(words, key=lambda w: w["start"])


def joined(words: list[dict]) -> str:
    return " ".join(NORMALIZE(w["text"]) for w in words)


def token_field(words: list[dict], key: str) -> list:
    """`key` of each token jiwer sees (an entry may normalize to several tokens)."""
    return [w.get(key) for w in words for _ in NORMALIZE(w["text"]).split()]


# --- text -------------------------------------------------------------------

def ngram_dup(tokens: list[str], n: int) -> int:
    """Extra occurrences of every n-gram seen more than once."""
    grams = Counter(zip(*(tokens[i:] for i in range(n))))
    return sum(c - 1 for c in grams.values() if c > 1)


def text_metrics(ref: str, hyp: str) -> tuple[dict, jiwer.WordOutput]:
    out = jiwer.process_words(ref, hyp, reference_transform=TO_WORDS, hypothesis_transform=TO_WORDS)
    n = out.hits + out.substitutions + out.deletions
    metrics = {
        "ref_words": n,
        "hyp_words": out.hits + out.substitutions + out.insertions,
        "S": out.substitutions, "D": out.deletions, "I": out.insertions, "C": out.hits,
        "wer": round(out.wer, 4),
        "ier": round(out.insertions / n, 4) if n else 0.0,
        "cer": round(jiwer.cer(ref, hyp, reference_transform=TO_CHARS, hypothesis_transform=TO_CHARS), 4),
        "cer_nospace": round(jiwer.cer(ref, hyp, reference_transform=TO_CHARS_NOSPACE,
                                       hypothesis_transform=TO_CHARS_NOSPACE), 4),
        "ngram_dup": ngram_dup(TO_WORDS(hyp)[0], NGRAM),
    }
    return metrics, out


def start_errors(ref_words, hyp_words, out: jiwer.WordOutput) -> dict:
    """|start − gold start| over exactly matched words, seconds."""
    rs, hs = token_field(ref_words, "start"), token_field(hyp_words, "start")
    errs = [abs(rs[c.ref_start_idx + k] - hs[c.hyp_start_idx + k])
            for c in out.alignments[0] if c.type == "equal" for k in range(c.ref_end_idx - c.ref_start_idx)]
    return {"start_med": round(statistics.median(errs), 3) if errs else None,
            "start_p90": round(statistics.quantiles(errs, n=10)[-1], 3) if len(errs) > 1 else None}


# --- speaker ----------------------------------------------------------------

def aligned_speakers(ref_words, hyp_words, out: jiwer.WordOutput) -> list[tuple[str, str]]:
    """(gold speaker, hyp speaker) for every token pair jiwer aligned (hit or substitution)."""
    ref_spk, hyp_spk = token_field(ref_words, "speaker"), token_field(hyp_words, "speaker")
    return [(ref_spk[c.ref_start_idx + k], hyp_spk[c.hyp_start_idx + k])
            for c in out.alignments[0] if c.type in ("equal", "substitute")
            for k in range(c.ref_end_idx - c.ref_start_idx)]


def hungarian_mapping(ref_labels, hyp_labels) -> dict[str, str]:
    """hyp label → gold label maximizing agreeing words; leftovers stay unmapped."""
    ref_ids, hyp_ids = sorted(set(ref_labels)), sorted(set(hyp_labels))
    rows, cols = linear_sum_assignment(contingency_matrix(ref_labels, hyp_labels), maximize=True)
    return {hyp: UNMAPPED for hyp in hyp_ids} | {hyp_ids[c]: ref_ids[r] for r, c in zip(rows, cols)}


def to_annotation(words: list[dict]) -> Annotation:
    """Speaker turns: same-speaker words closer than MERGE_GAP become one span."""
    ann = Annotation()
    for w in words:
        if w["end"] > w["start"]:
            ann[Segment(w["start"], w["end"])] = w["speaker"]
    return ann.support(collar=MERGE_GAP)


def speaker_metrics(ref_words, hyp_words, out: jiwer.WordOutput) -> dict:
    pairs = aligned_speakers(ref_words, hyp_words, out)
    ref_labels = [r for r, _ in pairs]
    hyp_labels = [h for _, h in pairs]
    mapping = hungarian_mapping(ref_labels, hyp_labels)
    mapped = [mapping[h] for h in hyp_labels]
    gold_speakers = sorted(set(ref_labels))

    p, r, f, support = precision_recall_fscore_support(
        ref_labels, mapped, labels=gold_speakers, zero_division=0)
    macro_p, macro_r, macro_f, _ = precision_recall_fscore_support(
        ref_labels, mapped, labels=gold_speakers, average="macro", zero_division=0)
    jer = JaccardErrorRate(collar=COLLAR)(to_annotation(ref_words), to_annotation(hyp_words))

    return {
        "aligned_words": len(pairs),
        "gold_speakers": len(gold_speakers),
        "hyp_speakers": len({w["speaker"] for w in hyp_words}),
        "mapping_hyp_to_gold": mapping,
        "accuracy": round(accuracy_score(ref_labels, mapped), 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f, 4),
        "per_speaker": {spk: {"precision": round(p[i], 4), "recall": round(r[i], 4),
                              "f1": round(f[i], 4), "support": int(support[i])}
                        for i, spk in enumerate(gold_speakers)},
        "jer": round(jer, 4),
    }


def turn_marks(hyp_words) -> list[bool]:
    """Per token: does a new speaker turn start here? YouTube marks changes
    (`turn_change`) without saying who; ours changes where the label does."""
    if any(w.get("turn_change") for w in hyp_words):
        marks = []
        for w in hyp_words:
            marks += [bool(w.get("turn_change"))] + [False] * (len(NORMALIZE(w["text"]).split()) - 1)
        return marks
    spk = token_field(hyp_words, "speaker")
    return [i > 0 and spk[i] != spk[i - 1] for i in range(len(spk))]


def turn_scores(ref_words, hyp_words, out: jiwer.WordOutput) -> dict:
    """Speaker-change P/R/F1 on aligned (equal/substitute) tokens: a gold change
    is a token whose speaker differs from the previous aligned gold token's; a
    hyp change is a turn start anywhere since the previous aligned hyp token."""
    ref_spk = token_field(ref_words, "speaker")
    marks = turn_marks(hyp_words)
    tp = fp = fn = 0
    prev_r = prev_h = None
    for chunk in out.alignments[0]:
        if chunk.type not in ("equal", "substitute"):
            continue
        for k in range(chunk.ref_end_idx - chunk.ref_start_idx):
            r, h = chunk.ref_start_idx + k, chunk.hyp_start_idx + k
            if prev_r is not None:
                gold = ref_spk[r] != ref_spk[prev_r]
                hyp = any(marks[prev_h + 1:h + 1])
                tp += gold and hyp
                fp += hyp and not gold
                fn += gold and not hyp
            prev_r, prev_h = r, h
    p = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * rec / (p + rec) if p + rec else 0.0
    return {"turn_p": round(p, 4), "turn_r": round(rec, 4), "turn_f1": round(f, 4), "gold_turns": tp + fn}


# --- one system on one clip -------------------------------------------------

def score(gold: dict, hyp: dict, with_speaker: bool) -> dict:
    """text (+ start timing), turn (when the hyp has speakers or turn marks)
    and, `with_speaker`, speaker metrics of `hyp` against `gold`."""
    ref_words, hyp_words = words_of(gold), words_of(hyp)
    text, out = text_metrics(joined(ref_words), joined(hyp_words))
    result = {"text": text | start_errors(ref_words, hyp_words, out)}
    if with_speaker or any(w.get("turn_change") for w in hyp_words):
        result["turn"] = turn_scores(ref_words, hyp_words, out)
    if with_speaker:
        result["speaker"] = speaker_metrics(ref_words, hyp_words, out)
    return result


def caption_style(data: dict) -> str:
    """"new" (punctuated YouTube captions, usually with turn marks) or "old"."""
    words = data["words"]
    punct = sum(bool(re.search(r"[.,?!]$", w["text"])) for w in words) / max(len(words), 1)
    return "new" if punct > 0.05 else "old"


# --- across clips -----------------------------------------------------------

def mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return float(statistics.mean(values)) if values else None


def get(row: dict, path: str):
    """row["ours"]["text"]["wer"] for "ours.text.wer"; None where missing."""
    for key in path.split("."):
        row = row.get(key) if isinstance(row, dict) else None
    return row


# (label, path in a clip row) of the metrics broken down by feature
FEATURE_METRICS = [("WER", "ours.text.wer"), ("CER", "ours.text.cer"), ("화자 Acc", "ours.speaker.accuracy"),
                   ("화자 F1", "ours.speaker.macro_f1"), ("JER", "ours.speaker.jer")]
# Numeric features: correlated with each metric and cut into terciles.
NUMERIC = ["duration", "speakers", "major_speakers", "minor_word_share", "speech_ratio", "chars_per_sec",
           "turns_per_min", "overlap_share", "whisper_share", "loud_share", "character_confidence"]
CATEGORICAL = [("장르", "genre"), ("세부 장르", "subgenre"), ("형식", "format"), ("분위기", "tone")]


def _grouped(rows: list[dict], key) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)
    return [{"group": g, "n": len(members)} | {label: mean(get(m, path) for m in members)
                                               for label, path in FEATURE_METRICS}
            for g, members in sorted(groups.items())]


def _tercile_key(f: str, lo: float, hi: float):
    def key(r):
        v = r["features"][f]
        return f"하 (<{lo:g})" if v < lo else f"상 (≥{hi:g})" if v >= hi else f"중 ({lo:g}–{hi:g})"
    return key


def _terciles(rows: list[dict], name: str) -> tuple[float, float] | None:
    """The tercile cuts of feature `name`; None when they would say nothing."""
    values = sorted(r["features"][name] for r in rows if r["features"][name] is not None)
    if len(set(values)) < 3:
        return None
    lo, hi = values[len(values) // 3], values[2 * len(values) // 3]
    return None if lo == hi else (lo, hi)  # mostly one value


def by_feature(rows: list[dict]) -> dict:
    """Clip rows ({"features": ..., "ours": ...}) → mean metrics per feature
    bin and Spearman ρ of every numeric feature with every metric."""
    f = lambda name: (lambda r: r["features"][name])  # noqa: E731
    groups = [(name, _grouped(rows, lambda r, k=key: r["features"][k] or "–")) for name, key in CATEGORICAL]
    groups.append(("길이", _grouped(rows, lambda r: duration_bin(f("duration")(r)))))
    # All speakers, cut where the major speakers are, so the two tables line up.
    major = _terciles(rows, "major_speakers")
    if major:
        groups.append(("화자 수 (전체)", _grouped(rows, _tercile_key("speakers", *major))))
    for name in NUMERIC:
        cuts = None if name in ("duration", "speakers") else _terciles(rows, name)
        if cuts:
            present = [r for r in rows if r["features"][name] is not None]
            groups.append((name, _grouped(present, _tercile_key(name, *cuts))))

    spearman = {}
    for name in NUMERIC:
        pts = [r for r in rows if r["features"][name] is not None]
        cells = {}
        for label, path in FEATURE_METRICS:
            if len(pts) < 4 or len({r["features"][name] for r in pts}) < 2:
                cells[label] = None
                continue
            rho, p = spearmanr([r["features"][name] for r in pts], [get(r, path) for r in pts])
            cells[label] = {"rho": float(rho), "p": float(p)}
        spearman[name] = cells
    return {"n": len(rows), "groups": [{"feature": n, "rows": g} for n, g in groups], "spearman": spearman}


STEPS = ("downloading", "preparing", "transcribing", "finishing")  # the worker's timings, in order


def _spread(values: list[float]) -> dict:
    v = sorted(values)
    return {"mean": statistics.fmean(v), "median": statistics.median(v), "p90": v[int(0.9 * (len(v) - 1))], "max": v[-1]}


def _rtf_fence(rows: list[dict]) -> float:
    """Tukey's upper fence (Q3 + 1.5 IQR) of total / video length."""
    v = sorted(r["rtf"] for r in rows)
    q1, q3 = v[int(0.25 * (len(v) - 1))], v[int(0.75 * (len(v) - 1))]
    return q3 + 1.5 * (q3 - q1)


def _scope(name: str, rows: list[dict]) -> dict:
    fence = _rtf_fence(rows)
    kept = [r for r in rows if r["rtf"] <= fence]
    out = []
    for label, rs in ((name, rows), (f"{name}, 이상치 제외", kept)):
        rho, p = spearmanr([r["duration"] for r in rs], [r["total"] for r in rs])
        tot, rtf = _spread([r["total"] for r in rs]), _spread([r["rtf"] for r in rs])
        out.append({"scope": label, "n": len(rs), "total_median": tot["median"], "total_mean": tot["mean"],
                    "rtf_median": rtf["median"], "rtf_mean": rtf["mean"], "rtf_p90": rtf["p90"],
                    "transcribing_share": sum(r["transcribing"] for r in rs) / sum(r["total"] for r in rs),
                    "rho": float(rho), "p": float(p)})
    out[1]["fence"] = fence
    out[1]["excluded"] = [r["id"] for r in rows if r["rtf"] > fence]
    return out


def processing_time(metas: list[dict], gold_ids: set[str] = frozenset()) -> dict:
    """Clip meta.json dicts (the worker's per-step `timings`) → seconds per step
    and in total, total / video length, means by length, genre and month,
    Spearman ρ of length with total, and the totals over every clip and the
    gold clips, each with and without the outliers (Tukey's fence on total / length)."""
    rows = []
    for meta in metas:
        t = meta.get("timings") or {}
        if not t or not meta.get("duration"):
            continue
        total = sum(t.get(s, 0.0) for s in STEPS)
        rows.append({"id": meta["id"], "title": meta["title"], "genre": meta.get("genre"), "gold": meta["id"] in gold_ids,
                     "month": datetime.fromtimestamp(meta["created_at"]).strftime("%Y-%m") if meta.get("created_at") else None,
                     "duration": meta["duration"], **{s: t.get(s, 0.0) for s in STEPS},
                     "total": total, "rtf": total / meta["duration"]})
    if not rows:
        return {"n": 0}

    def grouped(key) -> list[dict]:
        groups: dict[str, list[dict]] = {}
        for r in rows:
            groups.setdefault(key(r) or "–", []).append(r)
        return [{"group": g, "n": len(rs), "duration": mean(r["duration"] for r in rs),
                 "total": mean(r["total"] for r in rs), "rtf": mean(r["rtf"] for r in rs)}
                for g, rs in sorted(groups.items())]

    rho, p = spearmanr([r["duration"] for r in rows], [r["total"] for r in rows])
    return {"n": len(rows),
            "steps": {s: _spread([r[s] for r in rows]) for s in (*STEPS, "total", "duration", "rtf")},
            "groups": [{"feature": "길이", "rows": grouped(lambda r: duration_bin(r["duration"]))},
                       {"feature": "장르", "rows": grouped(lambda r: r["genre"])},
                       {"feature": "변환 월", "rows": grouped(lambda r: r["month"])}],
            "spearman": {"rho": float(rho), "p": float(p)},
            "scopes": _scope("전체", rows) + (_scope("gold", [r for r in rows if r["gold"]]) if gold_ids else []),
            "clips": rows}


KSPON_DUAL = re.compile(r"\(([^)]*)\)/\(([^)]*)\)")  # (spelling)/(pronunciation)
KSPON_NOISE = re.compile(r"[A-Z]/[.,?!]*")  # b/ breath, o/ overlap, l/ laugh, n/ noise, u/ unclear (upper-cased)
KSPON_STUCK_NOISE = re.compile(r"([.,?!])[A-Z]/$")  # "들어서.b/"
KSPON_FILLER = re.compile(r"(.+?)/([.,?!]*)")  # 어/, 그/ …: an interjection


def kspon_ref(raw: str) -> list[tuple[str, bool]]:
    """KsponSpeech `raw_transcription` → normalized reference tokens, each with
    whether it is a tagged interjection. Spelling over pronunciation, as in
    `orthographic_transcription`; noise tags and the + / * markers go."""
    tokens = []
    for t in KSPON_DUAL.sub(r"\1", raw).upper().split():  # orthographic_transcription capitalizes English
        t = KSPON_STUCK_NOISE.sub(r"\1", t)
        if KSPON_NOISE.fullmatch(t):
            continue
        filler = KSPON_FILLER.fullmatch(t)
        word = filler[1] + filler[2] if filler else t
        tokens += [(piece, bool(filler)) for piece in NORMALIZE(word.replace("+", "").replace("*", "")).split()]
    return tokens


def drop_fillers(raw: str, hyp: str) -> tuple[str, str]:
    """Reference and hypothesis without the interjections: the tagged ones in
    the reference, and the hypothesis words aligned (hit or substitution) to
    them, so an interjection we did transcribe does not become an insertion."""
    ref = kspon_ref(raw)
    hyp_words = NORMALIZE(hyp).split()
    dropped = set()
    if hyp_words and any(f for _, f in ref):
        out = jiwer.process_words(" ".join(t for t, _ in ref), " ".join(hyp_words))
        for c in out.alignments[0]:
            if c.type in ("equal", "substitute"):
                dropped |= {c.hyp_start_idx + k for k in range(c.ref_end_idx - c.ref_start_idx)
                            if ref[c.ref_start_idx + k][1]}
    return (" ".join(t for t, f in ref if not f),
            " ".join(w for i, w in enumerate(hyp_words) if i not in dropped))


def _char_errors(refs: list[str], hyps: list[str], transform) -> tuple[jiwer.CharacterOutput | None, int]:
    """jiwer's character alignment of the pairs with a reference, and the
    characters of hypotheses whose reference is empty (all insertions)."""
    pairs = [(r, h if h.strip() else " ") for r, h in zip(refs, hyps) if NORMALIZE(r)]
    extra = sum(len(transform(h)[0]) for r, h in zip(refs, hyps) if not NORMALIZE(r) and NORMALIZE(h))
    if not pairs:
        return None, extra
    out = jiwer.process_characters([r for r, _ in pairs], [h for _, h in pairs],
                                   reference_transform=transform, hypothesis_transform=transform)
    return out, extra


def _cer(out: jiwer.CharacterOutput, extra: int) -> float:
    return (out.substitutions + out.deletions + out.insertions + extra) / (out.hits + out.substitutions + out.deletions)


def pooled_cer(recs: list[dict], raw: dict[str, str] | None = None) -> dict:
    """CER pooled over sentences ({id, ref, hyp, error}): (S + D + I) / N, after
    dropping errored requests and `[unk]` in the reference. With `raw` (id →
    raw_transcription), also `cer_no_filler`: the same without interjections
    (drop_fillers)."""
    ok = [r for r in recs if not r.get("error")]
    refs = [UNK.sub("", r["ref"]) for r in ok]
    hyps = [r["hyp"] for r in ok]
    chars, extra = _char_errors(refs, hyps, TO_CHARS)
    nospace, extra_nospace = _char_errors(refs, hyps, TO_CHARS_NOSPACE)
    result = {
        "sentences": len(recs), "errors": len(recs) - len(ok), "empty_hyp": sum(not r["hyp"].strip() for r in ok),
        "cer": round(_cer(chars, extra), 4), "cer_nospace": round(_cer(nospace, extra_nospace), 4),
        "S": chars.substitutions, "D": chars.deletions, "I": chars.insertions + extra,
    }
    if raw:
        pairs = [drop_fillers(raw[r["id"]], r["hyp"]) for r in ok]
        clean, extra_clean = _char_errors([r for r, _ in pairs], [h for _, h in pairs], TO_CHARS)
        result |= {"cer_no_filler": round(_cer(clean, extra_clean), 4),
                   "filler_words": sum(f for r in ok for _, f in kspon_ref(raw[r["id"]]))}
    return result
