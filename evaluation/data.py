# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy>=2.0",
#     "python-dotenv>=1.0",
#     "supabase>=2.0",
# ]
# ///
"""Clips, gold and video features.

    uv run evaluation/data.py --refresh                 # export Supabase clips + features.csv
    uv run evaluation/data.py --sample 15               # ... + clips without gold to review
    uv run evaluation/data.py --add-gold edited.json=1032aae4390a

Clips: data/input/clips/<id>/{transcript.json, meta.json}, exported from the
Supabase `clips` table. Gold: data/input/golden/<clip id>.json, the same
transcript format with a `clip` header (id, youtube_id, title).
Hand-made tags: data/input/clips/tags.json (CATEGORIES), the only file there in git. README.md.
"""

import argparse
import contextlib
import csv
import io
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hearing_to_seeing.design.volume import classify_volume, relative_volumes  # noqa: E402
from hearing_to_seeing.schema import Transcript  # noqa: E402

CLIPS_DIR = ROOT / "data/input/clips"
GOLD_DIR = ROOT / "data/input/golden"
META_KEYS = ("id", "youtube_id", "title", "channel", "genre", "duration", "created_at", "timings")

ANIMATION = "애니메이션"
MINOR_WORDS = 10  # a speaker with fewer words than this is a bit part
REVIEWED = "영상 검토"  # speaker_profiles reason when the video review named the speaker
PUNCT = re.compile(r"[^\w\s]")

# Hand-made tags, id → {subgenre, topic, format, tone}. subgenre is the work's
# (every clip of a work gets the same one); topic, format and tone are the
# clip's. topic is free text; the others come from these lists.
CATEGORIES = {
    "subgenre": ("로맨스·멜로", "코미디", "액션·범죄", "스릴러·미스터리", "판타지", "직업물",
                 "가족·휴먼", "학원·청춘", "사극·시대극", "권력·재벌", "교양·정보",
                 "예능·리얼리티", "게임·스포츠"),
    # 연속 장면: one scene or episode played through; 여러 장면 모음: highlights or a
    # compilation; 진행·해설: a host, lecturer or narrator carries it
    "format": ("연속 장면", "여러 장면 모음", "진행·해설"),
    "tone": ("잔잔한 대화", "갈등·대립", "코믹·과장", "긴장·액션", "감정·울음", "흥분·환호"),
}
TAGS = ("subgenre", "topic", "format", "tone")
PIPELINE = ("reviewed", "character_confidence")  # features of the run, not of the video


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data, indent: int = 2):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=indent) + "\n", encoding="utf-8")


# --- clips and gold ---------------------------------------------------------

def export(clips_dir: Path = CLIPS_DIR) -> int:
    """Every ready clip in Supabase → <clips_dir>/<id>/. Returns how many."""
    from dotenv import load_dotenv
    from web.db import SupabaseStore

    load_dotenv(ROOT / ".env")
    store = SupabaseStore()
    n = 0
    for row in store.list(limit=10_000):
        transcript = store.get_transcript(row["id"])
        if not transcript:
            continue
        meta = {k: row.get(k) for k in META_KEYS} | {
            "status": "ready", "source_url": f"https://www.youtube.com/watch?v={row['youtube_id']}"}
        write_json(clips_dir / row["id"] / "transcript.json", transcript)
        write_json(clips_dir / row["id"] / "meta.json", meta)
        # The same run without Gemini (`pipeline.run`'s on_stt), where the worker kept it.
        stt = store.table().select("transcript_stt").eq("id", row["id"]).execute().data[0]["transcript_stt"]
        if stt:
            write_json(clips_dir / row["id"] / "transcript_stt.json", stt)
        n += 1
    return n


def clips(clips_dir: Path = CLIPS_DIR) -> dict[str, dict]:
    """Clip id → meta.json, for clips with a transcript."""
    return {p.parent.name: load_json(p) for p in sorted(clips_dir.glob("*/meta.json"))
            if (p.parent / "transcript.json").is_file()}


def pairs(gold_dir: Path = GOLD_DIR, clips_dir: Path = CLIPS_DIR) -> list[dict]:
    """{id, meta, gold, hyp, stt} for every gold file whose clip is exported;
    `stt` (the transcript without Gemini) is None where the clip has none."""
    metas = clips(clips_dir)
    out = []
    for gold in sorted(gold_dir.glob("*.json")):
        if gold.stem not in metas:
            print(f"  skip  {gold.name}  (no clip {gold.stem} in {clips_dir})")
            continue
        stt = clips_dir / gold.stem / "transcript_stt.json"
        out.append({"id": gold.stem, "meta": metas[gold.stem], "gold": gold,
                    "hyp": clips_dir / gold.stem / "transcript.json", "stt": stt if stt.is_file() else None})
    return out


def add_gold(src: Path, clip_id: str, gold_dir: Path = GOLD_DIR, clips_dir: Path = CLIPS_DIR) -> Path:
    """A reviewed transcript → <gold_dir>/<clip id>.json with the clip header."""
    meta = load_json(clips_dir / clip_id / "meta.json")
    data = {k: v for k, v in load_json(src).items() if k != "clip"}
    dst = gold_dir / f"{clip_id}.json"
    write_json(dst, {"clip": {"id": clip_id, "youtube_id": meta["youtube_id"], "title": meta["title"]}} | data)
    return dst


# --- features ---------------------------------------------------------------

def _words(data: dict) -> list[dict]:
    words = [w for w in data.get("words", []) if PUNCT.sub("", w["text"]).strip()]
    return sorted(words, key=lambda w: w["start"])


def _union_seconds(words: list[dict]) -> float:
    total, end = 0.0, float("-inf")
    for w in words:  # sorted by start
        if w["end"] <= end:
            continue
        total += w["end"] - max(w["start"], end)
        end = w["end"]
    return total


def _overlapped(words: list[dict]) -> int:
    """Words that overlap in time a word of another speaker."""
    hit = set()
    for i, w in enumerate(words):
        for j in range(i + 1, len(words)):
            v = words[j]
            if v["start"] >= w["end"]:
                break
            if v["speaker"] != w["speaker"] and v["end"] > w["start"]:
                hit.update((i, j))
    return len(hit)


def features(data: dict, meta: dict | None = None) -> dict:
    """Video features of one transcript dict. `meta` (a clip's meta.json) gives
    the genre and the video's duration; without it the duration is where the
    last word ends."""
    meta = meta or {}
    words = _words(data)
    n = len(words)
    duration = meta.get("duration") or (max((w["end"] for w in words), default=0.0))
    minutes = duration / 60 if duration else 0.0

    per_speaker: dict[str, int] = {}
    for w in words:
        per_speaker[w["speaker"]] = per_speaker.get(w["speaker"], 0) + 1
    minor = [s for s, c in per_speaker.items() if c < MINOR_WORDS]

    speech = _union_seconds(words)
    chars = sum(len(PUNCT.sub("", w["text"]).replace(" ", "")) for w in words)
    turns = sum(1 for a, b in zip(words, words[1:]) if a["speaker"] != b["speaker"])

    with contextlib.redirect_stdout(io.StringIO()):  # its note on words without volume
        relative = relative_volumes(Transcript.from_dict({"words": words}).words)
    classes = [classify_volume(w.volume) for w in relative]

    profiles = data.get("speaker_profiles") or {}
    confidences = [p["confidence"] for p in profiles.values() if p.get("confidence") is not None]

    def share(k: int) -> float:
        return round(k / n, 4) if n else 0.0

    return {
        "genre": meta.get("genre"),
        "animation": meta.get("genre") == ANIMATION,
        "duration": round(duration, 1),
        "words": n,
        "speakers": len(per_speaker),
        "minor_speakers": len(minor),
        "major_speakers": len(per_speaker) - len(minor),
        "minor_word_share": share(sum(per_speaker[s] for s in minor)),
        "speech_ratio": round(speech / duration, 4) if duration else 0.0,
        "chars_per_sec": round(chars / speech, 2) if speech else 0.0,
        "turns_per_min": round(turns / minutes, 2) if minutes else 0.0,
        "overlap_share": share(_overlapped(words)),
        "whisper_share": share(classes.count("whisper")),
        "loud_share": share(classes.count("loud")),
        "reviewed": any(REVIEWED in (p.get("reason") or "") for p in profiles.values()),
        "character_confidence": round(sum(confidences) / len(confidences), 3) if confidences else None,
    }


def load_tags(clips_dir: Path = CLIPS_DIR) -> dict[str, dict]:
    """The clips' tags ({} without tags.json); a value outside CATEGORIES raises."""
    path = clips_dir / "tags.json"
    tags = load_json(path) if path.is_file() else {}
    for cid, t in tags.items():
        for key, allowed in CATEGORIES.items():
            if t.get(key) not in allowed:
                raise ValueError(f"{path}: {cid} {key} {t.get(key)!r} is not one of {allowed}")
    return tags


def clip_features(pair: dict, tags: dict[str, dict]) -> dict:
    """A gold pair's features: the video's from the gold, so the pipeline's own
    errors do not leak in; PIPELINE ones from the pipeline's transcript."""
    meta = pair["meta"]
    row = {k: tags.get(pair["id"], {}).get(k) for k in TAGS} | features(load_json(pair["gold"]), meta)
    run = features(load_json(pair["hyp"]), meta)
    return row | {k: run[k] for k in PIPELINE}


def duration_bin(seconds: float) -> str:
    return "≤5분" if seconds <= 300 else "5–10분" if seconds <= 600 else ">10분"


def speakers_bin(count: int) -> str:
    return "≤3명" if count <= 3 else "4–6명" if count <= 6 else "≥7명"


# --- sampling clips to make gold for ----------------------------------------

def stratified(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Round-robin over genre × length × speaker-count strata, so every
    stratum gives one clip before any gives a second."""
    rng = random.Random(seed)
    strata: dict[tuple, list[dict]] = {}
    for r in rows:
        key = (r["genre"], duration_bin(r["duration"]), speakers_bin(r["speakers"]))
        strata.setdefault(key, []).append(r)
    for members in strata.values():
        rng.shuffle(members)
    order = sorted(strata)
    rng.shuffle(order)
    picked = []
    while len(picked) < n and any(strata[k] for k in order):
        for k in order:
            if strata[k] and len(picked) < n:
                picked.append(strata[k].pop())
    return picked


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clips-dir", type=Path, default=CLIPS_DIR)
    parser.add_argument("--gold-dir", type=Path, default=GOLD_DIR)
    parser.add_argument("--refresh", action="store_true", help="export the clips from Supabase first")
    parser.add_argument("--sample", type=int, default=0, help="clips without gold to pick for review")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--add-gold", action="append", default=[], metavar="FILE=CLIP_ID",
                        help="save a reviewed transcript as that clip's gold (repeatable)")
    args = parser.parse_args()

    if args.refresh:
        print(f"exported {export(args.clips_dir)} clips to {args.clips_dir}")
    for spec in args.add_gold:
        src, cid = spec.rsplit("=", 1)
        print(f"gold  {add_gold(Path(src), cid, args.gold_dir, args.clips_dir)}")

    tags = load_tags(args.clips_dir)
    golds = {p.stem for p in args.gold_dir.glob("*.json")}
    rows = [{"id": cid, "title": meta["title"], "gold": cid in golds}
            | {k: tags.get(cid, {}).get(k, "") for k in TAGS}
            | features(load_json(args.clips_dir / cid / "transcript.json"), meta)
            for cid, meta in clips(args.clips_dir).items()]
    with open(args.clips_dir / "features.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} clips ({sum(r['gold'] for r in rows)} with gold) → {args.clips_dir / 'features.csv'}")

    if args.sample:
        picked = stratified([r for r in rows if not r["gold"]], args.sample, args.seed)
        lines = [f"{r['id']}\t{r['genre']}\t{duration_bin(r['duration'])}\t{speakers_bin(r['speakers'])}\t{r['title']}"
                 for r in picked]
        (args.clips_dir / "sample.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\nsample ({len(picked)}) → {args.clips_dir / 'sample.txt'}")
        print("\n".join(lines))


if __name__ == "__main__":
    main()
