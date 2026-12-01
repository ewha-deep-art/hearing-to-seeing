# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy>=2.0",
#     "python-dotenv>=1.0",
#     "yt-dlp",
# ]
# ///
"""External data to score against the same metrics.

    uv run evaluation/external.py youtube              # captions for every gold clip, missing only

    # KsponSpeech runs our STT, in the worker image (the STT server is reachable from Docker):
    docker compose run --rm -v ./evaluation:/home/worker/app/evaluation --entrypoint uv cli \
        run --no-sync --with huggingface_hub --with pyarrow --with jiwer \
        python evaluation/external.py kspon --mode concat

youtube: YouTube's Korean auto captions (`ko-orig`, YouTube's own ASR; `ko`
can be a translation) → data/output/compare/youtube/<clip id>.json, speaker
"YT" on every word, ">>" kept as `turn_change`. The raw json3 is cached in
youtube_raw/.

kspon: HuggingFace jubang0219/KsponSpeech (official eval_clean / eval_other,
3,000 sentences each, CC BY-NC-ND, under data/input/ksponspeech, not
committed). Each request runs `stt.decode` (all passes, Korean, no
diarization) and `stt.parse_result`, the pipeline's text path.
  --mode sentence  one request per sentence (13 s each: 22 h for all 6,000)
  --mode concat    sentences joined in id order with GAP s of silence into
                   chunks of at most CHUNK_SECONDS; each word goes back to the
                   sentence whose window holds its midpoint (1.9 h)
Results append to data/output/compare/kspon/<split>[_concat].jsonl, so a rerun
resumes; run.py scores them.
"""

import argparse
import json
import re
import time
import wave
from pathlib import Path

from data import ROOT, load_json, pairs, write_json

EXT_DIR = ROOT / "data/output/compare"
YT_DIR = EXT_DIR / "youtube"
YT_RAW_DIR = EXT_DIR / "youtube_raw"
KSPON_DIR = EXT_DIR / "kspon"
KSPON_DATA = ROOT / "data/input/ksponspeech"
SPLITS = ("eval_clean", "eval_other")


# --- YouTube auto captions --------------------------------------------------

TRACK = "ko-orig"
TAG = re.compile(r"\[[^\]]*\]")  # [음악], [박수] …


def fetch_json3(youtube_id: str, client: str | None = None) -> tuple[dict | None, bool]:
    """(json3 caption dict or None, whether uploaded captions exist)."""
    import yt_dlp

    opts = {"quiet": True, "no_warnings": True, "skip_download": True, "ignore_no_formats_error": True}
    if client:
        opts["extractor_args"] = {"youtube": {"player_client": [client]}}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={youtube_id}", download=False)
        manual = bool(info.get("subtitles"))
        track = next((f for f in info.get("automatic_captions", {}).get(TRACK, []) if f["ext"] == "json3"), None)
        if track is None:
            return None, manual
        return json.loads(ydl.urlopen(track["url"]).read()), manual


def caption_words(caps: dict) -> list[dict]:
    """json3 events → words. Each seg is one word; it ends where the next seg
    of the same event starts, the last one at the event's end or the next
    word's start, whichever comes first (caption windows overlap). YouTube's
    speaker-change marker ">>" is dropped from the text and kept as
    `turn_change` on the next word."""
    words = []
    for ev in caps.get("events", []):
        if ev.get("aAppend") or "segs" not in ev:
            continue
        t0 = ev["tStartMs"]
        t_end = t0 + ev.get("dDurationMs", 0)
        segs = [(t0 + s.get("tOffsetMs", 0), TAG.sub("", s.get("utf8", "")).strip(), s.get("isSpeakerChange"))
                for s in ev["segs"]]
        for k, (start, text, change) in enumerate(segs):
            end = segs[k + 1][0] if k + 1 < len(segs) else max(t_end, start)
            for piece in text.split():
                if piece == ">>":
                    change = True
                    continue
                word = {"text": piece, "start": start / 1000, "end": end / 1000, "speaker": "YT"}
                if change:
                    word["turn_change"] = True
                    change = False
                words.append(word)
    words.sort(key=lambda w: w["start"])
    for w, nxt in zip(words, words[1:]):
        if nxt["start"] > w["start"]:
            w["end"] = min(w["end"], nxt["start"])
    return words


def youtube(clip_ids: list[tuple[str, str]], force: bool = False) -> dict:
    """(clip id, YouTube id) → YT_DIR/<clip id>.json. Returns the status per clip."""
    import yt_dlp

    status = {}
    for clip, video in clip_ids:
        out, raw = YT_DIR / f"{clip}.json", YT_RAW_DIR / f"{clip}.json3"
        if out.exists() and not force:
            continue
        manual = None
        if raw.exists():
            caps = load_json(raw)
        else:
            try:
                caps, manual = fetch_json3(video)
            except yt_dlp.utils.DownloadError:
                caps = manual = None  # some videos only open for another client
            try:
                if caps is None and manual is None:
                    caps, manual = fetch_json3(video, client="mweb")
            except yt_dlp.utils.DownloadError as e:
                status[clip] = {"auto": False, "error": str(e)}
                print(f"  fail  {clip}  {e}")
                continue
            if caps is not None:
                write_json(raw, caps, indent=None)
        if caps is None:
            status[clip] = {"auto": False, "manual": manual}
            print(f"  none  {clip}")
            continue
        words = caption_words(caps)
        write_json(out, {"language": "ko", "words": words}, indent=1)
        status[clip] = {"auto": True, "manual": manual, "words": len(words)}
        print(f"  ok    {clip}  {len(words):4d} words")
    return status


# --- KsponSpeech ------------------------------------------------------------

GAP = 2.0
CHUNK_SECONDS = 590.0  # under stt.LONG_SECONDS, so a chunk gets every pass, as a sentence does


def kspon_path(split: str, mode: str) -> Path:
    return KSPON_DIR / (f"{split}.jsonl" if mode == "sentence" else f"{split}_concat.jsonl")


def load_jsonl(path: Path) -> dict[str, dict]:
    """id (or chunk name) → record."""
    if not path.exists():
        return {}
    return {(rec := json.loads(line)).get("id") or rec["chunk"]: rec
            for line in path.read_text(encoding="utf-8").splitlines()}


def sentences(split: str) -> list[dict]:
    """{id, wav, ref, seconds} for every sentence, writing the WAVs on first use."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    parquet = hf_hub_download("jubang0219/KsponSpeech", f"data/{split}-00000-of-00001.parquet",
                              repo_type="dataset", local_dir=KSPON_DATA)
    wav_dir = KSPON_DATA / "wav" / split
    wav_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in pq.read_table(parquet).to_pylist():
        wav = wav_dir / r["audio"]["path"]
        if not wav.exists():
            wav.write_bytes(r["audio"]["bytes"])
        with wave.open(str(wav)) as w:
            seconds = w.getnframes() / w.getframerate()
        rows.append({"id": wav.stem, "wav": wav, "ref": r["orthographic_transcription"], "seconds": seconds})
    return rows


def kspon_raw(split: str) -> dict[str, str]:
    """id → `raw_transcription` (with the interjection and noise tags), from the
    parquet sentences() downloaded; {} without it."""
    path = KSPON_DATA / "data" / f"{split}-00000-of-00001.parquet"
    if not path.exists():
        return {}
    import pyarrow.parquet as pq

    rows = pq.read_table(path, columns=["audio", "raw_transcription"]).to_pylist()
    return {Path(r["audio"]["path"]).stem: r["raw_transcription"] for r in rows}


def transcribe(wav: Path) -> tuple[list, str | None]:
    """The merged words, or [] and the error."""
    from hearing_to_seeing import stt

    try:
        results, language = stt.decode(str(wav), "ko", diarize=False)
        return stt.parse_result(results, language).words, None
    except stt.STTRequestError as exc:
        return [], str(exc)


def run_sentences(split: str, todo: list[dict]):
    path = kspon_path(split, "sentence")
    done = load_jsonl(path)
    with open(path, "a", encoding="utf-8") as f:
        for k, s in enumerate(todo):
            if s["id"] in done:
                continue
            t0 = time.monotonic()
            words, error = transcribe(s["wav"])
            rec = {"id": s["id"], "ref": s["ref"], "hyp": " ".join(w.text for w in words),
                   "seconds": round(s["seconds"], 2), "elapsed": round(time.monotonic() - t0, 2), "error": error}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {split} {k + 1}/{len(todo)} {s['id']} {rec['elapsed']:.1f}s  {rec['hyp'][:40]}", flush=True)


def chunks(todo: list[dict]) -> list[list[dict]]:
    """Consecutive sentences, each chunk at most CHUNK_SECONDS with the gaps."""
    out, cur, length = [], [], 0.0
    for s in todo:
        add = s["seconds"] + (GAP if cur else 0.0)
        if cur and length + add > CHUNK_SECONDS:
            out.append(cur)
            cur, length, add = [], 0.0, s["seconds"]
        cur.append(s)
        length += add
    if cur:
        out.append(cur)
    return out


def write_chunk(members: list[dict], path: Path) -> list[tuple[float, float]]:
    """Joins the sentences' audio with GAP s of silence; each one's (start, end) in the chunk."""
    spans, frames, t = [], [], 0.0
    params = None
    for k, s in enumerate(members):
        with wave.open(str(s["wav"])) as w:
            if params is None:
                params = w.getparams()
            elif (w.getnchannels(), w.getsampwidth(), w.getframerate()) != params[:3]:
                raise ValueError(f"{s['id']}: audio format differs from the chunk's")
            if k:
                frames.append(b"\0" * (int(GAP * params.framerate) * params.sampwidth * params.nchannels))
                t += GAP
            frames.append(w.readframes(w.getnframes()))
            spans.append((t, t + s["seconds"]))
            t += s["seconds"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as out:
        out.setparams(params)
        out.writeframes(b"".join(frames))
    return spans


def split_words(words: list, spans: list[tuple[float, float]]) -> list[list[str]]:
    """Each word goes to the sentence whose window holds its midpoint; windows
    meet halfway between one sentence's end and the next one's start."""
    bounds = [(a_end + b_start) / 2 for (_, a_end), (b_start, _) in zip(spans, spans[1:])]
    texts = [[] for _ in spans]
    for w in words:
        mid = (w.start + w.end) / 2
        texts[sum(mid >= b for b in bounds)].append(w.text)
    return texts


def run_concat(split: str, todo: list[dict]):
    path = kspon_path(split, "concat")
    log = KSPON_DIR / f"{split}_concat_chunks.jsonl"
    done_chunks = load_jsonl(log)
    parts = chunks(todo)
    with open(path, "a", encoding="utf-8") as f, open(log, "a", encoding="utf-8") as g:
        for k, members in enumerate(parts):
            name = f"{members[0]['id']}-{members[-1]['id']}"
            if name in done_chunks:
                continue
            spans = write_chunk(members, KSPON_DATA / "chunks" / split / f"{name}.wav")
            t0 = time.monotonic()
            words, error = transcribe(KSPON_DATA / "chunks" / split / f"{name}.wav")
            elapsed = round(time.monotonic() - t0, 2)
            for s, text in zip(members, split_words(words, spans)):
                rec = {"id": s["id"], "ref": s["ref"], "hyp": " ".join(text), "seconds": round(s["seconds"], 2),
                       "chunk": name, "error": error}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            g.write(json.dumps({"chunk": name, "sentences": len(members), "audio_s": round(spans[-1][1], 1),
                                "elapsed": elapsed, "error": error}, ensure_ascii=False) + "\n")
            f.flush()
            g.flush()
            print(f"  {split} chunk {k + 1}/{len(parts)} {name} {len(members)} sentences "
                  f"{spans[-1][1]:.0f}s audio {elapsed:.0f}s{'  ERROR ' + error if error else ''}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="source", required=True)
    yt = sub.add_parser("youtube", help="YouTube auto captions for every gold clip")
    yt.add_argument("--force", action="store_true", help="convert again even where a caption file exists")
    ks = sub.add_parser("kspon", help="our STT on KsponSpeech eval")
    ks.add_argument("--split", choices=SPLITS + ("both",), default="both")
    ks.add_argument("--mode", choices=("sentence", "concat"), default="concat")
    ks.add_argument("--limit", type=int, default=None, help="first N sentences of each split")
    args = parser.parse_args()

    if args.source == "youtube":
        status = youtube([(p["id"], p["meta"]["youtube_id"]) for p in pairs()], args.force)
        path = EXT_DIR / "youtube_status.json"
        write_json(path, (load_json(path) if path.exists() else {}) | status)
        return

    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    KSPON_DIR.mkdir(parents=True, exist_ok=True)
    run = run_sentences if args.mode == "sentence" else run_concat
    for split in SPLITS if args.split == "both" else (args.split,):
        run(split, sentences(split)[:args.limit])


if __name__ == "__main__":
    main()
