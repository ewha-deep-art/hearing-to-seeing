# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "jiwer>=3.1",
#     "numpy>=2.0",
#     "pyannote.metrics>=3.2",
#     "pyarrow",
#     "python-dotenv>=1.0",
#     "scikit-learn>=1.5",
#     "scipy>=1.13",
#     "supabase>=2.0",
#     "yt-dlp",
# ]
# ///
"""Score our pipeline and the external systems against the gold, then write the report.

    uv run evaluation/run.py                      # local clips (exported from Supabase when there are none) and caption files
    uv run evaluation/run.py --refresh --youtube  # export clips from Supabase, fetch missing captions first

For each gold clip: ours (text, speaker, turn) and, where its captions exist,
YouTube's auto captions (text, turn when marked). Then the mean of ours over
every clip, ours vs YouTube on the same clips, ours broken down by video
feature, pooled CER on whatever KsponSpeech results external.py saved, and the
worker's processing time of every exported clip.
Output: data/output/eval/<date>/{results.json, results.csv, report.md}.
"""

import argparse
import csv
from datetime import date
from pathlib import Path

import data
import external
import metrics as m
import report

EVAL_DIR = data.ROOT / "data/output/eval"

SUMMARY = [("wer", "ours.text.wer"), ("cer", "ours.text.cer"), ("cer_nospace", "ours.text.cer_nospace"),
           ("ier", "ours.text.ier"), ("ngram_dup", "ours.text.ngram_dup"),
           ("speaker_acc", "ours.speaker.accuracy"), ("speaker_p", "ours.speaker.macro_precision"),
           ("speaker_r", "ours.speaker.macro_recall"), ("speaker_f1", "ours.speaker.macro_f1"),
           ("jer", "ours.speaker.jer"), ("turn_f1", "ours.turn.turn_f1")]
TEXT = ["wer", "cer", "cer_nospace", "D", "I"]
TURN = ["turn_p", "turn_r", "turn_f1"]


def score_clips(pairs: list[dict]) -> list[dict]:
    tags = data.load_tags()
    rows = []
    for p in pairs:
        gold = data.load_json(p["gold"])
        ours = m.score(gold, data.load_json(p["hyp"]), with_speaker=True)
        stt = m.score(gold, data.load_json(p["stt"]), with_speaker=True) if p["stt"] else None
        row = {"id": p["id"], "title": p["meta"]["title"], "features": data.clip_features(p, tags),
               "suspect": ours["text"]["wer"] < m.SUSPECT_WER, "ours": ours, "stt": stt, "youtube": None}
        yt = external.YT_DIR / f"{p['id']}.json"
        if yt.exists():
            captions = data.load_json(yt)
            row["youtube"] = m.score(gold, captions, with_speaker=False)
            row["caption_style"] = m.caption_style(captions)
        rows.append(row)
        print(f"  {p['id']}  WER {ours['text']['wer']:.3f}  화자 Acc {ours['speaker']['accuracy']:.3f}"
              + (f"  STT만 WER {stt['text']['wer']:.3f}  화자 Acc {stt['speaker']['accuracy']:.3f}" if stt else "")
              + (f"  YouTube WER {row['youtube']['text']['wer']:.3f}" if row["youtube"] else ""))
    return rows


def compare_youtube(rows: list[dict]) -> dict:
    """Ours vs YouTube, means over the clips that have captions."""
    rows = [r for r in rows if r["youtube"]]
    scopes = [("전체", rows), ("gold 의심 제외", [r for r in rows if not r["suspect"]]),
              ("유튜브 새 형식", [r for r in rows if r["caption_style"] == "new"]),
              ("유튜브 옛 형식", [r for r in rows if r["caption_style"] == "old"])]
    marked = [r for r in rows if "turn" in r["youtube"]]  # YouTube marked speaker changes
    return {
        "text": [{"scope": name, "n": len(sub)}
                 | {system: {k: m.mean(m.get(r, f"{system}.text.{k}") for r in sub) for k in TEXT}
                    for system in ("ours", "youtube")}
                 for name, sub in scopes],
        "turn": {"n": len(marked)} | {system: {k: m.mean(m.get(r, f"{system}.turn.{k}") for r in marked)
                                               for k in TURN} for system in ("ours", "youtube")},
        "youtube_start": {k: m.mean(m.get(r, f"youtube.text.{k}") for r in rows) for k in ("start_med", "start_p90")},
    }


def score_kspon() -> list[dict]:
    out = []
    for split in external.SPLITS:
        raw = external.kspon_raw(split)
        for mode in ("concat", "sentence"):
            recs = external.load_jsonl(external.kspon_path(split, mode))
            if recs:
                out.append({"split": split, "mode": mode} | m.pooled_cer(list(recs.values()), raw))
    return out


def write_csv(rows: list[dict], path: Path):
    header = ["id", "title", *(k for k, _ in SUMMARY), "youtube_wer", "youtube_cer"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([r["id"], r["title"], *(m.get(r, p) for _, p in SUMMARY),
                        m.get(r, "youtube.text.wer"), m.get(r, "youtube.text.cer")])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refresh", action="store_true", help="export the clips from Supabase again first")
    parser.add_argument("--youtube", action="store_true", help="fetch the captions missing for gold clips first")
    parser.add_argument("--date", type=date.fromisoformat, default=date.today(), help="output folder name")
    args = parser.parse_args()

    if args.refresh or not data.clips():
        print(f"exported {data.export()} clips")
    pairs = data.pairs()
    if args.youtube:
        external.youtube([(p["id"], p["meta"]["youtube_id"]) for p in pairs])
    print(f"{len(pairs)} gold clips")
    rows = score_clips(pairs)

    results = {
        "date": args.date.isoformat(),
        "settings": {"ngram": m.NGRAM, "collar": m.COLLAR, "merge_gap": m.MERGE_GAP, "suspect_wer": m.SUSPECT_WER},
        "summary": {"n": len(rows)} | {k: m.mean(m.get(r, p) for r in rows) for k, p in SUMMARY},
        # The same clips without Gemini, where the worker kept that transcript.
        "summary_stt": {"n": sum(1 for r in rows if r["stt"])}
                       | {k: m.mean(m.get(r, "stt" + p[len("ours"):]) for r in rows if r["stt"]) for k, p in SUMMARY},
        "youtube": compare_youtube(rows),
        "by_feature": m.by_feature(rows),
        "kspon": score_kspon(),
        "timing": m.processing_time(list(data.clips().values()), {p["id"] for p in pairs}),
        "clips": rows,
    }
    out = EVAL_DIR / args.date.isoformat()
    data.write_json(out / "results.json", results)
    write_csv(rows, out / "results.csv")
    print(f"\nsaved {out}/results.json, results.csv, {report.write(results, out).name}")


if __name__ == "__main__":
    main()
