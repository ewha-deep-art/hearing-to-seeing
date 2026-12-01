"""run.py's results.json → report.md (Korean).

    uv run evaluation/report.py                                   # the newest data/output/eval/<date>/
    uv run evaluation/report.py data/output/eval/2026-12-01/results.json

run.py calls render() itself; this is for re-rendering without rescoring.
"""

import argparse
import json
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent.parent / "data/output/eval"

# KsponSpeech CER (%) of commercial services, cited from
# https://github.com/rtzr/Awesome-Korean-Speech-Recognition (normalization not published).
KSPON_REFERENCE = [("리턴제로 VITO", 6.64, 6.77), ("Naver Clova Speech", 8.05, 7.96), ("AWS Transcribe", 8.58, 8.89),
                   ("ETRI", 9.99, 7.15), ("Azure", 10.26, 9.56), ("Google v2", 11.82, 11.59),
                   ("OpenAI Whisper", 12.06, 11.34), ("Gemini 2.0 flash", 18.41, 14.48),
                   ("Deepgram nova-2", 23.48, 21.18)]
FEATURE_COLS = ["genre", "subgenre", "topic", "format", "tone", "duration", "speakers", "major_speakers",
                "minor_word_share", "chars_per_sec", "turns_per_min", "overlap_share", "whisper_share", "reviewed"]
METRIC_LABELS = ["WER", "CER", "화자 Acc", "화자 F1", "JER"]


def fmt(v) -> str:
    if isinstance(v, bool):
        return "예" if v else "아니오"
    if isinstance(v, float):
        return f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"
    return "–" if v is None else str(v).replace("|", "∣")


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def pct(v) -> str:
    return "–" if v is None else f"{v * 100:.2f}%"


def name(row: dict, width: int = 30) -> str:
    return row["title"][:width] + (" \\*" if row["suspect"] else "")


def summary(res: dict) -> list[str]:
    s, yt = res["summary"], res["youtube"]
    rows = [["자체 gold", f"클립 {s['n']}개",
             f"WER {fmt(s['wer'])}, CER {fmt(s['cer'])}, 화자 Acc {fmt(s['speaker_acc'])}, 화자 F1 {fmt(s['speaker_f1'])}",
             "–"]]
    if yt["text"] and yt["text"][0]["n"]:
        all_ = yt["text"][0]
        rows.append(["유튜브 자동자막", f"같은 클립 {all_['n']}개",
                     f"WER {fmt(all_['ours']['wer'])}, 전환 F1 {fmt(yt['turn']['ours']['turn_f1'])}",
                     f"WER {fmt(all_['youtube']['wer'])}, 전환 F1 {fmt(yt['turn']['youtube']['turn_f1'])}"])
    concat = {k["split"]: k for k in res["kspon"] if k["mode"] == "concat"}
    if concat:
        splits = [concat.get(s) for s in ("eval_clean", "eval_other")]
        rows.append(["KsponSpeech", "eval clean / other",
                     "CER " + " / ".join(pct(k and k["cer"]) for k in splits),
                     "VITO 6.64% / 6.77%, Whisper 12.06% / 11.34%"])
    return ["## 요약", "", table(["평가", "데이터", "우리", "비교 대상"], rows), ""]


def own_gold(res: dict) -> list[str]:
    s, rows = res["summary"], res["clips"]
    out = [f"## 1. 자체 gold (클립 {s['n']}개)", "",
           table(["", "WER", "CER", "CER(공백X)", "IER", "5-Dup", "화자 Acc", "화자 P", "화자 R", "화자 F1", "JER", "전환 F1"],
                 [["평균", s["wer"], s["cer"], s["cer_nospace"], s["ier"], s["ngram_dup"], s["speaker_acc"],
                   s["speaker_p"], s["speaker_r"], s["speaker_f1"], s["jer"], s["turn_f1"]]]), ""]
    body = []
    for r in sorted(rows, key=lambda r: r["title"]):
        t, sp = r["ours"]["text"], r["ours"]["speaker"]
        body.append([name(r), r["id"], t["ref_words"], sp["gold_speakers"], sp["hyp_speakers"], t["wer"], t["cer"],
                     t["S"], t["D"], t["I"], sp["accuracy"], sp["macro_f1"], sp["jer"]])
    out += ["### 클립별", "",
            table(["클립", "id", "gold 단어", "gold 화자", "우리 화자", "WER", "CER", "S", "D", "I",
                   "화자 Acc", "화자 F1", "JER"], body), "",
            f"\\* gold 의심: 우리 WER < {res['settings']['suspect_wer']}. 출력을 거의 그대로 둔 gold일 수 있다.", ""]
    return out


def by_feature(res: dict) -> list[str]:
    bf, rows = res["by_feature"], res["clips"]
    out = [f"## 2. 영상 특징별 성능 (클립 {bf['n']}개)", "",
           "영상 특징은 gold 기준, `reviewed`(영상 리뷰가 화자를 정함)·`character_confidence`는 파이프라인 결과 기준이다.", "",
           "### 클립별 특징", "",
           table(["클립", *FEATURE_COLS, *METRIC_LABELS],
                 [[name(r), *(r["features"][c] for c in FEATURE_COLS), r["ours"]["text"]["wer"],
                   r["ours"]["text"]["cer"], r["ours"]["speaker"]["accuracy"], r["ours"]["speaker"]["macro_f1"],
                   r["ours"]["speaker"]["jer"]] for r in sorted(rows, key=lambda r: r["title"])]), "",
           "### 구간별 평균", ""]
    for g in bf["groups"]:
        out += [f"#### {g['feature']}", "",
                table([g["feature"], "n", *METRIC_LABELS],
                      [[row["group"], row["n"], *(row[l] for l in METRIC_LABELS)] for row in g["rows"]]), ""]
    out += ["### Spearman 상관 (ρ, p)", "", f"n = {bf['n']}. p < 0.05에 *를 붙였다. 표본이 작아 방향을 보는 용도다.", ""]
    body = []
    for feature, cells in bf["spearman"].items():
        body.append([feature, *("–" if c is None else f"{c['rho']:+.2f}{'*' if c['p'] < 0.05 else ''} ({c['p']:.2f})"
                                for c in (cells[l] for l in METRIC_LABELS))])
    return out + [table(["특징", *METRIC_LABELS], body), ""]


def youtube(res: dict) -> list[str]:
    yt = res["youtube"]
    rows = [r for r in res["clips"] if r["youtube"]]
    if not rows:
        return []
    cols = [("wer", "WER"), ("cer", "CER"), ("cer_nospace", "CER(공백X)"), ("D", "D"), ("I", "I")]
    body = [[s["scope"], label, s["n"], *(s[system][k] for k, _ in cols)]
            for s in yt["text"] for system, label in (("ours", "우리"), ("youtube", "유튜브"))]
    out = [f"## 3. 유튜브 자동자막 비교 (클립 {len(rows)}개)", "",
           "유튜브 `ko-orig`(자체 한국어 음성인식) 자막을 같은 gold로 채점했다. "
           "새 형식은 문장부호와 화자 전환 `>>` 표시가 있는 자막, 옛 형식은 둘 다 없는 자막이다.", "",
           table(["범위", "시스템", "n", *(n for _, n in cols)], body), "",
           f"화자 전환 (유튜브가 전환을 표시한 클립 {yt['turn']['n']}개):", "",
           table(["시스템", "전환 P", "전환 R", "전환 F1"],
                 [[label, *(yt["turn"][system][k] for k in ("turn_p", "turn_r", "turn_f1"))]
                  for system, label in (("ours", "우리"), ("youtube", "유튜브"))]), "",
           f"유튜브 단어 시작 시각 오차 (gold 대비, 초): 중앙값 평균 {fmt(yt['youtube_start']['start_med'])}, "
           f"p90 평균 {fmt(yt['youtube_start']['start_p90'])}. gold 시간은 우리 출력을 고쳐 만든 것이라 우리 값은 비교하지 않는다.", "",
           "### 클립별", ""]
    body = []
    for r in sorted(rows, key=lambda r: r["youtube"]["text"]["wer"] - r["ours"]["text"]["wer"]):
        o, y = r["ours"], r["youtube"]
        body.append([name(r, 40), "새" if r["caption_style"] == "new" else "옛", o["text"]["ref_words"],
                     o["text"]["wer"], y["text"]["wer"], o["text"]["cer"], y["text"]["cer"], y["text"]["start_med"],
                     o["turn"]["turn_f1"], (y.get("turn") or {}).get("turn_f1")])
    out += [table(["클립", "유튜브 형식", "gold 단어", "우리 WER", "유튜브 WER", "우리 CER", "유튜브 CER",
                   "유튜브 start 중앙", "우리 전환 F1", "유튜브 전환 F1"], body), "",
            "유튜브 WER − 우리 WER 차이가 작은 순.", ""]
    return out


def kspon(res: dict) -> list[str]:
    if not res["kspon"]:
        return []
    out = ["## 4. 공개 벤치마크: KsponSpeech", "",
           "공식 eval_clean·eval_other(각 3,000문장). 정답은 `orthographic_transcription`, 남은 `[unk]`는 지운다. "
           "문장 전체를 합산한 CER (S + D + I) / N이다.", "",
           table(["split", "방식", "문장", "요청 오류", "빈 결과", "CER", "CER(공백X)", "S", "D", "I"],
                 [[k["split"], "이어붙이기" if k["mode"] == "concat" else "문장 단위", k["sentences"], k["errors"],
                   k["empty_hyp"], pct(k["cer"]), pct(k["cer_nospace"]), k["S"], k["D"], k["I"]]
                  for k in res["kspon"]]), "",
           "상용 서비스 (rtzr/Awesome-Korean-Speech-Recognition 표 인용, 정규화 규칙 비공개라 기준이 다를 수 있다):", "",
           table(["서비스", "eval_clean", "eval_other"], [[n, f"{c:.2f}%", f"{o:.2f}%"] for n, c, o in KSPON_REFERENCE]), ""]
    return out


def render(res: dict) -> str:
    out = [f"# 전사·화자 평가 결과 ({res['date']})", ""]
    for section in (summary, own_gold, by_feature, youtube, kspon):
        out += section(res)
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, nargs="?", help="run.py's results.json (default: the newest)")
    args = parser.parse_args()
    path = args.results or max(EVAL_DIR.glob("*/results.json"))
    out = path.with_name("report.md")
    out.write_text(render(json.loads(path.read_text(encoding="utf-8"))), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
