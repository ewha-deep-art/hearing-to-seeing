"""run.py's results.json → report.md (Korean).

    uv run evaluation/report.py                                   # the newest data/output/eval/<date>/
    uv run evaluation/report.py data/output/eval/2026-12-01/results.json

run.py calls write() itself; this is for re-rendering without rescoring.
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
                "minor_word_share", "chars_per_sec", "turns_per_min", "overlap_share", "whisper_share"]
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
    gold = lambda x: f"WER {fmt(x['wer'])}, CER {fmt(x['cer'])}, 화자 Acc {fmt(x['speaker_acc'])}, 화자 F1 {fmt(x['speaker_f1'])}"  # noqa: E731
    stt = res.get("summary_stt") or {}
    rows = [["자체 gold, WhisperX 단독", f"클립 {stt['n']}개", gold(stt), "–"]] if stt.get("n") else []
    rows.append(["자체 gold, 리뷰 적용", f"클립 {s['n']}개", gold(s), "–"])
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
    tm = res.get("timing") or {}
    if tm.get("n"):
        st = tm["steps"]
        rows.append(["처리 시간", f"변환한 클립 {tm['n']}개",
                     f"중앙값 {secs(st['total']['median'])} (영상 길이의 {st['rtf']['median']:.2f}배)", "–"])
    return [table(["평가", "데이터", "우리", "비교 대상"], rows), ""]


MEAN_HEADER = ["", "WER", "CER", "CER(공백X)", "IER", "5-Dup", "화자 Acc", "화자 P", "화자 R", "화자 F1", "JER", "전환 F1"]
MEAN_KEYS = ["wer", "cer", "cer_nospace", "ier", "ngram_dup", "speaker_acc", "speaker_p", "speaker_r", "speaker_f1",
             "jer", "turn_f1"]
CLIP_HEADER = ["클립", "id", "gold 단어", "gold 화자", "우리 화자", "WER", "CER", "S", "D", "I", "화자 Acc", "화자 F1", "JER"]
COMPARE = [("wer", "WER"), ("cer", "CER"), ("speaker_acc", "화자 Acc"), ("speaker_f1", "화자 F1"), ("jer", "JER"),
           ("turn_f1", "전환 F1")]


def clip_rows(rows: list[dict], system: str) -> list[list]:
    body = []
    for r in sorted(rows, key=lambda r: r["title"]):
        t, sp = r[system]["text"], r[system]["speaker"]
        body.append([name(r), r["id"], t["ref_words"], sp["gold_speakers"], sp["hyp_speakers"], t["wer"], t["cer"],
                     t["S"], t["D"], t["I"], sp["accuracy"], sp["macro_f1"], sp["jer"]])
    return body


def stt_gold(res: dict) -> list[str]:
    s, rows = res.get("summary_stt") or {}, [r for r in res["clips"] if r.get("stt")]
    if not s.get("n"):
        return []
    n = "" if s["n"] == len(res["clips"]) else f" (클립 {s['n']}개)"
    return [f"### WhisperX 적용 성능{n}", "",
            "영상 리뷰, 작품 조회(RAG), 이름 교정 등 Gemini 호출 없이 WhisperX 4패스와 로컬 voice 화자 분리만으로 낸 결과다. "
            "워커가 같은 STT 결과로 함께 저장한 `transcript_stt`를 채점한다.", "",
            table(MEAN_HEADER, [["평균", *(s[k] for k in MEAN_KEYS)]]), "",
            "#### 클립별", "",
            table(CLIP_HEADER, clip_rows(rows, "stt")), ""]


def own_gold(res: dict) -> list[str]:
    s, rows = res["summary"], res["clips"]
    out = ["### 리뷰 적용 성능", "",
           "WhisperX 결과에 Gemini 영상 리뷰(화자 지정), 작품 조회(RAG), 이름 교정을 더한 현재 파이프라인의 결과다.", ""]
    both = [r for r in rows if r.get("stt")]
    if both:
        out += ["#### WhisperX 단독과 비교", "",
                table(["범위", "n", "설정", *(label for _, label in COMPARE)],
                      [["전체", len(both), label, *(_avg(both, system, k) for k, _ in COMPARE)]
                       for system, label in (("stt", "WhisperX 단독"), ("ours", "리뷰 적용"))]), ""]
    out += ["#### 평균", "",
            table(MEAN_HEADER, [["평균", *(s[k] for k in MEAN_KEYS)]]), "",
            "#### 클립별", "",
            table(CLIP_HEADER, clip_rows(rows, "ours")), "",
            f"\\* gold 의심: 우리 WER < {res['settings']['suspect_wer']}. 출력을 거의 그대로 둔 gold일 수 있다.", ""]
    return out


SUMMARY_PATHS = {"wer": "text.wer", "cer": "text.cer", "speaker_acc": "speaker.accuracy",
                 "speaker_f1": "speaker.macro_f1", "jer": "speaker.jer", "turn_f1": "turn.turn_f1"}


def _avg(rows: list[dict], system: str, key: str) -> float | None:
    values = []
    for r in rows:
        v = r[system]
        for k in SUMMARY_PATHS[key].split("."):
            v = v.get(k) if isinstance(v, dict) else None
        if v is not None:
            values.append(v)
    return sum(values) / len(values) if values else None


def by_feature(res: dict) -> list[str]:
    bf, rows = res["by_feature"], res["clips"]
    out = [f"#### 영상 특징별 성능 (클립 {bf['n']}개)", "",
           "영상 특징은 gold 기준, `character_confidence`는 파이프라인 결과 기준이다.", "",
           "##### 클립별 특징", "",
           table(["클립", *FEATURE_COLS, *METRIC_LABELS],
                 [[name(r), *(r["features"][c] for c in FEATURE_COLS), r["ours"]["text"]["wer"],
                   r["ours"]["text"]["cer"], r["ours"]["speaker"]["accuracy"], r["ours"]["speaker"]["macro_f1"],
                   r["ours"]["speaker"]["jer"]] for r in sorted(rows, key=lambda r: r["title"])]), "",
           "##### 구간별 평균", ""]
    for g in bf["groups"]:
        out += [f"###### {g['feature']}", "",
                table([g["feature"], "n", *METRIC_LABELS],
                      [[row["group"], row["n"], *(row[l] for l in METRIC_LABELS)] for row in g["rows"]]), ""]
    out += ["##### Spearman 상관 (ρ, p)", "", f"n = {bf['n']}. p < 0.05에 *를 붙였다. 표본이 작아 방향을 보는 용도다.", ""]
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
    out = [f"### 유튜브 자동자막 비교 (클립 {len(rows)}개)", "",
           "유튜브 `ko-orig`(자체 한국어 음성인식) 자막을 같은 gold로 채점했다. "
           "새 형식은 문장부호와 화자 전환 `>>` 표시가 있는 자막, 옛 형식은 둘 다 없는 자막이다.", "",
           table(["범위", "시스템", "n", *(n for _, n in cols)], body), "",
           f"화자 전환 (유튜브가 전환을 표시한 클립 {yt['turn']['n']}개):", "",
           table(["시스템", "전환 P", "전환 R", "전환 F1"],
                 [[label, *(yt["turn"][system][k] for k in ("turn_p", "turn_r", "turn_f1"))]
                  for system, label in (("ours", "우리"), ("youtube", "유튜브"))]), "",
           f"유튜브 단어 시작 시각 오차 (gold 대비, 초): 중앙값 평균 {fmt(yt['youtube_start']['start_med'])}, "
           f"p90 평균 {fmt(yt['youtube_start']['start_p90'])}. gold 시간은 우리 출력을 고쳐 만든 것이라 우리 값은 비교하지 않는다.", "",
           "#### 클립별", ""]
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
    concat = [k for k in res["kspon"] if k["mode"] == "concat"]
    if not concat:
        return []
    ours = {k["split"]: k["cer"] for k in concat}
    return ["## 벤치마크 데이터셋 기반 평가", "",
            "KsponSpeech 공식 eval_clean·eval_other(각 3,000문장). 정답은 `orthographic_transcription`, 남은 `[unk]`는 지운다. "
            "문장을 2초 무음을 끼워 590초 이하로 이어붙여 요청하고, 문장 전체를 합산한 CER (S + D + I) / N을 잰다.", "",
            table(["split", "문장", "요청 오류", "빈 결과", "CER", "S", "D", "I"],
                  [[k["split"], k["sentences"], k["errors"], k["empty_hyp"], pct(k["cer"]), k["S"], k["D"], k["I"]]
                   for k in concat]), "",
            "상용 서비스 (rtzr/Awesome-Korean-Speech-Recognition 표 인용, 정규화 규칙 비공개라 기준이 다를 수 있다):", "",
            table(["", "eval_clean", "eval_other"],
                  [["**우리**", f"**{pct(ours.get('eval_clean'))}**", f"**{pct(ours.get('eval_other'))}**"]]
                  + [[n, f"{c:.2f}%", f"{o:.2f}%"] for n, c, o in KSPON_REFERENCE]), "",
            "- KsponSpeech는 말더듬과 간투사(그, 어, 아, 뭐, 이제)까지 전사한다. Whisper 계열은 이를 빼고 적어서 삭제 오류로 잡힌다.",
            "- 문장이 짧아서(대부분 몇 초) 아주 짧은 문장은 결과가 비기도 한다.",
            "- 스튜디오 2인 대화의 짧은 문장이라 다중 패스, 화자 분리, 영상 리뷰의 장점이 드러나지 않는다. "
            "드라마·영화·애니 클립인 우리 서비스와 조건이 달라서, 일반 대화 텍스트 정확도로만 본다.", ""]


def secs(v: float) -> str:
    return f"{v:.0f}초" if v < 60 else f"{int(v // 60)}분 {v % 60:02.0f}초"


STEP_LABELS = [("downloading", "다운로드"), ("preparing", "준비"), ("transcribing", "전사"),
               ("finishing", "저장"), ("total", "전체"), ("duration", "영상 길이"), ("rtf", "배율 (전체 / 길이)")]


def timing(res: dict) -> list[str]:
    tm = res.get("timing") or {}
    if not tm.get("n"):
        return []
    st = tm["steps"]
    out = [f"# 처리 시간 분석 결과 (클립 {tm['n']}개)", "",
           "워커가 Supabase `clips.timings`에 남긴 단계별 시간(초)이다. gold 여부와 상관없이 내려받은 클립 전부다. "
           "전사(transcribing)에는 STT 패스·영상 리뷰·작품 조회(RAG)·피치가 모두 들어 있다. 대기열 대기 시간은 빠져 있고, "
           "클립마다 변환한 시점의 파이프라인과 서버 상태로 잰 값이다.", "",
           table(["단계", "평균", "중앙값", "p90", "최대"],
                 [[label, *(f"{st[k][q]:.2f}" if k == "rtf" else f"{st[k][q]:.1f}" for q in ("mean", "median", "p90", "max"))]
                  for k, label in STEP_LABELS]), "",
           f"영상 길이와 전체 처리 시간의 Spearman ρ = {tm['spearman']['rho']:+.2f} (p = {tm['spearman']['p']:.3f}).", ""]
    if tm.get("scopes"):
        out += ["## 범위별", "",
                "이상치: 배율이 Tukey 상한(Q3 + 1.5·IQR)을 넘는 클립. 서버 상태로 크게 튄 값을 빼고 보기 위한 것이다.", "",
                table(["범위", "n", "전체 중앙값", "전체 평균", "배율 중앙값", "배율 평균", "배율 p90", "전사 비중", "ρ (길이, 전체)", "제외"],
                      [[c["scope"], c["n"], f"{c['total_median']:.1f}", f"{c['total_mean']:.1f}", f"{c['rtf_median']:.2f}",
                        f"{c['rtf_mean']:.2f}", f"{c['rtf_p90']:.2f}", f"{c['transcribing_share'] * 100:.1f}%",
                        f"{c['rho']:+.2f}{'*' if c['p'] < 0.05 else ''} ({c['p']:.3f})",
                        (f"배율 > {c['fence']:.2f}: " + ", ".join(c["excluded"])) if "fence" in c else "–"]
                       for c in tm["scopes"]]), ""]
    for g in tm["groups"]:
        out += [f"### {g['feature']}", "",
                table([g["feature"], "n", "영상 길이 평균", "전체 평균", "배율 평균"],
                      [[r["group"], r["n"], f"{r['duration']:.1f}", f"{r['total']:.1f}", f"{r['rtf']:.2f}"]
                       for r in g["rows"]]), ""]
    out += ["## 클립별", "",
            table(["클립", "id", "gold", "변환 월", "영상 길이", "다운로드", "준비", "전사", "저장", "전체", "배율"],
                  [[r["title"][:30], r["id"], r.get("gold"), r["month"], f"{r['duration']:.1f}",
                    *(f"{r[k]:.1f}" for k in ("downloading", "preparing", "transcribing", "finishing", "total")),
                    f"{r['rtf']:.2f}"] for r in sorted(tm["clips"], key=lambda r: -r["rtf"])]), "",
            "배율이 큰 순.", ""]
    return out


def render(res: dict) -> str:
    out = ["# 정량 평가 결과", "", *summary(res), "## 골드셋 기반 평가", ""]
    for section in (stt_gold, own_gold, by_feature, youtube, kspon, timing):
        out += section(res)
    return "\n".join(out)


def write(res: dict, folder: Path) -> Path:
    """report.md in `folder`, replacing the one there."""
    out = folder / "report.md"
    out.write_text(render(res), encoding="utf-8")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, nargs="?", help="run.py's results.json (default: the newest)")
    args = parser.parse_args()
    path = args.results or max(EVAL_DIR.glob("*/results.json"))
    print(f"saved {write(json.loads(path.read_text(encoding='utf-8')), path.parent)}")


if __name__ == "__main__":
    main()
