# 전사·화자 평가

검수본(gold)과 파이프라인 결과를 비교하고, 같은 gold로 유튜브 자동자막을, 공개 벤치마크로 STT를 채점한다. 현재 결과(2026-12-01)는 [report.md](../data/output/eval/2026-12-01/report.md)에 있다. `run.py`를 다시 돌리면 `data/output/eval/<날짜>/report.md`에 표가 새로 만들어진다.

## 실행

```
uv run evaluation/run.py                        # 로컬 클립(없으면 Supabase에서 받음) + 저장된 자막·벤치마크 결과로 채점, 보고서 작성
uv run evaluation/run.py --refresh --youtube    # Supabase에서 클립을 다시 받고, 없는 유튜브 자막을 받은 뒤 채점
uv run evaluation/report.py                     # 가장 최근 results.json으로 보고서만 다시 작성

uv run evaluation/data.py --sample 15           # gold가 없는 클립 중 검수할 표본 → data/input/clips/sample.txt
uv run evaluation/data.py --add-gold 검수본.json=<clip id>   # 검수본을 그 클립의 gold로 저장
uv run evaluation/external.py youtube           # gold 클립의 유튜브 자동자막
docker compose run --rm -v ./evaluation:/home/worker/app/evaluation --entrypoint uv cli \
    run --no-sync --with huggingface_hub --with pyarrow --with jiwer \
    python evaluation/external.py kspon --mode concat   # KsponSpeech에 우리 STT 실행 (워커 이미지)
```

| 파일 | 역할 |
|---|---|
| `data.py` | Supabase 클립 내보내기, gold ↔ 클립 짝, 영상 특징·태그, 표본 추출 |
| `metrics.py` | 모든 정량 지표 (텍스트, 화자, 화자 전환, 시각 오차, 특징별 집계, 벤치마크 CER) |
| `external.py` | 외부 데이터: 유튜브 자동자막, KsponSpeech |
| `run.py` | 위 셋으로 채점·비교 → `results.json`, `results.csv`, `report.md` |
| `report.py` | `results.json` → `report.md` |

## 데이터

- **클립** (`data/input/clips/<id>/{transcript.json, meta.json}`): Supabase `clips` 테이블의 ready 클립. git에는 올리지 않는다. 처음 실행할 때 받고, `--refresh`로 다시 받는다.
- **gold** (`data/input/golden/<clip id>.json`): 사람이 영상을 들으며 고친 전사. 파이프라인 전사와 같은 형식(`words`: text, start, end, speaker)이고 맨 앞에 `clip` (id, youtube_id, title)이 붙는다. 파일 이름의 id로 클립과 짝짓는다. 일부 gold는 같은 파이프라인 출력을 고쳐 만들었기 때문에, 고치지 않은 부분은 그대로 맞은 것으로 잡힐 수 있다. 우리 WER < 0.04인 클립은 보고서에 gold 의심으로 표시한다.
- **태그** (`data/input/clips/tags.json`): 클립마다 손으로 매긴 subgenre·topic·format·tone. 범주는 `data.py`의 `CATEGORIES`에 있고, 목록에 없는 값이 있으면 오류가 난다. 새 클립에는 직접 한 줄 추가한다. 세부 장르는 작품 단위, 나머지는 클립 단위다.
- **표본** (`--sample N`): gold가 없는 클립을 장르 × 길이(≤5분 / 5–10분 / >10분) × 화자 수(≤3 / 4–6 / ≥7명) 층으로 나누고, 층마다 하나씩 돌아가며 뽑는다.
- **유튜브 자동자막** (`data/output/compare/youtube/<clip id>.json`): `ko-orig` 트랙(유튜브 자체 한국어 음성인식. `ko`는 번역일 수 있다)의 json3. 단어별 시작 시각을 쓰고 `[음악]` 같은 태그는 지운다. 화자 전환 표시 `>>`는 다음 단어의 `turn_change`로 남긴다. 일부 영상은 기본 클라이언트로 열리지 않아 `mweb`으로 다시 받는다.
  - 문장부호와 `>>`가 있는 새 형식과 둘 다 없는 옛 형식 두 가지가 있다. 품질 차이가 커서 따로 집계한다.
- **KsponSpeech** (`data/output/compare/kspon/*.jsonl`): HuggingFace `jubang0219/KsponSpeech`의 공식 eval_clean·eval_other(각 3,000문장, CC BY-NC-ND, 커밋 안 함). 정답은 `orthographic_transcription`이고, 남은 `[unk]`는 지운다.
  - 요청마다 `stt.decode`(4패스, 한국어, 화자 분리 없음)와 `stt.parse_result`를 돌린다.
  - 문장 단위로 돌리면 문장당 13초가 걸린다. 그래서 문장을 id 순으로 2초 무음을 끼워 590초 이하로 이어붙이고(`concat`), 단어는 중간 시각이 속한 문장으로 되돌린다.
  - 상용 서비스 값은 [rtzr/Awesome-Korean-Speech-Recognition](https://github.com/rtzr/Awesome-Korean-Speech-Recognition) 표에서 인용한다. 정규화 규칙이 공개되지 않아 기준이 다를 수 있다.

## 지표

공통 전처리: 문장부호를 지우고 공백 기준으로 단어를 나눈다. N은 gold 단어 수다.

### 텍스트

| 지표 | 의미 |
|---|---|
| WER | 단어 오류율 (S + D + I) / N (`jiwer.process_words`) |
| S / D / I / C | 치환 / 삭제 / 삽입 / 일치 단어 수 |
| CER | 글자 오류율. 한국어는 띄어쓰기 차이가 WER을 키우므로 함께 본다 |
| CER(공백X) | 공백을 지운 CER. 시스템마다 다른 띄어쓰기 규칙의 영향을 없앤다 |
| IER | 삽입 오류율 I / N. 환각으로 생긴 단어의 비율 |
| 5-Dup | 결과에서 두 번 이상 나온 5-gram의 초과 등장 수. 반복 루프 탐지용 |
| start 중앙 / p90 | 일치 단어의 \|시작 시각 − gold 시작 시각\| (초). gold 시간은 우리 출력을 고친 것이라 유튜브에만 의미가 있다 |
| 벤치마크 CER | 문장 전체를 합산한 (S + D + I) / N |

### 화자

| 지표 | 의미 |
|---|---|
| 화자 Acc | 정렬된 단어 중 화자가 맞은 비율 |
| 화자 P / R / F1 | gold 화자별 precision / recall / F1의 단순 평균(macro). 단역은 F1이 0이 되기 쉬워 Acc와 함께 본다 |
| JER | 화자별 발화 구간 Jaccard 오류의 평균 (`pyannote.metrics`, 시간 기준) |
| 전환 P / R / F1 | 화자가 바뀌는 위치의 일치. 유튜브는 누가 말하는지 없이 전환만 표시하므로 이것만 비교할 수 있다 |

- **단어 정렬**: WER의 jiwer 정렬을 그대로 쓴다. 일치·치환으로 짝지어진 단어 쌍만 화자를 비교한다.
- **라벨 매핑**: 결과 라벨(`SPEAKER_xx` 또는 인물 이름)과 gold 라벨을 겹치는 단어 수 표로 만든다. 그다음 헝가리안 알고리즘으로 일치가 최대가 되도록 1:1 매핑한다. 짝을 못 찾은 라벨은 `<unmapped>`로 두고 오답으로 센다.
- **JER 구간**: 같은 화자의 단어 간격이 0.5초 이하면 한 발화로 합치고, 경계 오차는 0.25초까지 무시한다. gold에는 검수하며 늘어난 단어 구간이 있어 값이 높게 나온다. 클립끼리 상대 비교하는 용도로 본다.
- **전환 위치**: 정렬된 단어 사이에서 gold 화자가 바뀌면 gold 전환이다. 이전 정렬 단어 이후 결과에 전환이 하나라도 있으면 결과 전환이다.

### 영상 특징

특징별로 구간 평균과 Spearman 상관을 본다. 표본이 수십 개라서 회귀는 하지 않고 방향만 본다. 특징은 gold 전사에서 재므로 파이프라인이 놓친 화자나 대사가 섞이지 않는다. `reviewed`와 `character_confidence`만 파이프라인 결과에서 잰다.

| 특징 | 의미 |
|---|---|
| genre, duration | 클립 메타데이터. genre는 웹 진열 분류(드라마/영화/애니메이션/기타) |
| subgenre, format, tone, topic | 손으로 매긴 태그 (위 데이터 참고). topic은 자유 서술이라 클립별 표에만 나온다 |
| speakers / minor_speakers / major_speakers | 화자 수 / 단어 10개 미만 단역 수 / 그 차이 |
| minor_word_share | 단역 단어 비율 |
| speech_ratio | 단어 구간 합집합 ÷ 영상 길이 |
| chars_per_sec | 발화 중 초당 글자 수 (말 빠르기) |
| turns_per_min | 분당 화자 전환 수 |
| overlap_share | 다른 화자 단어와 시간이 겹치는 단어 비율 |
| whisper_share / loud_share | `design/volume.py` 기준 속삭임 / 큰 소리 단어 비율 |
| reviewed | 영상 리뷰가 화자를 정했는지 |
| character_confidence | 화자 → 캐릭터 판단의 평균 확신도 |

수치 특징은 3분위(하·중·상)로 나눠 평균을 낸다. 값이 거의 하나뿐인 특징은 건너뛴다.
