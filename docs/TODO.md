# TODO

남은 과제. 측정은 [evaluation/README.md](../evaluation/README.md).

## STT·화자 분리

- **디코딩 옵션** ([stt.py](../src/hearing_to_seeing/stt.py)): `temperatures`·`hotwords`·`repetition_penalty`가 WhisperX 배치 디코딩에서 적용되지 않음. 반복 루프를 디코더에서 막으려면 서버에 temperature fallback 경로가 필요함.
- **Gemini 한도** ([review.py](../src/hearing_to_seeing/review.py)): 화자 정확도는 영상 검토가 있으면 0.92 안팎, 없으면 0.804. 무료 티어 한도(프로젝트·모델당 하루 20회)가 차면 0.804로 떨어짐. 유료 티어가 대안.
- **짧은 발화 화자**: 1초 미만 발화는 목소리로 확인할 수 없어 리뷰 판단에 달려 있음.
- **gold 외 영상 검증**: 측정은 gold 클립에만 근거함.
- **긴 공백 뒤 타이밍**: 긴 공백 뒤 대사 시작 시각이 어긋남.

