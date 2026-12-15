# 작업자 인원 집계 CPU 재현

기존 `src/people_count.py`는 작업자(0)와 신호수(1)를 신뢰도 0.25에서 함께 셉니다.
보존 ONNX의 새 `--count-people`은 같은 클래스와 점수 기준을 쓰는 선택 옵션입니다.
원본 Windows GUI, 모델 형식, 영상 리사이즈가 달라 원본과 완전히 동일하다고 보지 않습니다.
기본 구조물·넘어짐 출력은 바뀌지 않습니다.

`people`에는 프레임별 `worker`, `signal_man`, `total`, 정규화 박스 `boxes`가 있습니다.
이는 박스 수로, 이동 궤적이나 여러 프레임에 걸친 고유 인원 수가 아닙니다.
클래스 간 서로 겹치는 검출이 중복 집계될 수 있고, 0은 **모델이 사람을 검출하지 못했다**는
뜻이지 현장이 비었거나 안전하다는 뜻이 아닙니다.

## 동일 파일로 검증

아래 두 영상은 [Pexels 이용 조건](https://www.pexels.com/license/)을 확인해 검증에 사용했고,
저장소에는 원본 영상을 넣지 않았습니다. 게시자 원본을 받고 SHA-256이 정답 파일과
일치하는지 확인합니다. 다른 해상도나 재인코딩 파일은 기존 결과와 직접 비교하지 않습니다.

| 영상 | 1부터 센 표본 프레임 | 사람이 센 인원 | 보존 ONNX 출력 |
|---|---|---:|---|
| [8964295, Mikael Blomkvist](https://www.pexels.com/video/engineer-and-a-worker-looking-at-the-camera-8964295/) | 1, 31, 61, 91 | 매 프레임 2 | 0, 0, 0, 0 |
| [8829702](https://www.pexels.com/video/a-man-walking-in-the-construction-site-8829702/) | 61, 91 | 매 프레임 1 | 0, 0 |

영상 2개에서 판별 가능한 6프레임만 수동으로 셌습니다. 두 번째 영상 초반의 가림이 심한
프레임은 제외했습니다. 정확한 인원수 **0/6**, 과소 집계 **6/6**(절대오차 평균 1.67명).
일반 사람 수를 세었으며 신호수 역할은 판별하지 않았습니다. 이 표본은 전체 데이터,
학습과의 완전 분리, 실제 운영 또는 위험구역 침입 성능을 보증하지 않습니다.
이 결과에 맞춰 임계값이나 기본 모델을 바꾸지 않았습니다.

```bash
python -m pip install -r requirements-inference.txt
python src/infer_onnx.py --input /path/to/8964295.mp4 --max-frames 91 --count-people > count.jsonl
python -m src.evaluate_people_counts --manifest docs/people-count/8964295.expected.json --trace count.jsonl
```

두 번째 영상도 번호만 바꾸어 재현할 수 있습니다. 평가 도구는 영상 또는 모델 해시,
중복·누락 프레임이 맞지 않으면 결과를 내지 않습니다. 다음 검증에서 별도 사람 모델을
같은 두 영상 및 별도로 남긴 추가 장면과 비교하고, 신호수 구분과 위험구역 판정은 따로 평가해야 합니다.
