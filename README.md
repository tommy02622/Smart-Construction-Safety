# Smart Construction Safety

YOLOv8 기반 건설 현장 위험 요소 탐지 프로젝트입니다. 산업 현장 이미지와 영상에서 개구부, 불량 덮개, 작업자 및 중장비 주변 상황을 확인하는 PC용 탐지 프로그램을 구현했습니다.

2025 탄소중립 INNOVATION ACADEMY 5기 최우수상 수상작입니다.

## 담당 작업

- 프로젝트 구조 설계와 안전 이미지 데이터셋 탐색 및 구성
- 데이터 라벨링, YOLOv8 탐지·세그멘테이션 모델 학습 및 튜닝
- 학습 모델을 이미지와 영상에 적용하는 프로그램 구현 및 결과 확인
- Orion Board용 RKNN 모델 변환과 보드 탑재 시도

발표자료 제작과 최종 발표를 제외한 기술 작업을 담당했습니다.

## 저장소 구성

| 경로 | 내용 |
| --- | --- |
| [`src/`](src/) | 위험 구역, 개구부, 인원 및 중장비 관련 PC 추론 코드 |
| [`models/`](models/) | 학습 모델과 ONNX/RKNN 변환 파일 |
| [`training_results/`](training_results/) | 학습 로그 및 라벨 분포 |
| [`runs/segment/`](runs/segment/) | 이미지·영상 탐지 결과 |
| [`videos_input/`](videos_input/) | 테스트 입력 영상 |
| [`videos_output/`](videos_output/) | PC 추론 결과 영상 |
| [`orion_deploy/`](orion_deploy/) | 보드 탑재를 위해 준비한 RKNN 파일 |

## 확인 가능한 결과

- [위험 요소 탐지 이미지](runs/segment/predict3/H-220805_A26_N-03_001_0001.jpg)
- [라벨 분포](training_results/labels.jpg)
- [PC 영상 추론 출력](videos_output/output_hazard.mp4)
- [학습 결과 CSV](training_results/results.csv)

## 실행 범위

`src/`의 스크립트는 PC 환경에서 작성되었으며 모델·영상 경로가 당시 로컬 경로로 지정되어 있습니다. 다른 컴퓨터에서 실행하려면 각 스크립트의 경로를 현재 저장소 위치에 맞게 변경해야 합니다. 공개 저장소에는 전체 학습 데이터셋이 포함되어 있지 않습니다.

`.rknn` 파일은 변환 산출물이지만, Orion Board에서의 최종 실행·FPS·전력 측정 완료를 뜻하지 않습니다. 온디바이스 동작은 탑재를 시도한 단계로 구분합니다.

## 정량 평가 도구 (포트폴리오 개선)

모델 실행과 분리해, 사람이 검수한 프레임별 정답과 같은 프레임의 예측 결과를 비교합니다.
별도 설치 없이 Python 3.9 이상에서 동작합니다. 저장소의 기존 학습 파일은 읽거나 실행하지 않습니다.

```bash
python src/evaluate_hazards.py --truth examples/hazard_truth.synthetic.jsonl --predictions examples/hazard_predictions.synthetic.jsonl
python -m unittest discover -s tests -v
```

예제 3프레임은 **동작 확인용 합성 데이터**입니다. 기본값(신뢰도 0.25, IoU 0.50)에서 TP 1 / FP 2 / FN 1, 정밀도 33.3% / 재현율 50.0%를 반환합니다. 이 수치는 모델 성능이 아닙니다.

### 보유 데이터에서 평가하는 방법

1. 학습에 쓰지 않은 영상·현장으로 평가 세트를 고정합니다. 같은 영상의 인접 프레임이 학습과 평가에 동시에 들어가지 않도록 합니다. 위험이 없는 프레임도 포함합니다.
2. JSONL의 각 줄에 하나의 `frame` ID와 `objects` 배열을 적습니다. 별도의 예측 JSONL에는 동일 ID와 `predictions` 배열을 적습니다. 객체의 `xyxy`는 전체 프레임 기준으로 정규화한 `[x1,y1,x2,y2]`이며, 예측에는 `score`를 추가합니다. 대상 클래스는 기존 코드와 같은 11·13·14·15·16번입니다. 해당 객체가 없으면 빈 배열을 넣고 프레임은 생략하지 않습니다.
3. `--iou`, `--score`로 기준을 명시하고 결과 JSON을 보관합니다. 예측은 점수 높은 순으로 같은 프레임·클래스의 아직 매칭되지 않은 정답과 겹침을 비교합니다. 중복 검출은 오탐으로 잡힙니다. 전체·클래스별 TP/FP/FN과 정밀도·재현율을 출력하며 분모가 0인 경우 숫자 대신 `null`로 표시합니다.
4. 실제 결과를 공유할 때는 평가 영상 수와 추출 규칙, 정답 개수, 고정 모델 버전, 임계치, 대표 오탐/미탐을 같이 기록합니다. 임계치 선택에 쓴 영상과 최종 보고 영상은 분리합니다.

이 도구는 **프레임별 박스 평가**용이며 마스크·이벤트 단위 성능, 실시간 처리 속도, Orion Board/NPU 구동, 현장 안전성은 검증하지 않습니다.
