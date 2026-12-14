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
python src/evaluate_hazards.py --truth examples/hazard_truth.synthetic.jsonl --predictions examples/hazard_predictions.synthetic.jsonl --unbound-fixture
python -m unittest discover -s tests -v
```

예제 3프레임은 **동작 확인용 합성 데이터**입니다. 기본값(신뢰도 0.25, IoU 0.50)에서 TP 1 / FP 2 / FN 1, 정밀도 33.3% / 재현율 50.0%를 반환합니다. 이 수치는 모델 성능이 아닙니다.

### 보유 데이터에서 평가하는 방법

1. 학습에 쓰지 않은 영상·현장으로 평가 세트를 고정합니다. 같은 영상의 인접 프레임이 학습과 평가에 동시에 들어가지 않도록 합니다. 위험이 없는 프레임도 포함합니다.
2. JSONL의 각 줄에 하나의 `frame` ID와 `objects` 배열을 적습니다. 별도의 예측 JSONL에는 동일 ID와 `predictions` 배열을 적습니다. 객체의 `xyxy`는 전체 프레임 기준으로 정규화한 `[x1,y1,x2,y2]`이며, 예측에는 `score`를 추가합니다. 대상 클래스는 기존 코드와 같은 11·13·14·15·16번입니다. 해당 객체가 없으면 빈 배열을 넣고 프레임은 생략하지 않습니다.
3. 정답의 각 줄에 사람이 검수한 원본 파일의 소문자 SHA-256(`sha256sum`)을 `source_sha256`으로, 디코딩 순서(첫 프레임은 1, 단일 이미지는 1)를 `source_frame`으로 기록합니다. 예측 파일은 같은 정보를 추론 시 기록하며, 모든 줄이 하나의 `model_sha256`을 사용해야 합니다. 파일명·프레임 ID가 같아도 원본 해시나 순서가 다르면 채점하지 않습니다. 정답에 예측 파일의 해시를 복사하지 말고 검수한 파일에서 직접 계산하세요.
4. `--iou`, `--score`로 기준을 명시하고 결과 JSON을 보관합니다. 예측은 점수 높은 순으로 같은 프레임·클래스의 아직 매칭되지 않은 정답과 겹침을 비교합니다. 중복 검출은 오탐으로 잡힙니다. 전체·클래스별 TP/FP/FN과 정밀도·재현율을 출력하며 분모가 0인 경우 숫자 대신 `null`로 표시합니다.
5. 실제 결과를 공유할 때는 평가 영상 수와 추출 규칙, 정답 개수, 고정 모델 버전, 임계치, 대표 오탐/미탐을 같이 기록합니다. 임계치 선택에 쓴 영상과 최종 보고 영상은 분리합니다.

이 도구는 **프레임별 박스 평가**용이며 마스크·이벤트 단위 성능, 실시간 처리 속도, Orion Board/NPU 구동, 현장 안전성은 검증하지 않습니다.

## 헤드리스 CPU 추론 (포트폴리오 개선)

기존 Windows 경로와 GUI를 전제로 한 코드는 원본으로 보존했습니다. 새 CLI는 GitHub에 보관한
YOLOv8-seg ONNX를 사용해 이미지 또는 동영상의 위험 후보 박스를 프레임별 JSONL로 기록합니다.
마스크, 음성, 경보 전달, 실시간 카메라 및 현장 안전 제어는 구현 범위에 포함하지 않습니다.

Python 3.12에서 검증한 실행 예시:

```bash
python -m pip install -r requirements-inference.txt
python src/infer_onnx.py --smoke
python src/infer_onnx.py --input path/to/reviewed.mp4 --frame-prefix reviewed --max-frames 300 > predictions.jsonl
python src/evaluate_hazards.py --truth reviewed_truth.jsonl --predictions predictions.jsonl
python -m unittest discover -s tests -v
```

- **모델 검증:** 저장소 커밋 23004b331798909406cd9baee02178a1b368e005의 models/best.onnx
  (Git blob a8f885e5c76007964034f92edea5ff0c8edeb6dd)를 사용합니다.
  CLI는 고정 SHA-256과 입력·출력 형식이 일치해야만 CPU로 추론합니다. 검토한 모델은 ONNX opset 19,
  표준 연산과 내부 가중치만 사용합니다. .pt 가중치를 읽지 않습니다.
- **구조물 위험:** 기존 클래스 11·13·14·15·16을 유지하며 기본 점수는 0.25입니다.
  비율을 유지해 입력을 맞추고, 추론 좌표를 원래 이미지로 복원한 뒤 같은 클래스의 중복 박스를 제거합니다.
  JSON의 predictions 배열은 위 평가 도구에 바로 입력할 수 있습니다. 정답에는 동일한 프레임 ID가 필요합니다
  (예: reviewed/000001). 관련 항목이 없는 프레임도 남깁니다.
- **넘어짐:** 기존 스크립트는 worker/signal_man 박스의 가로/세로가 0.8보다 크면 한 프레임에서 표시했습니다.
  새 경로는 보존 모델의 명시적 person_fallen(클래스 17)만 사용합니다. 기본 점수 0.35, 연속 3프레임에서
  박스 IoU 0.4 이상으로 연결될 때 confirmed가 true가 됩니다. 단일 이미지에서는 기본값으로 확정하지 않습니다.
  이 값은 검증 데이터가 없는 시작값이며, 빠른 움직임·프레임 누락·가림·낮은 FPS에서 미탐이나 지연이 생길 수
  있습니다. confirmed는 연속 조건을 만족했다는 뜻이지 실제 사고가 확정됐다는 뜻이 아닙니다.
- **검증 범위:** 실제 ONNX 모델과 합성 회색 입력을 사용해 CLI를 실행했습니다. 합성 텐서 테스트로 클래스,
  좌표 복원, 중복 억제, 일시 후보 및 가림 뒤 초기화를 확인했습니다. 실제 위험 영상에서 기존 규칙 대비
  정확도가 올랐는지, 실시간 FPS나 NPU 성능은 아직 측정하지 않았습니다.

다음 검증에서는 같은 승인된 영상을 두 방식으로 처리해 구조물별 정밀도·재현율과, 넘어짐 사건 단위의
미탐·오탐·감지 지연을 기록합니다. 넘어짐과 쪼그려 작업하기 등 정상 동작을 함께 포함하고 검증용 영상과
임계값 조정용 영상을 분리합니다.
 
## 굴착기 마스크와 영상상 원형 추적
 
보존 ONNX의 정규화 박스 좌표 디코딩을 수정했습니다. 실제 굴착기 영상에서 분할 마스크 복원과 원형 추적을
비교한 [검증 기록](docs/excavator_tracking.md), 가지치기 전/후 도형 수치를 제공합니다. 영상상의 픽셀 원은
작업 반경이나 안전거리로 사용하지 않습니다. [구조 위험 데이터 준비](docs/structural_71407.md)는 별도 작업입니다.

### 넘어짐 이벤트 비교

[넘어짐 평가 재현 절차](docs/fall_pilot.md)에서 기존 박스 비율에 기반한
이식용 비교군과 클래스 17 경보를 같은 영상으로 평가합니다. 연출 영상의
이벤트 검증이며, 개구부 등 구조물 박스 평가와 별개입니다.
