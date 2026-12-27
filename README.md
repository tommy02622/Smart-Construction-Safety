# Industrial Safety Vision

**건설 현장 위험 탐지와 온디바이스 모델 변환**

2025 탄소중립 INNOVATION ACADEMY 5기 최우수상 · 팀 프로젝트

[영상과 성능 그래프](https://tommy02622.github.io/ai-project-portfolio/safety.html) · [모델별 전후 비교](docs/retraining_ko.md) · [Orion O6 검증](docs/orion_o6_ko.md) · [전체 실행 기록](EXPERIMENTS.md)

![기존 방식과 재학습 후 작업자, 개구부, 지게차, 넘어짐 재현율](docs/portfolio.svg)

## 담당한 일

현장별 탐지 시나리오를 정하고, 공개 이미지를 선별해 데이터셋을 구성했다. 라벨링, YOLOv8 학습 및 튜닝, PC용 이미지·영상 추론, 초기 RK3588용 RKNN 변환을 맡았다. 이후 개구부와 덮개의 혼동, 작은 보호구 누락, 넘어짐 오탐을 분석하고 탐지 모델 세 개와 영상 분류기를 별도로 검증했다.

| 작업 | 방법 | 결과 |
|---|---|---|
| 지정 구역 진입 | 작업자 박스 하단 중앙점과 구역 좌표 비교 | [구역 재생](docs/custom_zone_replay.md) · [PC 출력 예시](videos_output/output_custom_zone.mp4) |
| 개구부 | YOLOv8n · 512 입력 | 별도 사진 27장에서 정탐 4 → 11, 오탐 1 → 3 |
| 작업자·보호구 | YOLOv8n · 640 입력 | 검증 사진 200장에서 작업자 재현율 31.4% → 87.9% |
| 굴착기·덤프트럭 | YOLOv8n · 416 입력 | 각각 67장과 34장에서 재현율 65.2%, 66.7% |
| 넘어짐 | 광학 흐름 78개 특징 + 로지스틱 회귀 | 4명, 영상 160개에서 사람 단위 교차검증 정확도 86.25% |

[로그 및 측정값](docs/retraining.json) · [기능별 예시와 검증 절차](docs/feature_audit_ko.md) · [학습 데이터 준비](docs/retraining_run.md)

개구부는 근사 라벨을 사용했고 장소 간 중복 여부를 확인하지 못했다. 넘어짐 수치는 전체 영상 단위 결과다. 영상 위의 경고는 검토용 시각화다. 실제 사고 예방률이나 현장 경보 지연은 검증 범위 밖이다.

## Orion O6 / CIX P1

```mermaid
flowchart LR
    A[YOLOv8n] --> B[ONNX]
    B --> C[CixBuilder 보정과 컴파일]
    C --> D[CIX 패키지]
    D --> E[X2 시뮬레이션]
    E --> F[박스와 점수 대조]
    B --> F
```

사진 6장과 공통 영상 첫 프레임에서 **ONNX 검출 박스 33개 중 31개가 변환 후 대응**했다. 중장비 박스 두 개가 사라졌다. 이 비교는 변환 전후 출력이 얼마나 유지되는지 평가한다. 실물 보드 FPS, 전력, 발열은 측정하지 않았다. 초기 RKNN 파일은 RK3588용이다.

## 코드와 재현

| 살펴볼 내용 | 위치 |
|---|---|
| 추론과 비교 | [재학습 모델 추론](src/use_retrained.py) · [평가](src/replay_retrained.py) |
| 영상 검토 | [넘어짐 점수](src/fall_review.py) · [기능별 화면](src/feature_gallery.py) |
| 보드 검증 | [시뮬레이터](src/orion_sim.py) · [박스 원자료](docs/orion_parity.json) · [실기 벤치마크](src/orion_board.py) |

```sh
python -m pip install -r requirements-inference.txt
python -m unittest discover -s tests -q
```

추가 학습 및 CIX 실험은 [재학습 절차](docs/retraining_run.md)와 [Orion O6 환경 설정](docs/orion_o6_ko.md)을 따른다. 연구용 원본과 후속 가중치, 전용 SDK는 별도로 준비해야 한다. 기존 모델과 과거 검증 기록은 [기술 기록](EXPERIMENTS.md)에서 확인할 수 있다.
