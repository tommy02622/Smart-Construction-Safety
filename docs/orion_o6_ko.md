# Orion O6 전용 변환과 X2 시뮬레이션

**YOLOv8n 3개를 CIX P1용으로 변환해 패키지 내부의 실행 그래프를 시뮬레이션했다. 실물 보드에서 측정한 FPS는 없다.** 기존 RK3588용 RKNN은 사용하지 않았다. 넘어짐은 광학 흐름과 로지스틱 회귀를 쓰는 별도 CPU 작업으로 이번 범위에서 제외했다.

## 무엇을 검증했나

[Radxa의 O6용 SDK](https://docs.radxa.com/en/orion/o6/app-development/artificial-intelligence/env-setup)와 [YOLOv8n 예제](https://docs.radxa.com/en/orion/o6/app-development/artificial-intelligence/Vision/yolov8n)를 기준으로 Linux x86-64에서 CixBuilder 6.1.3407.2를 사용했다. 타깃은 X2_1204MP3이며 각 모델의 학습용 사진 32장으로 보정했다. 내부 정수 연산과 FP16을 섞었다. 입력은 RGB NCHW uint8, 출력은 FP16이다. 공식 EngineInfer는 입력을 양자화하므로 이 경로에선 0~1 float32를 전달한다.

| 파일 | 입력 | 출력 | 컴파일 오류 / 경고 | 사진 2장 대응 | 공통 영상 첫 프레임 대응 |
|---|---|---|---:|---:|---:|
| site.cix | 640×640 | 1×10×8400 | 0 / 52 | 21/21 | 5/5 |
| earth.cix | 416×416 | 1×7×3549 | 0 / 38 | 3/3 | 1/3 |
| void.cix | 512×512 | 1×5×5376 | 0 / 46 | 1/1 | 양쪽 0개 |

변환 후 CIX 파일을 SDK cixpack으로 풀고 원본 컨테이너에 포함된 ELF와 바이트가 일치하는지 확인했다. AIPUJob과 libaipu_simulator_x2.so에서 이를 실행했다. 보드의 NOE 런타임, 카메라, 전력, 발열과 실시간 처리 성능은 검증하지 않았다. 최적화 단계의 자료형 및 타일링 관련 경고 등은 로컬 증거 묶음에 기록했다.

[비교 원자료](orion_parity.json)에는 입력과 모델의 해시, 박스 좌표, 검출 점수와 시뮬레이션 시간이 있다. 사진은 앞서 검토한 예시와 음성 사례를 포함한 6장이다. 각 모델에 2장씩, 같은 영상 0번 프레임을 각각 한 번씩 넣어 총 9회 비교했다. 클래스별 NMS 0.45 후 동일 클래스끼리 IoU 0.50 이상으로 일대일 대응시켰다. 검출 기준은 보호구 0.35, 나머지 0.25다.

**ONNX 박스 33개 중 31개가 대응했고 새로 추가된 박스는 없었다.** 이는 출력 보존 여부만 나타낸다. 정답 기준 정확도와 현장 재현율은 별도 평가가 필요하다. 사진 6장에서 박스 수가 유지됐지만 굴착기 사진의 최고 점수는 0.960에서 0.559로 하락했다. 영상 첫 프레임에는 Veo 표시가 있다. 육안으로 본 굴착기 팔 부근의 추가 박스(0.273)와 왼쪽 트럭(0.253)이 변환 후 사라졌고 굴착기 본체는 0.422에서 0.254로 하락했다. 이 프레임에 사람이 검수한 전체 정답은 없다. 단일 장면에 맞춰 임계값을 낮추지 않았다.

버킷 부근에 사람으로 표시한 박스가 양쪽에 남아 있다. 육안으로 오탐이 의심되며 두 출력의 일치가 실제 정답을 보장하지 않는 사례다. 중장비 모델에서 FP16 선호 범위를 164–181에서 130–181로 넓힌 추가 후보도 컴파일했다. 첫 프레임의 시뮬레이션이 6분을 넘어 중단했다. 점수 회복과 속도 개선은 확인되지 않아 기본 패키지에서 제외했다.

## 프레임 처리량 해석

시뮬레이터에서 측정한 실행 시간은 프레임당 약 59~162초다. 호스트 부하와 동시 실행에 영향을 받는 기능 검증 시간이다. 실제 영상의 연속 프레임 성능은 측정하지 않았다.

SDK aipuestimator로 각 양자화 그래프의 183개 노드 추정 사이클을 더했다. [CIX 예제의 1,200MHz 조건](https://github.com/cixtech/ai_model_hub/blob/main/models/ComputeVision/Object_Detection/onnx_yolo_v3/ReadMe.md)을 가정하고 노드와 모델이 모두 직렬로 실행된다고 단순 계산했다. 해당 예제의 다른 모델 속도는 사용하지 않았다.

| 모델 | 노드 추정 사이클 합 | 단순 환산 ms |
|---|---:|---:|
| site | 55,812,378 | 46.51 |
| earth | 10,689,521 | 8.91 |
| void | 27,770,448 | 23.14 |
| 합계 | 94,272,347 | 78.56 |

직렬 가정에서 초당 약 12.7회에 해당한다. 이 값은 O6의 FPS 예측치나 상한·하한으로 사용할 수 없다. 예를 들어 site의 Concat_3 한 노드가 전체 추정 사이클의 약 88%를 차지한다. 컴파일 후 실제 타일링과 병렬성, 메모리 대역폭, 클록 변화, CPU 후처리, 영상 입출력은 단순 합산으로 재현되지 않는다. 24 FPS 달성이나 과거 0.9 FPS 문제 해결 여부는 실기에서 확인해야 한다.

## 재현

[학습 데이터와 가중치 준비](retraining_run.md) 후 아래 순서로 실행한다. WORK는 새 작업 디렉터리다. CIX 빌드 단계에는 Linux x86-64, Python 3.10, Graphviz, CixBuilder, SDK의 libtinfo5 등이 필요하다. 실행한 환경은 WSL2 Ubuntu 22.04로 CPU용 torch 2.7.0, torchvision 0.22.0, tensorflow-cpu 2.14.0, numpy 1.24.3, ONNX 1.17.0을 사용했다. SDK tar.gz SHA-256은 ab35aa0141f9354debea286d2e31ad9a46ffe8d9870f5a0128c4c93b8ef013a1이다.

```bash
python -m src.orion_prepare DATA WEIGHTS WORK/inputs --video orion_deploy/videos_input/Construction_Site_Accident_Video.mp4
bash scripts/orion_build.sh WORK
python -m src.orion_check WORK WEIGHTS parity.json
```

## 실물 보드 측정

배포 묶음의 최상위에서 실행한다. Radxa 공식 환경의 libnoe와 CIX ai_model_hub_25_Q3의 utils.NOE_Engine이 필요하다. 아래 경로는 실제 설치 위치에 맞춘다. 패키지에는 모델, 결과 JSON과 NoE 전용 벤치마크, 비교 영상이 있다. Python 경로에 공식 모델 허브가 없으면 실행이 중단된다. CPU 대체 경로는 없다.

```bash
export PYTHONPATH=/path/to/ai_model_hub_25_Q3:$PYTHONPATH
for task in site earth void all; do
    python3 -m src.orion_board Construction_Site_Accident_Video.mp4 --task "$task" --frames 192 --report "o6-$task.json"
done
```

준비 추론 3회 후 읽기·전처리·NPU 호출·박스 처리를 포함한 처리량과 지연 중앙값·95백분위를 남긴다. 저장·표시·넘어짐은 제외한다. all에서는 세 모델을 매 프레임 순서대로 실행한다. 첫 프레임 박스를 parity.json과 비교하고, 현장 적용 전 장시간 연속 영상으로 누락과 발열을 별도 점검한다.
