# 현장 안전 AI 검증과 RK3588 진단

## 기능별 정답 대조

[재학습 기록](retraining_ko.md)의 평가를 마친 뒤 사진 8건과 넘어짐 영상 1건을 성공 사례로 선별했다. 이 사례 수로 정확도를 추정하지 않는다. 인원수와 안전모는 같은 사진을 사용했다. 구역은 사람 박스 하단 중앙점으로 판단한다. PPE 미착용 단정, 중장비와의 거리 측정, 자동 경보는 검증 범위에서 제외했다.

[데이터 준비](retraining_run.md) 후 FFmpeg와 실험 환경에서 아래처럼 실행한다. DATA에는 site-data, earth-data, photos, fall.zip이 필요하다. WEIGHTS에는 ONNX 3개와 sha256.json 및 metrics 폴더가 있어야 한다. 사진 원본과 가중치 해시를 확인하고 새로 추론한다. 기존 모델 수치는 저장한 before에서, 영상 점수는 동일 출연자를 학습에서 제외한 fall-results.json에서 읽는다. 사진은 해당 항목의 모든 정답과 예측이 IoU 0.50 이상으로 일대일 대응해야 한다.

```bash
python -m src.feature_gallery DATA WEIGHTS
```

생성된 features.html은 오프라인에서 열 수 있다. 지정 구역 폭을 바꾸면 현재 사진만 다시 계산한다. 사진과 영상은 로컬 연구용으로 유지한다.

## 기존 변환 파일과 재생 속도

두 best.rknn은 SHA-256이 동일하다. befafd4eb44e6d231077160caf56bcbeb35c558e59b4e140978c06b80b51e90e

컨테이너에서 rk3588, 2.3.2, RKNN_OP_NNBG, 입력 1×3×640×640, 출력 1×54×8400 및 1×32×160×160을 확인했다. 기존 학습 기록은 YOLOv8s-seg다. 저장된 그래프만으로 과거 실행 장치를 알 수 없다. videos_output/result_output.avi의 192프레임에서 좌측 상단의 0.9 FPS 표시는 고정되어 있다. 파일은 20 FPS로 재생되고 비교한 입력은 24 FPS다. 당시 실행용 test_npu.py가 없어 표시값의 산식을 모른다.

## 보드에서 실행

[Rockchip RKNN](https://github.com/airockchip/rknn-toolkit2)용 Linux RK3588과 일치하는 드라이버, RKNN Toolkit Lite2, Python 3.10 이상, NumPy와 OpenCV가 필요하다. [Radxa Orion O6](https://docs.radxa.com/en/orion/o6)는 CIX P1을 사용하므로 대상에서 제외한다. 다음 명령은 저장소 또는 동봉한 진단 묶음의 최상위에서 실행한다.

```bash
cat /proc/device-tree/model
cat /proc/device-tree/compatible
model=orion_deploy/best.rknn
video=orion_deploy/videos_input/Construction_Site_Accident_Video.mp4
python3 -m src.edge_probe "$model" "$video" --frames 48 --report auto.json
python3 -m src.edge_probe "$model" "$video" --frames 48 --cores all --report all.json
python3 -m src.edge_probe "$model" "$video" --frames 48 --report saved.json --save check.mp4
```

기존 결과 파일은 덮어쓰지 않는다. 지원 장치가 확인되지 않거나 NPU 초기화가 실패하면 중지한다. SDK와 부하 정보는 읽을 수 있는 경우만 기록한다. 실행 중 다른 터미널에서 읽기 권한이 있으면 `watch -n 0.5 cat /sys/kernel/debug/rknpu/load`로 부하를 대조한다. 한 번 읽은 부하로 사용률을 단정하지 않는다.

- 먼저 check.mp4와 first_hits를 원본 ONNX와 대조한다. 기존 RKNN 정규화 설정은 미확인이다. 기본 입력은 RGB NHWC uint8이며 필요하면 별도 파일명으로 --input-mode unit을 시험한다. 정규화와 출력 좌표가 동일한지 검증하기 전에는 정확도 비교에 쓰지 않는다.
- 준비 추론 3회 후 같은 입력을 반복한 fixed_input과 영상 루프의 stages를 분리했다. inference는 런타임 호출과 데이터 전달을 포함한다. read, prepare, boxes, draw_encode의 평균·중앙값·95백분위를 보고 병목을 찾는다. boxes는 클래스별 NMS까지 포함하고 마스크 복원·화면 표시·위험 규칙을 제외한다. 실제 서비스와 부하가 다르다.
- 출력 파일은 원본 재생률을 유지한다. throughput_fps는 영상 루프 시작부터 인코더 종료까지 걸린 시간으로 계산한다. 24 FPS 실시간 처리는 전체 프레임당 약 41.7 ms 이내여야 한다.

## PC 참고 측정

Windows ONNX Runtime CPU 2스레드, OpenCV 1스레드, 동일 1280×720 영상 첫 48프레임, 박스와 MP4 저장 포함. 1회 측정이며 시스템 부하에 민감하다. 모델별 독립 실행값을 합산해 동시 실행 속도로 해석할 수 없다.

| 모델 | 입력 | 평균 추론 ms | 박스 후처리 ms | 그리기·저장 ms | 처리 FPS |
|---|---:|---:|---:|---:|---:|
| 기존 YOLOv8s-seg | 640 | 1746.0 | 89.2 | 34.5 | 0.52 |
| 사람·보호구·지게차 YOLOv8n | 640 | 334.0 | 12.1 | 26.8 | 2.47 |
| 중장비 YOLOv8n | 416 | 131.7 | 3.2 | 20.4 | 5.75 |
| 개구부 YOLOv8n | 512 | 240.2 | 1.5 | 25.3 | 3.38 |

재현 시 모델과 --profile을 archive, site, earth, void 중 맞는 값으로 지정한다. 새 3개 모델은 ONNX이고 RKNN으로 변환하지 않았다. 실제 보드 FPS는 미측정이다.

```bash
python -m src.edge_probe models/best.onnx orion_deploy/videos_input/Construction_Site_Accident_Video.mp4 --backend cpu --profile archive --frames 48 --save archive.mp4 --report archive.json
```
