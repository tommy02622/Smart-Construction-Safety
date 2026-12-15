# 사람 자세 기반 넘어짐 경보 비교

실험 CLI입니다. 기존 설치·경보·개구부 동작은 바꾸지 않습니다. 사람 후보가
겹치지 않고 한 명으로 식별되는 경우만 검사합니다. 카메라 영상에서 어깨와
골반 관절을 읽고, 짧은 시간에 몸통 중심이 아래로 이동한 뒤 옆으로 기운
자세가 유지될 때 경보를 시작합니다. 관절을 신뢰할 수 없거나 여러 사람이
경쟁하는 프레임은 `unknown`이며 정상으로 분류하지 않습니다.
앞뒤로 넘어지는 등 화면상 몸통이 수평으로 보이지 않는 사건과 가림은
놓칠 수 있습니다. CCTV 현장·다중 인물·안전 제어에 사용하는 설정이 아닙니다.

## 고정 입력

- 모델: OpenCV Zoo MediaPipe [사람 검출](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/person_detection_mediapipe),
  [자세 추정](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/pose_estimation_mediapipe),
  디렉터리 라이선스 Apache 2.0. 두 `_2023mar.onnx` FP32 원본 파일의 해시와
  입출력 형식을 CLI에서 확인합니다. 사람 검출 앵커 2,254개는 공식 참조값과
  전체 대조했습니다. 제3자 영상·가중치를 이 커밋에서 배포하지 않습니다.
- 영상: [GMDCSA24 저자 배포본](https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos/tree/5abac7693229900cf80f722e878fbb119211fc1c), Alam 등, *Data in Brief* 57 (2024).
  아래 경로를 재인코딩하지 않고 받아 왼쪽 이름으로 저장합니다.
- 참가자 1 자료에서 작동을 확인한 다음 기준과 입력 파일을 고정했습니다.
  참가자 2·3은 이 기준 확인에 쓰지 않았습니다. 두 사람의 평가 영상은 같은
  실내에서 연출한 자료라, 사람 분리를 여러 현장·카메라로 검증했다는 뜻은
  아닙니다. 영상과 CSV의 넘어짐 시작 시점을 대조했습니다.

| 로컬 이름 | 원본 경로 | 동작 |
|---|---|---|
| gm-2-Fall-01.mp4 | Subject 2/Fall/01.mp4 | 옆으로 넘어짐, 1.4초 |
| gm-2-ADL-03.mp4 | Subject 2/ADL/03.mp4 | 침대 정리 후 눕기 |
| gm-2-ADL-04.mp4 | Subject 2/ADL/04.mp4 | 허리 굽히기 |
| gm-3-Fall-04.mp4 | Subject 3/Fall/04.mp4 | 걷다 뒤로 넘어짐, 1.2초 |
| gm-3-ADL-04.mp4 | Subject 3/ADL/04.mp4 | 바닥 물건 집기 |

## 실행

Python 3.12, FFmpeg의 `ffprobe`, 저장소의 CPU 추론 의존성이 필요합니다.

```bash
python -m pip install -r requirements-inference.txt
mkdir -p archived pose
for clip in gm-2-Fall-01 gm-2-ADL-03 gm-2-ADL-04 gm-3-Fall-04 gm-3-ADL-04; do
  python src/infer_onnx.py --input "media/$clip.mp4" --frame-prefix "$clip" \
    --compare-aspect-fall --max-frames 3000 > "archived/$clip.jsonl" || exit 1
  python src/pose_fall.py --input "media/$clip.mp4" \
    --person-model models/person_detection_mediapipe_2023mar.onnx \
    --pose-model models/pose_estimation_mediapipe_2023mar.onnx \
    > "pose/$clip.jsonl" || exit 1
done
python src/evaluate_pose_fall.py --manifest docs/pose_fall_manifest.json \
  --media-dir media --archive-dir archived --pose-dir pose
```

세 방식에 같은 원본과 같은 재생 시각을 사용합니다. 시작 시점 이전부터
계속 울린 경보는 탐지로 세지 않습니다. 넘어짐이 없는 영상에서는 새 경보의 시작점을
오경보로 기록합니다. 지연은 영상 시각으로 계산하며 실제 처리 지연, FPS,
전력 및 보드 성능을 뜻하지 않습니다. `longest_unknown_seconds`은 영상에서
연달아 확인하지 못한 시간이며 마지막 프레임 타임스탬프까지만 계산합니다.

## 고정 홀드아웃 결과 (실내 연출 5개, 1,243프레임)

| 방식 | 넘어짐 검출 | 일반 동작 오경보 시작 | 넘어지기 전 오경보 시작 |
|---|---:|---:|---:|
| 기존 비율 규칙의 ONNX 이식 | 0/2 | 4건 (영상 2/3) | 1건 |
| 기존 모델의 클래스 17 연속 확인 | 0/2 | 0건 | 0건 |
| 자세 기반 실험 | 2/2 | 0건 | 0건 |

자세 기반 경보의 첫 탐지 지연은 각각 **1.208초**, **1.249초**였습니다.
판정 유보는 전체 50/1,243프레임, 연속 최장 0.304초였습니다. 결과와
클립별 판정은 [원본 JSON](pose_fall_results.json)에 있습니다. 기존
프로젝트의 넘어짐 데모에서도 클래스 17의 경보는 0프레임, 자세 경보는
105/192프레임이었지만 이 영상은 홀드아웃 집계에 넣지 않았습니다.
표본이 작고 같은 실내 환경입니다. 다중 작업자·야간·가림과 실제 보드
동작은 별도 검증이 필요합니다. 기존 경보 기본값은 유지합니다.

## 길이가 다른 평가 영상 비교

`python -m src.evaluate_pose_fall`에 `--window-seconds 2`를 덧붙이면
기존 집계는 유지하면서 넘어짐 시작 후 2초를 기준으로도 별도 집계합니다.
기준은 평가 전에 정합니다. 경보가 기준 시간 안에 시작하면 `within_window`,
기준 시간 뒤라면 `late`입니다. 경보가 없고 영상이 먼저 끝났으면
`right_censored`(관찰 시간이 부족한 영상), 충분히 이어졌으면
`missed_with_full_window`로 구분합니다. 개발·홀드아웃 집계는 분리되며,
일반 동작 영상의 오경보 건수는 기존 방식으로 확인할 수 있습니다.
이 기능은 관찰 조건을 정리할 뿐 기존 모델과 경보 기준을 바꾸지 않습니다.
