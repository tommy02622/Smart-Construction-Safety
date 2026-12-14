# 넘어짐 이벤트 비교: CPU 재현 실험

기존 Windows 스크립트는 작업자·신호수 박스의 가로/세로가 0.8보다 크면
넘어짐으로 표시합니다. 여기서는 동일한 ONNX 출력에서 사람 클래스 0·1, 점수
0.10 이상을 골라 **원본 이미지 픽셀 비율**에 이 기준을 적용합니다. 예전
학습 가중치 런타임·증강까지 재현한 것은 아닙니다. 같은 출력의 기본 비교군은
클래스 17 점수 0.35 이상 및 연속 3프레임 겹침 확인입니다. 옵션을 켜도 기존
구조물 예측과 클래스 17 출력은 바뀌지 않습니다.

데이터: [GMDCSA24 저자 배포본](https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos/tree/5abac7693229900cf80f722e878fbb119211fc1c).
E. Alam, A. Sufian, P. Dutta, M. Leo, I. A. Hameed, *GMDCSA-24:
A dataset for human fall detection in videos*, Data in Brief 57, 2024.
영상은 재배포하지 않습니다. 아래 네 원본 파일을 다운로드하고 왼쪽 이름으로
로컬 폴더에 저장합니다. 변환·재인코딩하지 않습니다. 논문과 원본 CSV의
이벤트 시작값을 사용하고, 영상에서 동작 전환을 육안으로 대조했습니다.

| 로컬 파일 | 저자 배포본 경로 | 활동 |
| --- | --- | --- |
| gm-1-Fall-05.mp4 | Subject 1/Fall/05.mp4 | 걷다가 넘어짐, 1.8초 |
| gm-1-ADL-01.mp4 | Subject 1/ADL/01.mp4 | 앉았다가 침대에 눕기 |
| gm-4-Fall-03.mp4 | Subject 4/Fall/03.mp4 | 앞으로 넘어짐, 1.7초 |
| gm-4-ADL-05.mp4 | Subject 4/ADL/05.mp4 | 팔굽혀펴기 |

Python 3.12, FFmpeg의 `ffprobe`, 기존 CPU 의존성이 필요합니다.

```bash
python -m pip install -r requirements-inference.txt
mkdir -p traces
for clip in gm-1-Fall-05 gm-1-ADL-01 gm-4-Fall-03 gm-4-ADL-05; do
  python src/infer_onnx.py --input "pilot-media/$clip.mp4" \
    --frame-prefix "$clip" --compare-aspect-fall --max-frames 1000 --threads 1 \
    > "traces/$clip.jsonl" || exit 1
done
python src/evaluate_fall_pilot.py --manifest docs/fall_pilot_manifest.json \
  --media-dir pilot-media --trace-dir traces
```

영상 원본 해시·모델 해시·전체 프레임 순서를 확인해 잘리거나 바뀐 입력을
거부합니다. 프레임 번호를 평균 FPS로 나누지 않고 원본 프레임의 재생
시각을 사용합니다. 첫 알림 시작점만 일정한 기준으로 판정합니다. 실제 정답
시작 전부터 계속 켜진 경보는 미리 울린 오경보이며 검출로 인정하지 않습니다.
넘어짐 없는 영상에서는 새로 켜진 경보마다 오경보 1건으로
셉니다. 지연은 정답 시각과 영상 내 탐지 시점 차이이며 CPU 처리시간이 아닙니다.

참가자 1은 개발용, 참가자 4는 소규모 홀드아웃으로 분리했습니다. 기준은 네
영상에 맞춰 조정하지 않았습니다. 각 구간은 양성 1개·음성 1개이며, 연출 실내
자료입니다. 독립 학습 이력, 현장 정확도, 근무자 보호 효과 또는 실제 보드
구동을 입증하지 않습니다.

## 이번 실행

[측정 원본 JSON](fall_pilot_results.json): 총 839프레임을 끝까지 재생했습니다.
두 비교군 모두 넘어짐 2건 중 0건 검출(개발 0/1, 홀드아웃 0/1), 넘어짐 없는
2개 클립에서 기록된 오경보 시작은 0건이었습니다. 오경보 0건은 높은 정밀도를
뜻하지 않습니다. 두 넘어짐 영상 374프레임에서 작업자·신호수 박스는 합계
2프레임에만 있었고, 클래스 17 후보는 한 번도 없었습니다. 따라서 이 자료에서는
3프레임 확인을 줄이거나 사람 박스 비율만 바꾸는 것으로는 근본 문제가 해결되지
않습니다. 원래 출력은 옵션을 켜고 끄며 동일한 데모 12프레임으로 비교해
같은 것을 확인했습니다. 어느 방식도 기본 경보로 새로 채택하지 않았습니다.
