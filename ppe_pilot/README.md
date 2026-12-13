# 건설 PPE 크롭 분류 파일럿

**새로 학습한 실험입니다.** 기존 산업안전 공모전 모델의 넘어짐·개구부 탐지와는 별개입니다.
정답 박스로 이미 잘라낸 머리 또는 몸통을 받아, 안전모·안전조끼의 착용/미착용을 분류합니다.
**전체 화면에서 사람이나 PPE를 찾아내는 탐지기가 아닙니다.**

![검증 결과 그래프: 정답 크롭 기준 안전모 미착용 재현율 93.26%, 조끼 미착용 재현율 96.12%](validation.svg)

## 재현

Python 3.12, NumPy 2.5.5, OpenCV 4.13.0 (CPU)에서 검증했습니다.
아래는 저장소 루트에서 실행합니다. 원본 이미지·가중치는 Git에 저장하지 않습니다.

```bash
python -m pip install -r ppe_pilot/requirements.txt
curl -fL https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip -o construction-ppe.zip
python -m ppe_pilot.run construction-ppe.zip --weights-out ppe-weights.npz > ppe-metrics.json
python -m unittest ppe_pilot.test -v
python -m ppe_pilot.predict head path/to/head-crop.png ppe-weights.npz
python -m ppe_pilot.predict torso path/to/torso-crop.png ppe-weights.npz
```

다운로드 약 618 MiB. 학습 스크립트는 압축을 풀지 않고 공식 ZIP SHA-256과 이미지별 manifest SHA-256을 검사합니다.
가중치는 숫자 배열만 담긴 NPZ로 만들고, 추론에서 pickle을 사용하지 않습니다. 재실행할 때 가중치 출력 경로는 새 이름을 사용합니다.

## 공식 검증 분할 결과

미착용을 양성으로 정의했습니다. 학습에서 매번 최빈 클래스인 ‘착용’만 예측하는 기준선의 미착용 재현율은 두 과제 모두 0%, 균형 정확도는 50%였습니다. 지역화 성능(mAP)은 측정하지 않았습니다.

| 미착용 클래스 | 검증 크롭 | 정밀도 | 재현율 | 오탐 / 미탐 | 균형 정확도 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 안전모 | 472 | 75.11% | 93.26% (166/178) | 55 / 12 | 87.28% |
| 안전조끼 | 468 | 75.15% | 96.12% (124/129) | 41 / 5 | 92.01% |

고정된 HOG·HSV 특징과 클래스 균형 가중 로지스틱 분류기를 학습했습니다. 입력은 정답 박스에서 상하좌우 5%
여유를 둔 영역입니다. 정규화 통계는 학습 분할에서만 만들었습니다. 클래스별 검증 결과와 혼동행렬은
[metrics.json](metrics.json)에 있습니다. 검증 이미지 200장 중 하나를 학습 이미지와 dHash 거리가
4 이하이고 가로세로비 차이가 5% 이내인 근접 일치 후보라 제외했습니다. 이 간단한 감사는 장면·영상 단위
중복이나 재가공·리사이즈를 모두 배제하지 않습니다. 총 800장 학습, 199장 검증 이미지에서 평가했고,
8픽셀 미만인 크롭 5개를 제외했습니다.

원본 manifest에 개별 이미지의 실사/합성 출처가 표기돼 있지 않습니다. 파일명 **접두어만으로** 나눴을 때
안전모 미착용 재현율은 source 89.47%, ultralytics 97.59%, 조끼는 91.38%, 100.00%였습니다.
이 차이는 데이터 구성에 따라 점수가 달라질 수 있음을 보여주지만, 어느 쪽이 실사라고 단정할 수 없습니다.
예측 대상 부위가 가려졌거나 사진 밖에 있으면 ‘미착용’으로 판단할 수 없으며, 별도 실사 테스트도 없습니다.

## 전체 화면 탐지로 확장하는 순서

1. 같은 ZIP의 원본 YOLO 박스를 사용합니다. 12개 클래스 일괄 학습으로 첫 탐지 baseline을 만들면
   공개 YAML의 클래스 매핑을 그대로 쓸 수 있고, 별도 4종 파일럿에서는 클래스 0·2·6·11을
   헬멧·조끼·미착용 역할에 맞춰 필터링하고 0–3으로 다시 매핑해야 합니다.
2. [Ultralytics 학습 절차](https://docs.ultralytics.com/modes/train/)로 전체 화면 detector를
   만듭니다. 데이터 YAML의 path를 압축을 풀어 검증한 로컬 절대 경로로 맞춘 후,
   연산이 허용된 환경에서 우선 yolo26n.yaml, imgsz=320, epochs=1로 학습·검증 호출만 시험합니다.
   1 epoch 수치는 포트폴리오 성능으로 쓰지 않습니다. 본 학습은 데이터 분리, 훈련 설정, 모델/패키지
   라이선스와 모델 출처를 기록한 뒤 시작합니다.
3. 정답/추론 박스를 같은 이미지에 비교하고, 독립적인 장면·현장 영상에서 클래스별 AP50,
   AP50–95, 미착용 정밀도·재현율을 측정합니다. 예시 이미지는 원본 출처와 사용 권한을 확인한
   뒤 얼굴·식별정보를 제거한 것만 공개합니다. 현재 결과 그림은 원본 인물이 포함되지 않은 지표 그래프입니다.

## 데이터 출처

[Ultralytics Construction-PPE Dataset](https://docs.ultralytics.com/datasets/detect/construction-ppe),
Ultralytics team, November 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
파생 작업: 정답 박스 크롭, 중복 후보 제외, 모델 학습 및 지표 시각화. 저장소에 원본 사진/라벨을 포함하지 않았습니다.
