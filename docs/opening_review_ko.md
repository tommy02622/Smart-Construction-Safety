# 모델이 개구부를 놓친 이유

기준은 f371949의 best.onnx다. 클래스 15의 점수를 낮춰 경보를 늘리는 대신, 클래스 12·14와 경합한 위치를 검토자가 다시 볼 수 있도록 분리했다. 기본 실행 경로, 학습 가중치와 보드 파일은 유지했다.

| 실제 사진 | 기존 검출 | 원본과 좌우 반전의 일치 판정 | 검토 근거 |
| --- | --- | --- | --- |
| img_0147 열린 개구부 | 미탐 | 미탐 | 반전한 입력에서 14번 0.2704, 15번 0.2617. 복원한 후보와 수동 정답 박스 IoU 0.946 |
| img_0002 덮개 | 오탐 1건 | 검출 0건 | 같은 위치의 덮개와 개구부가 충돌 |

**결정은 보류했다.** 자동 검출 TP/FP/FN은 0/1/1에서 0/0/1로 바뀌었다. 검토 대기 2장, 검토 비율 100%다. 자동 검출 재현율은 여전히 0/1이다. 후보가 없는 경우도 미확인이다. 해당 사진을 본 뒤 점수 경합 규칙을 설계했으므로 두 사진은 이 규칙의 개발용 사례로만 해석한다. 다른 현장으로 일반화할 근거가 없다. 첨부 인수인계의 2/6과는 평가셋이 다르다.

## 재현

Python 3.11, ONNX Runtime 1.23.2 CPU, OpenCV, NumPy로 실행했다. 이미지 원본은 [Wu 외, ARGus/RCASR, CC BY 4.0](https://github.com/Trilives/argus/tree/1f2e39583ea02384f2f520870058368e17fc436b/data/gold_images)에서 위 두 jpg만 별도 폴더에 받는다. 사진과 생성된 HTML은 공개 저장소에 포함하지 않는다. [매니페스트](argus_opening_replay.json)는 원본 지문과 검토용 박스를 담는다. img_0147의 테두리는 사진을 보고 직접 지정했다.

~~~sh
python -m src.opening_review --images ../photos
python -m src.review_html --images ../photos --output ../review.html
python -m src.mine_review_frames videos_input/Construction_Site_Hole_Revealed.mp4 --stride 5 --limit 40 --gap 15
python -m unittest discover -s tests -q
~~~

원본·반전 각각 신뢰도 0.25, 대응 IoU 0.50을 적용한다. 덮개가 최고 점수이고 개구부 점수가 0.25 이상이며 최고점의 90% 이상인 경우에도 검토 목록에 남긴다. 두 번 추론하므로 지연과 검토 부담을 모두 측정해야 한다. [이번 실행](argus_cpu.json)의 시간에는 준비와 화면 출력이 빠져 있다. Orion이나 Raspberry Pi 실측은 하지 않았다.

영상에서는 5프레임마다 한 번씩 총 39장을 읽었다. 모두 클래스 15 최고 점수가 0.05 미만이었다. 자동 판정의 사각지대를 찾기 위해 이 경우에도 [간격을 둔 대조 프레임](opening_queue.json)을 남긴다. 영상 제목을 정답으로 간주하지 않는다.

## 재학습에 들어갈 조건

[기존 자료 점검](opening_training_preflight.md) 기준으로 양성 학습 장소가 한 곳, 검증 장소가 0곳이다. 양성 학습 장소 1곳과 검증 장소 1곳을 더 확보하고 각 분할의 음성 자료를 점검해야 최소 검사를 통과한다. 이는 충분한 수량의 보장이 아니다. [AI Hub 71407 검토](structural_71407.md)에서 불량 덮개와 열린 구멍은 따로 다룬다. 학습에 쓸 수 있는 실사와 장소 단위 라벨을 확보한 뒤 기존 prepare_opening_training으로 누수 여부를 검사하고, 새 현장에서 미탐·덮개 오탐·검토 비율과 보드 지연을 함께 비교한다. 현장 안전 판단용으로 검증되지 않았다.
