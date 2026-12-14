# 굴착기 약한 탐지 복구: 모델 재학습 전 점검

원 도형·마스크 처리·2프레임 재확인은 그대로 두고, 점수가 잠깐 낮아져도 추적을
유지하는 재생 옵션을 추가했다. 0.25 이상 검출로만 시작한다. 0.10 이상 약한 후보는
최근 강한 검출 후 최대 0.20초 동안, 직전 후보와 마지막 강한 후보 양쪽에 박스 IoU가
0.35 이상인 후보 1개일 때만 쓴다. 모호한 후보, 미검출, 불량 마스크에서는 재사용하지
않는다. 기본 모드는 변경하지 않았으며 작업자 경보·안전거리 산정에 사용하지 않는다.

## 동일 ONNX·동일 프레임·동일 도형 비교

숫자는 원을 표시한 프레임 수다. 육안 검증으로 센 올바른 탐지 수는 아니다.

| 설정 | 개발 영상 530f | 여기서 처음 검증한 굴착기 영상 154f | 별도 지게차 영상 앞 160f |
| --- | ---: | ---: | ---: |
| 기존 0.25 | 307 | 8 | 0 |
| 고정 0.15 | 321 | 10 | 0 |
| 고정 0.10 | 349 | 14 | 0 |
| 고정 0.075 | 359 | 16 | 0 |
| 최근 강한 탐지에 한정한 0.10 | 340 | 10 | 0 |

- 개발 영상: 제한 복구는 기존 표시 프레임을 잃지 않고 33개를 추가했다(판단 보류
  223→190). 고정 0.10은 55개를 추가했지만 추가 후보가 생기는 등 13개를 잃었다.
  제한 복구의 최장 공백은 92→91프레임으로 사실상 그대로다.
- 별도 굴착기 영상: 제한 복구로 2프레임만 추가됐다. 사전에 일정 간격으로 뽑아
  육안 표시한 굴착기 8장에서는 5개 설정 모두 정탐 0/8이었다. 지게차 7장에서는 오탐
  0/7이었지만, 두 장면뿐이라 정밀도는 산출 불가이며 일반적 오탐률은 말할 수 없다.
  이 표본에 모델 학습 영상이 포함됐는지는 확인되지 않았다.
- 결론: 순간 누락은 일부 완화했지만 낯선 장면에서의 굴착기 재현율은 해결하지 못했다.
  컷오프를 기본값으로 낮추지 않는다. 다음은 별도 각도·거리로 라벨을 확장하고
  영상 단위 분리 후 탐지기를 개선하는 작업이다.

## 재현

```bash
python -m pip install -r requirements-inference.txt
python -m src.excavator_recovery --input development.webm
python -m src.excavator_recovery --input positive.webm --max-frames 160 --trace positive.json
python -m src.excavator_recovery --input negative.webm --max-frames 160 --trace negative.json
python -m src.evaluate_excavator_recovery --labels docs/excavator_recovery_labels.json --positive positive.json --negative negative.json
python src/compare_excavator.py --input development.webm --recovery-confidence .10
python -m unittest discover -s tests -q
```

- 개발: KEmel49, [Excavator digging land and loading truck](https://commons.wikimedia.org/wiki/File:Excavator_digging_land_and_loading_truck.webm), CC BY-SA 4.0.
- 검증 양성: 驭龙飞车手, [Hyundai excavator undergoing excavation work (20240311) V2](https://commons.wikimedia.org/wiki/File:Hyundai_excavator_undergoing_excavation_work_(20240311)_V2.webm), CC BY 4.0.
- 검증 음성: Ethan Manalastas, [10K AT Exercise Beverly Morning (1028669)](https://commons.wikimedia.org/wiki/File:10K_AT_Exercise_Beverly_Morning_(1028669).webm), 미국 정부 저작물. 1번 검은 프레임은 주석 표본에서 제외.
- [라벨](excavator_recovery_labels.json) · [실측 JSON](excavator_recovery_metrics.json).
  박스는 원본 320×180 축소 영상에 표시한 근사치로, 640×640 레터박스 좌표에 옮겼다.
  IoU 0.50 기준이며 주석 없는 프레임은 정답 계산에서 제외한다. 원본/영상 캡처는 저장소에 포함하지 않았다.

### 입력 파일의 일치 확인

프레임 번호가 같아도 영상이 바뀌면 정답 위치는 일치하지 않는다. 새 재생 기록은
원본 영상 SHA-256과 검증된 ONNX의 SHA-256을 기록한다. 평가기는 각 영상의
해시가 정답 파일과 일치하고, 양성/음성이 서로 다른 영상일 때만 점수를 계산한다.
이전 스키마에서 생성한 JSON은 위의 재생 명령으로 다시 만든다. 이 확인은 파일을
잘못 짝짓는 실수를 막는 용도이며, 라벨 품질이나 기록의 진위까지 인증하지는 않는다.

이 평가의 음성 원본은 AV1이다. Linux x86_64에서 고정 OpenCV 4.13.0.92
휠만으로는 해당 영상이 디코딩되지 않았다. 이 영상의 재평가는 별도 가상환경에
같은 NumPy/ONNX Runtime과 `opencv-python-headless==5.1.0.95`를 설치해
재생했다. 원본 해시를 유지하려면 재인코딩한 파일에 기존 정답을 붙이지 않는다.
이 버전 조합의 Raspberry Pi/ARM 호환성은 이 실험에서 검증하지 않았다.
