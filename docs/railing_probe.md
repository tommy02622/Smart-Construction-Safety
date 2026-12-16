# 비어 있는 단부와 설치된 난간: 사진 영역 진단

보관된 모델에서 클래스 11 `railing_missing`이 실제 사진의 특정 영역에
후보를 내는지 확인했습니다. 난간의 높이, 구조 강도, 설치 적합성 또는
현장 준수 여부는 이 실험의 정답이 아닙니다. 빈 공간의 정답 박스 경계를
임의로 정해 정밀도·재현율을 계산하지 않습니다.

## 자료와 결과

사진 전체를 기존 입력 그대로 추론한 뒤, 미리 검토한 관심 영역에
예측 박스 면적의 절반 이상이 들어오는 경우만 그 영역의 후보로 셉니다.
다른 클래스·영역, 잘린 가장자리, 사진 전체의 안전 여부는 미평가입니다.
모델 점수는 기존 0.25이며, 모델과 가중치는 변경하지 않았습니다.

| 출처와 확인한 영역 | 기대 | 관찰 |
|---|---|---|
| [Washington FACE 71-203-2021s 사진 2, PDF 6쪽](https://www.lni.wa.gov/safety-health/safety-research/files/2021/71_203_2021s_RooferFallsFromSlickRoof.pdf#page=6), 화면 상단 난간이 보이지 않는 지붕 단부만 | 후보 있음 | 없음 |
| [미 육군 공병대, Brad Lein, Vicenza 지붕 공사, 사진 9017506](https://www.dvidshub.net/image/9017506/usace-europe-district-takes-fall-safety-seriously-across-continent), 화면 가운데 설치된 지붕 난간 | 후보 없음 | 없음 |
| [OSHA 3146 PDF 12쪽](https://www.osha.gov/sites/default/files/publications/OSHA3146.pdf#page=12), 자료가 적절히 설치됐다고 설명하는 전경의 목재 난간 | 후보 없음 | 없음 |

양성 영역 하나에서 후보가 없었습니다(0/1). 설치된 난간 영역 두 곳에서도
후보가 없었습니다. 세 사진 어디에도 클래스 11 예측이 없었기 때문에
음성 대조군 결과는 모델이 두 상태를 구별했다는 증거가 아닙니다.
다른 구조 클래스와 섞어 집계하지 않았고 실제 현장 일반화, 라즈베리파이,
새 모델 학습 또는 개선도 검증하지 않았습니다.
원본 이미지, PDF, 인물 정보는 이 저장소에 포함하지 않습니다.

## 재현

1. 링크의 WA FACE PDF를 `wa-roof.pdf`, OSHA PDF를 `osha3146.pdf`로
   받습니다. Vicenza 사진 원본은 일치하는
   [Wikimedia Commons 파일](https://commons.wikimedia.org/wiki/File:USACE_Europe_District_takes_fall_safety_seriously_across_the_continent_(9017506).jpg)
   에서 `rail-media/usace-roof.jpg`로 받습니다.
2. Poppler 25.03.0에서 아래와 같이 사진만 추출했습니다. 다른 버전의
   결과가 매니페스트의 이미지 SHA-256과 다르면 원본을 확인해야 하며
   기존 정답의 해시만 바꿔서는 안 됩니다.

```sh
mkdir -p rail-media
pdfimages -f 6 -l 6 -j wa-roof.pdf rail-media/wa-roof
pdfimages -f 12 -l 12 -j osha3146.pdf rail-media/osha
python -m src.replay_structural_images --manifest docs/railing_probe_manifest.json \
  --images rail-media --model models/best.onnx > railing-probe.json
```

WA FACE PDF SHA-256은
`d0136465f0b997ca52707dca61ce070d90e54e2ef2468f795b4cce524aed2ed8`,
OSHA PDF는
`ee461d74cd28328bed187fca0a3a63485380d7ea4b9ad73b10dfae97873d689b`입니다.
JSON의 `regional_probes`에는 기대/일치 건수가, 사진별 `probe`에는
영역 및 관찰 상태가 들어갑니다. 전수 박스가 없는 이번 실행에서
`metrics`는 `null`입니다. 기존 개구부 전체 박스 평가와 새 영역 진단은
혼용할 수 있어도 서로의 분모를 변경하지 않습니다.
