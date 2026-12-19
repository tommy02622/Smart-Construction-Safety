# 재학습 재현 안내

[결과와 해석](retraining_ko.md) · [집계 JSON](retraining.json)

저장소 루트에서 Python 3.11과 별도 환경을 사용한다. PC 실험은 Windows, RTX 3050 4GB, PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124, Ultralytics 8.3.221, NumPy 2.2.6, OpenCV headless 4.13.0.92, scikit-learn 1.7.1로 수행했다. 추론에는 CPU ORT 1.23.2와 GPU ORT 1.21.1을 분리해 사용했다. CPU로 재현할 때는 아래 파일로 설치한다. OpenCV 일반판은 학습 패키지 의존성 때문에 넣었다. PC에서 영상 프레임을 고정해 비교하려면 FFmpeg도 필요하다. 라이브 서비스나 보드용 설정은 포함하지 않는다.

~~~sh
python -m pip install -r requirements-retraining.txt
python -m unittest discover -s tests -q
~~~

## 원본 준비

아래 명령의 DATA는 저장소 밖의 새 디렉터리로 바꾼다. 저장소에는 원본 미디어와 새 가중치를 포함하지 않는다. 파일을 승인받은 출처에서만 준비한다. 해시가 다르면 입력 버전을 먼저 검토한다.

| DATA 안의 이름 | 제공처와 범위 |
|---|---|
| base.pt | [Ultralytics YOLOv8n](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt) 사전학습 가중치. 공식 배포본 SHA-256은 [train_site.py](../src/train_site.py)에 고정 |
| ppe.zip | [Construction-PPE](construction_ppe_intake.md) 2026년 11월판, CC BY 4.0 |
| train.zip, valid.zip, test.zip | [keremberke / construction-safety-object-detection](https://huggingface.co/datasets/keremberke/construction-safety-object-detection/tree/a19eace121442bce60da9f5036dc16bf9f2f6fa6/data), Roboflow 자료의 COCO 변환본, CC BY 4.0 |
| fall.zip | [Alam 외 GMDCSA24 저자 코드 아카이브](https://codeload.github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos/zip/5abac7693229900cf80f722e878fbb119211fc1c), [출처와 네 영상 설명](fall_pilot.md) |
| combined.csv, photos/img_NNNN.jpg | [ARGus 통합 목록](https://github.com/Trilives/argus/blob/1f2e39583ea02384f2f520870058368e17fc436b/data/image_pool/manifest.csv)과 각 행의 release_relpath. 필요한 ID는 [학습 및 검증](../src/floor_data.py), [추가 평가](../src/benchmark_floor.py), 기존 2·147번이다. 아래 도구가 선택한 파일만 확인한다. |
| 167401.pdf, 209858.pdf, 259960.pdf | [NIOSH](opening_pilot.md) 및 [Washington FACE](opening_candidate_grounding.md) 원본. PyMuPDF 2.3에서 원본 PDF 해시, 추출 객체 번호, 시각 지문과 그림을 확인했다. Poppler로 만든 기존 PNG와는 별도 실행이다. |
| urban.zip | [Paudel · Pandey, Urban Community Issues v1](https://zenodo.org/records/18871460)의 Data_sets.zip. open_manhole과 good_road만 별도 평가 |
| positive.webm, negative.webm, kanagawa.webm | [기존 고정 굴착기 양성·음성](excavator_recovery.md)과 [Kanagawa 영상](excavator_kanagawa.md) |
| wa.pdf, roof.jpg, mta-26040996778.jpg | [난간 사진 자료](railing_probe.md)의 첫 두 원본과 [MTA 보호구 사진](ppe_yolov8_pilot.md) |

ARGus의 사진 소유자는 China Construction Third Engineering Bureau (Shenzhen) Co., Ltd.이다. Wu, F., Jiang, X., Zhang, W., Wang, B., Gong, J. (2026), [ARGus / RCASR 연구 사진](https://doi.org/10.5281/zenodo.21535053). 연구용 92장 중 88장은 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), 54·87·604·814번은 Apache 2.0이다. 평가용 gold 사진 29장은 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). 직접 경계 박스를 추가하고 검토 화면에서 사진을 축소했다. 비상업 연구로 제한하고 상용 이전 전 사진·모델별 권리를 재확인한다. Ultralytics 라이선스도 별도로 적용된다.

## 학습과 평가

~~~sh
python -m src.fetch_floor DATA
python -m src.train_site DATA void --epochs 32 --size 512 --batch 8
python -m src.benchmark_floor DATA
python -m src.review_retraining DATA review.html
python -m src.replay_opening_shift DATA
python -m src.train_site DATA site --epochs 12 --size 448 --batch 10 --export640
python -m src.benchmark_site DATA site val
python -m src.benchmark_site DATA site val --run site640
python -m src.train_site DATA earth --epochs 12 --size 416 --batch 6 --export640
python -m src.benchmark_site DATA earth test extra val
python -m src.benchmark_site DATA earth test extra val --run earth640
python -m src.train_site DATA earth --epochs 32 --size 416 --batch 12 --run earth32
python -m src.benchmark_site DATA earth test extra val --run earth32
python -m src.replay_retrained DATA
python -m src.train_motion DATA
python -m src.compare_motion DATA
python -m src.posture_check DATA --window 9
python -m src.posture_check DATA
~~~

학습 기본값은 GPU 0이며 CPU에서는 --device cpu를 추가한다. 비교는 CPU가 기본이며 GPU를 지원하는 명령만 --gpu를 받는다. 훈련용 ZIP은 처음 데이터 폴더를 만들 때 검사한다. 기존 폴더의 내용을 바꾸거나 서로 다른 실험의 캐시를 섞지 않는다. 도중에 중단된 earth는 11회 저장본을 이어 12회까지 진행했다. seed 2026, 앞 10개 층 동결, AdamW, 초기 학습률 0.001, AMP 해제, ONNX opset 17로 설정했다. 데이터 순서와 실행 환경에 따라 수치와 파일 해시는 달라질 수 있다. results.csv의 시간에는 재개와 PC 대기 시간이 반영돼 속도 비교에 사용하지 않는다.

## 로컬 실행

실험 폴더에 저장한 void.onnx, earth.onnx, site.onnx, motion-model.json과 sha256.json을 사용한다. 직접 재학습하면 각각 runs/void, runs/earth, runs/site640의 weights/best.onnx를 위 이름으로 복사하고, 새 체크섬을 파일명에서 SHA-256 문자열로 연결한 JSON으로 만든다. 임의의 출처에서 가져온 가중치와 해시를 함께 신뢰하지 않는다.

~~~sh
python -m src.use_retrained ../safety-trained void videos_input/Construction_Site_Hole_Revealed.mp4 --stride 30
python -m src.use_retrained ../safety-trained site images/H-220927_E01_N-50_003_0001.jpg --zone "[[0.25,0.5],[0.75,0.5],[0.75,0.9],[0.25,0.9]]"
python -m src.use_retrained ../safety-trained earth images/OIP.webp
python -m src.use_retrained ../safety-trained motion videos_input/Construction_Worker_Slips_and_Falls.mp4
python -m src.use_retrained ../safety-trained combined videos_input/Construction_Worker_Slips_and_Falls.mp4
python -m src.bench_retrained_cpu ../safety-trained
~~~

검출 결과는 원본 화면 기준 0~1 범위의 좌상단과 우하단 좌표다. 동영상은 1번부터 세며 stride 단위로 출력한다. motion과 combined는 짧은 영상 전체를 읽고 하나의 검토 신호를 낸다. 검출이 없거나 review가 false여도 안전하다는 의미는 없다.
