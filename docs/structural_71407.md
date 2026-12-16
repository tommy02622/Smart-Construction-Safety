# 구조 위험 데이터 준비: AI-Hub 71407 (승인된 로컬 자료용)

[건설 현장 위험 상태 판단 데이터](https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=71407)
공개 명세 v1.1을 참고했습니다. 실제 다운로드 승인이나 사용 약관 동의를 이 저장소에서 대신하지 않습니다.
로그인하지 않은 공식 페이지의 경량 샘플도 로그인이 필요했고, 데이터 페이지의 샘플 좌표는 일부가 생략되어 있어
원본 스키마·좌표 단위를 확인할 수 없었습니다. 코드와 예제 테스트에 원본 이미지·라벨은 넣지 않았습니다.

| AI-Hub 객체 | 프로젝트 연결 후보 | 확인할 점 |
| --- | --- | --- |
| SO-06 열린 해치의 개폐형 작업발판 | 13 hatch_open | 라벨 범위가 실제 프로젝트 정답 범위와 일치하는지 확인 |
| SO-14 안전난간 미설치 단부 | 11 railing_missing | 미설치 단부, 개구부 난간 결함 및 기타 난간을 같은 것으로 취급하지 않기 |
| SO-19 미흡한 개구부 덮개 | 14 cover_bad | ‘일반 덮개’인 SO-07과 구분 |
| SO-04 비정상 작업발판 | 16 scaffold_bad 후보 | 일부 작업발판 결함인지, 전체 비계 결함과 같은 정답인지 먼저 확인 |
| 명시적인 노출 개구부 객체 매핑 미확인 | 15 opening_hole | 바닥이나 시나리오 코드만으로 정답을 만들지 않기 |

N-02/03/04/05는 상황 ID이며, SO 객체 ID와 혼용하지 않습니다. 정적 장면 분류나 ‘낙하’
시나리오를 사람이 높은 곳에서 낮은 곳으로 실제로 추락하는 시간적 사건의 정답으로 사용하지 않습니다.

## 승인된 자료를 받은 뒤

1. 원본 파일과 해당 이용 조건을 승인된 로컬 경로에 둡니다. 공식 메타데이터의 Raw_data_ID(촬영 원본)
   및 Location_ID(촬영 장소)를 확인합니다. 기존 저장소 예제와 AI-Hub 메타데이터의 파일 이름 양식이
   비슷하므로, 기존 모델의 학습 목록·원본 영상·촬영 장소 내역을 확보하기 전에는 이 데이터의
   ‘기존 모델에 대한 독립 검증’을 주장하지 않습니다. 서로 다른 장소 ID라 해도 같은 현장이면
   묶어서 따로 떼고, 영상·장소가 겹치지 않았음을 기록합니다.
2. 이미지의 모든 목표 객체를 직접 검수합니다. 미라벨 목표 객체가 남거나 가려져 평가할 수 없는
   이미지는 미검출 사례가 아닌 **평가 제외**입니다. 검수한 프레임만 사용자 지정 익명 ID로
   JSONL에 기록합니다. 예: {"frame":"reviewed/000001","label_path":"batch/001.json","fully_reviewed":true}.
   가려짐을 확인할 수 있는 원본이 없으면 fully_reviewed로 넣지 않습니다.
3. 검수한 하위 집합에만 대응 사전을 작성합니다. 예: {"SO-06":13}.
   도구는 문서에 보인 평면 배열 폴리곤만 박스로 변환합니다. 원본의 실제 오버레이·메타데이터
   일치로 단위를 확인한 후 pixels 또는 normalized를 명시합니다. 좌표가 안 맞으면 자동 추정·클리핑하지 않습니다.
4. 새 모델 개발용 장소와 비교용 장소를 분리합니다. 변환기는 같은 촬영 장소를 같은 쪽에 두고
   동일 원본 영상 ID의 장소 충돌, 범위를 벗어난 좌표, 미검수 프레임, 라벨 경로 탈출을 거부합니다.
   지정한 클래스별 양성 프레임이 양쪽에 없으면 실행을 중단합니다. 동일 현장의 다른 ID,
   재업로드 및 영상 재편집 유사도는 자동 검사하지 않으므로 사람이 추가 감사합니다.

```bash
python src/prepare_structural_71407.py --label-root PATH_TO_LOCAL_LABELS \
  --reviewed-manifest reviewed.jsonl --class-map object-map.json \
  --coordinates pixels --holdout-location 27 --emit holdout > holdout-truth.jsonl
python src/evaluate_hazards.py --truth holdout-truth.bound.jsonl --predictions holdout-predictions.jsonl
```

27은 형식을 보여 주는 예시로, 실제 홀드아웃을 지정했다는 뜻이 아닙니다.
변환기는 라벨만 읽으므로, 평가 전에 각 정답 ID를 실제 검수한 원본 이미지와 연결해 원본 이미지 SHA-256(`source_sha256`)과 `source_frame: 1`을 추가하여 holdout-truth.bound.jsonl을 만듭니다.
두 번째 명령의 예측은 같은 프레임 ID에 같은 원본 이미지와 번호를 기록해 기존/신규 모델에서 각각 생성합니다. `--unbound-fixture`는 합성 예제 전용입니다.
비교용 파일과 이미지 리스트는 그대로 고정하고, 임계값은 다른 검증용 장소에서만 조정합니다.
변환기는 이미지를 업로드·복사하지 않으며 GPS·원본 경로를 내보내지 않습니다.
테스트에는 공식 명세 형태로 직접 만든 합성 메타데이터만 사용했습니다. 실제 학습, 평가,
정확도 개선 및 현장 사용 가능성은 아직 검증하지 않았습니다.

## Opening candidate inventory before requesting frames

[AI Hub 71407](https://www.aihub.or.kr/aihubdata/data/view.do?currMenu=115&dataSetSn=71407&topMenu=100)
lists `DO-03` (개구부), 3,860 region annotations across the full release.
That is not the number of exposed horizontal floor voids or the count in
these selected archives. Keep this code **out** of any automatic mapping to
archive class 15. A box-shaped or polygon-shaped label establishes neither
floor orientation nor whether a cover is present. Scenario labels describe
the recording scenario, not its object boxes.

Start with the eight approved **label** ZIPs (about 7.3 MB total in the
[official file inventory](https://www.aihub.or.kr/aihubdata/data/view.do?aihubDataSe=data&currMenu=120&dataSetSn=71407&topMenu=100)),
not the paired image ZIPs (about 6.2 GB if all are fetched):

| Scenario | Train labels | Validation labels | Train images | Validation images |
|---|---:|---:|---:|---:|
| N-03 | 487826 | 488052 | 487713 | 487939 |
| N-04 | 487827 | 488053 | 487714 | 487940 |
| Y-03 | 487836 | 488062 | 487723 | 487949 |
| Y-04 | 487837 | 488063 | 487724 | 487950 |

Use an already approved local download. If using the [official shell
guide](https://www.aihub.or.kr/devsport/apishell/list.do), enumerate only
the label file keys; omitting the file-key argument requests the full release.
Keep API keys out of chat, version control and shared logs. The census itself
takes no key, needs no network access and never extracts ZIP members:

```sh
python -m src.census_opening_71407 \
  --shard '487826=/local/path/to/train-N03-labels.zip' \
  --shard '488052=/local/path/to/val-N03-labels.zip' > census-private.json
```

The report records examined frame/instance counts and observed geometry
shapes, candidate frame counts by site (sorted with IDs omitted), paired image
keys, and location/recording overlap between the supplied provider partitions.
It suppresses source IDs, label paths, GPS and coordinate payloads. Duplicate
frames, ambiguous sections, declared scenario mismatches and broken ZIPs fail
without emitting a usable report. A candidate count of zero is not evidence
that no object is present. Missing shards appear explicitly. Label provenance,
units and licensing still require human review.

Only after the census, inspect frames from useful paired archives privately,
sample separate sites and recordings, and independently label exposed floor
voids versus covers, guarded openings, edges and ambiguous views. Split by
location before fitting and keep the entire ARGus source as a separate final
test group. Do not assume the provider's split or the archived model's prior
training is disjoint. No AI Hub labels, images, API calls or model training
were used to test this command; the included cases are procedural ZIP fixtures.
