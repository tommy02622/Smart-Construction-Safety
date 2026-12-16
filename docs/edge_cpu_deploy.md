# ARM64 CPU 배포 사전 점검

이 문서는 보존된 `models/best.onnx`를 ARM64 Linux의 CPU로 실행하는 절차입니다.
별도의 학습, 모델 재변환, NPU 런타임이 필요하지 않습니다. 합성 입력 검증은 실제 현장 탐지 성능,
실기기 속도 또는 보드 호환성의 증거가 아닙니다.

## 준비와 실행

대상 프로필은 **64비트 Ubuntu 24.04 + CPython 3.12**입니다. Raspberry Pi에는
[Ubuntu에서 지원하는 Raspberry Pi 모델과 이미지](https://ubuntu.com/download/raspberry-pi)를
먼저 확인하세요. 32비트 OS는 제외합니다. Raspberry Pi OS의 시스템 Python은 배포판에 따라
다를 수 있어 이 프로필의 명령을 그대로 적용하지 마세요. 이 절차는 운영체제 재설치나 SD 카드
삭제를 전제로 하지 않습니다.

개발 PC의 검증 브랜치 체크아웃에서 커밋 해시를 먼저 확인한 뒤 필요한 파일만 묶습니다.

```bash
git rev-parse HEAD
git archive --format=tar.gz --prefix=safety-edge-cpu/ -o safety-edge-cpu.tar.gz HEAD \
  models/best.onnx requirements-inference.txt src/infer_onnx.py scripts/edge_cpu_smoke.py docs/edge_cpu_deploy.md
sha256sum safety-edge-cpu.tar.gz > safety-edge-cpu.tar.gz.sha256
```

두 파일을 보드의 사용자 폴더로 복사하고, 보드에서 실행합니다.

```bash
sha256sum -c safety-edge-cpu.tar.gz.sha256
tar -xzf safety-edge-cpu.tar.gz
cd safety-edge-cpu
test "$(uname -m)" = aarch64
python3.12 -m venv .venv-edge
.venv-edge/bin/python -m pip install --only-binary=:all: -r requirements-inference.txt
.venv-edge/bin/python scripts/edge_cpu_smoke.py --require-arm64
```

Python 또는 venv가 없으면 지원되는 Ubuntu 24.04 설치에서 `python3.12`와 `python3.12-venv`
패키지가 필요한지 확인하세요. 인터넷이 없는 보드에는 **동일 ARM64/Ubuntu/Python 프로필**의
다른 환경에서 `python3.12 -m pip download --only-binary=:all: -r requirements-inference.txt
-d wheelhouse`로 받은 디렉터리를 가져오고 설치 단계에 `--no-index --find-links wheelhouse`를
추가하세요. x86 패키지를 복사하지 않습니다.

정상 실행이면 합성 프레임 1개, JPEG 1개, MJPEG 영상 3개를 추론한 뒤 JSON 한 줄을 출력합니다.
JPEG 및 영상 출력의 입력 해시와 프레임 순서까지 검사합니다. 파일 모델 해시가 다르면 실행을
거부합니다. 승인된 실제 이미지·동영상 확인은 별도로 합니다.

```bash
.venv-edge/bin/python src/infer_onnx.py --input /path/to/authorized.mp4 \
  --frame-prefix pi-test --max-frames 120 --require-frames 120 --threads 2 --timing \
  > pi-test.jsonl 2> pi-test.stderr
grep '^edge_cpu_timing ' pi-test.stderr
```

최소 120프레임인 사용 허가 영상으로 실행하세요. 짧은 영상을 쓸 때는 두 프레임 수를 함께
줄이세요. 지정한 프레임 수보다 적게 디코딩되면 종료 코드 2이며 예측과 측정값을 내보내지
않습니다. 타이밍 JSON은 stderr에만 기록되므로 기존 예측 JSONL 형식은 바뀌지 않습니다.

- `replay_fps`: 로컬 파일 디코딩, 전·후처리, ONNX CPU 추론, JSON 임시 버퍼 기록을
  포함한 처리량입니다. 모델 로드, 양쪽 입력 해시 검사, stdout 출력은 제외합니다.
- `forward_p50_ms` / `forward_p95_ms`: ONNX 실행 시간 분포입니다. 첫 프레임도 포함합니다.
  `load_seconds`는 모델 읽기·해시 검사·세션 초기화 시간입니다.
- 동일한 영상 해시·프레임 수로 2회 이상 측정하고, 보드 모델명과 OS 이미지를 함께 기록하세요.
  예: Linux 보드에서 `tr -d '\0' < /proc/device-tree/model`로 모델 확인.
  가상머신이나 클라우드 ARM64에서 얻은 수치를 Raspberry Pi의 결과로 표기하지 않습니다.

이 절차는 카메라, 장시간 열 제한, AV1, 알림, 정확도 또는 안전성을 검증하지 않습니다.

## RKNN은 이 패키지와 별개

보존 `.rknn` 파일의 내부 타깃은 **Rockchip RK3588**입니다. Raspberry Pi용 ONNX CPU 흐름이나
[CIX P1 기반 Radxa Orion O6](https://docs.radxa.com/en/orion/o6)의 NPU와 서로 대체할 수 없습니다.
실제 보드의 모델명과 호환 런타임부터 확인해야 합니다. 이 절차는 RKNN 실행을 검증하지 않습니다.
