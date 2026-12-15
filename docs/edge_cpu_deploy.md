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
  --frame-prefix pi-test --max-frames 10 --threads 2 > pi-test.jsonl
```

실제 보드 검증에는 모델명·OS·Python·패키지 버전, 스모크 JSON, 실제 재생의 처리 프레임과
처리 시간을 남기세요. 위 테스트는 카메라, 장시간 열 제한, AV1, 알림, 정확도 또는 안전성을
검증하지 않습니다.

## RKNN은 이 패키지와 별개

보존 `.rknn` 파일의 내부 타깃은 **Rockchip RK3588**입니다. Raspberry Pi용 ONNX CPU 흐름이나
[CIX P1 기반 Radxa Orion O6](https://docs.radxa.com/en/orion/o6)의 NPU와 서로 대체할 수 없습니다.
실제 보드의 모델명과 호환 런타임부터 확인해야 합니다. 이 절차는 RKNN 실행을 검증하지 않습니다.
