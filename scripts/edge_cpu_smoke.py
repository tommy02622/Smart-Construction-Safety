"""Check the shipped model and decoded input on one CPU; not an accuracy test."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
MODEL_SHA = '21a8f0c880c88fc1f172b967ab4d86fc242364e88efa7dcd8e7a16c425295ccb'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def infer(*args):
    cmd = [sys.executable, str(ROOT / 'src' / 'infer_onnx.py'), '--model',
           str(ROOT / 'models' / 'best.onnx'), '--threads', '2', *map(str, args)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=180)
    if proc.returncode:
        raise ValueError(f'inference exited {proc.returncode}: {proc.stderr.strip()}')
    return [json.loads(line) for line in proc.stdout.splitlines()]


def check_rows(rows, prefix, count, media=None):
    require(len(rows) == count, f'{prefix}: expected {count} frames, got {len(rows)}')
    digest = hashlib.sha256(media.read_bytes()).hexdigest() if media else None
    for index, row in enumerate(rows, 1):
        require(row.get('frame') == f'{prefix}/{index:06d}', 'wrong trace frame ID')
        for key in ('predictions', 'fall_candidates'):
            require(isinstance(row.get(key), list), f'missing detection list: {key}')
        fields = ('source_sha256', 'source_frame', 'model_sha256')
        if media is None:
            require(not any(field in row for field in fields), 'unexpected synthetic provenance')
        else:
            require(tuple(row.get(field) for field in fields) == (digest, index, MODEL_SHA),
                    'trace does not bind to the source frame and archived model')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-arm64', action='store_true')
    args = parser.parse_args()
    machine = platform.machine().lower()
    if args.require_arm64 and (platform.system() != 'Linux' or machine not in ('aarch64', 'arm64')):
        parser.error(f'expected ARM64 Linux; got {platform.system()} {machine}')
    try:
        import cv2
        import numpy as np
        import onnxruntime as ort

        with TemporaryDirectory(prefix='safety-cpu-') as folder:
            image = Path(folder) / 'probe.jpg'
            video = Path(folder) / 'probe.avi'
            # Self-generated only: no public or private recordings are redistributed.
            frame = np.full((120, 160, 3), 114, dtype=np.uint8)
            require(cv2.imwrite(str(image), frame), 'JPEG encoding failed')
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 5, (160, 120))
            try:
                require(writer.isOpened(), 'MJPEG encoder unavailable')
                for x in (20, 40, 60):
                    sample = frame.copy()
                    cv2.rectangle(sample, (x, 30), (x+30, 60), (30, 90, 180), -1)
                    writer.write(sample)
            finally:
                writer.release()

            check_rows(infer('--smoke'), 'frame', 1)
            check_rows(infer('--input', image, '--frame-prefix', 'jpeg'), 'jpeg', 1, image)
            check_rows(infer('--input', video, '--frame-prefix', 'mjpeg', '--max-frames', 4),
                       'mjpeg', 3, video)
        print(json.dumps({
            'status': 'ok', 'os': platform.system(), 'arch': machine,
            'python': platform.python_version(), 'numpy': np.__version__, 'opencv': cv2.__version__,
            'onnxruntime': ort.__version__, 'model_sha256': MODEL_SHA,
            'frames': {'synthetic': 1, 'jpeg': 1, 'mjpeg': 3},
        }, sort_keys=True))
    except (OSError, ValueError, ImportError, subprocess.TimeoutExpired) as exc:
        print(f'edge CPU smoke failed: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
