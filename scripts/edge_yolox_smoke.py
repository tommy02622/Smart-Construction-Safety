"""Exercise the optional YOLOX path on a digest-pinned positive and a blank."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMAGE_SHA256 = '88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5'
MODEL_SHA256 = 'c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063'


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def smoke(image, model, require_arm64):
    arch = platform.machine().lower()
    if require_arm64 and arch not in ('aarch64', 'arm64'):
        raise ValueError(f'expected native ARM64 environment, found {arch}')
    if sha256(image) != IMAGE_SHA256 or sha256(model) != MODEL_SHA256:
        raise ValueError('fixture or model SHA-256 mismatch')
    positive = cv2.imread(str(image))
    if positive is None or positive.shape != (512, 512, 3):
        raise ValueError('unexpected fixture dimensions')
    with TemporaryDirectory(prefix='edge-yolox-') as tmp:
        video, zone = Path(tmp)/'test.avi', Path(tmp)/'zone.json'
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 5, (512, 512))
        try:
            if not writer.isOpened():
                raise ValueError('MJPEG encoder unavailable')
            writer.write(positive)
            writer.write(np.full_like(positive, 114))
        finally:
            writer.release()
        source = sha256(video)
        zone.write_text(json.dumps({
            'source_sha256': source,
            'polygon_xy': [[.05, .05], [.95, .05], [.95, .95], [.05, .95]],
        }), encoding='utf-8')
        start = perf_counter()
        process = subprocess.run([
            sys.executable, '-m', 'src.replay_custom_zone', '--input', str(video),
            '--zone', str(zone), '--model', str(model), '--max-frames', '2',
        ], cwd=ROOT, capture_output=True, text=True, timeout=120, check=True)
        elapsed = round(perf_counter() - start, 3)
        rows = [json.loads(line) for line in process.stdout.splitlines()]
        if [row.get('source_frame') for row in rows] != [1, 2]:
            raise ValueError('unexpected decoded frame order')
        if any(row.get('source_sha256') != source or row.get('zone_sha256') != sha256(zone)
               or row.get('model_sha256') != MODEL_SHA256 for row in rows):
            raise ValueError('broken source/model/zone trace binding')
        counts = [len(row['people']) for row in rows]
        if counts != [1, 0] or rows[1]['state'] != 'no_detection':
            raise ValueError(f'positive/blank smoke expected [1, 0], got {counts}')
    return dict(status='ok', architecture=arch, opencv=cv2.__version__,
                person_boxes=counts, model_sha256=MODEL_SHA256,
                fixture_sha256=IMAGE_SHA256, cli_wall_seconds=elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--require-arm64', action='store_true')
    args = parser.parse_args()
    try:
        print(json.dumps(smoke(args.image.resolve(), args.model.resolve(), args.require_arm64)))
    except subprocess.CalledProcessError as exc:
        print(f'YOLOX replay failed: {exc.stderr.strip()}', file=sys.stderr)
        return 2
    except (OSError, ValueError, subprocess.TimeoutExpired, cv2.error) as exc:
        print(f'YOLOX smoke failed: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
