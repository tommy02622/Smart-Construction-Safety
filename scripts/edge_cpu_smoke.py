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


def invoke(*args):
    cmd = [sys.executable, str(ROOT / 'src' / 'infer_onnx.py'), '--model',
           str(ROOT / 'models' / 'best.onnx'), '--threads', '2', *map(str, args)]
    return subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=180)


def checked(proc):
    if proc.returncode:
        raise ValueError(f'inference exited {proc.returncode}: {proc.stderr.strip()}')
    return [json.loads(line) for line in proc.stdout.splitlines()]


def infer(*args):
    return checked(invoke(*args))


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
            video_args = ('--input', video, '--frame-prefix', 'mjpeg', '--max-frames', 4)
            plain = invoke(*video_args)
            timed = invoke(*video_args, '--require-frames', 3, '--timing')
            check_rows(checked(timed), 'mjpeg', 3, video)
            require(checked(plain) == checked(timed) and plain.stdout == timed.stdout,
                    'opt-in timing changed the prediction trace')
            rows = [json.loads(line.removeprefix('edge_cpu_timing '))
                    for line in timed.stderr.splitlines() if line.startswith('edge_cpu_timing ')]
            require(len(rows) == 1, 'expected one timing record on stderr')
            timing = rows[0]
            require(timing['schema'] == 'edge_cpu_replay_timing_v1' and timing['frames'] == 3
                    and timing['model_sha256'] == MODEL_SHA and timing['threads'] == 2
                    and timing['source_sha256'] == hashlib.sha256(video.read_bytes()).hexdigest()
                    and 0 < timing['forward_p50_ms'] <= timing['forward_p95_ms']
                    and timing['load_seconds'] > 0 and timing['replay_fps'] > 0,
                    'invalid replay timing')
            short = invoke(*video_args, '--require-frames', 4, '--timing')
            require(short.returncode == 2 and not short.stdout
                    and 'decoded 3 frames; required at least 4' in short.stderr
                    and 'edge_cpu_timing ' not in short.stderr,
                    'short replay must fail without a prediction trace or timing report')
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
