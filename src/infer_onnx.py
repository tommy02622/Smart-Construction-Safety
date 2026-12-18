"""CPU-only video/image box inference for the archived construction safety ONNX."""
import argparse
import hashlib
import json
import platform
import shutil
from pathlib import Path
import sys
from tempfile import SpooledTemporaryFile
from time import perf_counter

import numpy as np


SIZE = 640
CLASS_COUNT = 18
CLASS_IDS = (11, 13, 14, 15, 16, 17)
PEOPLE = (0, 1)
PEOPLE_COUNT_SCORE = .25
ASPECT_CONFIDENCE = .1
ASPECT_RATIO = .8
ARCHIVE_SHA256 = "21a8f0c880c88fc1f172b967ab4d86fc242364e88efa7dcd8e7a16c425295ccb"


def tensor(frame, cv2):
    """Same centered letterbox convention as the image-model export."""
    h, w = frame.shape[:2]
    gain = min(SIZE / w, SIZE / h)
    sw, sh = round(w * gain), round(h * gain)
    sw, sh = max(1, sw), max(1, sh)
    left, top = (SIZE - sw) // 2, (SIZE - sh) // 2
    canvas = np.full((SIZE, SIZE, 3), 114, dtype=np.uint8)
    canvas[top:top + sh, left:left + sw] = cv2.resize(frame, (sw, sh))
    x = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
    return x / 255, (left, top, sw, sh)


def overlaps(box, boxes):
    lo = np.maximum(box[:2], boxes[:, :2])
    hi = np.minimum(box[2:], boxes[:, 2:])
    inter = np.maximum(hi - lo, 0).prod(axis=1)
    sizes = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    area = (box[2:] - box[:2]).prod()
    union = area + sizes - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def archived_box_pixels(xywh):
    """Pinned best.onnx emits normalized model-space xywh, not input pixels."""
    coords = xywh * SIZE
    return np.column_stack((coords[:, :2] - coords[:, 2:] / 2,
                            coords[:, :2] + coords[:, 2:] / 2))


def boxes_from_output(raw, geometry, structural, fall, iou=.45, *, include_people=False,
                      include_covers=False):
    """Decode raw YOLOv8-seg output, using box scores but not mask prototypes."""
    if raw.shape != (1, 4 + CLASS_COUNT + 32, 8400) or not np.isfinite(raw).all():
        raise ValueError(f'unexpected or non-finite detection tensor: {raw.shape}')
    rows = raw[0].T
    probs = rows[:, 4:4 + CLASS_COUNT]
    if (probs < 0).any() or (probs > 1).any():
        raise ValueError('class probabilities outside [0, 1]')
    labels = probs.argmax(axis=1)
    scores = probs.max(axis=1)
    left, top, sw, sh = geometry
    result = []
    for cls in CLASS_IDS + (PEOPLE if include_people else ()) + ((12,) if include_covers else ()):
        threshold = ASPECT_CONFIDENCE if cls in PEOPLE else fall if cls == 17 else structural
        ranked = np.flatnonzero((labels == cls) & (scores >= threshold))
        ranked = ranked[np.argsort(-scores[ranked], kind='stable')[:1000]]
        boxes = archived_box_pixels(rows[ranked, :4])
        boxes = np.clip((boxes - [left, top, left, top]) / [sw, sh, sw, sh], 0, 1)
        indices = np.flatnonzero((boxes[:, 2:] > boxes[:, :2]).all(axis=1))
        kept = 0
        while indices.size and kept < 100:
            i = indices[0]
            result.append(dict(class_id=cls, xyxy=boxes[i].tolist(),
                               score=float(scores[ranked[i]])))
            indices = indices[1:]
            indices = indices[overlaps(boxes[i], boxes[indices]) <= iou]
            kept += 1
    return sorted(result, key=lambda hit: -hit['score'])


def portable_aspect_fall(detections, width, height):
    """Original aspect-ratio criterion, without the old engine or test-time augmentation."""
    for hit in detections:
        if hit['class_id'] not in PEOPLE:
            continue
        x0, y0, x1, y1 = hit['xyxy']
        if (x1 - x0) * width > ASPECT_RATIO * (y1 - y0) * height:
            return True
    return False


def count_people(detections):
    """Count visible archived worker/signal-man boxes, not unique tracks."""
    boxes = [hit for hit in detections if hit['class_id'] in PEOPLE
             and hit['score'] >= PEOPLE_COUNT_SCORE]
    worker = sum(hit['class_id'] == 0 for hit in boxes)
    signal_man = len(boxes) - worker
    return dict(worker=worker, signal_man=signal_man, total=len(boxes), boxes=boxes)


class FallConfirmation:
    """Require overlapping class-17 boxes on consecutive frames; never infer from aspect ratio."""
    def __init__(self, frames, threshold=.4):
        self.frames = frames
        self.threshold = threshold
        self.previous = []

    def step(self, candidates):
        current, result = [], []
        available = list(self.previous)
        for hit in candidates:
            box = np.array(hit['xyxy'])
            count = 1
            if available:
                scores = overlaps(box, np.array([x[0] for x in available]))
                best = int(scores.argmax())
                if scores[best] >= self.threshold:
                    count = available.pop(best)[1] + 1
            current.append((box, count))
            result.append({**hit, 'consecutive_frames': count,
                           'confirmed': count >= self.frames})
        self.previous = current
        return result


def open_model(path, ort, threads):
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != ARCHIVE_SHA256:
        raise ValueError('model does not match the verified repository ONNX SHA-256')
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    model = ort.InferenceSession(blob, sess_options=opts, providers=['CPUExecutionProvider'])
    inputs, outputs = model.get_inputs(), model.get_outputs()
    if (len(inputs) != 1 or inputs[0].shape != [1, 3, SIZE, SIZE]
            or inputs[0].type != 'tensor(float)' or len(outputs) != 2
            or outputs[0].shape != [1, 54, 8400] or outputs[1].shape != [1, 32, 160, 160]):
        raise ValueError('unexpected ONNX input/output signature')
    return model, inputs[0].name, outputs[0].name


def read_frames(path, synthetic, cv2, maximum):
    if synthetic:
        yield np.full((360, 640, 3), 114, dtype=np.uint8)
        return
    if not path.is_file():
        raise ValueError('input file does not exist')
    if path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError('image could not be decoded')
        yield image
        return
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError('video could not be opened')
        for _ in range(maximum):
            ok, frame = capture.read()
            if not ok:
                break
            yield frame
    finally:
        capture.release()


def media_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=Path('models/best.onnx'), type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--input', type=Path)
    group.add_argument('--smoke', action='store_true', help='run one synthetic blank frame')
    parser.add_argument('--frame-prefix', default='frame')
    parser.add_argument('--max-frames', type=int, default=300)
    parser.add_argument('--require-frames', type=int, default=1,
                        help='fail without emitting a trace if fewer frames decode')
    parser.add_argument('--timing', action='store_true',
                        help='emit separate CPU replay timing JSON on stderr')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--structural-score', type=float, default=.25)
    parser.add_argument('--fall-score', type=float, default=.35)
    parser.add_argument('--compare-aspect-fall', action='store_true',
                        help='emit an experimental portable worker-box baseline without augmentation')
    parser.add_argument('--count-people', action='store_true',
                        help='count archived worker/signal-man boxes per frame at score >= .25')
    parser.add_argument('--fall-frames', type=int, default=3)
    args = parser.parse_args(argv)
    if not (0 < args.structural_score <= 1 and 0 < args.fall_score <= 1):
        parser.error('score thresholds must be in (0, 1]')
    if min(args.max_frames, args.threads, args.fall_frames) < 1 or not args.frame_prefix.strip():
        parser.error('counts must be positive and frame-prefix must not be empty')
    if not 1 <= args.require_frames <= args.max_frames:
        parser.error('require-frames must be in [1, max-frames]')
    if args.smoke and args.require_frames != 1:
        parser.error('synthetic smoke can only provide one frame')
    import cv2
    import onnxruntime as ort

    load_start = perf_counter()
    model, input_name, output_name = open_model(args.model, ort, args.threads)
    load_seconds = perf_counter() - load_start
    forward_ms = []
    tracker = FallConfirmation(args.fall_frames)
    source = None if args.smoke else media_sha256(args.input)
    count = 0
    # Keep incomplete or changed-source traces out of stdout.
    with SpooledTemporaryFile(max_size=2 * 1024 * 1024, mode='w+t', encoding='utf-8') as output:
        replay_start = perf_counter()
        for count, frame in enumerate(read_frames(args.input, args.smoke, cv2, args.max_frames), 1):
            data, geometry = tensor(frame, cv2)
            if args.timing:
                start = perf_counter()
            raw, = model.run([output_name], {input_name: data})
            if args.timing:
                forward_ms.append((perf_counter() - start) * 1000)
            detections = boxes_from_output(raw, geometry, args.structural_score, args.fall_score,
                                           include_people=args.compare_aspect_fall or args.count_people)
            row = {'frame': f'{args.frame_prefix}/{count:06d}',
                   'predictions': [d for d in detections if d['class_id'] in CLASS_IDS[:-1]],
                   'fall_candidates': tracker.step([d for d in detections if d['class_id'] == 17])}
            if args.compare_aspect_fall:
                h, w = frame.shape[:2]
                row['aspect_fall'] = portable_aspect_fall(detections, w, h)
                row['aspect_people_count'] = sum(d['class_id'] in PEOPLE for d in detections)
            if args.count_people:
                row['people'] = count_people(detections)
            if source is not None:
                row.update(source_sha256=source, source_frame=count, model_sha256=ARCHIVE_SHA256)
            print(json.dumps(row, allow_nan=False), file=output)
        replay_seconds = perf_counter() - replay_start
        if count == 0:
            raise ValueError('no decodable input frames')
        if count < args.require_frames:
            raise ValueError(f'decoded {count} frames; required at least {args.require_frames}')
        if source is not None and source != media_sha256(args.input):
            raise ValueError('source changed during inference; discard the trace')
        output.seek(0)
        shutil.copyfileobj(output, sys.stdout)
    print(f'processed {count} frame(s) on CPU', file=sys.stderr)
    if args.timing:
        p50, p95 = np.percentile(forward_ms, [50, 95])
        report = dict(schema='edge_cpu_replay_timing_v1', frames=count,
                      source_sha256=source, model_sha256=ARCHIVE_SHA256,
                      os=platform.system(), arch=platform.machine(),
                      python=platform.python_version(), onnxruntime=ort.__version__,
                      numpy=np.__version__, opencv=cv2.__version__, threads=args.threads,
                      load_seconds=load_seconds, replay_seconds=replay_seconds,
                      replay_fps=count / replay_seconds,
                      forward_p50_ms=float(p50), forward_p95_ms=float(p95))
        print('edge_cpu_timing ' + json.dumps(report, allow_nan=False, sort_keys=True),
              file=sys.stderr)
    return 0


def main():
    try:
        return run()
    except (ImportError, OSError, ValueError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
