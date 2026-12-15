"""Opt-in CPU person-count replay of fixed, SHA-bound video frames.

YOLOX tensor decode follows the OpenCV Zoo Apache-2.0 demo for its 2022nov
model. COCO class 0 is generic person, not a worker or signal-person role.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

from src.infer_onnx import media_sha256

YOLOX_PERSON_SHA256 = 'c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063'
SIDE = 640
SCORE = .5
IOU = .5


def load_detector(path):
    if media_sha256(path) != YOLOX_PERSON_SHA256:
        raise ValueError('YOLOX model SHA-256 mismatch')
    net = cv.dnn.readNetFromONNX(str(path))
    net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)
    if len(net.getUnconnectedOutLayersNames()) != 1:
        raise ValueError('unexpected YOLOX output signature')
    return net


def letterbox(bgr):
    height, width = bgr.shape[:2]
    ratio = min(SIDE / height, SIDE / width)
    w, h = int(width * ratio), int(height * ratio)
    if min(w, h) < 1:
        raise ValueError('unsupported frame aspect ratio')
    rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
    canvas = np.full((SIDE, SIDE, 3), 114, dtype=np.float32)
    canvas[:h, :w] = cv.resize(rgb, (w, h), interpolation=cv.INTER_LINEAR)
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None]), ratio


def decode(raw, ratio, width, height):
    data = np.asarray(raw)
    if data.shape != (1, 8400, 85) or not np.isfinite(data).all():
        raise ValueError('invalid YOLOX output')
    data = data[0]
    class_scores = data[:, 5:]
    # Match the official COCO suppression: only predictions whose top class is
    # person are eligible, and NMS is class-local in the upstream demo.
    score = data[:, 4] * class_scores[:, 0]
    indexes = np.flatnonzero((class_scores.argmax(axis=1) == 0) & (score > SCORE))
    if not indexes.size:
        return []
    grids, strides = [], []
    for step in (8, 16, 32):
        ys, xs = np.mgrid[:SIDE // step, :SIDE // step]
        grids.append(np.stack((xs, ys), axis=-1).reshape(-1, 2))
        strides.append(np.full((xs.size, 1), step))
    grid = np.concatenate(grids)[indexes]
    stride = np.concatenate(strides)[indexes]
    chosen = data[indexes]
    if np.abs(chosen[:, 2:4]).max() > 16:
        raise ValueError('YOLOX box scale out of range')
    center = (chosen[:, :2] + grid) * stride
    dimensions = np.exp(chosen[:, 2:4]) * stride
    boxes = np.concatenate((center - dimensions / 2, dimensions), axis=1)
    keep = cv.dnn.NMSBoxes(boxes.tolist(), score[indexes].tolist(), SCORE, IOU)
    hits = []
    for k in np.asarray(keep, dtype=int).ravel():
        x, y, w, h = boxes[k] / ratio
        x1, x2 = np.clip((x, x + w), 0, width).tolist()
        y1, y2 = np.clip((y, y + h), 0, height).tolist()
        if x1 < x2 and y1 < y2:
            hits.append({'score': round(float(score[indexes[k]]), 6),
                         'bbox_xyxy': [round(v, 3) for v in (x1, y1, x2, y2)]})
    return hits


def replay(video, manifest, model):
    from src.evaluate_people_counts import validate_manifest

    expected = validate_manifest(manifest)
    source = media_sha256(video)
    if source != manifest['source_sha256']:
        raise ValueError('video SHA-256 does not match count manifest')
    net = load_detector(model)
    cap = cv.VideoCapture(str(video))
    rows = []
    try:
        if not cap.isOpened():
            raise ValueError('cannot open input video')
        for index in range(1, max(expected) + 1):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f'video ended before annotated frame: {index}')
            if index not in expected:
                continue
            blob, ratio = letterbox(frame)
            net.setInput(blob)
            hits = decode(net.forward(), ratio, frame.shape[1], frame.shape[0])
            rows.append({'source_sha256': source, 'source_frame': index,
                         'model_sha256': YOLOX_PERSON_SHA256,
                         'people': {'total': len(hits), 'generic_person_boxes': hits}})
    finally:
        cap.release()
    if media_sha256(video) != source:
        raise ValueError('video changed during replay')
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error('threads must be positive')
    cv.setNumThreads(args.threads)
    try:
        manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
        for row in replay(args.input, manifest, args.model):
            print(json.dumps(row, separators=(',', ':')))
    except (OSError, ValueError, cv.error) as exc:
        print(f'YOLOX replay failed: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
