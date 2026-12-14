"""Experimental single-person fall replay using separately pinned ONNX models."""
import argparse
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
from tempfile import SpooledTemporaryFile

import numpy as np

if __package__:
    from .evaluate_fall_pilot import digest, media_timestamps
else:
    from evaluate_fall_pilot import digest, media_timestamps


PERSON = '47fd5599d6fa17608f03e0eb0ae230baa6e597d7e8a2c8199fe00abea55a701f'
POSE = '9d89c599319a18fb7d2e28451a883476164543182bafca5f09eb2cf767ed2f3f'
INPUT_PERSON = (1, 3, 224, 224)
INPUT_POSE = (1, 256, 256, 3)
POLICY = 'single-person-torso-drop-v1'


def anchors():
    cells = [[(x + .5) / side, (y + .5) / side]
             for side, repeats in ((28, 2), (14, 2), (7, 6))
             for y in range(side) for x in range(side) for _ in range(repeats)]
    return np.asarray(cells, np.float32)


ANCHORS = anchors()


def sigmoid(logits):
    return 1. / (1. + np.exp(-np.clip(logits, -40, 40)))


def load_model(path, expected_hash, input_shape, output_shapes, ort, threads):
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != expected_hash:
        raise ValueError('unrecognized ONNX model bytes')
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    model = ort.InferenceSession(blob, sess_options=opts, providers=['CPUExecutionProvider'])
    (x,) = model.get_inputs()
    bindings = {tuple(y.shape): y.name for y in model.get_outputs()}
    if (tuple(x.shape) != input_shape or x.type != 'tensor(float)' or
            set(bindings) != set(output_shapes)):
        raise ValueError('unexpected model signature')
    names = [bindings[shape] for shape in output_shapes]
    return lambda tensor: model.run(names, {x.name: np.ascontiguousarray(tensor)})


def detect_roi(frame, model, cv2):
    h, w = frame.shape[:2]
    scale = 224. / max(h, w)
    sw, sh = max(1, int(w * scale)), max(1, int(h * scale))
    x0, y0 = (224 - sw) // 2, (224 - sh) // 2
    original_to_input = np.array([sw / w, sh / h])
    pad = np.array([x0, y0])
    rgb = cv2.cvtColor(cv2.resize(frame, (sw, sh)), cv2.COLOR_BGR2RGB)
    canvas = np.zeros((224, 224, 3), np.float32)
    canvas[y0:y0+sh, x0:x0+sw] = rgb.astype(np.float32) / 127.5 - 1
    scores, regs = model(canvas.transpose(2, 0, 1)[None])
    if not np.isfinite(scores).all() or not np.isfinite(regs).all():
        raise ValueError('non-finite person detection output')
    scores = sigmoid(scores[0, :, 0])
    ranked = np.flatnonzero(scores >= .40)
    ranked = ranked[np.argsort(-scores[ranked], kind='stable')[:40]]
    selected = None
    for i in ranked:
        # First two virtual keypoints in the MediaPipe detector: hip center and full-body point.
        center, top = ((regs[0, i, 4:8].reshape(2, 2) + 224 * ANCHORS[i]) - pad) / original_to_input
        radius = float(np.linalg.norm(top - center))
        if not 10 <= radius <= 1.5 * max(w, h):
            continue
        if not (0 <= center[0] < w and 0 <= center[1] < h):
            continue
        if selected is None:
            selected = center, top, radius
        else:
            other, _, other_radius = selected
            # Nearby anchors describing the same body are redundant; ambiguous distant
            # candidates invalidate a single-subject sample.
            if np.linalg.norm(other - center) > .65 * min(radius, other_radius):
                return None
    return selected


def pose_warp(center, top, radius, cv2):
    direction = top - center
    angle = 90.0 + math.degrees(math.atan2(direction[1], direction[0]))
    matrix = cv2.getRotationMatrix2D(tuple(map(float, center)), angle, 128 / radius)
    matrix[:, 2] += 128 - center
    return matrix


def observe(frame, person_model, pose_model, cv2):
    roi = detect_roi(frame, person_model, cv2)
    if roi is None:
        return None
    warp = pose_warp(*roi, cv2)
    crop = cv2.warpAffine(frame, warp, (256, 256))
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    points, confidence = pose_model(rgb[None].astype(np.float32) / 255)
    if not np.isfinite(points).all() or not np.isfinite(confidence).all():
        raise ValueError('non-finite pose output')
    if confidence.item() < .5:
        return None
    points = points.reshape(39, 5)
    inv = cv2.invertAffineTransform(warp)
    xy = points[:, :2] @ inv[:, :2].T + inv[:, 2]
    probability = sigmoid(points[:, 3:]).min(axis=1)
    h, w = frame.shape[:2]
    pairs = [(s, hip) for s, hip in ((11, 23), (12, 24))
             if all(probability[i] >= .45 and 0 <= xy[i, 0] < w and 0 <= xy[i, 1] < h
                    for i in (s, hip))]
    if not pairs:
        return None
    shoulder, hip = xy[np.asarray(pairs)].mean(axis=0)
    delta = shoulder - hip
    length = float(np.linalg.norm(delta))
    if length < max(6.0, .012 * h):
        return None
    return ((shoulder + hip) / 2, length, float(abs(delta[1]) / length))


class FallRule:
    """Require upright evidence, a rapid torso descent and a persistent lateral posture."""
    def __init__(self):
        self.upright = deque()
        self.last = None
        self.horizontal = None
        self.alarmed = False

    def step(self, t, point):
        if point is None:
            if self.last and t - self.last[0] > .25:
                self.__init__()
            self.horizontal = None
            return 'unknown'
        center, length, vertical = point
        if self.last:
            elapsed = t - self.last[0]
            if (elapsed > .25 or np.linalg.norm(center - self.last[1]) >
                    (1.2 + 3 * elapsed) * max(length, self.last[2])):
                self.__init__()
        self.last = t, center, length
        while self.upright and t - self.upright[0][0] > 1.1:
            self.upright.popleft()
        if vertical >= .82:
            self.upright.append((t, center, length))
            self.alarmed = False
        if vertical <= .48:
            if self.horizontal is None and any(
                    .10 <= t - prior_t <= .90 and center[1] - prior[1] >= .85 * prior_len
                    and abs(center[0] - prior[0]) <= 2.2 * prior_len
                    for prior_t, prior, prior_len in self.upright):
                self.horizontal = t
            if self.horizontal is not None and t - self.horizontal >= .20:
                self.alarmed = True
            return 'alarm' if self.alarmed else 'observed'
        self.horizontal = None
        return 'observed'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('input', 'person-model', 'pose-model'):
        parser.add_argument('--'+arg, type=Path, required=True)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args(argv)
    if not 1 <= args.threads <= 8:
        parser.error('threads must be 1–8')
    import cv2
    import onnxruntime as ort
    try:
        cv2.setNumThreads(1)
        source = digest(args.input)
        times = media_timestamps(args.input)
        person = load_model(args.person_model, PERSON, INPUT_PERSON,
                            ((1, 2254, 1), (1, 2254, 12)), ort, args.threads)
        pose = load_model(args.pose_model, POSE, INPUT_POSE, ((1, 195), (1, 1),
                          (1, 256, 256, 1), (1, 64, 64, 39), (1, 117)), ort, args.threads)
        pose_head = lambda tensor: pose(tensor)[:2]
        video = cv2.VideoCapture(str(args.input))
        rule = FallRule()
        try:
            with SpooledTemporaryFile(max_size=2**20, mode='w+t', encoding='utf-8') as out:
                for idx, t in enumerate(times, 1):
                    ok, frame = video.read()
                    if not ok:
                        raise ValueError('decoded frames fewer than source timestamps')
                    point = observe(frame, person, pose_head, cv2)
                    print(json.dumps(dict(source_sha256=source, source_frame=idx, policy=POLICY,
                                          person_sha256=PERSON, pose_sha256=POSE,
                                          state=rule.step(float(t), point)), allow_nan=False), file=out)
                if video.read()[0] or digest(args.input) != source:
                    raise ValueError('frame count or source digest changed')
                out.seek(0)
                shutil.copyfileobj(out, sys.stdout)
        finally:
            video.release()
    except (ValueError, OSError, RuntimeError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
