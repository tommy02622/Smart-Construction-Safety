"""Replay an image-plane zone with pinned YOLOX generic person boxes on CPU."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import SpooledTemporaryFile
import shutil
import sys

import cv2 as cv

from src.infer_onnx import media_sha256, read_frames
from src.replay_yolox_people import YOLOX_PERSON_SHA256, decode, letterbox, load_detector

EPS = 1e-9
EDGE_MARGIN = 0.02


def cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def on_edge(a, b, p):
    return abs(cross(a, b, p)) <= EPS and all(
        min(a[i], b[i]) - EPS <= p[i] <= max(a[i], b[i]) + EPS for i in (0, 1))


def segments_touch(a, b, c, d):
    for start, end, point in ((a, b, c), (a, b, d), (c, d, a), (c, d, b)):
        if on_edge(start, end, point):
            return True
    def opposite(x, y):
        return (x > EPS and y < -EPS) or (y > EPS and x < -EPS)
    return opposite(cross(a, b, c), cross(a, b, d)) and opposite(cross(c, d, a), cross(c, d, b))


def load_polygon(vertices):
    if not isinstance(vertices, list) or not 3 <= len(vertices) <= 64:
        raise ValueError('polygon needs 3 to 64 vertices; do not repeat the first vertex')
    points = []
    for item in vertices:
        if not isinstance(item, list) or len(item) != 2 or any(
                type(n) not in (int, float) or not 0 <= n <= 1 for n in item):
            raise ValueError('polygon coordinates must be numbers in [0, 1]')
        points.append(tuple(float(n) for n in item))
    if len(set(points)) != len(points):
        raise ValueError('duplicate polygon vertex')
    for i, a in enumerate(points):
        b = points[(i + 1) % len(points)]
        if math.dist(a, b) <= EPS or abs(cross(points[i - 1], a, b)) <= EPS:
            raise ValueError('remove degenerate or collinear vertices')
        for j in range(i + 2, len(points)):
            if i == 0 and j == len(points) - 1:
                continue
            if segments_touch(a, b, points[j], points[(j + 1) % len(points)]):
                raise ValueError('polygon edges intersect or touch')
    return tuple(points)


def contains(polygon, point):
    x, y = point
    inside = False
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        if on_edge(a, b, point):
            return True
        if (a[1] > y) != (b[1] > y):
            if x < a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]):
                inside = not inside
    return inside


def classify(polygon, hits, width, height):
    people = []
    for hit in hits:
        x0, y0, x1, y1 = hit['bbox_xyxy']
        p = ((x0 + x1) / (2 * width), y1 / height)
        # Side/bottom truncation can invalidate the estimated ground point.
        # A top-clipped head does not by itself invalidate the lower edge.
        if x0 <= width * EDGE_MARGIN or x1 >= width * (1 - EDGE_MARGIN) or p[1] >= 1 - EDGE_MARGIN:
            status, estimate = 'unknown', None
        else:
            status = 'inside' if contains(polygon, p) else 'outside'
            estimate = list(p)
        people.append({**hit, 'ground_proxy_xy': estimate, 'zone_position': status})
    counts = {name: sum(p['zone_position'] == name for p in people)
              for name in ('inside', 'outside', 'unknown')}
    state = ('inside_detected' if counts['inside'] else
             'position_unknown' if counts['unknown'] else
             'outside_only_observed' if counts['outside'] else 'no_detection')
    return {'state': state, 'counts': counts, 'people': people}


def run(args):
    config_bytes = args.zone.read_bytes()
    config = json.loads(config_bytes)
    if not isinstance(config, dict) or set(config) != {'source_sha256', 'polygon_xy'}:
        raise ValueError('zone needs exactly source_sha256 and polygon_xy')
    polygon = load_polygon(config['polygon_xy'])
    source = media_sha256(args.input)
    if config['source_sha256'] != source:
        raise ValueError('zone input source SHA-256 mismatch')
    config_hash = hashlib.sha256(config_bytes).hexdigest()
    cv.setNumThreads(args.threads)
    net = load_detector(args.model)
    count = 0
    with SpooledTemporaryFile(max_size=2**20, mode='w+t', encoding='utf-8') as out:
        for count, frame in enumerate(read_frames(args.input, False, cv, args.frame or args.max_frames), 1):
            if args.frame and count != args.frame:
                continue
            height, width = frame.shape[:2]
            blob, ratio = letterbox(frame)
            net.setInput(blob)
            hits = decode(net.forward(), ratio, width, height)
            result = classify(polygon, hits, width, height)
            row = dict(source_sha256=source, source_frame=count, zone_sha256=config_hash,
                       model_sha256=YOLOX_PERSON_SHA256, **result)
            print(json.dumps(row, allow_nan=False, separators=(',', ':')), file=out)
        if count == 0 or (args.frame and count < args.frame):
            raise ValueError('requested frame not decodable')
        if media_sha256(args.input) != source or args.zone.read_bytes() != config_bytes:
            raise ValueError('source or zone changed during replay')
        out.seek(0)
        shutil.copyfileobj(out, sys.stdout)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('input', 'model', 'zone'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--max-frames', type=int, default=300)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--frame', type=int, help='evaluate only this 1-based decoded frame')
    args = parser.parse_args(argv)
    if min(args.max_frames, args.threads) < 1 or (
            args.frame is not None and not 1 <= args.frame <= args.max_frames):
        parser.error('threads/max-frames must be positive and frame within the decode range')
    try:
        run(args)
    except (OSError, ValueError, cv.error) as exc:
        print(f'custom-zone replay failed: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
