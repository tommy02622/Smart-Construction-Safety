"""Compare two unchanged CPU detectors on a separate, fixed excavator video."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from .evaluate_hazards import iou, metrics
from .score_excavator_candidate import (
    ARCHIVE_SHA256, ARCHIVED_SCORE, MATCH_IOU, MODEL_SHA, NMS, SCORE,
    open_pair, pick_frames, predict_pair,
)

LABEL_SHA = '662f706ec425ad4adfa90bae8d6bbc5e003f3be428886698fd3562dcc8d3ce1d'
SETS = ('near_pair', 'far_single')
MODELS = ('archived', 'candidate')


def normalize(box):
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= 480 and 0 <= y0 < y1 <= 270):
        raise ValueError('invalid preview coordinates')
    return [x0 / 480, y0 / 270, x1 / 480, y1 / 270]


def ignore_fraction(box, region):
    x0, y0, x1, y1 = box
    a0, b0, a1, b1 = region
    area = (x1 - x0) * (y1 - y0)
    return max(0, min(x1, a1) - max(x0, a0)) * max(0, min(y1, b1) - max(y0, b0)) / area


def match(targets, ignore, predictions):
    remaining = list(targets)
    tp = fp = excluded = 0
    for pred in sorted(predictions, key=lambda p: -p['score']):
        box = pred['xyxy']
        best, idx = max(((iou(box, t), i) for i, t in enumerate(remaining)), default=(0, -1))
        if best >= MATCH_IOU:
            remaining.pop(idx)
            tp += 1
        elif not any(iou(box, t) >= MATCH_IOU for t in targets) and any(
            ignore_fraction(box, region) >= .5 for region in ignore
        ):
            excluded += 1
        else:
            fp += 1
    return dict(tp=tp, fp=fp, fn=len(remaining), ignored=excluded)


def compare(archive, candidate, video):
    import cv2
    import onnxruntime as ort

    p = Path(__file__).resolve().parents[1] / 'docs' / 'excavator_kanagawa_labels.json'
    raw = p.read_bytes()
    if hashlib.sha256(raw).hexdigest() != LABEL_SHA:
        raise ValueError('fixed annotation SHA-256 mismatch')
    labels = json.loads(raw)
    requested = {int(i): v for i, v in labels['frames'].items()}
    pair = open_pair(archive, candidate, ort)
    rows = []
    for i, frame in pick_frames(video, labels['sha256'], requested).items():
        target = requested[i]
        truth = [normalize(box) for box in target['targets']]
        ignored = [normalize(box) for box in target['ignore']]
        boxes = predict_pair(frame, pair, cv2)[:2]
        groups = {
            name: dict(counts=match(truth, ignored, preds), detections=preds)
            for name, preds in zip(MODELS, boxes)
        }
        rows.append(dict(frame=i, stratum=target['stratum'], **groups))

    def summarize(subset, name):
        tp, fp, fn, ignored = (sum(r[name]['counts'][k] for r in subset)
                              for k in ('tp', 'fp', 'fn', 'ignored'))
        return dict(**metrics(tp, fp, fn), ignored=ignored, frames=len(subset))

    summary = {
        name: dict(all=summarize(rows, name), **{
            part: summarize([r for r in rows if r['stratum'] == part], name) for part in SETS
        })
        for name in MODELS
    }
    return dict(source_sha256=labels['sha256'], label_sha256=LABEL_SHA, archive_model_sha256=ARCHIVE_SHA256,
                candidate_model_sha256=MODEL_SHA, archived_confidence=ARCHIVED_SCORE,
                candidate_confidence=SCORE, matching_iou=MATCH_IOU, nms=NMS, metrics=summary, frames=rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('archive', 'candidate', 'video'):
        p.add_argument('--'+flag, type=Path, required=True)
    args = p.parse_args(argv)
    try:
        result = compare(args.archive, args.candidate, args.video)
    except (OSError, ValueError, ImportError, SyntaxError) as exc:
        print(f'Kanagawa replay failed: {exc}', file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
