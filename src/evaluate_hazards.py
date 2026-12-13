"""Evaluate archived hazard detections on annotated frames (bounding boxes only)."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

# Verify against src/hazard_detection.py and the archived model metadata.
HAZARDS = {11: 'railing_missing', 13: 'hatch_open', 14: 'cover_bad',
           15: 'opening_hole', 16: 'scaffold_bad'}


def unit(value):
    return type(value) in (int, float) and 0 <= value <= 1


def read_records(stream, *, predictions):
    """Accept one complete record per frame, including frames with no objects."""
    frames = {}
    key = 'predictions' if predictions else 'objects'
    for number, line in enumerate(stream, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError('frame record must be an object')
            frame = row.get('frame')
            if not isinstance(frame, str) or not frame.strip() or frame in frames:
                raise ValueError('frame must be a unique nonempty string')
            if not isinstance(row.get(key), list):
                raise ValueError(f'{key} must be a list (possibly empty)')
            groups = defaultdict(list)
            for obj in row[key]:
                if not isinstance(obj, dict):
                    raise ValueError('each box record must be an object')
                cls = obj.get('class_id')
                box = obj.get('xyxy')
                if type(cls) is not int or cls not in HAZARDS:
                    raise ValueError(f'unsupported class_id {cls}')
                if (not isinstance(box, list) or len(box) != 4 or
                    not all(unit(x) for x in box) or
                    not (box[0] < box[2] and box[1] < box[3])):
                    raise ValueError('xyxy must contain normalized coordinates with positive area')
                score = obj.get('score') if predictions else None
                if predictions and not unit(score):
                    raise ValueError('prediction score must be in [0, 1]')
                groups[cls].append((box, score))
            frames[frame] = groups
        except ValueError as exc:
            raise ValueError(f'{key} line {number}: {exc}') from exc
    if not frames:
        raise ValueError(f'{key} contains no frames')
    return frames


def iou(a, b):
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    intersection = (max(0, min(a[2], b[2]) - max(a[0], b[0])) *
                    max(0, min(a[3], b[3]) - max(a[1], b[1])))
    return intersection / (area(a) + area(b) - intersection)


def metrics(tp, fp, fn):
    return {'tp': tp, 'fp': fp, 'fn': fn, 'support': tp + fn,
            'precision': tp / (tp + fp) if tp + fp else None,
            'recall': tp / (tp + fn) if tp + fn else None}


def evaluate(truth, predictions, min_iou, min_score):
    if truth.keys() != predictions.keys():
        missing = sorted(truth.keys() - predictions.keys())
        extra = sorted(predictions.keys() - truth.keys())
        raise ValueError(f'frame sets differ: {len(missing)} missing {missing[:3]}, '
                         f'{len(extra)} unexpected {extra[:3]}')
    classes = {}
    for cls, name in HAZARDS.items():
        tp = fp = fn = 0
        for frame, class_boxes in truth.items():
            actual = [coords for coords, _ in class_boxes.get(cls, [])]
            candidates = [entry for entry in predictions[frame].get(cls, [])
                          if entry[1] >= min_score]
            # Highest confidence first; prefer best available IoU.
            remaining = set(range(len(actual)))
            for coords, _ in sorted(candidates, key=lambda x: -x[1]):
                match = max(((iou(coords, actual[i]), -i) for i in remaining),
                            default=(-1, 0))
                if match[0] >= min_iou:
                    remaining.remove(-match[1])
                    tp += 1
                else:
                    fp += 1
            fn += len(remaining)
        classes[name] = {'class_id': cls, **metrics(tp, fp, fn)}
    totals = [sum(row[k] for row in classes.values()) for k in ('tp', 'fp', 'fn')]
    return {'schema_version': 1, 'frames': len(truth), 'min_iou': min_iou,
            'min_score': min_score, 'micro': metrics(*totals), 'classes': classes}


def main(argv=None, *, stdout=None, stderr=None):
    stdout = sys.stdout if stdout is None else stdout
    stderr = sys.stderr if stderr is None else stderr
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--truth', required=True, type=Path)
    parser.add_argument('--predictions', required=True, type=Path)
    parser.add_argument('--iou', type=float, default=.5)
    parser.add_argument('--score', type=float, default=.25)
    args = parser.parse_args(argv)
    if not (unit(args.iou) and args.iou > 0 and unit(args.score)):
        print('error: --iou must be in (0, 1] and --score must be in [0, 1]',
              file=stderr)
        return 2
    try:
        with args.truth.open(encoding='utf-8') as f:
            truth = read_records(f, predictions=False)
        with args.predictions.open(encoding='utf-8') as f:
            predictions = read_records(f, predictions=True)
        report = evaluate(truth, predictions, args.iou, args.score)
    except (OSError, ValueError) as exc:
        print(f'error: {exc}', file=stderr)
        return 2
    print(json.dumps(report, indent=2, allow_nan=False), file=stdout)
    return 0


if __name__ == '__main__':
    sys.exit(main())
