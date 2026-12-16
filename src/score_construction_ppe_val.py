"""Score a pinned PPE ONNX on the publisher's development split, not field footage."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from zipfile import BadZipFile, ZipFile

import numpy as np

from src.audit_construction_ppe import SHA256, load_manifest, yolo_rows, zip_pairs
from src.evaluate_hazards import iou, metrics
from src.score_ppe_yolov8_pilot import (
    MODEL_SHA, MIN_IOU, NAMES, NMS, SCORE, decode, open_candidate, preprocessing,
)

LABELS = {0: 'safety_helmet', 2: 'safety_jacket'}


def ground_truth(data, width, height):
    scale = 640 / max(width, height)
    return [
        dict(label=LABELS[cls],
             xyxy=[max(0, x-w/2), max(0, y-h/2), min(1, x+w/2), min(1, y+h/2)],
             small=w * width * h * height * scale**2 < 32**2)
        for cls, x, y, w, h in yolo_rows(data) if cls in LABELS
    ]


def score_image(actual, predicted):
    report = {}
    for name in NAMES.values():
        truth = [hit for hit in actual if hit['label'] == name]
        remaining = set(range(len(truth)))
        tp = fp = small_tp = 0
        for pred in sorted((box for box in predicted if box['label'] == name),
                           key=lambda box: -box['score']):
            overlap, index = max(((iou(pred['xyxy'], truth[i]['xyxy']), -i) for i in remaining),
                                 default=(-1, 0))
            if overlap >= MIN_IOU:
                remaining.remove(-index)
                tp += 1
                small_tp += truth[-index]['small']
            else:
                fp += 1
        report[name] = dict(tp=tp, fp=fp, fn=len(remaining), small_tp=small_tp,
                            small_support=sum(hit['small'] for hit in truth))
    return report


def run(dataset, model):
    import cv2 as cv
    import onnxruntime as ort

    session, input_name, output_name = open_candidate(model, ort)
    totals = {n: dict(tp=0, fp=0, fn=0, small_tp=0, small_support=0) for n in NAMES.values()}
    with dataset.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != SHA256:
            raise ValueError('expected the pinned November 2026 dataset digest')
        stream.seek(0)
        with ZipFile(stream) as archive:
            pairs = zip_pairs(archive)
            meta = load_manifest(archive)
            validation = sorted((stem, pair) for (split, stem), pair in pairs.items()
                                if split == 'val')
            if len(validation) != 200:
                raise ValueError('expected the exact 200-image publisher validation split')
            for _, pair in validation:
                image_info = pair['images']
                published = meta['val', Path(image_info.filename).name]
                encoded = archive.read(image_info)
                if hashlib.sha256(encoded).hexdigest() != published['sha256']:
                    raise ValueError('validation image does not match its manifest')
                labels = archive.read(pair['labels'])
                if len(yolo_rows(labels)) != published['annotations']:
                    raise ValueError('validation labels do not match manifest count')
                frame = cv.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv.IMREAD_COLOR)
                if frame is None:
                    raise ValueError('cannot decode validation image')
                h, w = frame.shape[:2]
                tensor, geometry = preprocessing(frame)
                raw, = session.run([output_name], {input_name: tensor})
                scored = score_image(ground_truth(labels, w, h), decode(raw, geometry))
                for name, counts in scored.items():
                    for key, count in counts.items():
                        totals[name][key] += count
    out = {}
    for name, counts in totals.items():
        tp, fp, fn = (counts[k] for k in ('tp', 'fp', 'fn'))
        small_tp, small_support = (counts[k] for k in ('small_tp', 'small_support'))
        large_tp, large_support = tp-small_tp, tp+fn-small_support
        out[name] = dict(**metrics(tp, fp, fn),
                         small=dict(tp=small_tp, support=small_support,
                                    recall=small_tp/small_support if small_support else None),
                         other=dict(tp=large_tp, support=large_support,
                                    recall=large_tp/large_support if large_support else None))
    return dict(schema_version=1, images=200, split='publisher_val', model_sha256=MODEL_SHA,
                dataset_sha256=SHA256, confidence=SCORE, nms=NMS, matching_iou=MIN_IOU,
                external_site_holdout=False, training_overlap_verified=False, results=out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', required=True, type=Path)
    p.add_argument('--model', required=True, type=Path)
    a = p.parse_args(argv)
    try:
        result = run(a.archive, a.model)
    except (OSError, ImportError, BadZipFile, ValueError, KeyError, SyntaxError) as exc:
        print(f'PPE validation replay rejected: {exc}', file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
