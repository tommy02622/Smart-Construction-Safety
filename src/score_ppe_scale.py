"""Run a fixed local full-frame vs. full-frame-plus-slices PPE diagnosis."""
import argparse
from collections import defaultdict, Counter
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
import time
from zipfile import ZipFile

from src.audit_construction_ppe import SHA256, load_manifest, yolo_rows, zip_pairs
from src.evaluate_hazards import iou
from src.score_construction_ppe_val import ground_truth, score_image
from src.score_ppe_yolov8_pilot import MODEL_SHA, MIN_IOU, NMS, SCORE, decode, open_candidate, preprocessing


def tiles(width, height):
    """Four fixed 65% corner tiles in source pixels; not chosen by annotations."""
    tw, th = (65 * width + 99) // 100, (65 * height + 99) // 100
    return tuple(dict.fromkeys((x, y, x + tw, y + th)
                               for y in (0, height - th) for x in (0, width - tw)
                               if (tw, th) != (width, height)))


def remap(box, roi, width, height):
    x, y, x2, y2 = roi
    l, t, r, b = box['xyxy']
    return dict(box, xyxy=[(x + l*(x2-x))/width, (y+t*(y2-y))/height,
                           (x + r*(x2-x))/width, (y+b*(y2-y))/height])


def fuse(boxes):
    kept = []
    for box in sorted(boxes, key=lambda item: -item['score']):
        if not any(prior['label'] == box['label'] and iou(prior['xyxy'], box['xyxy']) > NMS
                   for prior in kept):
            kept.append(box)
    return kept


def run(dataset, model, *, limit=200):
    import cv2
    import numpy as np
    import onnxruntime as ort

    session, inp, out = open_candidate(model, ort)
    cv2.setNumThreads(1)

    def predict(frame):
        tensor, geo = preprocessing(frame)
        raw, = session.run([out], {inp: tensor})
        return decode(raw, geo)

    result = defaultdict(Counter)
    durations = defaultdict(list)
    native_bins = Counter()
    with dataset.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != SHA256:
            raise ValueError('publisher ZIP SHA-256 mismatch')
        stream.seek(0)
        with ZipFile(stream) as z:
            meta = load_manifest(z)
            pairs = sorted((stem, pair) for (split, stem), pair in zip_pairs(z).items() if split=='val')
            if len(pairs) != 200:
                raise ValueError('unexpected validation image count')
            for index, (_, pair) in enumerate(pairs[:limit], 1):
                img = pair['images']
                m = meta['val', Path(img.filename).name]
                raw, labels = z.read(img), z.read(pair['labels'])
                if hashlib.sha256(raw).hexdigest() != m['sha256'] or len(yolo_rows(labels)) != m['annotations']:
                    raise ValueError('image identity or annotation count mismatch')
                frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError('undecodable validation image')
                h,w=frame.shape[:2]
                stratum = 'native_640_or_less' if max(w,h) <= 640 else 'native_above_640'
                native_bins[stratum] += 1
                truth = ground_truth(labels,w,h)
                t=time.perf_counter_ns()
                base=predict(frame)
                t1=time.perf_counter_ns()
                more=list(base)
                for roi in tiles(w,h):
                    x,y,x2,y2=roi
                    more.extend(remap(b,roi,w,h) for b in predict(frame[y:y2,x:x2]))
                combo=fuse(more)
                t2=time.perf_counter_ns()
                durations['full'].append((t1-t)/1e6)
                durations['full_plus_four_tiles'].append((t2-t)/1e6)
                for policy, preds in [('full',base),('full_plus_four_tiles',combo)]:
                    for label, counts in score_image(truth,preds).items():
                        result[('all',policy,label)].update(counts)
                        result[(stratum,policy,label)].update(counts)
                if index % 20 == 0:
                    print(f'{index}/{limit}', file=sys.stderr)
    summary={}
    for (stratum,policy,label),counts in result.items():
        summary.setdefault(stratum,{}).setdefault(policy,{})[label]=dict(counts)
    return dict(dataset_sha256=SHA256, model_sha256=MODEL_SHA, fixed_confidence=SCORE,
                nms_iou=NMS, matching_iou=MIN_IOU, sample_count=limit,
                native_bins=dict(native_bins), results=summary,
                median_cpu_ms={k:median(v) for k,v in durations.items()},
                external_holdout=False, unknown_training_overlap=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--limit',type=int,default=200)
    a=p.parse_args()
    if not 1 <= a.limit <= 200:
        p.error('limit must be 1–200')
    print(json.dumps(run(a.archive,a.model,limit=a.limit),indent=2,allow_nan=False))
