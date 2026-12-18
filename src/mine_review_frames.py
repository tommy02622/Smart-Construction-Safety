"""Rank moments for manual review. Outputs frame references only, never labels."""
import argparse
import json
from pathlib import Path

from . import infer_onnx as model
from .evaluate_hazards import iou


def reason(hits, raw_peak):
    openings = [h for h in hits if h['class_id'] == 15]
    covers = [h for h in hits if h['class_id'] in (12, 14)]
    if any(iou(a['xyxy'], b['xyxy']) >= .5 for a in openings for b in covers):
        return 'cover_conflict'
    if openings:
        return 'opening_candidate'
    if raw_peak >= .25:
        return 'other_class_won'
    if raw_peak >= .05:
        return 'weak_signal'
    return 'control'


def shortlist(rows, per_group, gap):
    selected = []
    # Give priority to disagreements. Keep controls for possible silent misses.
    for category in ('cover_conflict', 'other_class_won', 'weak_signal', 'opening_candidate', 'control'):
        group = [r for r in rows if r['reason'] == category]
        if category != 'control':
            group.sort(key=lambda r: -r['peak'])
        kept = 0
        for row in group:
            if any(abs(row['frame'] - s['frame']) < gap for s in selected):
                continue
            selected.append(row)
            kept += 1
            if kept >= per_group:
                break
    return sorted(selected, key=lambda r: r['frame'])


def mine(path, stride, limit, per_group, gap):
    import cv2
    import onnxruntime as ort
    digest = model.media_sha256(path)
    session, inp, out = model.open_model(Path('models/best.onnx'), ort, 2)
    rows = []
    for idx, frame in enumerate(model.read_frames(path, False, cv2, stride * limit)):
        if idx % stride:
            continue
        blob, geometry = model.tensor(frame, cv2)
        raw, = session.run([out], {inp: blob})
        hits = model.boxes_from_output(raw, geometry, .25, .35, include_covers=True)
        peak = float(raw[0, 19].max())
        rows.append(dict(frame=idx+1, peak=peak, reason=reason(hits, peak)))
    if not rows or digest != model.media_sha256(path):
        raise ValueError('no samples or source changed')
    return dict(source_sha256=digest, model_sha256=model.ARCHIVE_SHA256,
                index_base=1, frames_sampled=len(rows), stride=stride,
                per_group=per_group, minimum_gap=gap,
                counts={k: sum(r['reason'] == k for r in rows) for k in sorted({r['reason'] for r in rows})},
                review_only=shortlist(rows, per_group, gap))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('video', type=Path)
    p.add_argument('--stride', type=int, default=10)
    p.add_argument('--limit', type=int, default=60)
    p.add_argument('--per-group', type=int, default=4)
    p.add_argument('--gap', type=int, default=30)
    a = p.parse_args()
    if min(a.stride, a.limit, a.per_group, a.gap) < 1:
        p.error('sampling arguments must be positive')
    print(json.dumps(mine(a.video, a.stride, a.limit, a.per_group, a.gap),
                     allow_nan=False, indent=2))
