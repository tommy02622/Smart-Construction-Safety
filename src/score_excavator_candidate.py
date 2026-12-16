"""Compare verified archived and candidate excavator boxes on frozen videos."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from .compare_excavator import excavator_candidates
from .evaluate_hazards import iou, metrics
from .infer_onnx import ARCHIVE_SHA256, media_sha256, open_model, tensor
from .score_ppe_yolov8_pilot import MODEL_SHA, NMS, SCORE, decode, preprocessing

LABEL_SHA = '98dfa8c05c80c021f326af87b5e7494cb758555f7243a9ab4400b6968df26c6c'
ARCHIVED_SCORE = .25
MATCH_IOU = .50
WIDTH, HEIGHT = 1920, 1080
EXCAVATOR = {8: 'excavator'}


def pick_frames(media, expected_sha, requested):
    """Decode both fixed sources via the same FFmpeg software pipeline."""
    if media_sha256(media) != expected_sha:
        raise ValueError('source SHA-256 mismatch')
    frames = {}
    maximum = max(requested)
    frame_size = WIDTH * HEIGHT * 3
    with subprocess.Popen(
        ['ffmpeg', '-v', 'error', '-nostdin', '-threads', '2', '-hwaccel', 'none',
         '-i', str(media.resolve()), '-map', '0:v:0', '-an', '-sn', '-dn',
         '-frames:v', str(maximum), '-fps_mode', 'passthrough',
         '-pix_fmt', 'bgr24', '-threads', '1', '-f', 'rawvideo', 'pipe:1'],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    ) as process:
        for i in range(1, maximum + 1):
            data = process.stdout.read(frame_size)
            if len(data) != frame_size:
                break
            if i in requested:
                frames[i] = np.frombuffer(data, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)
        process.stdout.close()
        if process.wait() or set(frames) != set(requested):
            raise ValueError('unable to decode all frozen frame ordinals')
    if media_sha256(media) != expected_sha:
        raise ValueError('source changed during video decode')
    return frames


def normalized(box, geo):
    l, t, w, h = geo
    return np.clip((np.asarray(box) - [l,t,l,t]) / [w,h,w,h], 0, 1).tolist()


def score_frame(truth, predictions):
    tp = 0
    fp = 0
    for it in sorted(predictions, key=lambda x: -x['score']):
        if truth is not None and not tp and iou(truth, it['xyxy']) >= MATCH_IOU:
            tp = 1
        else:
            fp += 1
    return dict(tp=tp, fp=fp, fn=int(truth is not None and not tp))


def open_pair(archive, candidate, ort):
    old, old_in, old_out = open_model(archive, ort, 2)
    payload = candidate.read_bytes()
    if hashlib.sha256(payload).hexdigest() != MODEL_SHA:
        raise ValueError('candidate SHA-256 mismatch')
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    new = ort.InferenceSession(payload, sess_options=opts, providers=['CPUExecutionProvider'])
    ni, no = new.get_inputs(), new.get_outputs()
    meta = ast.literal_eval(new.get_modelmeta().custom_metadata_map.get('names', '{}'))
    if (len(ni) != 1 or len(no) != 1 or ni[0].shape != [1,3,640,640]
            or ni[0].type != 'tensor(float)' or no[0].shape != [1,18,8400]
            or meta.get(8) != 'excavator'):
        raise ValueError('unknown candidate signature')
    return old, old_in, old_out, new, ni[0].name, no[0].name


def predict_pair(frame, pair, cv2):
    old, old_in, old_out, new, new_in, new_out = pair
    batch, geo = tensor(frame, cv2)
    old_raw, = old.run([old_out], {old_in: batch})
    old_boxes = [dict(score=s, xyxy=normalized(b, geo))
                 for b, s, _ in excavator_candidates(old_raw, ARCHIVED_SCORE)]
    old_boxes = [d for d in old_boxes if d['xyxy'][0] < d['xyxy'][2]
                 and d['xyxy'][1] < d['xyxy'][3]]
    batch, geometry = preprocessing(frame)
    new_raw, = new.run([new_out], {new_in: batch})
    new_boxes = decode(new_raw, geometry, classes=EXCAVATOR)
    return old_boxes, new_boxes, geo


def compare(archive, candidate, positive, negative):
    import cv2
    import onnxruntime as ort

    label_path = Path(__file__).resolve().parents[1]/'docs'/'excavator_recovery_labels.json'
    blob = label_path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != LABEL_SHA:
        raise ValueError('frozen annotation SHA-256 mismatch')
    labels = json.loads(blob)
    pair = open_pair(archive, candidate, ort)
    rows = []
    for label, media in (('positive', positive), ('negative', negative)):
        source = labels[label]
        requested = {int(i): box for i, box in source['frames'].items()}
        for i, frame in pick_frames(media, source['sha256'], requested).items():
            old_boxes, new_boxes, geo = predict_pair(frame, pair, cv2)
            truth = normalized(requested[i], geo) if requested[i] is not None else None
            rows.append(dict(scene=label, frame=i, source_sha256=source['sha256'],
                             archived=dict(counts=score_frame(truth,old_boxes), detections=old_boxes),
                             candidate=dict(counts=score_frame(truth,new_boxes),detections=new_boxes)))
    result = {name: metrics(*(sum(r[name]['counts'][key] for r in rows)
                              for key in ('tp','fp','fn'))) for name in ('archived','candidate')}
    return dict(label_sha256=LABEL_SHA, archive_model_sha256=ARCHIVE_SHA256,
                candidate_model_sha256=MODEL_SHA, archived_confidence=ARCHIVED_SCORE,
                candidate_confidence=SCORE, matching_iou=MATCH_IOU, nms=NMS,
                positive_frame_count=sum(r['scene']=='positive' for r in rows),
                negative_frame_count=sum(r['scene']=='negative' for r in rows),
                metrics=result, frames=rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('archive','candidate','positive','negative'):
        p.add_argument('--'+flag, type=Path, required=True)
    args = p.parse_args(argv)
    try:
        report = compare(args.archive, args.candidate, args.positive, args.negative)
    except (OSError, ValueError, ImportError, SyntaxError) as exc:
        print(f'excavator comparison failed: {exc}', file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
