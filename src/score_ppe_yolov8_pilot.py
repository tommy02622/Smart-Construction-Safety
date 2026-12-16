"""Replay the external PPE ONNX on two frozen gear-object pilots, CPU only."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from src.evaluate_hazards import iou, metrics
from src.infer_onnx import media_sha256

MODEL_SHA = '55f4dd2f53158eac4ff093d938b9fbda80c99454a03672145bbc36f539988249'
SIZE = 640
SCORE = .35
NMS = .45
MIN_IOU = .5
NAMES = {1: 'safety_helmet', 3: 'safety_jacket'}
MANIFESTS = {
    'original': ('ppe_intel_pilot_manifest.json', '198e2d6e66d45d1c249e75e241f145489d7a52e1de3e70a6c49aa124b199444d'),
    'additional': ('ppe_additional_holdout.json', '2e0df1363cb1a136c0f1d24c4c968d39503f13fa4d96def64d68ffdb0dacfc8b'),
}


def preprocessing(bgr):
    from PIL import Image

    height, width = bgr.shape[:2]
    scale = SIZE / max(width, height)
    w, h = round(width * scale), round(height * scale)
    if min(w, h) < 1:
        raise ValueError('unsupported image dimensions')
    x, y = (SIZE-w)//2, (SIZE-h)//2
    canvas = Image.new('RGB', (SIZE, SIZE), (114, 114, 114))
    rgb = Image.fromarray(np.ascontiguousarray(bgr[:, :, ::-1]))
    canvas.paste(rgb.resize((w, h), Image.Resampling.BILINEAR), (x, y))
    tensor = np.ascontiguousarray(np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255)
    return tensor, (width, height, scale, x, y)


def decode(output, geometry, *, classes=None):
    classes = NAMES if classes is None else classes
    if output.shape != (1, 18, 8400) or not np.isfinite(output).all():
        raise ValueError('unexpected ONNX output')
    rows = output[0].T
    prob = rows[:, 4:]
    if np.any((prob < 0) | (prob > 1)):
        raise ValueError('scores outside probability range')
    width, height, scale, dx, dy = geometry
    names = prob.argmax(axis=1)
    scores = prob.max(axis=1)
    candidates = np.flatnonzero((scores >= SCORE) & np.isin(names, list(classes)))
    candidates = candidates[np.argsort(-scores[candidates], kind='stable')]
    kept = {}
    results = []
    for idx in candidates:
        cx, cy, w, h = rows[idx, :4]
        if w <= 0 or h <= 0:
            continue
        raw = np.array([cx-w/2-dx, cy-h/2-dy, cx+w/2-dx, cy+h/2-dy]) / scale
        cls = int(names[idx])
        if any(iou(raw, b) > NMS for b in kept.setdefault(cls, [])):
            continue
        kept[cls].append(raw)
        box = np.clip(raw / [width, height, width, height], 0, 1).tolist()
        if box[0] < box[2] and box[1] < box[3]:
            results.append(dict(label=classes[cls], score=float(scores[idx]), xyxy=box))
    return results


def score(actual, predicted):
    rows = {}
    for label in NAMES.values():
        left = [r['xyxy'] for r in actual if r['label'] == label]
        tp = fp = 0
        for hit in sorted((p for p in predicted if p['label'] == label), key=lambda p: -p['score']):
            match = max(((iou(b, hit['xyxy']), -n) for n, b in enumerate(left)), default=(-1, 0))
            if match[0] >= MIN_IOU:
                left.pop(-match[1])
                tp += 1
            else:
                fp += 1
        rows[label] = dict(tp=tp, fp=fp, fn=len(left))
    return rows


def open_candidate(model_path, ort):
    model = model_path.read_bytes()
    if hashlib.sha256(model).hexdigest() != MODEL_SHA:
        raise ValueError('model SHA-256 mismatch')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(model, sess_options=options, providers=['CPUExecutionProvider'])
    inp, out = session.get_inputs(), session.get_outputs()
    metadata = ast.literal_eval(session.get_modelmeta().custom_metadata_map.get('names', '{}'))
    if (len(inp) != 1 or inp[0].shape != [1, 3, SIZE, SIZE] or inp[0].type != 'tensor(float)'
            or len(out) != 1 or out[0].shape != [1, 18, 8400]
            or metadata.get(1) != 'hardhat' or metadata.get(3) != 'safety vest'):
        raise ValueError('unrecognized PPE model signature')
    return session, inp[0].name, out[0].name


def run(model_path, media, subset):
    import cv2
    import onnxruntime as ort
    from src.infer_onnx import read_frames

    manifests = Path(__file__).resolve().parents[1] / 'docs'
    filename, expected = MANIFESTS[subset]
    source_manifest = (manifests / filename).read_bytes()
    sha = hashlib.sha256(source_manifest).hexdigest()
    if sha != expected:
        raise ValueError('fixed manifest SHA-256 mismatch')
    session, input_name, output_name = open_candidate(model_path, ort)
    rows = []
    for item in json.loads(source_manifest)['clips']:
        clip = media / item.get('file', item['id']+'.mp4')
        if media_sha256(clip) != item['source_sha256']:
            raise ValueError(f"media SHA-256 mismatch: {item['id']}")
        frames = read_frames(clip, False, cv2, item['frame'])
        try:
            selected = next((f for n, f in enumerate(frames, 1) if n == item['frame']), None)
        finally:
            frames.close()
        if selected is None or media_sha256(clip) != item['source_sha256']:
            raise ValueError(f"missing frame or media changed: {item['id']}")
        tensor, geometry = preprocessing(selected)
        output, = session.run([output_name], {input_name: tensor})
        predictions = decode(output, geometry)
        rows.append(dict(id=item['id'], source_sha256=item['source_sha256'], frame=item['frame'],
                         counts=score(item['boxes'], predictions), predictions=predictions))
    aggregate = {label: metrics(*(sum(r['counts'][label][key] for r in rows)
                                 for key in ('tp','fp','fn'))) for label in NAMES.values()}
    return dict(model_sha256=MODEL_SHA, manifest_sha256=sha, score=SCORE, nms=NMS,
                matching_iou=MIN_IOU, metrics=aggregate, frames=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--media-dir', type=Path, required=True)
    parser.add_argument('--subset', choices=MANIFESTS, required=True)
    args = parser.parse_args(argv)
    try:
        report = run(args.model, args.media_dir, args.subset)
    except (ImportError, OSError, ValueError, SyntaxError) as exc:
        print(f'PPE replay failed: {exc}', file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
