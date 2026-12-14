"""Replay a hash-bound, single-class structural photo benchmark on the archived model."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

if __package__:
    from . import evaluate_hazards as evaluation
    from . import infer_onnx as inference
else:
    import evaluate_hazards as evaluation
    import infer_onnx as inference


def freeze(entries):
    identifiers, digests, filenames = set(), set(), set()
    if not isinstance(entries, list) or not entries:
        raise ValueError('expected a nonempty photo list')
    for row in entries:
        key, name, digest, scene = (row[k] for k in ('id', 'file', 'sha256', 'scene'))
        if (not re.fullmatch(r'[A-Za-z0-9_-]+', key)
                or not re.fullmatch(r'[A-Za-z0-9_.-]+\.(png|jpg|jpeg)', name)
                or not re.fullmatch(r'[a-f0-9]{64}', digest)
                or not isinstance(scene, str) or not scene.strip()):
            raise ValueError('invalid photo ID, filename, source digest or scene')
        if key in identifiers or name in filenames or digest in digests:
            raise ValueError('duplicate photo ID, filename or source digest')
        identifiers.add(key)
        filenames.add(name)
        digests.add(digest)
        status = row['review']
        boxes = row.get('boxes')
        if status == 'boxes':
            if not isinstance(boxes, list) or any(
                not isinstance(b, list) or len(b) != 4 or
                not all(evaluation.unit(x) for x in b) or not (b[0] < b[2] and b[1] < b[3])
                for b in boxes
            ):
                raise ValueError('boxes must be exhaustive normalized positive-area annotations')
        elif status != 'present_only' or boxes is not None:
            raise ValueError('expected boxes or a separate present_only entry')


def checked_image(root, entry, cv2):
    root = root.resolve(strict=True)
    path = (root / entry['file']).resolve(strict=True)
    if path.parent != root:
        raise ValueError('photo path escapes the input directory')
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != entry['sha256']:
        raise ValueError(f'source SHA-256 mismatch: {entry["id"]}')
    frame = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f'cannot decode photo: {entry["id"]}')
    return frame


def checked_hits(hits, class_id):
    result = []
    for detection in hits:
        if detection['class_id'] != class_id:
            continue
        box, score = detection['xyxy'], detection['score']
        if (len(box) != 4 or not all(evaluation.unit(x) for x in box)
                or not (box[0] < box[2] and box[1] < box[3])
                or not evaluation.unit(score)):
            raise ValueError('invalid model box or confidence')
        result.append((box, score))
    return result


def evaluate_manifest(manifest, images, cv2, predict):
    entries, cls = manifest['images'], manifest['class_id']
    freeze(entries)
    if type(cls) is not int or cls not in evaluation.HAZARDS:
        raise ValueError('manifest must declare one structural class')
    threshold, overlap = manifest['score'], manifest['iou']
    if not all(evaluation.unit(x) and x > 0 for x in (threshold, overlap)):
        raise ValueError('threshold and IoU must be in (0, 1]')
    truth, predictions, reports = {}, {}, {}
    for entry in entries:
        key = entry['id']
        hits = checked_hits(predict(checked_image(images, entry, cv2), threshold), cls)
        reports[key] = dict(scene=entry['scene'], source_sha256=entry['sha256'],
                            review=entry['review'], predictions=[dict(xyxy=b, score=s) for b, s in hits])
        if entry['review'] == 'boxes':
            labeled = {cls: [(box, None) for box in entry['boxes']]}
            expected = {cls: hits}
            truth[key], predictions[key] = labeled, expected
            summary = evaluation.evaluate({key: labeled}, {key: expected}, overlap, threshold)
            reports[key]['metrics'] = summary['classes'][evaluation.HAZARDS[cls]]
        else:
            reports[key]['target_output_present'] = any(score >= threshold for _, score in hits)
    if not truth:
        raise ValueError('at least one box-scored photo required')
    summary = evaluation.evaluate(truth, predictions, overlap, threshold)
    return dict(schema_version=1, class_id=cls, class_name=evaluation.HAZARDS[cls],
                model_sha256=inference.ARCHIVE_SHA256,
                score=threshold, iou=overlap, scored_images=len(truth),
                presence_only_images=len(entries) - len(truth),
                metrics=summary['classes'][evaluation.HAZARDS[cls]], images=reports)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('manifest', 'images'):
        parser.add_argument('--' + argument, type=Path, required=True)
    parser.add_argument('--model', type=Path, default=Path('models/best.onnx'))
    parser.add_argument('--threads', type=int, choices=range(1, 9), default=2)
    args = parser.parse_args(argv)
    try:
        import cv2
        import onnxruntime as ort
        session, input_name, output_name = inference.open_model(args.model, ort, args.threads)

        def predict(frame, threshold):
            blob, geometry = inference.tensor(frame, cv2)
            raw, = session.run([output_name], {input_name: blob})
            return inference.boxes_from_output(raw, geometry, threshold, .35)

        manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
        report = evaluate_manifest(manifest, args.images, cv2, predict)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, ImportError, RuntimeError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
