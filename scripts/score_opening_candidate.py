"""Score a bound opening candidate using the existing structural IoU metric."""
import argparse
import json
from pathlib import Path
import sys

import cv2

from scripts.replay_opening_candidate import BOX_THRESHOLD, PROMPT, REVISION, TEXT_THRESHOLD, WEIGHT_SHA256
from src.replay_structural_images import evaluate_manifest


def compare(manifest, images, trace):
    if (manifest['class_id'] != 15 or manifest['score'] > BOX_THRESHOLD
            or trace.get('model_sha256') != WEIGHT_SHA256 or trace.get('revision') != REVISION
            or trace.get('prompt') != PROMPT or trace.get('box_threshold') != BOX_THRESHOLD
            or trace.get('text_threshold') != TEXT_THRESHOLD):
        raise ValueError('candidate identity, prompt, or policy mismatch')
    inputs = manifest['images']
    entries = trace['images']
    if set(entries) != {entry['id'] for entry in inputs}:
        raise ValueError('candidate trace image IDs do not match manifest')
    for row in inputs:
        item = entries[row['id']]
        if item.get('source_sha256') != row['sha256']:
            raise ValueError('candidate trace does not match manifest image SHA-256')
        for hit in item['detections']:
            if hit.get('class_id') != 15 or not BOX_THRESHOLD <= hit['score'] <= 1:
                raise ValueError('unexpected class or score in candidate trace')
    bound_hits = iter(entries[entry['id']]['detections'] for entry in inputs)
    result = evaluate_manifest(manifest, images, cv2, lambda *_: next(bound_hits))
    result.update(model_sha256=WEIGHT_SHA256, prompt=PROMPT, detector_box_threshold=BOX_THRESHOLD,
                  detector_text_threshold=TEXT_THRESHOLD, detector_revision=REVISION)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('manifest', 'images', 'trace'):
        parser.add_argument('--'+flag, required=True, type=Path)
    args = parser.parse_args()
    try:
        report = compare(json.loads(args.manifest.read_text()), args.images,
                         json.loads(args.trace.read_text()))
    except (ValueError, KeyError, OSError, TypeError) as exc:
        print(f'opening comparison failed: {exc}', file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
