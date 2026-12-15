"""Score sampled per-frame counts bound to a video and archived ONNX trace."""
import argparse
import json
from pathlib import Path
import sys

from src.infer_onnx import ARCHIVE_SHA256


def evaluate(expected, rows):
    if (type(expected) is not dict or set(expected) != {'source_sha256', 'counts'}
            or not isinstance(expected['source_sha256'], str)
            or len(expected['source_sha256']) != 64
            or any(c not in '0123456789abcdef' for c in expected['source_sha256'])
            or not isinstance(expected['counts'], dict) or not expected['counts']):
        raise ValueError('invalid count manifest')
    truth = expected['counts']
    if any(not k.isascii() or not k.isdecimal() or int(k) < 1 or k != str(int(k))
           or type(v) is not int or v < 0 for k, v in truth.items()):
        raise ValueError('count manifest needs positive frame keys and nonnegative integer counts')
    sample = {}
    seen = set()
    for row in rows:
        if (row.get('source_sha256') != expected['source_sha256']
                or row.get('model_sha256') != ARCHIVE_SHA256):
            raise ValueError('trace video or model does not match manifest')
        frame = row.get('source_frame')
        if type(frame) is not int or frame < 1 or frame in seen:
            raise ValueError('invalid or duplicate source frame')
        seen.add(frame)
        key = str(frame)
        if key in truth:
            people = row.get('people')
            total = people.get('total') if isinstance(people, dict) else None
            if type(total) is not int or total < 0:
                raise ValueError('missing or invalid count; run inference with --count-people')
            sample[key] = total
    if set(sample) != set(truth):
        raise ValueError('trace is missing at least one annotated frame')
    details = [dict(frame=int(key), expected=truth[key], observed=sample[key])
               for key in sorted(truth, key=int)]
    return dict(frames=len(details), exact=sum(x['observed'] == x['expected'] for x in details),
                under=sum(x['observed'] < x['expected'] for x in details),
                over=sum(x['observed'] > x['expected'] for x in details),
                mean_absolute_error=sum(abs(x['observed'] - x['expected']) for x in details)
                / len(details), details=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--trace', required=True, type=Path)
    args = parser.parse_args()
    try:
        expected = json.loads(args.manifest.read_text(encoding='utf-8'))
        with args.trace.open(encoding='utf-8') as stream:
            report = evaluate(expected, (json.loads(line) for line in stream))
    except (OSError, ValueError, AttributeError) as exc:
        print(f'count evaluation failed: {exc}', file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
