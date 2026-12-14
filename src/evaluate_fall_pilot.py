"""Score one staged fall (or no fall) per full replay, with clip and model integrity."""
import argparse
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


POLICIES = ('aspect', 'class17')


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def timestamp(value):
    result = Decimal(str(value))
    if not result.is_finite() or result < 0:
        raise ValueError('timestamps must be finite and nonnegative')
    return result


def media_timestamps(path):
    """Read actual per-frame presentation times (including variable-frame-rate clips)."""
    run = subprocess.run(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_frames',
         '-show_entries', 'frame=best_effort_timestamp_time', '-of', 'json', str(path)],
        capture_output=True, text=True, check=True, timeout=30)
    values = [Decimal(frame['best_effort_timestamp_time'])
              for frame in json.loads(run.stdout)['frames']]
    if not values or any(not x.is_finite() for x in values):
        raise ValueError('no valid video presentation timestamps')
    first = values[0]
    return [x - first for x in values]


def score_clip(rows, times, source, model, onset):
    if not rows or len(rows) != len(times):
        raise ValueError('trace must cover the entire video')
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('video timestamps must increase strictly')
    if onset is not None and not times[0] <= onset <= times[-1]:
        raise ValueError('fall onset outside decoded clip')
    active = dict.fromkeys(POLICIES, False)
    edges = {policy: [] for policy in POLICIES}
    people_frames = candidate_frames = 0
    for idx, (row, elapsed) in enumerate(zip(rows, times), 1):
        if (row['source_sha256'] != source or row['model_sha256'] != model or
                type(row['source_frame']) is not int or row['source_frame'] != idx):
            raise ValueError('trace source, model or frame index does not match')
        aspect = row['aspect_fall']
        people = row['aspect_people_count']
        candidates = row['fall_candidates']
        if (type(aspect) is not bool or type(people) is not int or people < 0 or
                (aspect and people == 0) or not isinstance(candidates, list) or
                any(type(hit['confirmed']) is not bool or hit['class_id'] != 17
                    for hit in candidates)):
            raise ValueError('invalid fall trace flags')
        people_frames += bool(people)
        candidate_frames += bool(candidates)
        for policy, status in zip(POLICIES, (aspect, any(hit['confirmed'] for hit in candidates))):
            if status and not active[policy]:
                edges[policy].append(elapsed)
            active[policy] = status
    result = dict(frames=len(rows), people_frames=people_frames, class17_candidate_frames=candidate_frames)
    for policy, starts in edges.items():
        valid = [x for x in starts if onset is not None and x >= onset]
        result[policy] = dict(detected=bool(valid) if onset is not None else None,
                              first_delay_seconds=float(valid[0] - onset) if valid else None,
                              false_alarm_starts=sum(onset is None or x < onset for x in starts))
    return result


def report(manifest, media, traces):
    model = manifest['model_sha256']
    clips = manifest['clips']
    if not re.fullmatch(r'[0-9a-f]{64}', model) or not clips:
        raise ValueError('missing model digest or clips')
    subjects = {}
    seen = set()
    results = {}
    for clip in clips:
        key, split, subject, source = (clip[k] for k in ('clip', 'split', 'subject', 'sha256'))
        if (not re.fullmatch(r'[A-Za-z0-9_-]+', key) or key in results or source in seen or
                split not in {'development', 'holdout'} or not re.fullmatch(r'[0-9a-f]{64}', source)):
            raise ValueError('unsafe, duplicate or invalid clip entry')
        if subject in subjects and subjects[subject] != split:
            raise ValueError('participant appears in both development and holdout')
        subjects[subject] = split
        seen.add(source)
        path = media / (key + '.mp4')
        if digest(path) != source:
            raise ValueError(f'media SHA-256 mismatch for {key}')
        rows = [json.loads(line) for line in (traces / (key + '.jsonl')).read_text().splitlines()]
        times = media_timestamps(path)
        if digest(path) != source:
            raise ValueError(f'media changed while scoring {key}')
        onset = None if clip['onset_seconds'] is None else timestamp(clip['onset_seconds'])
        results[key] = dict(split=split, onset_seconds=None if onset is None else float(onset),
                            **score_clip(rows, times, source, model, onset))
    return dict(schema_version=1, model_sha256=model, clips=results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'media-dir', 'trace-dir'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        with args.manifest.open() as stream:
            result = report(json.load(stream), args.media_dir, args.trace_dir)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, InvalidOperation,
            subprocess.SubprocessError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
