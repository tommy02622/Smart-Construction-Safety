"""Pair archived and experimental fall policies against the same full video and truth."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from decimal import InvalidOperation

if __package__:
    from .evaluate_fall_pilot import digest, media_timestamps, score_clip, timestamp
    from .pose_fall import PERSON, POSE, POLICY
else:
    from evaluate_fall_pilot import digest, media_timestamps, score_clip, timestamp
    from pose_fall import PERSON, POSE, POLICY


def score_pose(rows, times, sha, onset):
    if not rows or len(rows) != len(times):
        raise ValueError('pose trace must contain every source frame')
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('timestamps must increase strictly')
    if onset is not None and not times[0] <= onset <= times[-1]:
        raise ValueError('fall onset outside video')
    active = False
    starts = []
    unknown_frames = 0
    unknown_start = None
    longest_unknown = 0.
    for i, (row, t) in enumerate(zip(rows, times), 1):
        if (row['source_sha256'] != sha or type(row['source_frame']) is not int
                or row['source_frame'] != i or row['policy'] != POLICY
                or row['person_sha256'] != PERSON or row['pose_sha256'] != POSE):
            raise ValueError('pose trace source, position, or model/policy mismatch')
        state = row['state']
        if state not in {'alarm', 'observed', 'unknown'}:
            raise ValueError('invalid pose state')
        if state == 'unknown':
            unknown_frames += 1
            if unknown_start is None:
                unknown_start = t
            until = times[i] if i < len(times) else t
            longest_unknown = max(longest_unknown, float(until - unknown_start))
        else:
            unknown_start = None
        is_alarm = state == 'alarm'
        if is_alarm and not active:
            starts.append(t)
        active = is_alarm
    valid = [t for t in starts if onset is not None and t >= onset]
    return dict(detected=bool(valid) if onset is not None else None,
                first_delay_seconds=float(valid[0] - onset) if valid else None,
                false_alarm_starts=sum(onset is None or t < onset for t in starts),
                unknown_frames=unknown_frames, longest_unknown_seconds=longest_unknown)


HORIZON_STATES = ('within_window', 'late', 'missed_with_full_window',
                  'right_censored', 'not_a_fall')


def window_outcome(result, onset, last_pts, window_seconds):
    """Separate observed misses from clips ending before the requested window."""
    if onset is None:
        return 'not_a_fall'
    delay = result['first_delay_seconds']
    if delay is not None:
        return 'within_window' if timestamp(delay) <= window_seconds else 'late'
    if last_pts - onset < window_seconds:
        return 'right_censored'
    return 'missed_with_full_window'


def evaluate(manifest, media_dir, archive_dir, pose_dir, *, window_seconds=None):
    if window_seconds is not None:
        window_seconds = timestamp(window_seconds)
        if window_seconds <= 0:
            raise ValueError('fall scoring window must be positive')
    archive_model = manifest['model_sha256']
    if not re.fullmatch(r'[a-f0-9]{64}', archive_model) or not manifest['clips']:
        raise ValueError('invalid archive hash or empty clip list')
    results, sources, subjects = {}, set(), {}
    for clip in manifest['clips']:
        key, sha, split, subject = (clip[k] for k in ('clip', 'sha256', 'split', 'subject'))
        if (not re.fullmatch(r'[A-Za-z0-9_-]+', key) or not re.fullmatch(r'[a-f0-9]{64}', sha)
                or key in results or sha in sources or split not in {'development', 'holdout'}):
            raise ValueError('unsafe or duplicate clip')
        if subject in subjects and subjects[subject] != split:
            raise ValueError('participant appears in both splits')
        subjects[subject] = split
        sources.add(sha)
        path = media_dir / (key + '.mp4')
        if digest(path) != sha:
            raise ValueError('manifest does not match input')
        pts = media_timestamps(path)
        if digest(path) != sha:
            raise ValueError('input changed during scoring')
        onset = None if clip['onset_seconds'] is None else timestamp(clip['onset_seconds'])
        a, p = ([json.loads(line) for line in (d / (key + '.jsonl')).read_text().splitlines()]
                for d in (archive_dir, pose_dir))
        results[key] = dict(split=split, onset_seconds=clip['onset_seconds'],
                            **score_clip(a, pts, sha, archive_model, onset),
                            pose=score_pose(p, pts, sha, onset))
        if window_seconds is not None:
            row = results[key]
            row['window_outcome'] = {name: window_outcome(row[name], onset, pts[-1], window_seconds)
                                     for name in ('aspect', 'class17', 'pose')}
            row['followup_seconds'] = float(pts[-1] - onset) if onset is not None else None
    result = dict(schema_version=1, archive_model=archive_model, pose_policy=POLICY,
                  person_model=PERSON, pose_model=POSE, clips=results)
    if window_seconds is not None:
        result['window_seconds'] = float(window_seconds)
        result['window_summary_by_split'] = {
            split: {name: {state: sum(row['window_outcome'][name] == state for row in results.values()
                                      if row['split'] == split) for state in HORIZON_STATES}
                    for name in ('aspect', 'class17', 'pose')}
            for split in sorted({r['split'] for r in results.values()})
        }
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ('manifest', 'media-dir', 'archive-dir', 'pose-dir'):
        ap.add_argument('--' + arg, required=True, type=Path)
    ap.add_argument('--window-seconds', help='also classify post-onset coverage at this fixed window')
    args = ap.parse_args(argv)
    try:
        result = evaluate(json.loads(args.manifest.read_text()), args.media_dir,
                          args.archive_dir, args.pose_dir, window_seconds=args.window_seconds)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, InvalidOperation,
            subprocess.SubprocessError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
