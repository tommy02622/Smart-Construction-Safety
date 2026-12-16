"""Inventory DO-03 leads in authorized 71407 label ZIPs; no images or exports."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import sys
from zipfile import BadZipFile, ZipFile
from zlib import error as DeflateError

from .prepare_structural_71407 import normalize_polygon, positive_resolution, site_key

SHARDS = {
    '487826': ('train', 'N-03', '487713'), '487827': ('train', 'N-04', '487714'),
    '487836': ('train', 'Y-03', '487723'), '487837': ('train', 'Y-04', '487724'),
    '488052': ('val', 'N-03', '487939'), '488053': ('val', 'N-04', '487940'),
    '488062': ('val', 'Y-03', '487949'), '488063': ('val', 'Y-04', '487950'),
}
CONTROL_CLASSES = {'SO-01', 'SO-06', 'SO-07', 'SO-14', 'SO-19'}
MAX_ZIP = 64 * 1024**2
MAX_TOTAL = 320 * 1024**2
MAX_LABEL = 1024**2
MAX_ENTRIES = 40_000


def section(doc, name):
    matches = [doc[k] for k in (name, name + '.') if k in doc]
    if len(matches) != 1 or not isinstance(matches[0], dict):
        raise ValueError('missing, invalid, or ambiguous schema section')
    return matches[0]


def identity(value):
    if (not isinstance(value, str) or not value.strip()
            or len(value) > 255 or any(ord(c) < 32 for c in value)):
        raise ValueError('invalid source identity')
    return value.strip()


def geometry(ann, resolution):
    kind = ann.get('type')
    value = ann.get('value')
    if kind == 'polygon':
        try:
            normalize_polygon(value, resolution, 'pixels')
        except (ValueError, OverflowError):
            return 'polygon_invalid'
        # Shape only: neither plane nor fall-through state is implied.
        return 'polygon_plausible'
    if kind == 'bbox':
        if (isinstance(value, list) and len(value) == 4
                and all(type(x) in (int, float) and 0 <= x <= max(resolution)
                        and math.isfinite(x) for x in value)):
            return 'bbox_four_numbers_unverified_convention'
        return 'bbox_invalid'
    return 'unknown_geometry'


def inspect(doc, expected_scenario):
    raw = section(doc, 'Raw_Data_Info')
    src = section(doc, 'Source_Data_Info')
    learning = section(doc, 'Learning_Data_Info')
    if raw['Situation_ID'] != expected_scenario:
        raise ValueError('declared shard and label scenario disagree')
    loc = site_key(raw['Location_ID'])
    clip, frame = identity(raw['Raw_data_ID']), identity(src['Source_Data'])
    size = positive_resolution(raw['Resolution'])
    if max(size) > 16384:
        raise ValueError('resolution out of supported range')
    anns = learning['Annotations']
    if not isinstance(anns, list) or any(not isinstance(a, dict) for a in anns):
        raise ValueError('invalid annotation array')
    leads = [geometry(a, size) for a in anns if a.get('class_ID') == 'DO-03']
    controls = {a.get('class_ID') for a in anns
                if isinstance(a.get('class_ID'), str) and a.get('class_ID') in CONTROL_CLASSES}
    return loc, clip, frame, leads, controls


def read_zip(stream):
    with ZipFile(stream) as archive:
        entries = archive.infolist()
        if not 0 < len(entries) <= MAX_ENTRIES or sum(e.file_size for e in entries) > MAX_TOTAL:
            raise ValueError('label archive exceeds entry or expanded-size budget')
        seen = set()
        for e in entries:
            p = PurePosixPath(e.filename)
            if p.is_absolute() or '..' in p.parts or '\\' in e.filename or not p.parts:
                raise ValueError('invalid archive member path')
            if e.is_dir():
                continue
            canonical = p.as_posix()
            if (p.suffix.lower() != '.json' or canonical in seen or e.flag_bits & 1
                    or not 0 < e.file_size <= MAX_LABEL):
                raise ValueError('expected unique, unencrypted label JSON members only')
            seen.add(canonical)
            with archive.open(e) as f:
                data = f.read(MAX_LABEL + 1)
            if len(data) > MAX_LABEL:
                raise ValueError('label member exceeds size budget')
            yield json.loads(data.decode('utf-8-sig'))
        if not seen:
            raise ValueError('no label JSON members')


def census(shards):
    if not shards or any(k not in SHARDS for k in shards):
        raise ValueError('supply at least one allowlisted label file key')
    frames, recording_locations, prefixes = set(), {}, {}
    sites, clips, lead_sites, lead_clips = (defaultdict(set) for _ in range(4))
    records = []
    for key, path in sorted(shards.items()):
        split, scenario, peer = SHARDS[key]
        n_frames = n_candidate_frames = 0
        kinds, controls, by_site = Counter(), Counter(), Counter()
        with path.open('rb') as stream:
            if not 0 < stream.seek(0, 2) <= MAX_ZIP:
                raise ValueError('compressed label archive exceeds size budget')
            stream.seek(0)
            sha = hashlib.file_digest(stream, 'sha256').hexdigest()
            if sha in prefixes:
                raise ValueError('same archive supplied under two file keys')
            prefixes[sha] = key
            stream.seek(0)
            for doc in read_zip(stream):
                loc, clip, frame, leads, context = inspect(doc, scenario)
                if recording_locations.setdefault(clip, loc) != loc:
                    raise ValueError('same recording claims conflicting locations')
                if (clip, frame) in frames:
                    raise ValueError('duplicate source frame (within or across label archives)')
                frames.add((clip, frame))
                n_frames += 1
                sites[split].add(loc)
                clips[split].add(clip)
                if leads:
                    n_candidate_frames += 1
                    lead_sites[split].add(loc)
                    lead_clips[split].add(clip)
                    by_site[loc] += 1
                    kinds.update(leads)
                    controls.update(context)
        records.append(dict(label_file_key=key, published_partition=split, scenario=scenario,
                            paired_image_file_key=peer, archive_sha256=sha,
                            label_frames=n_frames, candidate_frames=n_candidate_frames,
                            candidate_instances=sum(kinds.values()), geometry=dict(sorted(kinds.items())),
                            candidate_site_frame_counts=sorted(by_site.values(), reverse=True),
                            coannotated_candidate_frames=dict(sorted(controls.items()))))
    return dict(schema_version=1, dataset='AI-Hub 71407', target_lead='DO-03',
                verified_opening_boxes=0, geometry_does_not_establish_open_void=True,
                selected_shards=records, remaining_label_keys=sorted(SHARDS.keys()-shards.keys()),
                location_overlap=len(sites['train'] & sites['val']),
                recording_overlap=len(clips['train'] & clips['val']),
                distinct_candidate_locations=len(lead_sites['train'] | lead_sites['val']),
                distinct_candidate_recordings=len(lead_clips['train'] | lead_clips['val']),
                split_use='provider_partition_is_not_a_site_disjoint_split_check')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--shard', action='append', required=True, metavar='FILE_KEY=LOCAL_ZIP')
    args = p.parse_args(argv)
    try:
        paths = {}
        for value in args.shard:
            k, sep, v = value.partition('=')
            if not sep or k not in SHARDS or k in paths or not v:
                raise ValueError('expected distinct allowlisted label FILE_KEY=LOCAL_ZIP')
            paths[k] = Path(v)
        report = census(paths)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError,
            BadZipFile, DeflateError, RuntimeError, NotImplementedError) as exc:
        # Avoid dumping malformed data, raw names, GPS, or paths in CLI errors.
        message = str(exc) if type(exc) is ValueError and not isinstance(exc, json.JSONDecodeError) else type(exc).__name__
        print(f'71407 label census rejected: {message}', file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
