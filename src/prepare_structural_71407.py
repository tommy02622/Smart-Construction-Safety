"""Convert reviewed local AI-Hub 71407 object labels into a location-disjoint split.

No downloads, images, GPS, start times or source paths are emitted. Location IDs
are used only to split, and never passed to output ground-truth records.
"""
import argparse
import json
import math
from pathlib import Path
import re
import sys


TARGETS = {11: 'railing_missing', 13: 'hatch_open', 14: 'cover_bad',
           15: 'opening_hole', 16: 'scaffold_bad'}


def positive_resolution(value):
    if not isinstance(value, str):
        raise ValueError('Resolution is not a documented "width, height" string')
    m = re.fullmatch(r'\s*(\d+)\s*,\s*(\d+)\s*', value)
    if not m or min(int(x) for x in m.groups()) < 1:
        raise ValueError('invalid image resolution')
    return tuple(int(x) for x in m.groups())


def site_key(site):
    if type(site) is int and site >= 0:
        return str(site)
    if isinstance(site, str) and re.fullmatch(r'0*[0-9]+', site):
        return str(int(site))
    raise ValueError('missing or invalid Location_ID')


def checked_map(mapping):
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError('provide explicit reviewed object class mapping')
    for source, target in mapping.items():
        if not re.fullmatch(r'SO-\d{2}', source) or type(target) is not int or target not in TARGETS:
            raise ValueError('only reviewed SO-XX static objects may map to archived hazard classes')
    return mapping


def normalize_polygon(flat, resolution, unit):
    if (not isinstance(flat, list) or len(flat) < 6 or len(flat) % 2
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in flat)):
        raise ValueError('expected documented flat finite polygon coordinates')
    w, h = resolution if unit == 'pixels' else (1, 1)
    xs, ys = flat[::2], flat[1::2]
    if not all(0 <= x <= w for x in xs) or not all(0 <= y <= h for y in ys):
        raise ValueError('polygon outside image; verify coordinate units and source dimensions')
    if min(xs) == max(xs) or min(ys) == max(ys):
        raise ValueError('polygon has degenerate extent')
    return [min(xs) / w, min(ys) / h, max(xs) / w, max(ys) / h]


def convert(doc, frame, mapping, unit):
    raw = doc['Raw_Data_Info.']
    labels = doc['Learning_Data_Info.']
    location = site_key(raw['Location_ID'])
    resolution = positive_resolution(raw['Resolution'])
    annotation = labels['Annotations']
    if not isinstance(annotation, list):
        raise ValueError('Annotations must be a list, possibly empty after review')
    objects = []
    for entry in annotation:
        source = entry['class_ID']
        if source not in mapping:
            continue
        if entry.get('type') != 'polygon':
            raise ValueError('mapped object is not a polygon; requires schema review')
        objects.append({'class_id': mapping[source],
                        'xyxy': normalize_polygon(entry['value'], resolution, unit)})
    return location, {'frame': frame, 'objects': objects}


def split(root, reviewed, mapping, unit, holdout):
    mapping = checked_map(mapping)
    holdout = {site_key(x) for x in holdout}
    if not holdout:
        raise ValueError('specify at least one held-out Location_ID')
    seen_frames, seen_label_paths, used_sites = set(), set(), set()
    clip_sites = {}
    groups = {'train': [], 'holdout': []}
    for item in reviewed:
        frame, path = item['frame'], item['label_path']
        if (item.get('fully_reviewed') is not True or not isinstance(frame, str) or
                not re.fullmatch(r'[A-Za-z0-9_./-]{1,120}', frame) or frame in seen_frames):
            raise ValueError('provide each unique fully reviewed frame with a stable pseudonym')
        candidate = (root / path).resolve()
        if (Path(path).is_absolute() or not candidate.is_relative_to(root)
                or candidate in seen_label_paths):
            raise ValueError('label must be an unused relative path under the local label root')
        seen_frames.add(frame)
        seen_label_paths.add(candidate)
        doc = json.loads(candidate.read_text(encoding='utf-8-sig'))
        loc, out = convert(doc, frame, mapping, unit)
        parent_clip = doc['Raw_Data_Info.']['Raw_data_ID']
        if not isinstance(parent_clip, str) or not parent_clip.strip():
            raise ValueError('missing Raw_data_ID')
        if clip_sites.setdefault(parent_clip, loc) != loc:
            raise ValueError('same source clip is assigned conflicting locations')
        used_sites.add(loc)
        groups['holdout' if loc in holdout else 'train'].append(out)
    if not holdout <= used_sites or not all(groups.values()):
        raise ValueError('all requested holdout locations and both splits must contain reviewed frames')
    target_classes = set(mapping.values())
    for name, rows in groups.items():
        have = {box['class_id'] for row in rows for box in row['objects']}
        if target_classes - have:
            raise ValueError(f'{name} lacks positives for class IDs {sorted(target_classes-have)}')
    return groups


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--label-root', type=Path, required=True)
    p.add_argument('--reviewed-manifest', type=Path, required=True,
                   help='local JSONL of frame pseudonym, relative label_path and fully_reviewed=true')
    p.add_argument('--class-map', type=Path, required=True, help='reviewed SO-XX to archived class ID JSON')
    p.add_argument('--coordinates', choices=('pixels', 'normalized'), required=True)
    p.add_argument('--holdout-location', action='append', required=True)
    p.add_argument('--emit', choices=('train', 'holdout'), required=True)
    a = p.parse_args(argv)
    try:
        reviewed = [json.loads(x) for x in a.reviewed_manifest.read_text(encoding='utf-8-sig').splitlines()
                    if x.strip()]
        class_map = json.loads(a.class_map.read_text(encoding='utf-8-sig'))
        report = split(a.label_root.resolve(), reviewed, class_map, a.coordinates, a.holdout_location)
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as problem:
        p.exit(2, f'error: {problem}\n')
    for row in report[a.emit]:
        print(json.dumps(row, allow_nan=False))


if __name__ == '__main__':
    main()
