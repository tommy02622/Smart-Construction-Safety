"""Read-only intake audit for the pinned November 2026 Construction-PPE ZIP."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from zipfile import ZipFile, BadZipFile

SHA256 = 'e5817aa9c73f33e525d76ca6bc6af4e4eac9dcea9bcfef1cfd1a71c09fbc1232'
NAMES = ('helmet', 'gloves', 'vest', 'boots', 'goggles', 'Person', 'no_helmet',
         'no_goggle', 'no_gloves', 'no_boots', 'forklift', 'no_vest')
SPLITS = ('train', 'val')
MEMBER = re.compile(r'construction-ppe/(images|labels)/(train|val)/([^/]+)\Z')
EPS = 1e-5
MANIFEST = 'construction-ppe/manifest.jsonl'


def yolo_rows(payload):
    data = []
    for line in payload.decode('utf-8').splitlines():
        tokens = line.split()
        if not tokens:
            continue
        if len(tokens) != 5 or not re.fullmatch(r'[0-9]{1,2}', tokens[0]):
            raise ValueError('expected class cx cy width height')
        cls, (x, y, w, h) = int(tokens[0]), tuple(map(float, tokens[1:]))
        if (not 0 <= cls < len(NAMES) or not all(math.isfinite(v) for v in (x, y, w, h))
                or min(w, h) <= 0 or min(x-w/2, y-h/2) < -EPS
                or max(x+w/2, y+h/2) > 1+EPS):
            raise ValueError('invalid normalized box or class ID')
        data.append((cls, x, y, w, h))
    return data


def boxes(payload):
    return [(cls, w, h) for cls, _, _, w, h in yolo_rows(payload)]


def zip_pairs(archive):
    groups = defaultdict(dict)
    members = archive.infolist()
    if len(members) > 10000 or sum(x.file_size for x in members) > 2_000_000_000:
        raise ValueError('unexpected archive size or member count')
    seen = set()
    for z in members:
        raw = z.filename.rstrip('/')
        if (not raw or '\\' in raw or any(p in ('', '.', '..') for p in raw.split('/'))
                or raw in seen or z.flag_bits & 1):
            raise ValueError('unsafe, encrypted, or duplicate ZIP member')
        seen.add(raw)
        if z.is_dir():
            continue
        if z.file_size > 25_000_000:
            raise ValueError('oversized ZIP member')
        if raw.startswith('construction-ppe/') and raw.split('/')[1] in ('images', 'labels'):
            m = MEMBER.fullmatch(raw)
            if not m:
                raise ValueError('unexpected dataset member location')
            kind, split, filename = m.groups()
            suffix = Path(filename).suffix.lower()
            allowed = {'.jpg', '.jpeg', '.png', '.webp'} if kind == 'images' else {'.txt'}
            if suffix not in allowed or (kind == 'labels' and z.file_size > 100_000):
                raise ValueError('unexpected image or label type/size')
            pair = groups[split, Path(filename).stem]
            if kind in pair:
                raise ValueError('duplicate image or label stem')
            pair[kind] = z
    if not groups or any(p.keys() != {'images', 'labels'} for p in groups.values()):
        raise ValueError('image/label pairing incomplete')
    return groups


def load_manifest(archive):
    if MANIFEST not in archive.namelist():
        raise ValueError('publisher manifest missing')
    meta = {}
    for line in archive.read(MANIFEST).splitlines():
        row = json.loads(line)
        if type(row) is not dict:
            raise ValueError('invalid publisher manifest row')
        file, split, digest, count = (row.get(k) for k in ('file', 'split', 'sha256', 'annotations'))
        if (not isinstance(file, str) or file != Path(file).name or not file or '\\' in file
                or split not in SPLITS or not isinstance(digest, str)
                or not re.fullmatch(r'[0-9a-f]{64}', digest)
                or type(count) is not int or count < 0 or (split, file) in meta):
            raise ValueError('invalid or duplicate publisher manifest key')
        if ('width' in row) != ('height' in row):
            raise ValueError('manifest width/height must be paired')
        if 'width' in row and any(type(row[k]) is not int or row[k] < 1
                               for k in ('width', 'height')):
            raise ValueError('invalid manifest dimensions')
        meta[split, file] = row
    return meta


def audit(archive):
    import cv2 as cv
    import numpy as np

    groups = zip_pairs(archive)
    meta = load_manifest(archive)
    report = {s: {'images': 0, 'empty_label_files': 0,
                  'boxes': {n: 0 for n in NAMES},
                  'small_box_area_at_640': {n: 0 for n in NAMES}} for s in SPLITS}
    hashes = {s: [] for s in SPLITS}
    manifest_declared_dimensions = manifest_dimension_mismatches = 0
    for (split, stem), pair in sorted(groups.items()):
        r = report[split]
        r['images'] += 1
        data = archive.read(pair['images'])
        digest = hashlib.sha256(data).digest()
        published = meta.pop((split, Path(pair['images'].filename).name), None)
        if published is None or digest.hex() != published['sha256']:
            raise ValueError(f'image differs from manifest: {split}/{stem}')
        gray = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_GRAYSCALE)
        if gray is None or min(gray.shape) < 9:
            raise ValueError(f'image failed decoding: {split}/{stem}')
        pixels = cv.resize(gray, (9, 8), interpolation=cv.INTER_AREA)
        dhash = int.from_bytes(np.packbits(pixels[:, 1:] > pixels[:, :-1]).tobytes(), 'big')
        hashes[split].append((digest, dhash))
        labeled = boxes(archive.read(pair['labels']))
        if len(labeled) != published['annotations']:
            raise ValueError(f'box count differs from manifest: {split}/{stem}')
        r['empty_label_files'] += not labeled
        h, w = gray.shape
        if 'width' in published:
            manifest_declared_dimensions += 1
            manifest_dimension_mismatches += (w, h) != (published['width'], published['height'])
        scale = 640 / max(w, h)
        for cls, bw, bh in labeled:
            n = NAMES[cls]
            r['boxes'][n] += 1
            r['small_box_area_at_640'][n] += bw * w * bh * h * scale**2 < 32**2
    if meta:
        raise ValueError('manifest lists images missing from archive')
    exact = near = 0
    for train_digest, dh1 in hashes['train']:
        for val_digest, dh2 in hashes['val']:
            exact += train_digest == val_digest
            near += train_digest != val_digest and (dh1 ^ dh2).bit_count() <= 3
    return {'splits': report, 'cross_split_identical_pairs': exact,
            'cross_split_nonidentical_dhash_le3_pairs': near,
            'manifest_image_hash_and_annotation_count_matches': len(groups),
            'manifest_declared_dimensions': manifest_declared_dimensions,
            'manifest_dimension_mismatches': manifest_dimension_mismatches,
            'scene_disjointness_verified': False, 'has_external_test': False}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    a = p.parse_args(argv)
    try:
        with a.archive.open('rb') as handle:
            if hashlib.file_digest(handle, 'sha256').hexdigest() != SHA256:
                raise ValueError('archive digest does not match the November 2026 publisher asset')
            handle.seek(0)
            with ZipFile(handle) as z:
                result = audit(z)
        if [result['splits'][s]['images'] for s in SPLITS] != [800, 200]:
            raise ValueError('publisher split counts changed')
        if sum(sum(result['splits'][s]['boxes'].values()) for s in SPLITS) != 14863:
            raise ValueError('publisher total box count changed')
        result['archive_sha256'] = SHA256
    except (OSError, BadZipFile, ValueError, ImportError) as e:
        print(f'PPE archive rejected: {e}', file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
