"""Audit/build a private per-site, single-class YOLO experiment pack."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys
from tempfile import mkdtemp
from urllib.parse import urlsplit

SPLITS = ('train', 'val', 'test')
KEY = re.compile(r'[A-Za-z0-9_-]{1,80}\Z')
DIGEST = re.compile(r'[0-9a-f]{64}\Z')
LICENSES = {'CC-BY-2.0', 'CC-BY-4.0', 'CC0-1.0', 'agency-public-use', 'owner-authorized', 'synthetic-original'}
# Freeze these replay-only inputs independently of caller-controlled manifests.
# Includes both scored and presence-only photos from the NIOSH and WA benchmarks.
FROZEN = {
    '20725fc6a7fe2b79b6e522e11df4114bed91fdc2a8df55c64efeeb7e6c7ca7be',
    '93939d952269fe51f919cafaae0b1a47ba2c0470baf7e063142d92de86af3611',
    '378b4b0ebb456ba0bd2c09006e30bc1d5d30a2fc96a22f2492682ff6b86716cc',
    'dce3ebb8ef0f2dd5352c6786eaced4e6ccb63a21503e7f0201d13e3e70b93513',
    '3f2f2391811bca16146dddffc8cd31015c51d44d5e2f6c20071348eb5eba42cf',
    'dbfce0ef073f4421aa2643a680fdc6f488f6cfd479c51d4c9bbfbd474fb777db',
    '7a3d9441f9900af7a2c3b9294557e0b280ac6d795737814ea0fbcbd30d53920b',
}
# Two explicitly reviewed ARGus photographs. Site identifiers are not public.
# Exact files may appear only as one held-out group, never in fitting or tuning.
ARGUS_TEST_ONLY = {
    '0b6ee85f2afac88b6bbcfc02a08bf32270d13b4264d0b3aa32bca1cd186e8fe9',
    '43316cfa691a6eb1eaea2488a537550bf25dac9790f688bf765b48da1f8eb786',
}
ARGUS_TEST_GROUP = 'argus-all-sites-conservative-holdout'
# 64-bit grayscale dHashes derived from the independently verified source bytes.
# Unlike the exact SHA set, these catch typical lossless re-encodes and resizes.
FROZEN_VISUAL = (0x33327676666ee673, 0x446673793d9e8fc7, 0x272600e121a5cd18,
                 0xd8723e1137193834, 0xa888cd8d9d9c1616, 0xc4cdcd95a19999e9,
                 0xf0f0f3f3727370f0)
ARGUS_VISUAL = (0x400000f078606068, 0xa8a82a0600062660)
NEAR_BITS = 3

MAX_INPUT_BYTES = 25 * 1024 * 1024


def is_key(x):
    return isinstance(x, str) and KEY.fullmatch(x) is not None


def yolo_line(box):
    if not isinstance(box, list) or len(box) != 4 or any(
            type(v) not in (float, int) or not 0 <= v <= 1 or not math.isfinite(v) for v in box):
        raise ValueError('expected normalized xyxy box coordinates')
    a, b, c, d = box
    if c - a < 1e-6 or d - b < 1e-6:
        raise ValueError('degenerate opening box')
    return '0 ' + ' '.join(format(x, '.8f') for x in ((a+c)/2, (b+d)/2, c-a, d-b))


def checked_media(root, row, cv, np):
    path = (root / row['file']).resolve(strict=True)
    if not path.is_relative_to(root) or Path(row['file']).is_absolute():
        raise ValueError('image path escapes input root')
    ext = path.suffix.lower()
    if ext not in ('.jpg', '.jpeg', '.png'):
        raise ValueError('expected JPG or PNG')
    with path.open('rb') as stream:
        blob = stream.read(MAX_INPUT_BYTES + 1)
    if len(blob) > MAX_INPUT_BYTES or hashlib.sha256(blob).hexdigest() != row['sha256']:
        raise ValueError('image exceeds byte limit or SHA-256 mismatch')
    if not ((ext == '.png' and blob.startswith(b'\x89PNG\r\n\x1a\n'))
            or (ext in ('.jpg', '.jpeg') and blob.startswith(b'\xff\xd8\xff'))):
        raise ValueError('image type does not match extension')
    gray = cv.imdecode(np.frombuffer(blob, np.uint8), cv.IMREAD_GRAYSCALE | cv.IMREAD_IGNORE_ORIENTATION)
    if gray is None or min(gray.shape) < 9:
        raise ValueError('image cannot be decoded or is too small')
    compact = cv.resize(gray, (9, 8), interpolation=cv.INTER_AREA)
    dhash = int.from_bytes(np.packbits(compact[:, 1:] > compact[:, :-1]).tobytes(), 'big')
    return path, ext, dhash


def visually_close(a, b):
    return (a ^ b).bit_count() <= NEAR_BITS


def exclude_frozen_derivatives(digest, dhash):
    if any(visually_close(dhash, frozen) for frozen in FROZEN_VISUAL):
        raise ValueError('possible derivative of existing frozen opening benchmark')
    if digest not in ARGUS_TEST_ONLY and any(visually_close(dhash, frozen) for frozen in ARGUS_VISUAL):
        raise ValueError('possible ARGus holdout derivative; use only the exact reserved originals')


def prepare(manifest, root, *, synthetic_smoke=False, intake_only=False):
    import cv2 as cv
    import numpy as np

    if (type(manifest) is not dict or manifest.get('schema_version') != 1
            or type(manifest.get('images')) is not list or not 1 <= len(manifest['images']) <= 10000):
        raise ValueError('expected a version-1 dataset with 1 to 10000 reviewed images')
    root = root.resolve(strict=True)
    scenes, assets, identifiers, digests = {}, {}, set(), set()
    groups = {split: [] for split in SPLITS}
    for row in manifest['images']:
        key, site, asset, split = (row[name] for name in ('id', 'site', 'asset', 'split'))
        if not all(is_key(x) for x in (key, site, asset)) or split not in SPLITS or key in identifiers:
            raise ValueError('invalid or duplicate pseudonym or invalid split')
        identifiers.add(key)
        if scenes.setdefault(site, split) != split or assets.setdefault(asset, (site, split)) != (site, split):
            raise ValueError('site or source-asset leakage across partitions')
        rights = row['license']
        if rights not in LICENSES or row.get('training_use_confirmed') is not True:
            raise ValueError('training rights and attribution require explicit review')
        if (rights == 'synthetic-original') != synthetic_smoke:
            raise ValueError('synthetic images belong only in a synthetic smoke pack')
        if (not isinstance(row.get('credit'), str) or not row['credit'].strip()
                or not isinstance(row.get('rights_basis'), str) or not row['rights_basis'].strip()):
            raise ValueError('human-reviewed credit and rights basis are required')
        if not synthetic_smoke and rights != 'owner-authorized':
            url = urlsplit(row.get('source_url', ''))
            if url.scheme != 'https' or not url.hostname or url.username or url.password:
                raise ValueError('public source attribution must be an HTTPS URL')
        digest = row['sha256']
        if not isinstance(digest, str) or not DIGEST.fullmatch(digest) or digest in digests or digest in FROZEN:
            raise ValueError('invalid, duplicate, or existing frozen-holdout SHA-256')
        if digest in ARGUS_TEST_ONLY and (split != 'test' or site != ARGUS_TEST_GROUP):
            raise ValueError('ARGus holdout must stay in its single reserved test group')
        digests.add(digest)
        if row.get('fully_reviewed') is not True or not isinstance(row.get('boxes'), list):
            raise ValueError('review every image with exhaustive boxes; empty means reviewed negative')
        lines = [yolo_line(box) for box in row['boxes']]
        source, ext, dhash = checked_media(root, row, cv, np)
        if not synthetic_smoke:
            exclude_frozen_derivatives(digest, dhash)
        if any(visually_close(other['dhash'], dhash)
               for name, records in groups.items() if name != split for other in records):
            raise ValueError('possible near-duplicate across partitions; review scene grouping')
        groups[split].append(dict(id=key, site=site, source=source, ext=ext, lines=lines,
                                  sha256=digest, dhash=dhash))
    counts, missing = {}, {}
    for split, rows in groups.items():
        positive_sites = len({r['site'] for r in rows if r['lines']})
        positive = sum(bool(r['lines']) for r in rows)
        negative = len(rows) - positive
        counts[split] = dict(sites=len({r['site'] for r in rows}), images=len(rows),
                             positive=positive, negative=negative, positive_sites=positive_sites,
                             boxes=sum(len(r['lines']) for r in rows))
        need = max(0, (2 if split == 'train' else 1) - positive_sites)
        if need or not negative:
            missing[split] = dict(positive_sites=need, negative_images=int(not negative))
    if missing and not intake_only:
        raise ValueError(f'insufficient reviewed positive sites or negatives: {missing}')
    return groups, dict(schema_version=1, class_map={'0': 'opening_hole', 'archived_id': 15},
                        synthetic_smoke=synthetic_smoke, counts=counts,
                        ready_for_pack=not missing, missing=missing)


def emit(groups, report, output):
    if report.get('ready_for_pack') is not True:
        raise ValueError('insufficient reviewed positive sites or negatives')
    output = output.resolve()
    if output.exists() or not output.parent.is_dir():
        raise ValueError('provide a new directory under an existing parent')
    work = Path(mkdtemp(prefix='.opening-pack-', dir=output.parent))
    try:
        for split, records in groups.items():
            images, labels = work/'images'/split, work/'labels'/split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            for r in records:
                out = images/(r['id']+r['ext'])
                shutil.copyfile(r['source'], out)
                with out.open('rb') as stream:
                    if hashlib.file_digest(stream, 'sha256').hexdigest() != r['sha256']:
                        raise ValueError('source changed during pack creation')
                (labels/(r['id']+'.txt')).write_text(''.join(line+'\n' for line in r['lines']), encoding='utf-8')
        (work/'data.yaml').write_text(
            'path: '+json.dumps(str(output), ensure_ascii=True)
            +'\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: opening_hole\n',
            encoding='utf-8')
        (work/'audit.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
        work.rename(output)
    finally:
        if work.exists():
            shutil.rmtree(work)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('manifest', 'images'):
        parser.add_argument('--'+flag, required=True, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--output', type=Path, help='optional new local directory; omission audits only')
    modes.add_argument('--intake-only', action='store_true',
                       help='validate available inputs and report missing sites without writing a pack')
    parser.add_argument('--synthetic-smoke', action='store_true')
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
        groups, report = prepare(manifest, args.images, synthetic_smoke=args.synthetic_smoke,
                                 intake_only=args.intake_only)
        if args.output is not None:
            emit(groups, report, args.output)
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        print(f'opening pack rejected: {exc}', file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
