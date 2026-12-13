"""Train and evaluate supervised PPE crop classifiers using the public pinned archive."""
import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np


ARCHIVE = 'e5817aa9c73f33e525d76ca6bc6af4e4eac9dcea9bcfef1cfd1a71c09fbc1232'
ROOT = 'construction-ppe'
TASKS = {'head': (0, 6), 'torso': (2, 11)}
CLASSES = {0: 'helmet', 6: 'no_helmet', 2: 'vest', 11: 'no_vest'}
HOG = cv2.HOGDescriptor((48, 48), (16, 16), (8, 8), (8, 8), 9)
FEATURE_DIM = HOG.getDescriptorSize() + 27


def class_task(cls):
    return next((name for name, pair in TASKS.items() if cls in pair), None)


def image_hash(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).reshape(-1)
    return int.from_bytes(np.packbits(bits).tobytes(), 'big')


def crop_box(image, box):
    cx, cy, bw, bh = box
    height, width = image.shape[:2]
    # Add a 5%-per-side context margin, bounded by the image.
    x1, x2 = max(0, int(width*(cx-.55*bw))), min(width, int(np.ceil(width*(cx+.55*bw))))
    y1, y2 = max(0, int(height*(cy-.55*bh))), min(height, int(np.ceil(height*(cy+.55*bh))))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return image[y1:y2, x1:x2]


def features(crop):
    resized = cv2.resize(crop, (48, 48), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    grad = HOG.compute(gray).ravel()
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    color = np.concatenate([np.histogram(hsv[:, :, c], bins=b,
                                        range=(0, upper))[0] / (48*48)
                            for c, b, upper in [(0, 12, 180), (1, 8, 256), (2, 7, 256)]])
    return np.concatenate((grad, color)).astype(np.float32)


def fit(train_x, train_y):
    means = train_x.mean(axis=0)
    scales = np.maximum(train_x.std(axis=0), .01)
    x = (train_x - means) / scales
    counts = np.bincount(train_y, minlength=2)
    if min(counts) == 0:
        raise ValueError('both supervised classes need training examples')
    weights_by_label = len(x) / (2 * counts)
    sample_weights = weights_by_label[train_y].astype(np.float32)
    coef = np.zeros(x.shape[1], dtype=np.float32)
    bias = 0.
    for _ in range(160):
        prob = 1 / (1 + np.exp(-np.clip(x @ coef + bias, -30, 30)))
        err = (prob - train_y) * sample_weights
        coef -= .03 * ((err @ x) / len(x) + .08 * coef)
        bias -= .03 * err.mean()
    return means, scales, coef, bias


def predict(model, x):
    means, scales, coef, bias = model
    return (((x - means) / scales) @ coef + bias >= 0).astype(np.int64)


def metrics(y, pred):
    def safe(a, b):
        return round(a / b, 4) if b else None

    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    bal = ((tp/(tp+fn) + tn/(tn+fp))/2) if (tp+fn) and (tn+fp) else None
    return dict(crops=len(y), tn=tn, fp=fp, fn=fn, tp=tp, accuracy=safe(tp+tn, len(y)),
                balanced_accuracy=round(bal, 4) if bal is not None else None,
                missing_precision=safe(tp, tp+fp), missing_recall=safe(tp, tp+fn),
                missing_f1=safe(2*tp, 2*tp+fp+fn))


def load_data(path):
    with path.open('rb') as file:
        if file_digest(file, 'sha256').hexdigest() != ARCHIVE:
            raise ValueError('archive SHA-256 does not match the pinned release')
    records = defaultdict(list)
    counts, skipped = Counter(), Counter()
    train_sha, train_h = set(), []
    with ZipFile(path) as archive:
        manifest = [json.loads(line) for line in archive.read(f'{ROOT}/manifest.jsonl').splitlines()]
        manifest.sort(key=lambda row: (row['split'] != 'train', row['file']))
        if Counter(r['split'] for r in manifest) != {'train': 800, 'val': 200}:
            raise ValueError('unexpected dataset split')
        seen = set()
        for row in manifest:
            split, img_file = row['split'], row['file']
            if (split, img_file) in seen or PurePosixPath(img_file).name != img_file:
                raise ValueError('invalid/duplicate manifest file')
            seen.add((split, img_file))
            content = archive.read(f'{ROOT}/images/{split}/{img_file}')
            digest = sha256(content).hexdigest()
            if digest != row['sha256']:
                raise ValueError(f'image manifest checksum mismatch: {img_file}')
            image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f'could not decode {img_file}')
            signature = image_hash(image)
            ratio = image.shape[1] / image.shape[0]
            if split == 'train':
                train_sha.add(digest)
                train_h.append((signature, ratio))
            elif digest in train_sha:
                skipped['val_exact_duplicate'] += 1
                continue
            elif any(abs(ratio - other_ratio)/max(ratio, other_ratio) <= .05
                     and (signature ^ other_hash).bit_count() <= 4
                     for other_hash, other_ratio in train_h):
                skipped['val_dhash_match'] += 1
                continue
            counts[split] += 1
            group = img_file.split('-', 1)[0]
            if group not in {'source', 'ultralytics'}:
                group = 'other'
            labels = archive.read(f'{ROOT}/labels/{split}/{PurePosixPath(img_file).stem}.txt')
            label_rows = labels.decode().splitlines()
            label_rows = [line for line in label_rows if line.strip()]
            if len(label_rows) != row['annotations']:
                raise ValueError(f'annotation count mismatch: {img_file}')
            for line in label_rows:
                cls, *box = line.split()
                cls = int(cls)
                task = class_task(cls)
                if task is None:
                    continue
                crop = crop_box(image, [float(x) for x in box])
                if crop is None:
                    skipped[f'{split}_tiny_{task}_crop'] += 1
                    continue
                records[split, task].append((features(crop), int(cls == TASKS[task][1]), group))
    return records, dict(counts), dict(skipped)


def train_and_evaluate(records):
    report, weights = {}, {}
    for task, pair in TASKS.items():
        tx, ty, _ = zip(*records['train', task])
        vx, vy, groups = zip(*records['val', task])
        tx, ty, vx, vy = map(np.asarray, (tx, ty, vx, vy))
        group_array = np.asarray(groups)
        model = fit(tx, ty)
        pred = predict(model, vx)
        majority = np.full_like(vy, np.bincount(ty).argmax())
        report[task] = dict(labels=[CLASSES[i] for i in pair],
                            train_worn=int((ty == 0).sum()), train_missing=int((ty == 1).sum()),
                            validation=metrics(vy, pred), train_majority_baseline=metrics(vy, majority),
                            by_filename_prefix={group: metrics(vy[group_array == group],
                                                               pred[group_array == group])
                                                for group in sorted(set(groups))})
        weights[task] = model
    return report, weights


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset_zip', type=Path)
    p.add_argument('--weights-out', type=Path,
                   help='optional numerical NumPy model weights output (.npz), no data images')
    args = p.parse_args(argv)
    if args.weights_out is not None and args.weights_out.suffix != '.npz':
        p.error('--weights-out path must use .npz')
    cv2.setNumThreads(2)
    records, counts, skips = load_data(args.dataset_zip)
    results, models = train_and_evaluate(records)
    if args.weights_out:
        array_names = ('mean', 'scale', 'coef', 'bias')
        with args.weights_out.open('xb') as file:
            np.savez_compressed(file, **{f'{task}_{k}': item for task, items in models.items()
                                        for k, item in zip(array_names, items)})
    print(json.dumps(dict(archive_sha256=ARCHIVE, model='balanced logistic, HOG+HSV',
                          retained_images=counts, skipped=skips,
                          versions=dict(numpy=np.__version__, opencv=cv2.__version__),
                          tasks=results), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
