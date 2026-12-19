"""GMDCSA24 video-level fall classifier. No timing/identity labels are features."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

FALL_HASH = "31003e8a1e4fb121a2ef84f3bca59f28e2cc33a30df9bacb5446200f0cf781b1"


def transition(prev, frame):
    flow = cv2.calcOpticalFlowFarneback(prev, frame, None, 0.5, 3, 13, 3, 5, 1.1, 0)
    flow -= np.median(flow.reshape(-1, 2), axis=0)
    x, y = flow.transpose(2, 0, 1)
    speed = np.hypot(x, y)
    weights = np.minimum(speed, 16)
    mask = weights > 1.0
    yy, xx = np.indices(y.shape)
    mass = weights.sum() + 1e-7
    vertical = np.maximum(y, 0)
    horizontal = np.abs(x)
    values = [
        mask.mean(),
        speed.mean(),
        np.percentile(speed, 95),
        np.percentile(speed, 99),
        vertical.mean(),
        horizontal.mean(),
        np.maximum(-y, 0).mean(),
        (vertical * weights).sum() / mass,
        (horizontal * weights).sum() / mass,
        (yy * weights).sum() / mass / y.shape[0],
        (xx * weights).sum() / mass / x.shape[1],
        ((y > 1.0) & (y > horizontal)).mean(),
        cv2.absdiff(prev, frame).mean(),
    ]
    return values


def summarize(motion):
    m = np.asarray(motion, dtype=np.float64)
    if len(m) < 3 or not np.isfinite(m).all():
        raise ValueError("need at least three valid motion samples")
    return np.concatenate(
        [
            m.mean(0),
            m.std(0),
            np.percentile(m, [50, 90, 100], axis=0).flatten(),
            np.abs(np.diff(m, axis=0)).max(0),
        ]
    )


def frames(path):
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not 5 <= fps <= 120:
            raise ValueError("bad FPS")
        prev, changes, n = None, [], 0
        while cap.grab():
            n += 1
            if (n - 1) % round(fps / 6):
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError("decode error")
            small = cv2.cvtColor(
                cv2.resize(frame, (128, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
            )
            if prev is not None:
                changes.append(transition(prev, small))
            prev = small
        return summarize(changes)
    finally:
        cap.release()


def clips(root, subjects=None):
    archive = root / "fall.zip"
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != FALL_HASH:
            raise ValueError("unexpected GMDCSA24 archive")
    with ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp) / "sample.mp4"
        seen = set()
        for file in sorted(z.namelist()):
            if not file.endswith(".mp4"):
                continue
            _, person, label, name = file.split("/")
            subject = int(person.split()[-1])
            if subjects and subject not in subjects:
                continue
            if label not in ("Fall", "ADL"):
                raise ValueError("unexpected clip label")
            blob = z.read(file)
            digest = hashlib.sha256(blob).hexdigest()
            if digest in seen:
                raise ValueError("duplicate clip")
            seen.add(digest)
            path.write_bytes(blob)
            yield (
                path,
                {
                    "clip": f"gm-{subject}-{label}-{name[:-4]}",
                    "subject": subject,
                    "target": int(label == "Fall"),
                    "sha256": digest,
                },
            )


def fit(x, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(x)
    lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=2026)
    lr.fit(scaler.transform(x), y)
    return {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "weights": lr.coef_[0].tolist(),
        "intercept": float(lr.intercept_[0]),
    }


def probability(x, params):
    z = (np.asarray(x) - params["mean"]) / params["scale"]
    logit = z @ params["weights"] + params["intercept"]
    return 1 / (1 + np.exp(-np.clip(logit, -60, 60)))


def score(rows, key):
    tp, fp, fn, tn = [
        sum(r["target"] == a and int(r[key] >= 0.5) == b for r in rows)
        for a, b in ((1, 1), (0, 1), (1, 0), (0, 0))
    ]
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "accuracy": (tp + tn) / len(rows),
    }


def train(rows, x):
    subjects = np.array([r["subject"] for r in rows])
    y = np.array([r["target"] for r in rows])
    for person in np.unique(subjects):
        subset = subjects != person
        params = fit(x[subset], y[subset])
        for i in np.where(~subset)[0]:
            rows[i]["motion"] = float(probability(x[i], params))
    return fit(x, y)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    rows, descriptors = [], []
    for path, record in clips(args.root):
        descriptors.append(frames(path))
        rows.append(record)
        if len(rows) % 20 == 0:
            print(len(rows), flush=True)
    if len(rows) != 160:
        raise ValueError("incomplete input")
    params = train(rows, np.stack(descriptors))
    print(score(rows, "motion"))
    (args.root / "motion-model.json").write_text(json.dumps(params, indent=2))
    (args.root / "motion-test.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
