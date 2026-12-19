"""Compare fixed ONNX outputs by image, not by validation mAP."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from .compare_motion import archived, load_session, predict
from .infer_onnx import ARCHIVE_SHA256, overlaps
from .replay_custom_zone import classify
from .train_site import CLASSES

ORIGINAL = {"person": [0, 1], "excavator": [3], "forklift": [4], "dump_truck": [5], "opening": [15]}
ZONE = ((0.25, 0.5), (0.75, 0.5), (0.75, 0.9), (0.25, 0.9))


def forward(model, frame):
    side = model.get_inputs()[0].shape[2]
    h, w = frame.shape[:2]
    scale = side / max(h, w)
    sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (side - sw) // 2, (side - sh) // 2
    arr = np.full((side, side, 3), 114, np.uint8)
    arr[y : y + sh, x : x + sw] = cv2.resize(frame, (sw, sh))
    tensor = np.ascontiguousarray(arr[:, :, ::-1].transpose(2, 0, 1)[None], np.float32) / 255
    return model.run(None, {model.get_inputs()[0].name: tensor})[0], (x, y, sw, sh)


def decode(output, ids, nclass, threshold=0.25, *, legacy=False):
    raw, (x, y, w, h) = output
    if raw.shape[:2] != (1, 4 + nclass + (32 if legacy else 0)) or not np.isfinite(raw).all():
        raise ValueError("invalid output")
    rows = raw[0].T
    scores = rows[:, 4 : 4 + nclass]
    label = scores.argmax(1)
    conf = scores.max(1)
    candidates = np.flatnonzero(np.isin(label, ids) & (conf >= threshold))
    order = candidates[np.argsort(-conf[candidates], kind="stable")]
    a = rows[order, :4] * (640 if legacy else 1)
    boxes = np.column_stack((a[:, :2] - a[:, 2:] / 2, a[:, :2] + a[:, 2:] / 2))
    boxes = np.clip((boxes - [x, y, x, y]) / [w, h, w, h], 0, 1)
    keeps = np.flatnonzero((boxes[:, 2:] > boxes[:, :2]).all(1))
    result = []
    while len(keeps) and len(result) < 100:
        i = keeps[0]
        result.append({"box": boxes[i].tolist(), "score": float(conf[order[i]])})
        keeps = keeps[1:]
        keeps = keeps[overlaps(boxes[i], boxes[keeps]) <= 0.45]
    return result


def match(gt, hits):
    unused = list(range(len(gt)))
    for hit in sorted(hits, key=lambda r: -r["score"]):
        if not unused:
            break
        ious = overlaps(np.array(hit["box"]), np.array([gt[i] for i in unused]))
        if max(ious) >= 0.5:
            unused.pop(int(ious.argmax()))
    tp = len(gt) - len(unused)
    return tp, len(hits) - tp, len(unused), unused


def div(n, d):
    return round(n / d, 5) if d else None


def summary(rows, key):
    tp = fp = fn = small = missed = 0
    for r in rows:
        a, b, c, remaining = match(r["gt"], r[key])
        tp += a
        fp += b
        fn += c
        for i, (x, y, u, v) in enumerate(r["gt"]):
            if (u - x) * (v - y) * r["scale_area"] < 1024:
                small += 1
                missed += i in remaining
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": div(tp, tp + fp),
        "recall": div(tp, tp + fn),
        "f1": div(2 * tp, 2 * tp + fp + fn),
        "small": small,
        "small_tp": small - missed,
    }


def people(rows, key):
    def zone(boxes):
        return classify(ZONE, [{"bbox_xyxy": b} for b in boxes], 1, 1)["counts"]

    errors = []
    tp = fp = fn = tn = unknown = excluded = 0
    for r in rows:
        out = [h["box"] for h in r[key]]
        errors.append(abs(len(r["gt"]) - len(out)))
        gt, pred = zone(r["gt"]), zone(out)
        if gt["unknown"] and not gt["inside"]:
            excluded += 1
            continue
        unknown += int(bool(pred["unknown"] and not pred["inside"]))
        if gt["inside"]:
            tp += int(bool(pred["inside"]))
            fn += int(not pred["inside"])
        else:
            fp += int(bool(pred["inside"]))
            tn += int(not pred["inside"])
    return {
        "mae": sum(errors) / len(rows),
        "exact": errors.count(0),
        "zone": {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "excluded": excluded, "unresolved": unknown},
    }


def dataset(folder, split):
    for path in sorted((folder / "images" / split).glob("*")):
        blob = path.read_bytes()
        frame = cv2.imdecode(np.frombuffer(blob, np.uint8), 1)
        labels = {}
        for line in (folder / "labels" / split / (path.stem + ".txt")).read_text().splitlines():
            c, x, y, w, h = map(float, line.split())
            labels.setdefault(int(c), []).append([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
        yield sha256(blob).hexdigest(), frame, labels


def benchmark(root, task, splits, gpu, run=None):
    run = run or task
    path = root / "runs" / run / "weights" / "best.onnx"
    old, new = archived(gpu), load_session(path, gpu)
    names = CLASSES[task]
    report = {
        "archive": ARCHIVE_SHA256,
        "model": sha256(path.read_bytes()).hexdigest(),
        "nms": 0.45,
        "iou": 0.5,
        "zone": ZONE,
        "results": {},
    }
    for split in splits:
        records = {k: [] for k in names}
        for digest, frame, labels in dataset(root / (task + "-data"), split):
            h, w = frame.shape[:2]
            before, after = predict(old, frame), forward(new, frame)
            for i, name in enumerate(names):
                threshold = 0.35 if name in ("helmet", "vest", "no_helmet", "no_vest") else 0.25
                row = {
                    "image": digest,
                    "gt": labels.get(i, []),
                    "scale_area": h * w * (640 / max(h, w)) ** 2,
                    "after": decode(after, [i], len(names), threshold),
                }
                if name in ORIGINAL:
                    row["before"] = decode(before, ORIGINAL[name], 18, threshold, legacy=True)
                records[name].append(row)
        if not records[names[0]]:
            raise ValueError("empty split")
        metrics = {"images": len(records[names[0]])}
        for name, rows in records.items():
            keys = [k for k in ("before", "after") if k in rows[0]]
            metrics[name] = {k: summary(rows, k) for k in keys}
            if name == "person":
                metrics["counts"] = {k: people(rows, k) for k in keys}
        report["results"][split] = metrics
        print(split, metrics, flush=True)
        (root / f"{run}-{split}-trace.json").write_text(json.dumps(records))
    (root / f"{run}-results.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("task", choices=CLASSES)
    p.add_argument("splits", nargs="+", choices=["test", "extra", "val"])
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--run")
    a = p.parse_args()
    cv2.setNumThreads(1)
    benchmark(a.root, a.task, a.splits, a.gpu, a.run)
