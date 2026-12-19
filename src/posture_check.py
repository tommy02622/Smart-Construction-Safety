"""Supplement clip motion with a sustained single-person vertical-to-horizontal change."""

import argparse
import json
from collections import deque
from pathlib import Path

import cv2

from .benchmark_site import decode, forward, load_session
from .train_motion import clips, score


def transition(records, window=12):
    # At about 6 Hz, require 3 low samples after an upright observation.
    history = deque(maxlen=window)
    low = 0
    for i, r in enumerate(records):
        if not r:
            history.clear()
            low = 0
            continue
        x, y, _w, h, ratio = r
        if ratio < 0.75:
            history.append((i, x, y, h))
        low = low + 1 if ratio > 1.25 else 0
        if low >= 3 and any(
            i - t <= window and abs(x - a) < 0.35 and y - b > 0.2 * height and h < 0.75 * height
            for t, a, b, height in history
        ):
            return i + 1
    return None


def scan(model, path, window=12):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 5 <= fps <= 120:
        cap.release()
        raise ValueError("invalid FPS")
    observations = []
    n = 0
    try:
        while cap.grab():
            n += 1
            if (n - 1) % round(fps / 6):
                continue
            ok, im = cap.retrieve()
            if not ok:
                raise ValueError("bad frame")
            hits = decode(forward(model, im), [0], 6)
            if len(hits) != 1:
                observations.append(None)
                continue
            a, b, c, d = hits[0]["box"]
            observations.append(
                ((a + c) / 2, (b + d) / 2, c - a, d - b, (c - a) * im.shape[1] / ((d - b) * im.shape[0]))
            )
    finally:
        cap.release()
    if not observations:
        raise ValueError("empty clip")
    sample = transition(observations, window)
    return {
        "frames": len(observations),
        "single": sum(bool(x) for x in observations),
        "posture": sample is not None,
        "first_sample": sample,
    }


def main(root, gpu, window):
    model = load_session(root / "runs/site640/weights/best.onnx", gpu)
    original = json.loads((root / "fall-results.json").read_bytes())["rows"]
    rows = {r["sha256"]: r for r in original}
    demo = scan(model, Path("videos_input/Construction_Worker_Slips_and_Falls.mp4"), window)
    print(demo, flush=True)
    for i, (path, meta) in enumerate(clips(root)):
        row = rows[meta["sha256"]]
        check = scan(model, path, window)
        if check["frames"] != row["frames"]:
            raise ValueError("different sampling")
        row.update(check)
        row["combined"] = row["motion"] >= 0.5 or row["posture"]
        if (i + 1) % 20 == 0:
            print(i + 1, flush=True)
    if len(original) != 160 or not all("posture" in row for row in original):
        raise ValueError("incomplete evaluation")
    report = {
        "demo": demo,
        "metrics": {k: score(original, k) for k in ["motion", "posture", "combined"]},
        "rows": original,
    }
    (root / ("posture12.json" if window == 12 else "posture.json")).write_text(
        json.dumps(report, indent=2)
    )
    print(report["metrics"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--window", choices=[9, 12], type=int, default=12)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    main(args.root, args.gpu, args.window)
