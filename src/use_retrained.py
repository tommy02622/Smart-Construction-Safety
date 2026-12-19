"""Offline inference with separately exported experimental weights."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .benchmark_site import CLASSES, decode, forward, load_session
from .posture_check import scan
from .replay_custom_zone import classify, load_polygon
from .train_motion import frames, probability


def verified(root, name):
    path = root / name
    expected = json.loads((root / "sha256.json").read_bytes())[name]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"weight checksum mismatch: {name}")
    return path


def detect(model, frame, task, polygon=None):
    raw = forward(model, frame)
    names = CLASSES[task]
    boxes = {
        name: decode(
            raw, [i], len(names), 0.35 if name in {"helmet", "vest", "no_helmet", "no_vest"} else 0.25
        )
        for i, name in enumerate(names)
    }
    report = {"detections": boxes}
    if task == "site":
        report["people"] = len(boxes["person"])
        if polygon:
            report["zone"] = classify(polygon, [{"bbox_xyxy": h["box"]} for h in boxes["person"]], 1, 1)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("task", choices=[*CLASSES, "motion", "combined"])
    p.add_argument("media", type=Path)
    p.add_argument("--zone", type=json.loads, help="normalized polygon for site, JSON")
    p.add_argument("--stride", type=int, default=1)
    a = p.parse_args()
    if a.stride < 1 or (a.zone is not None and a.task != "site"):
        p.error("stride must be positive and zone requires site")
    if a.task in ("motion", "combined"):
        params = json.loads(verified(a.weights, "motion-model.json").read_bytes())
        prob = float(probability(frames(a.media), params))
        extra = {}
        if a.task == "combined":
            extra = scan(load_session(verified(a.weights, "site.onnx")), a.media)
        print(
            json.dumps(dict(clip_score=prob, review=prob >= 0.5 or extra.get("posture", False), **extra))
        )
        return
    polygon = load_polygon(a.zone) if a.zone is not None else None
    model = load_session(verified(a.weights, a.task + ".onnx"))
    if a.media.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
        frame = cv2.imdecode(np.frombuffer(a.media.read_bytes(), np.uint8), 1)
        if frame is None:
            raise ValueError("cannot decode image")
        print(json.dumps(detect(model, frame, a.task, polygon)))
        return
    cap = cv2.VideoCapture(str(a.media))
    n = 0
    try:
        while cap.grab():
            n += 1
            if (n - 1) % a.stride:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError("cannot retrieve frame")
            print(json.dumps(dict(frame=n, **detect(model, frame, a.task, polygon))), flush=True)
        if not n:
            raise ValueError("cannot read video")
    finally:
        cap.release()


if __name__ == "__main__":
    main()
