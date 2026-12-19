"""Evaluate archived fall and motion labels on the same 6 Hz clips."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2

from .infer_onnx import (
    ARCHIVE_SHA256,
    FallConfirmation,
    boxes_from_output,
    portable_aspect_fall,
    tensor,
)
from .train_motion import clips, score


def load_session(path, gpu=False):
    if gpu:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested, driver unavailable")
    import onnxruntime as ort

    cfg = ort.SessionOptions()
    cfg.log_severity_level = 3
    cfg.intra_op_num_threads = 2
    cfg.inter_op_num_threads = 1
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if gpu else ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(path), sess_options=cfg, providers=providers)
    if gpu and "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError("CUDA provider failed")
    return session


def archived(gpu):
    path = Path("models/best.onnx")
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("wrong model")
    return load_session(path, gpu)


def predict(session, frame):
    x, geo = tensor(frame, cv2)
    raw = session.run([session.get_outputs()[0].name], {session.get_inputs()[0].name: x})[0]
    return raw, geo


def legacy(session, path):
    tracker = FallConfirmation(3)
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = sampled = 0
    alarm = aspect = False
    try:
        while cap.grab():
            n += 1
            if (n - 1) % round(fps / 6):
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError("bad frame")
            raw, geo = predict(session, frame)
            hits = boxes_from_output(raw, geo, 0.25, 0.35, include_people=True)
            aspect |= portable_aspect_fall(hits, frame.shape[1], frame.shape[0])
            alarm |= any(h["confirmed"] for h in tracker.step([h for h in hits if h["class_id"] == 17]))
            sampled += 1
    finally:
        cap.release()
    if not sampled:
        raise ValueError("empty video")
    return {"aspect": bool(aspect), "archive": bool(alarm), "frames": sampled}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    model = archived(a.gpu)
    print(model.get_providers(), flush=True)
    folder = a.root / "baseline"
    folder.mkdir(exist_ok=True)
    for i, (path, row) in enumerate(clips(a.root)):
        target = folder / (row["clip"] + ".json")
        if not target.exists() or json.loads(target.read_bytes()).get("sha256") != row["sha256"]:
            target.write_text(json.dumps({**row, **legacy(model, path)}))
        if (i + 1) % 10 == 0:
            print(i + 1, flush=True)
    rows = json.loads((a.root / "motion-test.json").read_bytes())
    if len(rows) != 160 or len({r["sha256"] for r in rows}) != 160:
        raise ValueError("expected 160 unique clips")
    for row in rows:
        base = json.loads((folder / (row["clip"] + ".json")).read_bytes())
        if base["sha256"] != row["sha256"]:
            raise ValueError("mismatched clip")
        row.update(base)

    def summary(subset):
        return {k: score(subset, k) for k in ["aspect", "archive", "motion"]}

    report = {
        "sample_hz": 6,
        "model_sha256": ARCHIVE_SHA256,
        "metrics": summary(rows),
        "by_subject": {i: summary([r for r in rows if r["subject"] == i]) for i in range(1, 5)},
        "rows": rows,
    }
    (a.root / "fall-results.json").write_text(json.dumps(report, indent=2))
    print(report["metrics"])


if __name__ == "__main__":
    main()
