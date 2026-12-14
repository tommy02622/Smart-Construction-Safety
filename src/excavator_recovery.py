"""Compare confidence policies on identical offline frames; no safety decision."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from .compare_excavator import (
    SingleTrack, excavator_candidates, mask_from_prototypes, robust_circle,
)
from .excavator_policy import Recovery, fixed
from .evaluate_excavator_recovery import TRACE_SCHEMA
from .infer_onnx import ARCHIVE_SHA256, open_model, tensor


def fingerprint(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def summarize(rows, fps):
    states = Counter()
    accepted = Counter()
    gap = longest = recovered = lost = 0
    for row in rows:
        display = row["observed"]
        states[row["detail"]] += 1
        if row["selected"]:
            accepted[row["selected"]] += 1
        gap = 0 if display else gap + 1
        longest = max(longest, gap)
        recovered += bool(display and not row["baseline_observed"])
        lost += bool(not display and row["baseline_observed"])
    return {
        "frames": len(rows), "observed": sum(r["observed"] for r in rows),
        "unknown_by_reason": dict(states - Counter({"observed": states["observed"]})),
        "accepted_by_source": dict(accepted), "longest_unknown_frames": longest,
        "longest_unknown_seconds": round(longest / fps, 3),
        "recovered_vs_baseline": recovered, "lost_vs_baseline": lost,
    }


def run():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", required=True, type=Path)
    cli.add_argument("--model", default=Path("models/best.onnx"), type=Path)
    cli.add_argument("--trace", type=Path)
    cli.add_argument("--max-frames", type=int, default=600)
    cli.add_argument("--threads", type=int, default=2)
    args = cli.parse_args()
    if not args.input.is_file() or min(args.max_frames, args.threads) < 1:
        cli.error("a local video and positive frame/thread counts are required")
    source_sha256 = fingerprint(args.input) if args.trace else None
    import cv2
    import onnxruntime as ort
    cv2.setNumThreads(args.threads)
    model, inp, head = open_model(args.model, ort, args.threads)
    proto = model.get_outputs()[1].name
    cap = cv2.VideoCapture(str(args.input))
    try:
        if not cap.isOpened():
            cli.error("could not decode video")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        thresholds = {"fixed_025": .25, "fixed_015": .15, "fixed_010": .10, "fixed_0075": .075}
        rec = Recovery(fps)
        policies = {name: SingleTrack(fps) for name in (*thresholds, "guarded_010")}
        trace = {name: [] for name in policies}
        for n in range(1, args.max_frames + 1):
            ok, frame = cap.read()
            if not ok:
                break
            batch, geo = tensor(frame, cv2)
            raw, prot = model.run([head, proto], {inp: batch})
            # Sorted NMS produces the same leading candidates at higher cutoffs.
            cand = excavator_candidates(raw, min(thresholds.values()))
            geom = {}
            baseline = False
            for name, tracker in policies.items():
                c, source = (rec.choose(cand) if name == "guarded_010" else
                             fixed(cand, thresholds[name]))
                if c is None:
                    tracker.reset()
                    display, detail = None, source
                else:
                    box, score, coefficients = c
                    key = id(c)
                    if key not in geom:
                        mask = mask_from_prototypes(prot[0], coefficients, box, geo, frame.shape[:2], cv2)
                        geom[key] = robust_circle(mask, cv2)
                    observation = geom[key]
                    if name == "guarded_010":
                        rec.observe(source, box, observation is not None)
                    display, detail = tracker.step(observation, box)
                if name == "fixed_025":
                    baseline = display is not None
                trace[name].append({
                    "frame": n, "observed": display is not None, "detail": detail,
                    "selected": source if c is not None else None,
                    "score": c[1] if c is not None else None,
                    "box_model_px": c[0].tolist() if c is not None else None,
                    "baseline_observed": baseline,
                })
    finally:
        cap.release()
    if not trace["fixed_025"]:
        cli.error("no decodable frames")
    if args.trace:
        if fingerprint(args.input) != source_sha256:
            cli.error("input video changed during replay")
        result = {"schema": TRACE_SCHEMA, "source_sha256": source_sha256,
                  "model_sha256": ARCHIVE_SHA256, "fps": fps, "trace": trace}
        args.trace.write_text(json.dumps(result, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: summarize(v, fps) for k, v in trace.items()}, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
