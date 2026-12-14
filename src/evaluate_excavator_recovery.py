"""Score manually labeled sampled frames. Never treat unlabeled frames as negatives."""
import argparse
import json
from pathlib import Path

import numpy as np

from .infer_onnx import overlaps


def score_frames(rows, labels):
    by_frame = {str(row["frame"]): row for row in rows}
    if len(by_frame) != len(rows) or not labels.keys() <= by_frame.keys():
        raise ValueError("label frame missing from trace or trace frames not unique")
    counts = dict(tp=0, fp=0, fn=0, tn=0)
    for frame, target in labels.items():
        record = by_frame[frame]
        box = record["box_model_px"] if record["observed"] else None
        if target is None:
            counts["fp" if box is not None else "tn"] += 1
        elif box is None:
            counts["fn"] += 1
        elif overlaps(np.asarray(box, float), np.asarray([target], float))[0] >= .50:
            counts["tp"] += 1
        else:
            counts["fp"] += 1
            counts["fn"] += 1
    return counts


def evaluate(inputs, labels):
    if not inputs or inputs.keys() != labels.keys():
        raise ValueError("each evaluated clip needs labels and a trace")
    policies = set(next(iter(inputs.values())))
    if any(set(trace) != policies for trace in inputs.values()):
        raise ValueError("all traces must contain identical policies")
    results = {}
    for policy in sorted(policies):
        by_clip = {name: score_frames(trace[policy], labels[name]["frames"])
                   for name, trace in inputs.items()}
        sums = {k: sum(v[k] for v in by_clip.values()) for k in ("tp", "fp", "fn", "tn")}
        tp, fp, fn = sums["tp"], sums["fp"], sums["fn"]
        results[policy] = {
            "by_clip": by_clip, **sums,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
        }
    return results


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--positive", required=True, type=Path)
    parser.add_argument("--negative", required=True, type=Path)
    args = parser.parse_args()
    labels = json.loads(args.labels.read_text())
    inputs = {n: json.loads(getattr(args, n).read_text())["trace"] for n in ("positive", "negative")}
    print(json.dumps(evaluate(inputs, {n: labels[n] for n in inputs}), indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
