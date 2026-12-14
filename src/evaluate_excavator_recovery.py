"""Score manually labeled sampled frames. Never treat unlabeled frames as negatives."""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from .infer_onnx import ARCHIVE_SHA256, overlaps

TRACE_SCHEMA = "excavator-recovery-trace-v2"
LABEL_SCHEMA = "frame-only-smoke-v1"
CLIPS = ("positive", "negative")
SHA256 = re.compile("[0-9a-f]{64}")


def validated_traces(documents, labels):
    """Bind the frame indices to the exact source video and known ONNX."""
    if not isinstance(labels, dict) or labels.get("schema") != LABEL_SCHEMA:
        raise ValueError("unsupported excavator label schema")
    if set(documents) != set(CLIPS):
        raise ValueError("positive and negative trace files are required")
    traces = {}
    checked_sources = set()
    for name in CLIPS:
        label = labels.get(name)
        source = label.get("sha256") if isinstance(label, dict) else None
        if not isinstance(source, str) or not SHA256.fullmatch(source):
            raise ValueError(f"{name}: missing or invalid video checksum in labels")
        if source in checked_sources:
            raise ValueError("positive and negative labels refer to the same video")
        checked_sources.add(source)
        document = documents[name]
        if not isinstance(document, dict) or document.get("schema") != TRACE_SCHEMA:
            raise ValueError(f"{name}: regenerate trace with the current replay command")
        if document.get("source_sha256") != source:
            raise ValueError(f"{name}: video checksum differs from the label file")
        if document.get("model_sha256") != ARCHIVE_SHA256:
            raise ValueError(f"{name}: trace does not use the expected archived ONNX")
        trace = document.get("trace")
        if not isinstance(trace, dict) or not trace or not all(isinstance(rows, list) and rows
                                                              for rows in trace.values()):
            raise ValueError(f"{name}: trace is empty or invalid")
        if not isinstance(label.get("frames"), dict) or not label["frames"]:
            raise ValueError(f"{name}: frame labels are empty or invalid")
        traces[name] = trace
    return traces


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
    try:
        labels = json.loads(args.labels.read_text(encoding="utf-8"))
        documents = {n: json.loads(getattr(args, n).read_text(encoding="utf-8")) for n in CLIPS}
        inputs = validated_traces(documents, labels)
        result = evaluate(inputs, {n: labels[n] for n in CLIPS})
    except (ValueError, OSError, KeyError, TypeError) as err:
        parser.error(str(err))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
