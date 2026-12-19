"""Single-session, two-thread ONNX CPU timing on the repository fixtures."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .benchmark_site import archived, forward, load_session, predict
from .use_retrained import verified


def benchmark(root):
    cv2.setNumThreads(1)
    frames = [cv2.imread(str(file)) for file in sorted(Path("images").glob("*"))]
    if len(frames) != 11 or any(f is None for f in frames):
        raise ValueError("unexpected fixture set")
    times = {}
    for key in ["archive", "earth", "site", "void"]:
        model = archived(False) if key == "archive" else load_session(verified(root, key + ".onnx"))
        run = predict if key == "archive" else forward
        for img in frames[:3]:
            run(model, img)
        runs = []
        for img in frames * 3:
            t = perf_counter()
            run(model, img)
            runs.append((perf_counter() - t) * 1000)
        times[key] = {
            "median_ms": round(float(np.median(runs)), 2),
            "p95_ms": round(float(np.percentile(runs, 95)), 2),
        }
    return times


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    print(json.dumps(benchmark(parser.parse_args().weights), indent=2))
