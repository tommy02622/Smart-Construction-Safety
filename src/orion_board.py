"""Measure CIX NOE inference on an actual Orion O6, without CPU fallback."""

import argparse
import json
import platform
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .edge_probe import PROFILES, boxes, preprocess, stats

MODELS = ("site", "earth", "void")


def forward(engine, task, im):
    side, nc = PROFILES[task]
    x, geo = preprocess(im, side, "cpu")
    begin = perf_counter()
    y = engine.forward(x)[0]
    end = perf_counter()
    out = np.asarray(y, dtype=np.float32).reshape(1, 4 + nc, sum((side // k) ** 2 for k in (8, 16, 32)))
    if not np.isfinite(out).all():
        raise ValueError("non-finite output")
    hits = boxes([out], geo, task)
    return hits, (end - begin) * 1000


def bench(root, video, tasks, frames):
    if platform.system() != "Linux" or platform.machine() != "aarch64":
        raise RuntimeError("requires an ARM64 Linux board with CIX NOE")
    from utils.NOE_Engine import EngineInfer

    manifest = json.loads((root / "parity.json").read_bytes())
    engines = {}
    cap = cv2.VideoCapture(str(video))
    try:
        ok, im = cap.read()
        if not ok:
            raise ValueError("empty video")
        first = {}
        for n in tasks:
            p = root / (n + ".cix")
            if sha256(p.read_bytes()).hexdigest() != manifest[n]["cix"]:
                raise ValueError("CIX hash mismatch")
            engines[n] = EngineInfer(str(p))
            for _ in range(3):
                first[n] = forward(engines[n], n, im)[0]
        cap.release()
        cap = cv2.VideoCapture(str(video))
        times = {n: [] for n in tasks}
        latencies = []
        counts = {n: 0 for n in tasks}
        start = perf_counter()
        for _ in range(frames):
            t = perf_counter()
            ok, im = cap.read()
            if not ok:
                break
            for n, engine in engines.items():
                hits, ms = forward(engine, n, im)
                times[n].append(ms)
                counts[n] += len(hits)
            latencies.append((perf_counter() - t) * 1000)
        elapsed = perf_counter() - start
        if not latencies:
            raise ValueError("no frames processed")
        return dict(
            frames=len(latencies),
            source_fps=cap.get(cv2.CAP_PROP_FPS),
            processing_fps=len(latencies) / elapsed,
            loop=stats(latencies),
            noe_call_ms={k: stats(v) for k, v in times.items()},
            first_frame=first,
            counts=counts,
        )
    finally:
        cap.release()
        for engine in engines.values():
            engine.clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--task", choices=[*MODELS, "all"], default="all")
    p.add_argument("--frames", type=int, default=192)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    if args.frames < 1 or args.report.exists():
        p.error("use a positive frame count and new report path")
    cv2.setNumThreads(1)
    result = bench(args.root, args.video, MODELS if args.task == "all" else [args.task], args.frames)
    with args.report.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
    print(result["processing_fps"])
