"""Compare unpacked X2 simulator predictions with ONNX. No clocks measured on hardware."""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path

import numpy as np

from .benchmark_site import match
from .edge_probe import PROFILES, boxes, load_session
from .train_site import CLASSES
from .use_retrained import verified


def compare(a, b, geo, name):
    if a.shape != b.shape or not np.isfinite(b).all():
        raise ValueError("invalid simulation output")
    old = boxes([a], geo, name)
    new = boxes([b], geo, name)
    rows = {}
    for i, k in enumerate(CLASSES[name]):
        onnx = [v for c, v in old if c == i]
        sim = [v for c, v in new if c == i]
        if not (onnx or sim):
            continue
        tp, fp, fn, _ = match([v["box"] for v in onnx], sim)
        rows[k] = dict(matched=tp, extra=fp, missing=fn, onnx=onnx, cix=sim)
    return rows


def cost(svg):
    cycles = list(map(int, re.findall(r"estimated cycle: (\d+),", svg)))
    if len(cycles) != 183 or not sum(cycles):
        raise ValueError("unexpected graph, review estimator output")
    total = sum(cycles)
    return dict(
        nodes=len(cycles),
        cycle_sum=total,
        largest_node=max(cycles),
        serial_ms_at_assumed_1200MHz=total / 1200000,
    )


def run(work, weights, output):
    results = {}
    for name in ["site", "earth", "void"]:
        p = work / "results" / name
        model = verified(weights, name + ".onnx")
        sess = load_session(model)
        digest = sha256((p / (name + ".cix")).read_bytes()).hexdigest()
        data = np.load(work / "inputs" / name / "test.npy", mmap_mode="r")
        rows = []
        for video in [False, True]:
            folder = p / "video" if video else p
            sim = json.loads((folder / "sim.json").read_bytes())
            if sim["cix"] != digest or [s["index"] for s in sim["samples"]] != (
                [0] if video else [0, 1]
            ):
                raise ValueError("incomplete or mismatched simulation")
            meta = json.loads((folder / ("video.json" if video else "inputs.json")).read_bytes())
            for case in sim["samples"]:
                i = case["index"]
                rec = meta if video else meta["test"][i]
                x = np.load(folder / "test.npy") if video else data[i : i + 1]
                if (
                    sha256(np.rint(x * 255).astype(np.uint8).tobytes()).hexdigest()
                    != case["input_sha256"]
                ):
                    raise ValueError("different model inputs")
                y = sess.run(None, {"images": x})[0]
                z = np.load(folder / f"sim-{i}.npy").reshape(y.shape)
                metrics = compare(y, z, rec["geometry"], name)
                rows.append(dict(sample=rec, sim_seconds=case["seconds"], classes=metrics))
                print(
                    name,
                    rec["file"],
                    {k: [v["matched"], v["extra"], v["missing"]] for k, v in metrics.items()},
                )
        results[name] = dict(
            cix=digest,
            onnx=sha256(model.read_bytes()).hexdigest(),
            side=PROFILES[name][0],
            cost=cost((p / "estimate.svg").read_text(encoding="utf8")),
            cases=rows,
        )
    output.write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["work", "weights", "output"]:
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.work, args.weights, args.output)
