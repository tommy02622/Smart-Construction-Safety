"""Earlier excavator failures, regional guardrail checks and output coverage."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from .benchmark_site import archived, decode, forward, load_session, match, predict
from .score_excavator_candidate import normalized, pick_frames
from .score_excavator_kanagawa import ignore_fraction, normalize
from .score_excavator_kanagawa import match as match_ignore


def excavators(root, old, new):
    labels = json.loads(Path("docs/excavator_recovery_labels.json").read_bytes())
    labels["kanagawa"] = json.loads(Path("docs/excavator_kanagawa_labels.json").read_bytes())
    results = {}
    for part in ("positive", "negative", "kanagawa"):
        src = labels[part]
        req = {int(k): v for k, v in src["frames"].items()}
        for i, frame in pick_frames(root / (part + ".webm"), src["sha256"], req).items():
            item = req[i]
            base = predict(old, frame)
            if part == "kanagawa":
                targets = [normalize(b) for b in item["targets"]]
                ignore = [normalize(b) for b in item["ignore"]]
                group = item["stratum"]
            else:
                targets = [normalized(item, base[1])] if item else []
                ignore = []
                group = part
            for model, hits in [
                ("before", decode(base, [3], 18, legacy=True)),
                ("after", decode(forward(new, frame), [0], 3)),
            ]:
                preds = [{"xyxy": h["box"], "score": h["score"]} for h in hits]
                results.setdefault(group, {}).setdefault(model, Counter()).update(
                    match_ignore(targets, ignore, preds)
                )
    return results


def rails(root, old):
    import pymupdf

    rows = json.loads(Path("docs/railing_probe_manifest.json").read_bytes())["images"]
    with pymupdf.open(str(root / "wa.pdf")) as doc:
        blobs = [doc.extract_image(17)["image"], (root / "roof.jpg").read_bytes()]
    results = {}
    for r, blob in zip(rows[:2], blobs, strict=True):
        if sha256(blob).hexdigest() != r["sha256"]:
            raise ValueError("different source")
        frame = cv2.imdecode(np.frombuffer(blob, np.uint8), 1)
        hits = decode(predict(old, frame), [11], 18, legacy=True)
        results[r["id"]] = {
            "expected": r["expected"],
            "candidates": sum(ignore_fraction(h["box"], r["roi"]) >= 0.5 for h in hits),
        }
    return results


def coverage(old, new):
    for path in sorted([*Path("images").glob("*"), *Path("videos_input").glob("*.mp4")]):

        def sample(path=path):
            if path.suffix != ".mp4":
                yield cv2.imread(str(path))
                return
            cap = cv2.VideoCapture(str(path))
            try:
                n = 0
                while cap.grab():
                    n += 1
                    if (n - 1) % 30 == 0:
                        yield cap.retrieve()[1]
            finally:
                cap.release()

        counts = Counter()
        for frame in sample():
            out = predict(old, frame)
            counts["frames"] += 1
            for i in range(18):
                if decode(out, [i], 18, 0.35 if i == 17 else 0.25, legacy=True):
                    counts[str(i)] += 1
            counts["new_opening_frames"] += int(bool(decode(forward(new, frame), [0], 1)))
        if not counts["frames"]:
            raise ValueError("empty media")
        yield path.name, counts


def main(root):
    cv2.setNumThreads(1)
    old = archived(False)
    results = {
        "excavators": excavators(root, old, load_session(root / "runs/earth/weights/best.onnx")),
        "rails": rails(root, old),
    }
    print(results, flush=True)
    if (root / "mta-26040996778.jpg").exists():
        r = json.loads(Path("docs/ppe_additional_holdout.json").read_bytes())["clips"][0]
        blob = (root / r["file"]).read_bytes()
        if sha256(blob).hexdigest() != r["source_sha256"]:
            raise ValueError("different gear image")
        im = cv2.imdecode(np.frombuffer(blob, np.uint8), 1)
        out = forward(load_session(root / "runs/site640/weights/best.onnx"), im)
        results["gear"] = {
            label: match(
                [b["xyxy"] for b in r["boxes"] if b["label"] == label], decode(out, [i], 6, 0.35)
            )[:3]
            for i, label in [(1, "safety_helmet"), (2, "safety_jacket")]
        }
    results["coverage"] = dict(coverage(old, load_session(root / "runs/void/weights/best.onnx")))
    (root / "replay.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
