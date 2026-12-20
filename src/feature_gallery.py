"""Re-run chosen cases and build a self-contained local review. Never invent labels."""

import argparse
import json
import subprocess
from base64 import b64encode
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np

from .benchmark_site import ZONE, load_session, match
from .fall_review import first_trigger, render, timeline, train_fold
from .replay_custom_zone import classify
from .use_retrained import detect, verified

CASES = [
    ("people", "site640-val", "person", 14),
    ("zone", "site640-val", "person", 93),
    ("helmet", "site640-val", "helmet", 14),
    ("vest", "site640-val", "vest", 69),
    ("forklift", "site640-val", "forklift", 168),
    ("excavator", "earth-extra", "excavator", 12),
    ("dump", "earth-test", "dump_truck", 1),
    ("opening", "floor", "opening", 0),
]


def uri(data, kind="image/jpeg"):
    return "data:" + kind + ";base64," + b64encode(data).decode("ascii")


def check_hits(gt, hits):
    if not gt or match(gt, hits)[:3] != (len(gt), 0, 0):
        raise ValueError("sample is not a complete match")


def clip(root, metrics, weights, fold=None):
    row = next(r for r in metrics["rows"] if r["clip"] == "gm-1-Fall-05")
    with ZipFile(root / "fall.zip") as z:
        data = z.read(next(n for n in z.namelist() if n.endswith("Subject 1/Fall/05.mp4")))
    if sha256(data).hexdigest() != row["sha256"] or row["target"] != 1 or row["motion"] < 0.5:
        raise ValueError("fall trace mismatch")
    with TemporaryDirectory() as tmp:
        src = Path(tmp) / "input.mp4"
        video = Path(tmp) / "clip.mp4"
        src.write_bytes(data)
        params = train_fold(root) if fold is None else json.loads(fold.read_bytes())
        trace = timeline(src, params, row["motion"])
        render(src, video, trace, row["motion"])
        (weights / "fall-review.mp4").write_bytes(video.read_bytes())
        (weights / "fall-timeline.json").write_text(
            json.dumps(
                dict(
                    sample=row["clip"],
                    clip_score=row["motion"],
                    trigger=first_trigger(trace),
                    trace=trace,
                ),
                indent=2,
            ),
            encoding="utf8",
        )
        poster = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                "3.4",
                "-i",
                str(video),
                "-frames:v",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "mjpeg",
                "-",
            ]
        )
        return dict(
            id="fall",
            video=uri(video.read_bytes(), "video/mp4"),
            image=uri(poster),
            score=row["motion"],
            trigger=first_trigger(trace),
            sample=row["clip"],
        )


def build(root, weights, fold=None):
    def read(name):
        return json.loads((weights / "metrics" / (name + ".json")).read_bytes())

    sessions = {k: load_session(verified(weights, k + ".onnx")) for k in ("site", "earth", "void")}
    cases = []
    for name, split, key, i in CASES:
        if key == "opening":
            task = "void"
            row = next(r for r in read("floor-results")["rows"] if r["id"] == "argus-open")
            path = root / "photos/img_0147.jpg"
        else:
            row = read(split + "-trace")[key][i]
            task = "site" if split.startswith("site") else "earth"
            path = next(
                (root / (task + "-data") / "images" / split.split("-")[1]).glob(row["image"][:24] + ".*")
            )
        data = path.read_bytes()
        im = cv2.imdecode(np.frombuffer(data, np.uint8), 1)
        if key == "opening":
            if sha256(im.tobytes()).hexdigest() != row["pixels"]:
                raise ValueError("opening mismatch")
        elif sha256(data).hexdigest() != row["image"]:
            raise ValueError("image mismatch")
        result = detect(sessions[task], im, task, ZONE)
        hits = result["detections"][key]
        gt = row["gt"]
        check_hits(gt, hits)
        if name == "zone":
            ref = classify(ZONE, [{"bbox_xyxy": b} for b in gt], 1, 1)["counts"]
            if result["zone"]["counts"] != ref or ref != dict(inside=1, outside=3, unknown=0):
                raise ValueError("zone mismatch")
        cases.append(
            dict(
                id=name,
                image=uri(data)
                if path.suffix.lower() == ".jpg"
                else uri(cv2.imencode(".png", im)[1], "image/png"),
                hits=hits,
                gt=gt,
                old=row.get("before"),
                sample=path.name,
            )
        )
        print(name, len(hits), path.name, flush=True)
    cases.append(clip(root, read("fall-results"), weights, fold))
    return cases


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--fold", type=Path, help="cached model fit on subjects 2, 3 and 4 only")
    a = p.parse_args()
    cases = build(a.data, a.weights, a.fold)
    html = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    (a.weights / "features.html").write_text(
        html.replace("/*CASES*/[]", json.dumps(cases).replace("</", "<\\/")), encoding="utf8"
    )
