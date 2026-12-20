"""Prepare CIX build inputs and a small, separate parity set for Radxa Orion O6."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

import cv2
import numpy as np

from .edge_probe import PROFILES, preprocess
from .use_retrained import verified


def cfg(name, side):
    return f"""[Common]
mode = build

[Parser]
model_type = ONNX
model_name = {name}
detection_postprocess =
model_domain = OBJECT_DETECTION
input_data_format = NCHW
input_model = {name}.onnx
input = images
output = output0
input_shape = [1, 3, {side}, {side}]
output_dir = ./out

[Optimizer]
dataset = numpydataset
calibration_data = calibration.npy
calibration_batch_size = 4
output_dir = ./out
dump_dir = ./out
quantize_method_for_activation = per_tensor_asymmetric
quantize_method_for_weight = per_channel_symmetric_restricted_range
save_statistic_info = True
trigger_float_op = disable & <[(164, 181)]:float16_preferred!>
cast_dtypes_for_lib = True

[GBuilder]
target = X2_1204MP3
outputs = {name}.cix
tiling = fps
"""


def prepare(data, weights, dest, name):
    side = PROFILES[name][0]
    dest.mkdir(parents=True, exist_ok=True)
    copyfile(verified(weights, name + ".onnx"), dest / (name + ".onnx"))
    (dest / "build.cfg").write_text(cfg(name, side), encoding="ascii")

    def collect(files, kind):
        arr = np.lib.format.open_memmap(
            dest / (kind + ".npy"), mode="w+", dtype=np.float32, shape=(len(files), 3, side, side)
        )
        records = []
        for i, path in enumerate(files):
            raw = path.read_bytes()
            frame = cv2.imdecode(np.frombuffer(raw, np.uint8), 1)
            x, geo = preprocess(frame, side, "cpu")
            arr[i] = x[0]
            records.append(dict(file=path.name, sha256=sha256(raw).hexdigest(), geometry=geo))
        arr.flush()
        return records

    folder = data / (name + "-data") / "images"
    files = sorted((folder / "train").glob("*"), key=lambda p: sha256(p.name.encode()).digest())[:32]
    if len(files) != 32:
        raise ValueError("need 32 training images")
    train = collect(files, "calibration")
    chosen = {
        "site": [
            "11b20875ee5f26201507fa3c",
            "73e60c0b422fe9ba74d6f967",
            "54310440e45ee01794c6f89c",
            "cd4805bdf99896f8d06c40ff",
        ],
        "earth": ["2d22a3532d9b9e5e9493f669", "21165583a3465d062fa4f35b"],
        "void": ["img_0147"],
    }
    paths = [
        next(
            data.glob("photos/" + n + ".jpg" if name == "void" else name + "-data/images/*/" + n + ".*")
        )
        for n in chosen[name]
    ]
    paths.extend(f for f in sorted((folder / "val").glob("*")) if f not in paths)
    test = collect(paths[:8], "test")
    if {r["sha256"] for r in train} & {r["sha256"] for r in test}:
        raise ValueError("calibration overlap")
    (dest / "inputs.json").write_text(json.dumps(dict(calibration=train, test=test), indent=2))


def prepare_video(video, dest, name):
    cap = cv2.VideoCapture(str(video))
    try:
        ok, im = cap.read()
        if not ok:
            raise ValueError("empty video")
        x, geo = preprocess(im, PROFILES[name][0], "cpu")
        dest.mkdir(parents=True, exist_ok=True)
        np.save(dest / "test.npy", x)
        (dest / "video.json").write_text(
            json.dumps(
                dict(
                    file=video.name,
                    sha256=sha256(video.read_bytes()).hexdigest(),
                    fps=cap.get(cv2.CAP_PROP_FPS),
                    frame=0,
                    geometry=geo,
                )
            ),
            encoding="utf8",
        )
    finally:
        cap.release()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", type=Path)
    for n in ["data", "weights", "out"]:
        p.add_argument(n, type=Path)
    a = p.parse_args()
    for name in ["earth", "void", "site"]:
        prepare(a.data, a.weights, a.out / name, name)
        if a.video:
            prepare_video(a.video, a.out / name / "video", name)
        print("prepared", name, flush=True)
