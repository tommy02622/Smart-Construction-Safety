"""Time a prerecorded clip on RK3588/RKNNLite or explicitly selected PC CPU."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .benchmark_site import decode, load_session
from .train_site import CLASSES

PROFILES = {"archive": (640, 18), "site": (640, 6), "earth": (416, 3), "void": (512, 1)}


def read_text(path):
    try:
        return Path(path).read_bytes().decode(errors="replace").replace("\x00", " ").strip()
    except OSError:
        return ""


def device():
    return dict(
        system=platform.system(),
        arch=platform.machine(),
        model=read_text("/proc/device-tree/model"),
        compatible=read_text("/proc/device-tree/compatible"),
        driver=read_text("/sys/kernel/debug/rknpu/version"),
        load=read_text("/sys/kernel/debug/rknpu/load"),
    )


def check_target(info):
    if info["system"] != "Linux" or "rk3588" not in info["compatible"].lower():
        raise RuntimeError("RK3588 not identified. Check the SoC. No automatic CPU fallback.")


def metadata(path):
    data = path.read_bytes()
    start = data.rfind(b'{"connection":')
    if not data.startswith(b"RKNN") or start < 0:
        raise ValueError("Unrecognized RKNN container")
    meta = json.loads(data[start:].rstrip(b"\x00"))
    return dict(
        target=meta["target_platform"],
        version=meta["version"],
        tensors=[r["size"] for r in meta["norm_tensor"]],
        ops=[n["op"] for n in meta["nodes"]],
    )


def preprocess(im, side, mode):
    h, w = im.shape[:2]
    s = side / max(w, h)
    sw, sh = max(1, round(w * s)), max(1, round(h * s))
    x, y = (side - sw) // 2, (side - sh) // 2
    arr = np.full((side, side, 3), 114, np.uint8)
    arr[y : y + sh, x : x + sw] = cv2.resize(im, (sw, sh))
    arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    if mode == "cpu":
        arr = np.ascontiguousarray(arr.transpose(2, 0, 1), np.float32) / 255
    elif mode == "unit":
        arr = arr.astype(np.float32) / 255
    return arr[None], (x, y, sw, sh)


def boxes(outputs, geo, profile):
    _, nc = PROFILES[profile]
    legacy = profile == "archive"
    channels = nc + 4 + 32 * legacy
    raw = next((v for v in outputs if v.ndim == 3 and channels in v.shape[1:]), None)
    if raw is None:
        raise ValueError("Expected a decoded YOLO output. Check the export and dimensions.")
    if raw.shape[1] != channels:
        raw = raw.transpose(0, 2, 1)
    result = []
    for i in range(nc):
        conf = 0.35 if (legacy and i == 17) or (profile == "site" and 1 <= i <= 4) else 0.25
        result.extend((i, h) for h in decode((raw, geo), [i], nc, conf, legacy=legacy))
    return result


def stats(ms):
    return dict(
        median_ms=round(float(np.median(ms)), 3),
        p95_ms=round(float(np.percentile(ms, 95)), 3),
        mean_ms=round(float(np.mean(ms)), 3),
    )


def run(a):
    info = device()
    result = dict(device=info, profile=a.profile, backend=a.backend, model=a.model.name)
    side, _ = PROFILES[a.profile]
    runtime = None
    cap = cv2.VideoCapture(str(a.video))
    writer = None
    try:
        if not cap.isOpened():
            raise ValueError("cannot open video")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not 0 < fps < 1000:
            raise ValueError("invalid source rate")
        if a.backend == "rknn":
            check_target(info)
            from rknnlite.api import RKNNLite

            meta = metadata(a.model)
            if "rk3588" not in meta["target"] or meta["tensors"][0] not in (
                [1, 3, side, side],
                [1, side, side, 3],
            ):
                raise ValueError("model target or input shape mismatch")
            result.update(meta=meta, input_mode=a.input_mode, cores=a.cores)
            runtime = RKNNLite()
            if runtime.load_rknn(str(a.model)) != 0:
                raise RuntimeError("RKNN load failed")
            mask = {
                "auto": RKNNLite.NPU_CORE_AUTO,
                "one": RKNNLite.NPU_CORE_0,
                "all": RKNNLite.NPU_CORE_0_1_2,
            }
            if runtime.init_runtime(core_mask=mask[a.cores]) != 0:
                raise RuntimeError("NPU init failed")
            result["sdk"] = (
                str(runtime.get_sdk_version()) if hasattr(runtime, "get_sdk_version") else None
            )

            def infer(arr):
                return runtime.inference(inputs=[arr], data_format=["nhwc"])
        else:
            session = load_session(a.model)
            name = session.get_inputs()[0].name

            def infer(arr):
                return session.run(None, {name: arr})

        ok, first = cap.read()
        if not ok:
            raise ValueError("empty video")
        mode = "cpu" if a.backend == "cpu" else a.input_mode
        data, geo = preprocess(first, side, mode)
        for _ in range(3):
            outputs = infer(data)
            if outputs is None:
                raise RuntimeError("inference failed")
            boxes(outputs, geo, a.profile)
        result["shapes"] = [list(t.shape) for t in outputs]
        result["first_hits"] = boxes(outputs, geo, a.profile)[:12]
        raw = []
        for _ in range(a.frames):
            t = perf_counter()
            outputs = infer(data)
            if outputs is None:
                raise RuntimeError("inference failed")
            raw.append((perf_counter() - t) * 1000)
        result["fixed_input"] = stats(raw)
        result["load_after_fixed"] = read_text("/sys/kernel/debug/rknpu/load")
        cap.release()
        cap = cv2.VideoCapture(str(a.video))
        h, w = first.shape[:2]
        if a.save:
            if a.save.exists():
                raise FileExistsError(a.save)
            writer = cv2.VideoWriter(str(a.save), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            if not writer.isOpened():
                raise RuntimeError("writer failed")
        measurements = []
        active = perf_counter()
        for _ in range(a.frames):
            t = [perf_counter()]
            ok, im = cap.read()
            if not ok:
                break
            t.append(perf_counter())
            data, geo = preprocess(im, side, mode)
            t.append(perf_counter())
            out = infer(data)
            t.append(perf_counter())
            if out is None:
                raise RuntimeError("inference failed")
            hits = boxes(out, geo, a.profile)
            t.append(perf_counter())
            if writer:
                for i, hit in hits:
                    x, y, u, v = np.rint(np.array(hit["box"]) * [w, h, w, h]).astype(int)
                    label = str(i) if a.profile == "archive" else CLASSES[a.profile][i]
                    cv2.rectangle(im, (x, y), (u, v), (100, 255, 40), 2)
                    cv2.putText(im, label, (x, max(18, y - 6)), 0, 0.6, (100, 255, 40), 2)
                writer.write(im)
            t.append(perf_counter())
            measurements.append(np.diff(t) * 1000)
        if writer:
            writer.release()
        elapsed = perf_counter() - active
        if not measurements:
            raise RuntimeError("no measured frames")
        names = ["read", "prepare", "inference", "boxes", "draw_encode"]
        result.update(
            source_fps=fps,
            frames=len(measurements),
            size=[w, h],
            write=bool(a.save),
            throughput_fps=round(len(measurements) / elapsed, 3),
            stages={k: stats(x) for k, x in zip(names, np.array(measurements).T)},
        )
        return result
    finally:
        cap.release()
        if writer:
            writer.release()
        if runtime is not None:
            runtime.release()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("video", type=Path)
    p.add_argument("--profile", choices=PROFILES, default="archive")
    p.add_argument("--backend", choices=["rknn", "cpu"], default="rknn")
    p.add_argument("--cores", choices=["auto", "one", "all"], default="auto")
    p.add_argument("--input-mode", choices=["uint8", "unit"], default="uint8")
    p.add_argument("--frames", type=int, default=48)
    p.add_argument("--save", type=Path)
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    if a.frames < 1:
        p.error("positive frame count required")
    cv2.setNumThreads(1)
    output = json.dumps(run(a), indent=2)
    if a.report:
        with a.report.open("x", encoding="utf8") as f:
            f.write(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
