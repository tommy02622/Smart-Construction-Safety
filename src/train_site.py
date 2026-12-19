"""Offline YOLOv8n transfer on pinned COCO construction / PPE data."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from .audit_construction_ppe import NAMES, SHA256

DIGEST = {
    "train": "84216c88ae301de89856d002d4aea79737bd21ca2788c343299aafc620c26e79",
    "valid": "7332feb6f5abd953e579d71f5b450b1cde4976d0aa8eb5982cc2ca0db45a7935",
    "test": "a093df4fb69d7e6618671a20a6317960edf2f5c49b2658928b87e6e6c27f4bbf",
    "ppe": SHA256,
    "base": "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36",
}
CLASSES = {
    "earth": ["excavator", "dump_truck", "wheel_loader"],
    "void": ["opening"],
    "site": ["person", "helmet", "vest", "no_helmet", "no_vest", "forklift"],
}


def check(path, key):
    import hashlib

    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST[key]:
            raise ValueError(f"unexpected content: {key}")
    return path


def earth(root):
    for part in ("valid", "test", "train"):
        with ZipFile(check(root / (part + ".zip"), part)) as z:
            d = json.loads(z.read("_annotations.coco.json"))
            labels = defaultdict(list)
            meta = {r["id"]: r for r in d["images"]}
            for a in d["annotations"]:
                cat = {2: 0, 13: 1, 16: 2}.get(a["category_id"])
                if cat is None:
                    continue
                r = meta[a["image_id"]]
                w, h = r["width"], r["height"]
                x, y, l, b = a["bbox"]
                x1, y1 = max(x, 0), max(y, 0)
                x2, y2 = min(x + l, w), min(y + b, h)
                if x2 > x1 and y2 > y1:
                    labels[r["id"]].append(
                        [cat, (x1 + x2) / (2 * w), (y1 + y2) / (2 * h), (x2 - x1) / w, (y2 - y1) / h]
                    )
            for r in meta.values():
                name = r["file_name"]
                split = {"test": "test", "valid": "val", "train": "train"}[part]
                # The publisher test has no excavators. Reserve a supplemental
                # split by source filename before fitting, without moving test to train.
                if (
                    part == "train"
                    and int(sha256(name.split(".rf.")[0].encode()).hexdigest(), 16) % 5 == 0
                ):
                    split = "extra"
                yield split, z.read(name), labels[r["id"]]


def site(root):
    with ZipFile(check(root / "ppe.zip", "ppe")) as z:
        mapping = {
            NAMES.index(n.lower() if n != "person" else "Person"): i
            for i, n in enumerate(CLASSES["site"])
        }
        for split in ("val", "train"):
            prefix = "construction-ppe/images/" + split + "/"
            for name in sorted(z.namelist()):
                if not name.startswith(prefix) or not name.lower().endswith(
                    (".jpg", ".jpeg", ".png", ".webp")
                ):
                    continue
                labels = []
                for line in (
                    z.read(name.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt")
                    .decode()
                    .splitlines()
                ):
                    if not line.strip():
                        continue
                    c, *coords = line.split()
                    if int(c) in mapping:
                        labels.append([mapping[int(c)], *map(float, coords)])
                yield split, z.read(name), labels


def dhash(frame):
    small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    return int.from_bytes(np.packbits(small[:, 1:] > small[:, :-1]).tobytes(), "big")


def prepare(root, task):
    import yaml

    if task == "void":
        from .floor_data import build

        return build(root)
    dest = root / (task + "-data")
    if dest.exists():
        raise FileExistsError(dest)
    seen = []
    counts, dropped, boxes = Counter(), Counter(), defaultdict(Counter)
    for split, blob, labels in (earth if task == "earth" else site)(root):
        img = cv2.imdecode(np.frombuffer(blob, np.uint8), 1)
        fingerprint = dhash(img)
        if any((fingerprint ^ h).bit_count() <= 3 for h in seen):
            dropped[split] += 1
            continue
        seen.append(fingerprint)
        name = sha256(blob).hexdigest()[:24]
        for sub in ("images", "labels"):
            (dest / sub / split).mkdir(exist_ok=True, parents=True)
        ext = (
            ".jpg"
            if blob.startswith(b"\xff\xd8")
            else ".png"
            if blob.startswith(b"\x89PNG")
            else ".webp"
        )
        (dest / "images" / split / (name + ext)).write_bytes(blob)
        if not all(len(r) == 5 and all(0 <= x <= 1 for x in r[1:]) for r in labels):
            raise ValueError("invalid normalized labels")
        (dest / "labels" / split / (name + ".txt")).write_text(
            "".join(" ".join(map(str, r)) + "\n" for r in labels)
        )
        counts[split] += 1
        boxes[split].update(CLASSES[task][r[0]] for r in labels)
    report = {"task": task, "retained": counts, "dropped": dropped, "objects": boxes}
    (dest / "split.json").write_text(json.dumps(report, indent=2))
    (dest / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": dest.as_posix(),
                "train": "images/train",
                "val": "images/val",
                "names": CLASSES[task],
            }
        )
    )
    print(report, flush=True)


def train(root, task, epochs, size, batch, device, run=None):
    import torch

    from ultralytics import YOLO

    if (root / "runs" / (run or task)).exists():
        raise FileExistsError("use a new run name for each fit")
    torch.set_num_threads(4)
    model = YOLO(check(root / "base.pt", "base"))
    model.train(
        data=str(root / (task + "-data") / "data.yaml"),
        epochs=epochs,
        imgsz=size,
        batch=batch,
        device=device,
        workers=0,
        seed=2026,
        project=str(root / "runs"),
        name=run or task,
        freeze=10,
        cache=False,
        plots=False,
        amp=False,
        mosaic=0.5,
        close_mosaic=2,
        optimizer="AdamW",
        lr0=0.001,
        patience=0,
        verbose=False,
        save=True,
    )
    result = YOLO(model.trainer.best)
    result.export(format="onnx", imgsz=size, opset=17, simplify=False, dynamic=False, device="cpu")


def export640(root, task):
    import shutil

    from ultralytics import YOLO

    dest = root / "runs" / (task + "640") / "weights"
    dest.mkdir(parents=True)
    model = shutil.copyfile(root / "runs" / task / "weights" / "best.pt", dest / "best.pt")
    YOLO(model).export(format="onnx", imgsz=640, opset=17, simplify=False, dynamic=False, device="cpu")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("task", choices=CLASSES)
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--size", type=int, default=416)
    p.add_argument("--device", default="0")
    p.add_argument("--run")
    p.add_argument("--export640", action="store_true")
    a = p.parse_args()
    root = a.root.resolve()
    if not (root / (a.task + "-data") / "data.yaml").is_file():
        prepare(root, a.task)
    if a.epochs:
        train(root, a.task, a.epochs, a.size, a.batch, a.device, a.run)
    if a.export640:
        export640(root, a.task)
