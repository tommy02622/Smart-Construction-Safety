"""Report a separate urban proxy and two repository video diagnostics."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from .benchmark_site import archived, decode, forward, load_session, predict, summary

SHA = "01a4d0b4cec1018fcee8acba67d75b88abe0ecba97364da6f3e4b3161790b29c"


def samples(root):
    path = root / "urban.zip"
    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("wrong urban archive")
    with ZipFile(path) as z:
        for group in ("open_manhole", "good_road"):
            for name in sorted(z.namelist()):
                if not name.startswith("Data_sets/" + group + "/images/") or not name.endswith(".jpg"):
                    continue
                gt = []
                for line in (
                    z.read(name.replace("/images/", "/labels/")[:-4] + ".txt").decode().splitlines()
                ):
                    if not line.strip():
                        continue
                    cls, x, y, w, h = map(float, line.split())
                    if cls == 5:
                        gt.append([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
                yield group, gt, cv2.imdecode(np.frombuffer(z.read(name), np.uint8), 1)


def clips():
    # Hand review at 300x170. Exclude ambiguous start/end frames.
    for part, boxes in [
        ("Hole_Revealed", [(48, 90, 212, 149)] * 5),
        ("Safety_Gap_Video", [(109, 72, 187, 116)] * 7),
    ]:
        cap = cv2.VideoCapture(f"videos_input/Construction_Site_{part}.mp4")
        try:
            for n in range(1, 182):
                if not cap.grab():
                    raise ValueError("missing frame")
                if (n - 1) % 30 == 0 and (part != "Hole_Revealed" or n >= 61):
                    b = boxes.pop()
                    yield part, [[x / y for x, y in zip(b, (300, 170, 300, 170))]], cap.retrieve()[1]
        finally:
            cap.release()


def main(root, gpu):
    before, after = archived(gpu), load_session(root / "runs/void/weights/best.onnx", gpu)
    rows = {}
    for source in [samples(root), clips()]:
        for group, gt, im in source:
            h, w = im.shape[:2]
            rows.setdefault(group, []).append(
                {
                    "gt": gt,
                    "scale_area": h * w * (640 / max(h, w)) ** 2,
                    "before": decode(predict(before, im), [15], 18, legacy=True),
                    "after": decode(forward(after, im), [0], 1),
                }
            )
    report = {
        k: {"images": len(v), "before": summary(v, "before"), "after": summary(v, "after")}
        for k, v in rows.items()
    }
    (root / "shift.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--gpu", action="store_true")
    args = p.parse_args()
    main(args.root, args.gpu)
