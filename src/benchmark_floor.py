"""Manual box audit on reserved gold photographs and verified report figures."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from .benchmark_site import archived, decode, forward, load_session, predict, summary
from .floor_data import box, manifest, read
from .prepare_opening_training import FROZEN_VISUAL
from .train_site import dhash

# Exposed floor cut-outs (including visible gaps between bars), not legal compliance.
GOLD = {
    89: (76, 72, 211, 151),
    116: (0, 27, 260, 159),
    132: (119, 92, 208, 150),
    137: (67, 81, 214, 136),
    155: (113, 69, 269, 112),
    163: (99, 98, 194, 160),
    176: (84, 86, 175, 150),
    185: (74, 73, 146, 117),
    192: (81, 93, 187, 150),
    216: (101, 86, 193, 152),
    225: (66, 60, 216, 164),
    267: (89, 106, 168, 144),
    284: (115, 99, 169, 127),
    309: (118, 58, 199, 143),
    319: (70, 69, 202, 188),
    446: (120, 83, 163, 129),
    467: (31, 5, 181, 96),
}
CONTROLS = [7, 9, 24, 66, 71, 143, 203, 261, 368, 508]
PDF = {
    167401: ("e45522b6a40d26f3d00b2a48717465e24beecad3562e3f86cbcb67ca40cac5fa", [156]),
    209858: ("dd9b522e8d04aceaab1d9c30fc89256fcde727a31dd1437d85e6ce17ebde0256", [28, 29, 32]),
    259960: ("88aa885a1a21b73b70e625f77e83ed9c5d581f3cb27184b996c20310a6c0ad38", [3, 27, 36]),
}


def sources(root):
    import pymupdf

    data = manifest(root)
    seen = [
        dhash(read(root, data[item["id"]])[1])
        for item in json.loads((root / "void-data" / "split.json").read_bytes())
    ]
    for row in json.loads(Path("docs/argus_opening_replay.json").read_bytes())["images"]:
        i = int(row["file"][4:-4])
        if data[i]["sha256"] != row["sha256"]:
            raise ValueError("different original photo")
        yield "original", row["id"], row["boxes"], read(root, data[i])[1]
    for i in [*GOLD, *CONTROLS]:
        if data[i]["subset"] != "gold":
            raise ValueError("not gold")
        _, im = read(root, data[i])
        if any((dhash(im) ^ h).bit_count() <= 3 for h in seen):
            raise ValueError(f"near duplicate {i}")
        seen.append(dhash(im))
        yield "additional", i, [box(GOLD[i])] if i in GOLD else [], im
    items = [
        row
        for name in ("opening_pilot", "opening_wa_holdout")
        for row in json.loads(Path(f"docs/{name}_manifest.json").read_bytes())["images"]
    ]
    j = 0
    for k, (digest, ids) in PDF.items():
        path = root / f"{k}.pdf"
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("wrong report")
        with pymupdf.open(str(path)) as doc:
            for ix in ids:
                frame = cv2.imdecode(np.frombuffer(doc.extract_image(ix)["image"], np.uint8), 1)
                row = items[j]
                if (dhash(frame) ^ FROZEN_VISUAL[j]).bit_count() > 3:
                    raise ValueError("figure mismatch")
                j += 1
                if row["review"] == "boxes":
                    yield "reports", row["id"], row["boxes"], frame


def run(root):
    model = root / "runs/void/weights/best.onnx"
    old, new = archived(False), load_session(model)
    rows = []
    for group, name, gt, im in sources(root):
        base = predict(old, im)
        h, w = im.shape[:2]
        rows.append(
            {
                "group": group,
                "id": name,
                "gt": gt,
                "scale_area": h * w * (640 / max(h, w)) ** 2,
                "pixels": sha256(im.tobytes()).hexdigest(),
                "before": decode(base, [15], 18, legacy=True),
                "after": decode(forward(new, im), [0], 1),
                "archive_candidates": {
                    i: len(decode(base, [i], 18, legacy=True)) for i in range(10, 17)
                },
            }
        )
    metrics = {
        g: {k: summary([r for r in rows if r["group"] == g], k) for k in ("before", "after")}
        for g in ("original", "additional", "reports")
    }
    print(metrics)
    (root / "floor-results.json").write_text(
        json.dumps(
            {"model": sha256(model.read_bytes()).hexdigest(), "metrics": metrics, "rows": rows}, indent=2
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
