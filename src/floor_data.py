"""Small non-commercial ARGus research pilot. Keep gold and PDF frames out of fitting."""

import csv
import json
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from .prepare_opening_training import exclude_frozen_derivatives, yolo_line
from .train_site import dhash

# Approximate visible rim in a 272 x 196 review grid. Exclude uncertain boundaries.
TRAIN = {
    110: (42, 83, 198, 130),
    112: (108, 96, 182, 122),
    127: (66, 60, 206, 146),
    172: (66, 64, 206, 160),
    174: (100, 67, 183, 148),
    193: (77, 43, 236, 158),
    217: (106, 103, 220, 178),
    237: (94, 69, 144, 149),
    254: (109, 130, 163, 177),
    279: (69, 86, 230, 120),
    352: (92, 86, 173, 118),
    353: (78, 68, 216, 114),
    417: (51, 95, 203, 140),
    476: (84, 45, 187, 143),
    510: (78, 64, 220, 145),
    604: (76, 82, 140, 138),
    660: (79, 94, 197, 137),
    691: (95, 62, 146, 164),
    693: (70, 77, 204, 156),
    765: (110, 32, 196, 112),
    814: (92, 27, 233, 168),
    840: (90, 91, 151, 111),
    863: (88, 88, 162, 166),
    921: (78, 58, 199, 135),
    928: (62, 37, 215, 151),
    972: (74, 34, 208, 108),
    1059: (129, 94, 211, 159),
    1063: (71, 71, 213, 164),
    1081: (23, 76, 249, 161),
    1125: (99, 90, 187, 168),
    1298: (89, 87, 154, 143),
    1366: (73, 66, 149, 106),
    1461: (34, 79, 177, 155),
    1475: (34, 71, 228, 131),
    1506: (69, 53, 202, 149),
}
NEG = [
    10,
    58,
    65,
    73,
    79,
    80,
    83,
    85,
    87,
    99,
    118,
    120,
    123,
    139,
    144,
    149,
    152,
    156,
    227,
    255,
    275,
    290,
    307,
    337,
    367,
    386,
    405,
    412,
    447,
    479,
    507,
    555,
    638,
    663,
    793,
    823,
    836,
    943,
    971,
    979,
    1076,
    1113,
    1257,
    1348,
    1407,
    1485,
]
VAL = {
    262: (79, 71, 170, 180),
    669: (112, 78, 144, 97),
    911: (57, 45, 198, 142),
    1181: (96, 58, 177, 140),
    1442: (40, 80, 134, 148),
    54: None,
    88: None,
    130: None,
    390: None,
    694: None,
    1067: None,
}

PIN = "08760f81cfd39b1fc30bb0fbb274a695f65aab3b8a6b8c9961cdf89562bb72d0"
BASE = "https://raw.githubusercontent.com/Trilives/argus/1f2e39583ea02384f2f520870058368e17fc436b/"


def manifest(root):
    file = root / "combined.csv"
    if sha256(file.read_bytes()).hexdigest() != PIN:
        raise ValueError("unexpected photo manifest")
    with file.open(encoding="utf8") as stream:
        return {int(r["image_id"][4:-4]): r for r in csv.DictReader(stream)}


def read(root, r):
    blob = (root / "photos" / r["image_id"]).read_bytes()
    if sha256(blob).hexdigest() != r["sha256"]:
        raise ValueError("unexpected photo")
    return blob, cv2.imdecode(np.frombuffer(blob, np.uint8), 1)


def box(coords):
    return [a / b for a, b in zip(coords, (272, 196, 272, 196), strict=True)]


def build(root):
    import yaml

    data = manifest(root)
    gold = {r["source_sha256"] for r in data.values() if r["subset"] == "gold"}
    dest = root / "void-data"
    if dest.exists():
        raise FileExistsError(dest)
    rows, seen = [], []
    train = {**TRAIN, **dict.fromkeys(NEG)}
    if len(train) != len(TRAIN) + len(NEG) or set(VAL) & set(train):
        raise ValueError("duplicate id")
    for part, labels in [("val", VAL), ("train", train)]:
        for i, coords in labels.items():
            r = data[i]
            if (
                r["subset"] != "research_unlabelled"
                or r["source_sha256"] in gold
                or r["source_byte_alias_of"]
            ):
                raise ValueError("gold/alias contamination")
            _blob, img = read(root, r)
            h = dhash(img)
            exclude_frozen_derivatives(r["sha256"], h)
            if any((prev ^ h).bit_count() <= 3 for prev in seen):
                raise ValueError(f"near duplicate at {i}")
            seen.append(h)
            rows.append(
                {
                    "id": i,
                    "split": part,
                    "license": r["license"],
                    "sha256": r["sha256"],
                    "boxes": [box(coords)] if coords else [],
                }
            )
    for r in rows:
        for d in ("images", "labels"):
            (dest / d / r["split"]).mkdir(parents=True, exist_ok=True)
        name = data[r["id"]]["image_id"]
        (dest / "images" / r["split"] / name).write_bytes(read(root, data[r["id"]])[0])
        (dest / "labels" / r["split"] / Path(name).with_suffix(".txt")).write_text(
            "".join(yolo_line(b) + "\n" for b in r["boxes"])
        )
    (dest / "split.json").write_text(json.dumps(rows, indent=2))
    (dest / "data.yaml").write_text(
        yaml.safe_dump(
            {"path": dest.as_posix(), "train": "images/train", "val": "images/val", "names": ["opening"]}
        )
    )
    print(len(train), len(VAL), flush=True)
