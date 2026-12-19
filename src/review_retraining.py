"""Build a private, self-contained review of all 29 ARGus comparisons."""

import argparse
import base64
import json
from pathlib import Path

import cv2

from .benchmark_floor import CONTROLS, GOLD
from .benchmark_site import match
from .floor_data import manifest, read


def render(root, output):
    photos = manifest(root)
    records = json.loads((root / "floor-results.json").read_bytes())["rows"]
    cards = []
    for r in records:
        if r["group"] == "reports":
            continue
        idx = {"argus-open": 147, "argus-covered": 2}.get(r["id"], r["id"])
        _, img = read(root, photos[idx])
        h, w = img.shape[:2]
        scale = min(1, 1000 / max(h, w))
        ok, encoded = cv2.imencode(".jpg", cv2.resize(img, (round(w * scale), round(h * scale))))
        if not ok:
            raise ValueError("encode error")
        counts = [match(r["gt"], r[key])[:3] for key in ("before", "after")]
        cards.append(
            {
                "id": idx,
                "photo": base64.b64encode(encoded).decode("ascii"),
                "gt": r["gt"],
                "before": r["before"],
                "after": r["after"],
                "counts": counts,
            }
        )
    if {r["id"] for r in cards} != {2, 147, *GOLD, *CONTROLS}:
        raise ValueError("unexpected review set")
    template = Path(__file__).with_name("review_retraining.html").read_text(encoding="utf-8")
    subset = [c for c in cards if c["id"] not in (2, 147)]
    for i in range(2):
        tp, fp, fn = (sum(c["counts"][i][j] for c in subset) for j in range(3))
        template = (
            template.replace(f"@tp{i}", str(tp))
            .replace(f"@fp{i}", str(fp))
            .replace(f"@recall{i}", f"{100 * tp / (tp + fn):.1f}%")
        )
    output.write_text(template.replace("/*DATA*/[]", json.dumps(cards)), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("output", type=Path)
    a = ap.parse_args()
    render(a.root, a.output)
