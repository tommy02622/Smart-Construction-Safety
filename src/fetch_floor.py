"""Fetch only the public anonymized photographs used by the noncommercial pilot."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

from .benchmark_floor import CONTROLS, GOLD
from .floor_data import BASE, NEG, PIN, TRAIN, VAL, manifest


def fetch(path, rel, digest):
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"local file mismatch: {path}")
        return
    with urlopen(BASE + rel, timeout=45) as stream:
        data = stream.read(25 * 1024 * 1024)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"wrong source: {rel}")
    with path.open("xb") as stream:
        stream.write(data)


def main(root):
    (root / "photos").mkdir(parents=True, exist_ok=True)
    fetch(root / "combined.csv", "data/image_pool/manifest.csv", PIN)
    data = manifest(root)
    for idx in sorted([*TRAIN, *NEG, *VAL, *GOLD, *CONTROLS, 2, 147]):
        row = data[idx]
        fetch(root / "photos" / row["image_id"], row["release_relpath"], row["sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
