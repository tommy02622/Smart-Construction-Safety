"""Classify one already-cropped head or torso, not a full frame."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .run import CLASSES, FEATURE_DIM, TASKS, features, predict
else:
    from run import CLASSES, FEATURE_DIM, TASKS, features, predict


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('task', choices=TASKS)
    p.add_argument('crop', type=Path)
    p.add_argument('weights', type=Path)
    a = p.parse_args()
    try:
        # Decode from bytes to support local paths containing non-ASCII characters.
        crop = cv2.imdecode(np.frombuffer(a.crop.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if crop is None or min(crop.shape[:2]) < 8:
            raise ValueError('input must be a decodable crop with at least 8 px on each side')
        with np.load(a.weights, allow_pickle=False) as f:
            model = tuple(f[f'{a.task}_{k}'] for k in ('mean', 'scale', 'coef', 'bias'))
        if tuple(x.shape for x in model) != ((FEATURE_DIM,),)*3 + ((),):
            raise ValueError('weights have unexpected shapes')
        if not all(np.isfinite(x).all() for x in model) or not (model[1] > 0).all():
            raise ValueError('weights are invalid')
        pred = predict(model, features(crop)[None])[0]
    except (OSError, ValueError, KeyError, cv2.error) as exc:
        p.error(str(exc))
    print(json.dumps({'task': a.task, 'predicted_label': CLASSES[TASKS[a.task][pred]],
                      'scope': 'pre-cropped region only'}))


if __name__ == '__main__':
    main()
