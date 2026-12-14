"""Confidence policies for offline excavator replay."""

import math

if __package__:
    from .infer_onnx import overlaps
else:
    from infer_onnx import overlaps


class Recovery:
    """Weak observations preserve recent strong tracks, but never start one."""

    def __init__(self, fps, low=.10, high=.25, seconds=.20, min_iou=.35):
        if not (math.isfinite(fps) and fps > 0 and 0 < low < high <= 1
                and 0 < seconds <= 1 and 0 < min_iou <= 1):
            raise ValueError("invalid recovery settings")
        self.low, self.high, self.min_iou = low, high, min_iou
        self.max_age = max(1, math.floor(seconds * fps + 1e-9))
        self.reset()

    def reset(self):
        self.strong = self.previous = None
        self.age = 0

    def choose(self, candidates):
        viable = [c for c in candidates if c[1] >= self.low]
        strong = [c for c in viable if c[1] >= self.high]
        if len(strong) > 1:
            self.reset()
            return None, "ambiguous"
        if len(strong) == 1:
            return strong[0], "strong"
        if len(viable) != 1 or self.strong is None or self.age >= self.max_age:
            self.reset()
            return None, "ambiguous" if len(viable) > 1 else "not_detected"
        box = viable[0][0]
        if (overlaps(box, self.strong[None])[0] < self.min_iou or
                overlaps(box, self.previous[None])[0] < self.min_iou):
            self.reset()
            return None, "weak_no_match"
        return viable[0], "weak"

    def observe(self, source, box, valid):
        if not valid:
            self.reset()
        elif source == "strong":
            self.strong = self.previous = box.copy()
            self.age = 0
        elif source == "weak":
            self.previous = box.copy()
            self.age += 1


def fixed(candidates, threshold):
    passed = [c for c in candidates if c[1] >= threshold]
    if len(passed) != 1:
        return None, "ambiguous" if len(passed) > 1 else "not_detected"
    return passed[0], "fixed"


