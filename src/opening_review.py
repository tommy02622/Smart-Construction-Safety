"""Compare one- and two-view ONNX inference on the same verified photographs."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from . import infer_onnx as model
from .evaluate_hazards import iou
from .replay_structural_images import evaluate_manifest


def unflip(hit):
    x1, y1, x2, y2 = hit["xyxy"]
    return {**hit, "xyxy": [1-x2, y1, 1-x1, y2]}


def review(original, mirror):
    """Two-view agreement is a review cue, not a safety clearance."""
    openings = [h for h in original if h["class_id"] == 15]
    reflected = [unflip(h) for h in mirror]
    covers = [h for h in original + reflected if h["class_id"] in (12, 14)]
    peers = [h for h in reflected if h["class_id"] == 15]
    accepted, uncertain = [], []
    for h in sorted(openings, key=lambda row: -row["score"]):
        best = max(peers, key=lambda p: iou(h["xyxy"], p["xyxy"]), default=None)
        if best is None or iou(best["xyxy"], h["xyxy"]) < .5:
            uncertain.append({**h, "reason": "single_view"})
            continue
        peers.remove(best)
        if any(iou(h["xyxy"], c["xyxy"]) >= .5 for c in covers):
            uncertain.append({**h, "reason": "cover_conflict"})
        else:
            accepted.append({**h, "score": min(h["score"], best["score"])})
    uncertain.extend({**p, "reason": "mirror_only"} for p in peers)
    return accepted, uncertain


def runner_up(raw, geometry, threshold, mirror=False):
    """Keep near-ties hidden by winner-takes-all decoding, for review only."""
    import numpy as np
    rows = raw[0].T
    scores = rows[:, 4:4+model.CLASS_COUNT]
    winners = scores.argmax(axis=1)
    candidates = np.flatnonzero(np.isin(winners, [12, 14]) &
                                (scores[:, 15] >= threshold) &
                                (scores[:, 15] >= .9 * scores.max(axis=1)))
    left, top, w, h = geometry
    result = []
    for j in sorted(candidates, key=lambda k: -scores[k, 15]):
        corners = model.archived_box_pixels(rows[j:j+1, :4])[0]
        box = np.clip((corners - [left, top, left, top]) / [w,h,w,h], 0, 1).tolist()
        if box[0] >= box[2] or box[1] >= box[3]:
            continue
        hit = dict(class_id=15, xyxy=box, score=float(scores[j, 15]),
                   winner=int(winners[j]), winner_score=float(scores[j, winners[j]]),
                   reason="cover_near_tie", view="mirror" if mirror else "original")
        if mirror:
            hit = unflip(hit)
        if all(iou(hit["xyxy"], p["xyxy"]) < .5 for p in result):
            result.append(hit)
        if len(result) >= 20:
            break
    return result


def experiment(manifest, images, threads):
    import cv2
    import onnxruntime as ort
    import numpy as np
    import hashlib

    if manifest["class_id"] != 15:
        raise ValueError("only class 15 can be compared")
    session, input_name, output = model.open_model(Path("models/best.onnx"), ort, threads)
    timings, diagnostics, cached = [], {}, {}

    def single(frame, threshold, mirror=False):
        tensor, geometry = model.tensor(frame, cv2)
        start = perf_counter()
        raw, = session.run([output], {input_name: tensor})
        timings.append((perf_counter()-start)*1000)
        hits = model.boxes_from_output(raw, geometry, threshold, .35, include_covers=True)
        return hits, float(np.max(raw[0, 4+15])), runner_up(raw, geometry, threshold, mirror)

    def baseline(frame, threshold):
        key = hashlib.sha256(frame.tobytes()).hexdigest()
        if key in cached:
            raise ValueError("duplicate decoded frame")
        hits, score, ties = single(frame, threshold)
        cached[key] = hits, ties
        diagnostics[key] = {"max_class15_raw": score}
        return hits

    def candidate(frame, threshold):
        key = hashlib.sha256(frame.tobytes()).hexdigest()
        mirror, score, ties = single(cv2.flip(frame, 1), threshold, True)
        initial, original_ties = cached[key]
        hits, uncertain = review(initial, mirror)
        for tie in original_ties + ties:
            if all(iou(tie["xyxy"], p["xyxy"]) < .5 for p in uncertain + hits):
                uncertain.append(tie)
        diagnostics[key].update(max_class15_mirror=score, review=uncertain,
                                state="review" if uncertain else "candidate" if hits else "unverified")
        return hits

    base = evaluate_manifest(manifest, images, cv2, baseline)
    trial = evaluate_manifest(manifest, images, cv2, candidate)
    for entry, diag in zip(manifest["images"], diagnostics.values()):
        if entry["review"] == "boxes":
            diag["review_iou_per_target"] = [
                max((iou(box, hit["xyxy"]) for hit in diag["review"]), default=0.)
                for box in entry["boxes"]]
        trial["images"][entry["id"]]["diagnostics"] = diag
    return dict(baseline=base, two_view=trial,
                runtime=dict(ort=ort.__version__, threads=threads, forward_passes=len(timings),
                             forward_ms_mean=round(sum(timings)/len(timings), 1)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("docs/argus_opening_replay.json"))
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=2)
    args = parser.parse_args()
    report = experiment(json.loads(args.manifest.read_bytes()), args.images, args.threads)
    print(json.dumps(report, indent=2, allow_nan=False))
