# Excavator box replay: close pair and distant single

Follow-up to [the initial excavator comparison](excavator_candidate.md). This tests a
different 2026 video than the road excavator or forklift clips. It supplies neither
new weights nor a substitute for the segmentation model or hazard zone logic.

## Fixed evaluation

- [Excavators – Kanagawa – 2026 Jan 16.webm, Nesnad](https://commons.wikimedia.org/w/index.php?title=File:Excavators_-_Kanagawa_-_2026_Jan_16.webm&oldid=1236930715),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Source video is not vendored.
  `excavator_kanagawa_labels.json` contains new hand-drawn boxes on a 480×270 preview,
  frozen before running either model. The ordinal is 1-based in the original 1920×1080
  video after FFmpeg software decoding. Two viewpoints in one uploaded video are
  **not** two independent sites, and the model vendors' training overlap is unknown.
- Near view: three frames with two identifiable excavators each. Far view: three
  frames with one identifiable excavator each. Tiny cropped machinery along the
  lower image edge is marked ignore rather than called a negative. Predictions
  match at one-to-one IoU ≥ .50, highest confidence first; an unmatched prediction
  in an ignore region is excluded only when at least half of its own box is inside
  the region and it is not a duplicate of a scored target. Neither model had an
  ignored prediction on the measured clip. No fully negative frame is in this
  replay; there is no estimate of background-only false-alarm rate here.
- Exact archived and candidate ONNX hashes and thresholds are those of the initial
  comparison: archive class 3 at .25, candidate class 8 at .35, NMS .45. The
  archived detector retains its original two-box cap; these frames have at most
  two scored instances. Different score scales are not a calibration comparison.

| Fixed stratum | Frames | Labeled instances | Archived TP / FP / FN | Candidate TP / FP / FN |
|---|---:|---:|---:|---:|
| Near pair | 3 | 6 | 3 / 0 / 3 | 6 / 0 / 0 |
| Distant single | 3 | 3 | 0 / 0 / 3 | 3 / 0 / 0 |
| Total | 6 | 9 | 3 / 0 / 6 | 9 / 0 / 0 |

These are repeated frame-instance counts, not nine different machines. In
particular the archive did detect the foreground machine in the near view; its
near misses were on the second machine, and it missed all three far-view frames.
The initial video still has one candidate false positive and is not pooled into a
general or field-performance headline.

## Reproduce on CPU

Download the original video from the cited source and check SHA-256
`f5934dae66644f2e563598b6f9fc55126cbd7acc301163d1ab1a9fe170036c26`.
Use the existing ONNX setup and provenance from the initial comparison, and run
from the repository root:

```bash
python -m src.score_excavator_kanagawa \
  --archive models/best.onnx --candidate /path/to/candidate.onnx \
  --video /path/to/kanagawa.webm
```

The output includes source, label and model hashes, counts by viewpoint, and
predictions by frame. This is CPU-only measured on x86; no Raspberry Pi,
segmentation, zone shape, risk distance, or safety readiness is established.
