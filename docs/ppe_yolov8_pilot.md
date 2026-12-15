# Helmet and vest: a second CPU candidate

This optional pilot scores **visible gear boxes**, not who is wearing gear
or whether a person is compliant. The historical construction ONNX does not
have helmet/vest classes, so the comparison is between two external models,
not to historical PPE performance.

Use Constructelligence's [pinned v0.3 ONNX export](https://huggingface.co/constructelligence/construction-site-safety-hazards/tree/aa75a5f5bf9d1caac57be2d574c7c87948fb6a1c).
The model card describes this as an evaluation model. Its weights are
AGPL-3.0; they are **not** redistributed here, integrated into the original
detector, or served over a network. This repository's replay reads the
user-supplied verified weight locally, without pickle. Respect the upstream
license before sharing a package or offering any service.

Input is a 640 RGB letterbox, candidate default confidence 0.35 and per-class
NMS 0.45; Intel uses the vendor example's 0.40. Neither was changed based
on these frames, and scores are not calibrated across models. Both are
scored at IoU 0.50. Original four clips reuse the [Intel pilot](ppe_intel_pilot.md).
An additional image was independently annotated before inference:
[Concrete for stair treads in an emergency egress stairwell](https://commons.wikimedia.org/wiki/File:Concrete_for_stair_treads_in_an_emergency_egress_stairwell_between_the_concourse_and_terminal._%28CM014B,_1-22-2018%29_%2826040996778%29.jpg)
by MTA Capital Construction Mega Projects, CC BY 2.0. No photo or video
is copied into this repository. Training overlap for either model is unknown.

| Frozen sample | Gear | Intel TP / FP / FN | YOLOv8 TP / FP / FN |
| --- | --- | ---: | ---: |
| Four video frames | Helmet | 0 / 0 / 5 | 2 / 1 / 3 |
| Four video frames | Vest | 0 / 0 / 1 | 1 / 0 / 0 |
| One separate photo | Helmet | 0 / 0 / 2 | 2 / 0 / 0 |
| One separate photo | Vest | 0 / 0 / 2 | 2 / 0 / 0 |

All three helmet misses came from the same distant, shaded video frame.
One candidate box overlapped a helmet but included enough of the head
that it failed the IoU rule; it counts as one false positive and one miss.
The test has only three positive scenes and the new photo contributes two
of the three vests. This favors further testing of the candidate; it does
not establish a model replacement, field safety, or Raspberry Pi performance.

Download only `buildvision-hazards-v0.3.onnx` from the pinned revision.
The file's SHA-256 is
`55f4dd2f53158eac4ff093d938b9fbda80c99454a03672145bbc36f539988249`.
Install the CPU inference requirements and Pillow 13.0.0 in Python 3.12.
Use IDs and source file hashes in the two manifests; name the MTA original
`mta-26040996778.jpg` and the original four videos by ID plus `.mp4`.

```sh
python -m src.score_ppe_yolov8_pilot --model /local/model.onnx --media-dir /local/four-videos --subset original
python -m src.score_ppe_yolov8_pilot --model /local/model.onnx --media-dir /local/mta-photo --subset additional
```
