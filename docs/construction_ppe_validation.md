# Fixed 200-image PPE development baseline

Run from the repository root with the CPU inference dependencies and Pillow
13.0.0. Use the two pinned files described in [the dataset intake](construction_ppe_intake.md)
and [the independent small pilot](ppe_yolov8_pilot.md). No data or weights
are included in this repository.

```sh
python -m src.score_construction_ppe_val \
  --archive /local/construction-ppe.zip --model /local/buildvision-hazards-v0.3.onnx
```

The published validation split is **not** the final acceptance test. It mixes
unknown proportions of collected and generated images and does not expose
site identities. Training overlap with this external model is unverified.
The archive and model digests are both mandatory, and the runner checks image
hashes and label counts while evaluating. All 200 photos contribute, including
those without a helmet or a vest. Confidence is fixed at .35, per-class NMS
IoU at .45 and matching IoU at .50; these are the previously frozen pilot
settings, not tuned to this split. There is no comparison to the historical
ONNX, which does not output these PPE classes.

Matches are one-to-one within each class, in descending prediction confidence.
A missed box contributes to recall, and an unmatched prediction contributes to
the global per-class false-positive count. Small-object *recall* uses the
ground-truth area below 32×32 pixels at a 640-pixel longest side; it does not
assign size-specific precision to unmatched predictions. We do not interpret
a negative detection as an equipment violation.

| Class | TP / FP / FN | Precision | Recall | Small-box recall | Other-box recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Helmet | 179 / 27 / 115 | 86.9% | 60.9% | 38/153 (24.8%) | 141/141 (100%) |
| Vest | 191 / 4 / 149 | 97.9% | 56.2% | 12/141 (8.5%) | 179/199 (89.9%) |

The candidate missed most small PPE annotations at these fixed settings.
Because of the mixed source and unknown overlap, even the strong larger-box
results do not support deployment. Keep this as a development baseline for
a targeted fit and recheck any improvement on separately sourced fixed-camera
footage before adoption. No default weight or threshold changed.
