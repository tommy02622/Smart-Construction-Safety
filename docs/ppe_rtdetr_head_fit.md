# CPU PPE head-only fit

This is an isolated fitting experiment for helmet and vest, not a deployed
construction detector. It does not train opening, railing, harness or fall
classes. It writes only the eight fitted classification tensors in a local
safetensors file; that file is **not** a complete on-device model.

Use the [pinned Apache-2.0 RT-DETRv2 R18](https://huggingface.co/PekingU/rtdetr_v2_r18vd/tree/5650961749fa93567c0d46fc7f43ea4f9e914107)
`config.json` and `model.safetensors`, and the [pinned Construction-PPE ZIP](construction_ppe_intake.md).
The CLI verifies both model and dataset identities, does not download any
files itself, and uses a built-in Transformers implementation with
safetensors, not a pickle checkpoint.

In a dedicated Python 3.12 environment on Linux x86-64:

```sh
python -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu \
  'torch==2.9.1' 'torchvision==0.24.1'
python -m pip install --only-binary=:all: 'transformers==4.57.3' 'scipy==1.17.1' \
  'safetensors==0.7.0' 'pillow==13.0.0' 'numpy==2.5.4'
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m src.fit_ppe_rtdetr \
  --archive /local/construction-ppe.zip --model-dir /local/rtdetr \
  --output /local/new-ppe-head.safetensors
```

`--smoke` limits both sides to two images and is not a quality comparison.
The full experiment assigns classes 0/1 to helmet/vest, draws 160 images
from the train split in fixed seeded order without taking validation images,
and runs one AdamW update per image using four CPU threads. It freezes the
pretrained feature backbone and geometry weights; only the new classification
heads receive gradients. It scores the same 200 images with the initialized
and updated head at confidence .35 and matching IoU .50, without picking an
operating point from the validation split. Small-box support is label area
below 32×32 pixels at 640 longest side, as in the previous development benchmark.
The images are a mixed collected/generated development set, not a field holdout.

The initialized two-class head is random; comparison to it only checks that
the fitting path learns something useful. It is not the project's historical
model and is not a competitive baseline. The
[previous PPE development result](construction_ppe_validation.md) on the same
split is a better reference, but detector scores are not calibrated to one
another and the publisher split is not an independent field benchmark.

## Observed result: reject this head-only candidate

The 160 selected training images provided 268 helmet and 298 vest boxes.
All eight classification tensors changed. On the 200 development images:

| Model | Helmet TP / FP / FN | Helmet small TP / support | Vest TP / FP / FN | Vest small TP / support |
| --- | ---: | ---: | ---: | ---: |
| RT-DETRv2, random new head | 108 / 33,135 / 186 | 6 / 153 | 185 / 24,866 / 155 | 53 / 141 |
| RT-DETRv2, fitted head | 5 / 1,067 / 289 | 3 / 153 | 43 / 2,772 / 297 | 20 / 141 |
| Previous YOLOv8 candidate | 179 / 27 / 115 | 38 / 153 | 191 / 4 / 149 | 12 / 141 |

The fitted head reduced many spurious activations relative to its random
initialization, but recall also dropped and overall precision was only 0.47%
for helmet and 1.53% for vest. A higher count of small vests did not overcome
the overall error tradeoff. Do not export or adopt this head as an edge
deployment model. For a different experiment, fit a detector that can learn
PPE localization as well as class scores and keep field imagery separate.

## Joint classification and localization experiment

`--fit-boxes` selects 400 seeded train images (including the previous 160 as
a deterministic prefix), from the same split. With the same initialization and
input resolution it also updates the decoder and encoder bounding-box heads
at learning rate .0001; classification remains .001. The backbone is frozen.
The output contains partial fitted head weights, not a standalone model.
Both the fit mode and the count of bounding-box tensors actually updated are
recorded. The before/after scores use the same prior 200-image development
split and fixed cutoffs; two factors changed (sample count and trainable
layers), so this is not a controlled isolation of either factor.

The 400 selected images contained 664 helmet and 757 vest boxes. All eight
classification and all 24 bounding-box tensors changed. On the same 200
development images, the joint result was **helmet 7 TP / 175 FP / 287 FN**
(6/153 small) and **vest 88 TP / 714 FP / 252 FN** (28/141 small). Compared
with the 160-image head-only experiment, false positives dropped and more
gear objects matched, but overall precision was still 3.85% for helmet and
10.97% for vest. It substantially underperformed the older YOLOv8 candidate
on this split. This head was not adopted or exported; do not treat the
small-vest result as an improvement in isolation from the false positives.
