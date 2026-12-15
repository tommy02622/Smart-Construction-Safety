# Intel safety gear detector: small public-video pilot

The archived construction model's 18 labels do not include helmets or
vests. This is a separate **candidate screen**, not a before/after accuracy
comparison or wearable-equipment compliance check. We looked only for
visible hard-hat and high-visibility vest objects in single frames.

The [Intel FP32 Geti export](https://github.com/open-edge-platform/edge-ai-resources/blob/4f002b31fae3af7361b1f43c48c243bd8d513d9b/models/FP32/worker-safety-gear-detection.zip)
was tested with OpenVINO CPU, API version 2026.1.0, Model API 0.4.8,
NumPy 2.3.5 and OpenCV headless 4.13.0.92. The archive includes Apache-2.0
text; the separate Hugging Face integration card is MIT. Neither the
weights nor any image/video is distributed here. The archive SHA-256 is
`172bad9a53011a14eb559edec089272cd9536769ad5a0ba5c9ee10392347391f`.

- Input is RGB, as in the model archive's code example. Model API uses the
  embedded resizing and normalization. Cutoff 0.40 is from the
  [Intel integration example](https://huggingface.co/Intel/worker-safety-detection).
- [Frozen boxes](ppe_intel_pilot_manifest.json) use normalized xyxy on original
  video frames, one frame per clip. Source file digests are mandatory; use
  original variants whose hashes match. Matching is same-class, greedy in
  score order, IoU ≥ 0.50. No tuning on these frames.
- [Blomkvist 8964295](https://www.pexels.com/video/8964295/) and
  [Espinoza 2048246](https://www.pexels.com/video/construction-workers-doing-the-road-2048246/)
  provide positives. [Lach 8829702](https://www.pexels.com/video/8829702/)
  (visible worker without target gear) and
  [Moore 9554338](https://www.pexels.com/video/an-aerial-view-of-a-house-under-construction-9554338/)
  (no visible worker) are negative controls for these classes only.

| Class | True positives | False positives | Misses |
| --- | ---: | ---: | ---: |
| Hard hat | 0 | 0 | 5 |
| High-visibility vest | 0 | 0 | 1 |

All four scored frames returned zero boxes at this cutoff. Precision is
undefined, not 100%. The same wrapper did detect both objects on frames
135 and 220 of the
[Intel sample video](https://github.com/open-edge-platform/edge-ai-resources/blob/4f002b31fae3af7361b1f43c48c243bd8d513d9b/videos/Safety_Full_Hat_and_Vest.avi)
(SHA-256 `fb384e78e9e66223117cb8f38ab39f71636974baa53e84ba09f7d1002bdb0cfe`).
That is a pipeline check, not independent model evaluation. The candidate
was not adopted. The four clips do not measure field accuracy or establish
training disjointness. Missing a box never implies gear is missing or that a
site is safe.

After checking the archive hash, extract just the `model.xml` and
`model.bin` members under `deployment/Detection/model/` into an empty
local folder. There is no need to execute vendor scripts. In a separate
Python 3.12 CPU environment:

```sh
python -m pip install openvino==2026.1.0 openvino-model-api==0.4.8 numpy==2.3.5 opencv-python-headless==4.13.0.92
python scripts/score_intel_ppe_pilot.py --model-dir /local/intel-model --media-dir /local/video-files
```

Keep videos named by the IDs in the manifest plus `.mp4`. The evaluator
verifies the XML, BIN, manifest, and each video before scoring. It runs
only on local files and produces aggregate counts and per-frame predictions.
