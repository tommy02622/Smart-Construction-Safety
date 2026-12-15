# Optional generic person-count replay (CPU)

This is a comparison, not a replacement for the archived detector. It runs the
official [OpenCV Zoo YOLOX ONNX](https://github.com/opencv/opencv_zoo/tree/a74cdfad334b102cbd8daed769fbe1d4cb1c327a/models/object_detection_yolox)
on only the 1-indexed frames named by a count manifest. The OpenCV Zoo directory
is Apache-2.0; see its [license](https://github.com/opencv/opencv_zoo/blob/a74cdfad334b102cbd8daed769fbe1d4cb1c327a/models/object_detection_yolox/LICENSE).
The model itself is not in this repository. The replay follows the upstream
demo's RGB/640 letterbox and fixed score/NMS cutoffs of 0.5/0.5. It emits generic
COCO person boxes, not worker or signal roles, unique tracks or decisions about
whether an area is safe.

From the repository root in the CPU inference environment:

```sh
python -m pip install -r requirements-inference.txt
curl -fL -o yolox.onnx 'https://media.githubusercontent.com/media/opencv/opencv_zoo/a74cdfad334b102cbd8daed769fbe1d4cb1c327a/models/object_detection_yolox/object_detection_yolox_2022nov.onnx'
printf '%s  %s\n' c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063 yolox.onnx | sha256sum -c -
python -m src.replay_yolox_people --input 8964295.mp4 --manifest docs/people-count/8964295.expected.json --model yolox.onnx > yolox.trace.jsonl
python -m src.evaluate_people_counts --manifest docs/people-count/8964295.expected.json --trace yolox.trace.jsonl --detector yolox-person
```

Get original test videos from their linked Pexels pages. Only SHA-bound count
manifests are included; changes to the downloaded media require a new verified
manifest, not a hash edit to pass a failing check. The model hash is checked
before OpenCV loads it. The report rejects a trace from a different model or
video, duplicate frames and missing annotated frames.

| Source | Fixed sample | Archived model: exact count | YOLOX: exact count |
|---|---|---:|---:|
| [Mikael Blomkvist, 8964295](https://www.pexels.com/video/8964295/) | 1, 31, 61, 91: two people each | 0/4 | 4/4 |
| [Ron Lach, 8829702](https://www.pexels.com/video/8829702/) | 61, 91: one person each | 0/2 | 1/2 |
| [Daniel Moore, 9554338](https://www.pexels.com/video/an-aerial-view-of-a-house-under-construction-9554338/) | 1, 31, 61, 91: no visible person | 4/4 | 4/4 |
| Total | Ten sampled frames, three scenes | 4/10, MAE 1.00 | 9/10, MAE 0.10 |

The remaining miss is frame 61 of 8829702, where the person is partially hidden
by framing. The no-person check is one distant aerial scene, not a broad
false-positive study. Adjacent samples are not independent scenes. Training
overlap with archived weights is unknown. The table is a desktop CPU replay;
it says nothing about physical Raspberry Pi performance, openings, falls, or
field safety. Do not interpret zero detections as proof that no one is there.
