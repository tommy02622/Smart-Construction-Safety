# Construction-PPE candidate training intake

This is an optional PPE-only development dataset, not an evaluation of the
archived model and not a substitute for opening, railing, harness or fall-event
training. Nothing here changes the default detector or validates a live site.

**Source:** [Ultralytics Construction-PPE, November 2026](https://docs.ultralytics.com/datasets/detect/construction-ppe), images and
labels CC BY 4.0 per publisher and included license. The
[official downloadable asset](https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip)
is asset ID 705336072, 647,666,037 bytes. The older archive at the same URL
had a different class map and must not be substituted. Pin the current
[publisher release digest](https://api.github.com/repos/ultralytics/assets/releases/tags/v0.0.0):
`e5817aa9c73f33e525d76ca6bc6af4e4eac9dcea9bcfef1cfd1a71c09fbc1232`.
Do not add the dataset or third-party weights to this repository.

```sh
python -m src.audit_construction_ppe /path/to/construction-ppe.zip
```

Confirmed on that archive: 800 training and 200 validation images
(14,863 annotations, 12 classes). All 1,000 image hashes and per-image box
counts matched the publisher manifest; all 707 declared dimensions matched.
All images had labels. The tool found zero identical byte pairs and zero
other train/validation file pairs within three bits under its visual hash.
This does not detect all copies or establish scene/recording independence.

| Class | Train boxes | Validation boxes | Small validation boxes |
| --- | ---: | ---: | ---: |
| helmet | 1,282 | 294 | 153 |
| vest | 1,476 | 340 | 141 |
| no_helmet | 634 | 179 | 104 |
| no_vest | 437 | 130 | 50 |

Small means label area below 32×32 pixels after a 640-pixel longest-side
resize. It is not an observed error rate and does not prove camera distance.
The publisher describes a mixture of collected and generated images but the
bundled manifest has no per-image real/generated flag, site, or video group.
Use this as development data only. Before adopting a model, compare on
separate real footage with site-disjoint labels, including small/distant and
occluded cases, and report false detections and misses with denominators.
Do not use absence of a helmet/vest detection as proof of a violation.
