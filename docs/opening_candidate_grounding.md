# Class-15 opening: additional field-photo holdout and model trial

This is a **negative experimental result**. The original on-device detector,
thresholds, and runtime are unchanged. No model here is validated for a safety
decision.

## Fixed inputs

- Use the [original NIOSH/ FACE pilot](opening_pilot.md). Its annotated opening
  and two controls contribute to the comparison. The plywood image remains
  presence-only.
- Additional source: **Washington State Department of Labor & Industries,
  Washington FACE**, report 71-274-2026. [CDC copy of the public
  report](https://stacks.cdc.gov/view/cdc/259960/cdc_259960_DS1.pdf);
  [source content/credit policy](https://lni.wa.gov/agency/privacy-security-statement/#information-considered-public-information).
  The photos themselves are not in the repository. Reproduce the extraction:

```sh
mkdir -p wa-photos
curl -fL 'https://stacks.cdc.gov/view/cdc/259960/cdc_259960_DS1.pdf' -o wa-photos/source.pdf
printf '%s  %s\n' 88aa885a1a21b73b70e625f77e83ed9c5d581f3cb27184b996c20310a6c0ad38 wa-photos/source.pdf | sha256sum -c -
pdfimages -png wa-photos/source.pdf wa-photos/259960
```

Freeze one positive box for the visible stairwell opening (PDF page 2,
extracted index 007); the ground-floor view (page 14/index 063) is a negative
for a visible floor opening, not for ceiling or overhead hazards. The oblique
view (page 11/index 048) is presence-only because its edges are partly
occluded. These three Washington images are from the **same site**, not three
independent scenes. The photos were not used to fine-tune this candidate.

## Candidate and measurements

Use [IDEA-Research Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71)
(Apache-2.0), frozen CPU inference, no pickle, no hosted inference. The prompt
was fixed before comparing: `uncovered hole in the floor.`; box threshold
0.40, text threshold 0.30. All returned detections were treated conservatively
as target proposals; decoded text is retained, not post-filtered after seeing
results. Both models use the same truth and IoU ≥ 0.50. Confidence scores
between these models are not calibrated to one another.

| Scored images | Annotated openings | Archived: TP / FP / FN | Grounding DINO: TP / FP / FN |
|---|---:|---:|---:|
| Original pilot (3; excludes presence-only) | 1 | 0 / 0 / 1 | 0 / 2 / 1 |
| WA holdout (2; excludes presence-only) | 1 | 0 / 0 / 1 | 0 / 3 / 1 |
| Total (5 scored; 2 more presence-only) | 2 | 0 / 0 / 2 | 0 / 5 / 2 |

In the Washington close-up, the proposal labeled `uncovered hole` pointed to
a small patch to the right, not the stairwell; the other proposal enclosed
almost the entire image. The negative ground-level view produced a `floor`
proposal that was also wrong for class 15. The candidate is not recommended
as a replacement. Both models missed both scored openings. Do not tune on
these views and then call them held-out; mark any such use explicitly.

## Reproduce

Use the existing CPU inference environment for the archived replay and
scoring. Use a separate Python 3.12 environment for the candidate (tested
with PyTorch 2.7.1+cpu, torchvision 0.22.1+cpu, Transformers 4.52.4,
Pillow 11.2.1, NumPy 2.2.6 and safetensors 0.5.3). Install matching CPU wheels
from the official PyTorch index. Download only the listed files from the pinned
model revision, not the pickle checkpoint:

```sh
mkdir -p grounding-checkpoint
base='https://huggingface.co/IDEA-Research/grounding-dino-tiny/resolve/a2bb814dd30d776dcf7e30523b00659f4f141c71'
for file in config.json preprocessor_config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt model.safetensors; do
  curl -fL "$base/$file" -o "grounding-checkpoint/$file" || exit 1
done
python -m src.replay_structural_images --manifest docs/opening_wa_holdout_manifest.json --images wa-photos
# Substitute the Python executable in the separate candidate environment:
candidate-python scripts/replay_opening_candidate.py grounding-checkpoint docs/opening_wa_holdout_manifest.json wa-photos > wa.trace.json
python -m scripts.score_opening_candidate --manifest docs/opening_wa_holdout_manifest.json --images wa-photos --trace wa.trace.json
```

The candidate verifies weight and photo SHA-256 before inference and loads
local safetensors with remote code disabled. Scoring refuses a trace from
another image set or model. This study evaluates offline photos on desktop
CPU only, not on a Raspberry Pi. Keep additional site-level validation separate
from model selection and use distinct, rights-verified training scenes.
