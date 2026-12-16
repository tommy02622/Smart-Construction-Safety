# Assemble an opening-only training experiment

The portable project's archived target is class **15** (`opening_hole`).
A **separate detector trained on a one-class pack** would instead use class
**0**. Do not overwrite the old multiclass model or reuse its class IDs
without an explicit mapping.

1. Only include photos/video frames permitted for this training use, with
   source and credit kept in the private manifest. A listing, preview,
   claimed platform mAP or broad license label is not a substitute for
   checking the actual image source, attribution and export.
2. Mark every visible exposed floor void that fits the target. A working
   cover, closed hatch, ground-level obstacle, view from below or ordinary
   window is not a class-15 opening. Unclear/truncated target boundaries are
   not negative labels; omit the image or reserve it for a separate
   presence-only review.
3. Split by actual site and original recording, not by frame, camera angle,
   saved filename or provider-supplied random split. Record site and asset
   pseudonyms with stable values across even re-encoded or cropped copies.
   Keep the existing NIOSH and Washington photo replay sets untouched.
4. Run the audit. It verifies file hashes, minimum per-split balance, source
   grouping and a conservative grayscale near-duplicate check across
   splits. That heuristic cannot identify all crops or angle changes.
   Inspect source provenance and a contact sheet as well.

Example entry, with illustrative fields (not a real annotation):

```json
{
  "id": "camera-a-0100",
  "file": "session-a/frame-0100.png",
  "site": "site-a",
  "asset": "original-camera-a-recording",
  "split": "train",
  "sha256": "<64 lowercase hex characters>",
  "license": "owner-authorized",
  "credit": "Authorized source/photographer",
  "rights_basis": "Recorded approval to train on this asset",
  "training_use_confirmed": true,
  "fully_reviewed": true,
  "boxes": [[0.25, 0.12, 0.75, 0.62]]
}
```

Put entries under `{"schema_version":1,"images":[...]}`. Public sources
also need an HTTPS `source_url`, an approved rights basis and credit.
Use an empty `boxes` list only after reviewing for negatives. Each split
must have a positive and a negative, and the training split needs at least
two sites with **positively annotated openings**, not merely two site names. These are leakage/balance checks, **not a sufficiency standard**.

```sh
python -m src.prepare_opening_training --manifest reviewed.json --images local-media
# Before all splits are available, audit reviewed media and list missing sites:
python -m src.prepare_opening_training --manifest reviewed.json --images local-media --intake-only
# Optional copy to a new private directory to start an isolated experiment:
python -m src.prepare_opening_training --manifest reviewed.json --images local-media --output ./private-yolo-pack
```

An intake with `ready_for_pack: false` is not a training dataset. Intake
retains the same rights, hash, duplicate and existing-benchmark checks and
cannot write a pack. For example, backgrounds from another site do not make
up for having only one site with a visible opening.

The pack contains YOLO box labels, images, a dataset YAML and an aggregate
audit. It contains no source URLs or rights details; keep the original
manifest privately next to it. Do not publish the pack without separate
permission. `--synthetic-smoke` accepts only locally generated originals
and marks the audit as synthetic; it has no bearing on real detection.
Existing replay assets are blocked by source SHA-256 and a visual check
(described below). Exclude the entire replay site manually even when a
substantial crop or alternate view has a different fingerprint.

## Real intake snapshot (2026-12-16)

The private intake originally had eight rows, but the Washington FACE
71-274-2026 JPEG candidate and the frozen PNG called `same-site-oblique`
were two encodings of the same 2217×1663 photo. Their exact file hashes differ,
but their difference hashes match, they show the same viewpoint, and both
come from the same agency case. Remove this entire site from training intake,
not just the detected derivative.

The corrected intake has seven reviewed images. It has one training site
with a positive, no positive validation site, and one conservatively grouped
external test source with a positive. Strict export rejects the intake. At a
minimum another independent training positive site and an independent
validation positive site must be added; meeting the minimum would still not
demonstrate sufficient training data. No model was trained on this intake.

The external source is [Wu et al., ARGus / RCASR gold photographs (CC BY
4.0)](https://github.com/Trilives/argus/tree/1f2e39583ea02384f2f520870058368e17fc436b/data/gold_images).
The public inspection **rule status is not an object bounding box**. Two files
were hash-verified and reviewed manually: `img_0147` (one visible exposed
floor void) and `img_0002` (covered opening, negative for class 15). Archive
replay at confidence 0.25 / IoU 0.50 missed the single opening and made one
false detection on the negative photo. This is a two-photo baseline, not
a site-level accuracy estimate or evidence of training-data independence.

The publisher does not release site keys. Treat the entire ARGus collection
as a single external holdout group, not as separate sites inferred from
filenames. Never use it for training or validation if testing on it here.
The two reviewed exact hashes are locked to the test group. Do not evade
that rule with other frames, JPEG re-encoding, alternate views, or repacks.
No third-party photos, training weights, or personal information are shipped.

### Protect the frozen replay from resized copies

The packer also checks a 64-bit grayscale difference hash against the seven
existing replay assets and the two reserved ARGus originals. The fingerprints
were computed from the SHA-256–verified inputs, not supplied by the incoming
manifest. A distance of at most three bits aborts real intake, including an
intake-only audit, regardless of how the reviewer renamed or grouped the
candidate file. The two exact ARGus originals may enter only their reserved
test group; altered lookalikes are excluded from all splits. No source images
are bundled with the fingerprint blocklist.

This conservative screening catches common recompression and resize operations
but does not prove scene independence. It may flag visually similar unrelated
images and can miss crops, flips, and other substantial changes. Keep
source-asset and site grouping, and compare sources manually before training.
