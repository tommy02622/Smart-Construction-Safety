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
The two existing replay manifests are blocked by source SHA-256. This
does not rule out modified/recropped copies: exclude the sites manually
even when the exact hashes differ.

**Current status:** the two Roboflow class-15 leads were discoverable, but
full annotated exports were not obtained; no real training data or weights
are included. The pack builder was exercised on procedural files only.
This step prepares and tests the data pipeline, not a trained model or a
validated safety system.
