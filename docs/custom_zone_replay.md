# Replay a user-drawn zone without a desktop

`src/custom_zone.py` is the original interactive Windows demo. The opt-in
`src.replay_custom_zone` is a separate CPU replay for a local image/video and
one polygon, not a replacement for live monitoring or the archived detector.
It uses the [same pinned YOLOX ONNX](people_yolox_replay.md) as the optional
person counter, so its boxes are generic person detections, not worker roles.

1. Choose a fixed view and mark polygon vertices in order on the uncropped
   input. Convert pixel coordinates to x / width, y / height. Reconfigure if
   the viewpoint moves. Concave polygons are allowed; crossing edges,
   repeated or collinear vertices, and out-of-range coordinates are rejected.
2. Compute the file SHA-256 and create a JSON file. The digest binds the zone
   to that exact input. Example with a placeholder digest:

   ```json
   {"source_sha256":"<64 hex characters>","polygon_xy":[[0.2,0.4],[0.8,0.4],[0.9,0.9],[0.1,0.9]]}
   ```

3. Install `requirements-inference.txt`, verify the model via the linked
   instructions, then run:

   ```sh
   python -m src.replay_custom_zone --input clip.mp4 --zone zone.json \
     --model object_detection_yolox_2022nov.onnx --frame 1 > zone.jsonl
   ```

   Without `--frame`, the command emits one row per decoded frame up to
   `--max-frames` (default 300). No GUI is needed. Each row carries input,
   model and zone SHA-256 values. A mismatched or changed source rejects the
   entire trace. This binding is for offline, fixed-view replay, not a stream.

The box bottom midpoint is only a screen-space proxy for feet. An exact
polygon boundary counts as inside. A detection whose sides or bottom come
within 2% of the relevant image dimension is conservatively reported as
`unknown`. That development margin accounts for boxes that stop just short
of a visibly clipped image edge, not internal occlusion; a desk, barrier or
another person can still invalidate this proxy. Per-box results distinguish
inside, outside and unknown. `inside_detected` takes precedence so an
unknown person never masks a known estimate; inspect the unknown count too.
`no_detection` and `outside_only_observed` do not mean the area is clear.
This replay does not measure physical distance, verify fixed camera pose,
assign identities, count entry events, or decide whether a site is safe.

Development smoke on x86 CPU: GMDCSA24 subject 1 Fall-05 frame 1 (staged;
before the fall) yields one inside and one outside when the same person is
tested with two different polygons. Pexels 8964295 frame 1 gives two
indeterminate positions (feet cropped). Pexels 9554338 frame 1 gives no
detected people. These are end-to-end sanity checks, not accuracy
estimates, site validation, or Raspberry Pi benchmarks. Automated tests
cover geometry, edge truncation, no detections, and source mismatch.
