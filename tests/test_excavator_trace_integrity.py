import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from src.evaluate_excavator_recovery import (
    ARCHIVE_SHA256, LABEL_SCHEMA, TRACE_SCHEMA, evaluate, validated_traces,
)
from src.excavator_recovery import fingerprint


class TraceIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.labels = {"schema": LABEL_SCHEMA, "positive": {"sha256": "1" * 64, "frames": {"1": [1, 1, 9, 9]}},
                       "negative": {"sha256": "2" * 64, "frames": {"1": None}}}
        self.docs = {}
        for name in ("positive", "negative"):
            self.docs[name] = {"schema": TRACE_SCHEMA, "source_sha256": self.labels[name]["sha256"],
                               "model_sha256": ARCHIVE_SHA256,
                               "trace": {"fixed_025": [{"frame": 1, "observed": name == "positive",
                                                        "box_model_px": self.labels[name]["frames"]["1"]}]}}

    def test_trace_binds_exact_file_hash(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "input.webm"
            path.write_bytes(b"fake test video bytes")
            self.assertEqual(fingerprint(path), hashlib.sha256(b"fake test video bytes").hexdigest())

    def test_correct_trace_reaches_evaluation(self):
        traces = validated_traces(self.docs, self.labels)
        result = evaluate(traces, {k: self.labels[k] for k in traces})["fixed_025"]
        self.assertEqual((result["tp"], result["tn"], result["precision"], result["recall"]), (1, 1, 1, 1))

    def test_swapped_and_duplicate_video_fail(self):
        for positive in (self.docs["negative"], {**self.docs["positive"], "source_sha256": "3" * 64}):
            with self.assertRaisesRegex(ValueError, "positive: video checksum"):
                validated_traces({**self.docs, "positive": positive}, self.labels)
        bad = copy.deepcopy(self.labels)
        bad["negative"]["sha256"] = self.labels["positive"]["sha256"]
        with self.assertRaisesRegex(ValueError, "same video"):
            validated_traces(self.docs, bad)

    def test_legacy_and_model_mismatch_fail(self):
        for field, value, error in [("schema", None, "regenerate"), ("model_sha256", "4" * 64, "expected archived ONNX")]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, error):
                validated_traces({**self.docs, "positive": {**self.docs["positive"], field: value}}, self.labels)

    def test_cli_does_not_emit_metrics_for_wrong_clip(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / "labels.json").write_text(json.dumps(self.labels))
            (root / "trace.json").write_text(json.dumps(self.docs["negative"]))
            proc = subprocess.run([sys.executable, "-m", "src.evaluate_excavator_recovery",
                                   "--labels", str(root / "labels.json"),
                                   "--positive", str(root / "trace.json"),
                                   "--negative", str(root / "trace.json")],
                                  capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(proc.stdout, "")
        self.assertIn("positive: video checksum differs", proc.stderr)
