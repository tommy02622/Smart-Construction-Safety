import unittest
import numpy as np

from src.excavator_policy import Recovery, fixed
from src.excavator_recovery import summarize
from src.evaluate_excavator_recovery import score_frames


def candidate(score, x=0):
    return np.array([x, 0, x + 30, 30], dtype=float), score, None


def advance(policy, candidates, valid=True):
    selected, reason = policy.choose(candidates)
    if selected is not None:
        policy.observe(reason, selected[0], valid)
    return reason


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.p = Recovery(30)

    def test_no_weak_start_or_restart(self):
        self.assertEqual(advance(self.p, [candidate(.12)]), "not_detected")
        self.assertEqual(advance(self.p, [candidate(.30)]), "strong")
        self.assertEqual(advance(self.p, [candidate(.12)]), "weak")
        self.assertEqual(advance(self.p, []), "not_detected")
        self.assertEqual(advance(self.p, [candidate(.12)]), "not_detected")

    def test_weak_never_keeps_track_forever(self):
        advance(self.p, [candidate(.30)])
        self.assertEqual([advance(self.p, [candidate(.12)]) for _ in range(7)],
                         ["weak"] * 6 + ["not_detected"])

    def test_motion_is_tied_to_last_strong_box(self):
        advance(self.p, [candidate(.30)])
        self.assertEqual(advance(self.p, [candidate(.12, 9)]), "weak")
        self.assertEqual(advance(self.p, [candidate(.12, 18)]), "weak_no_match")

    def test_ambiguity_or_bad_mask_clears_history(self):
        advance(self.p, [candidate(.30)], valid=False)
        self.assertEqual(advance(self.p, [candidate(.12)]), "not_detected")
        advance(self.p, [candidate(.30)])
        self.assertEqual(advance(self.p, [candidate(.3), candidate(.31, 50)]), "ambiguous")
        self.assertEqual(advance(self.p, [candidate(.12)]), "not_detected")

    def test_weak_competitor_does_not_hide_unique_strong_observation(self):
        self.assertEqual(advance(self.p, [candidate(.30), candidate(.12, 50)]), "strong")
        self.assertEqual(advance(self.p, [candidate(.12), candidate(.14, 50)]), "ambiguous")
        self.assertEqual(fixed([candidate(.30), candidate(.12, 50)], .10)[1], "ambiguous")

    def test_summary_does_not_count_unknown_as_observed(self):
        r = summarize([
            {"observed": False, "detail": "not_detected", "selected": None, "baseline_observed": True},
            {"observed": True, "detail": "observed", "selected": "weak", "baseline_observed": False},
        ], 30)
        self.assertEqual((r["observed"], r["longest_unknown_frames"]), (1, 1))
        self.assertEqual((r["recovered_vs_baseline"], r["lost_vs_baseline"]), (1, 1))
        self.assertEqual(r["unknown_by_reason"], {"not_detected": 1})

    def test_frame_labels_exclude_unlabeled_frames_and_penalize_wrong_location(self):
        rows = [{"frame": 1, "observed": True, "box_model_px": [1, 1, 9, 9]},
                {"frame": 2, "observed": True, "box_model_px": [1, 1, 9, 9]},
                {"frame": 3, "observed": False, "box_model_px": None}]
        self.assertEqual(score_frames(rows, {"1": [20, 20, 30, 30], "3": None}),
                         {"tp": 0, "fn": 1, "fp": 1, "tn": 1})
        with self.assertRaises(ValueError):
            score_frames(rows, {"4": None})


if __name__ == "__main__":
    unittest.main()
