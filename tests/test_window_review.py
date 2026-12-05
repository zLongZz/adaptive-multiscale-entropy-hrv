import unittest

import numpy as np

from modules.layer5_rhythm_detection.window_review import (
    REVIEW_COLUMNS, _nominate_five_minutes, decide_review, score_uncertain_windows,
)


class ReviewDecisionTest(unittest.TestCase):
    def test_minute_agreement_veto_and_triage_boundaries(self):
        whole = np.array([[.50, .20, .30], [.10, .80, .10], [.10, .10, .80],
                          [.68, .20, .12], [.59, .26, .15], [.50, .30, .20]])
        sinus = np.zeros((6, 15))
        af = np.zeros((6, 15))
        sinus[0] = .7
        af[1, 1:] = .7
        sinus[2, :2] = .7
        af[2, 2:4] = .7
        sinus[5] = .7
        af[5, :2] = .5
        result = decide_review(whole, np.full(6, 15), sinus, af)
        self.assertEqual(result.review_minute_agreement.tolist(),
                         ["Sinus", "AFib", "MixedOrOther", "Uncertain", "Uncertain", "Uncertain"])
        self.assertEqual(result.review_rhythm.tolist(),
                         ["Sinus", "AFib", "MixedOrOther", "Sinus", "Uncertain", "Uncertain"])
        self.assertEqual(result.review_triage_sensitivity.iloc[4], "Sinus")

    def test_first_local_candidate_requires_consecutive_minutes(self):
        sinus = np.zeros((2, 15))
        sinus[0, 3:8] = .90
        sinus[0, 10:] = .99
        sinus[1, ::2] = .99
        result = _nominate_five_minutes(np.array([450., 0.]), sinus)
        self.assertEqual(result[0], 630.)
        self.assertTrue(np.isnan(result[1]))

    def test_insufficient_intervals_preserve_abstention(self):
        result = score_uncertain_windows(np.ones(15), np.arange(15.), [0.])
        self.assertEqual(tuple(result.columns), REVIEW_COLUMNS)
        self.assertEqual(result.review_rhythm.iloc[0], "Uncertain")
        self.assertTrue(np.isnan(result.review_af_score.iloc[0]))
        self.assertTrue(np.isnan(result.review_5min_start_sec.iloc[0]))
        with self.assertRaises(ValueError):
            score_uncertain_windows([1, 1], [1, 0], [0])

    def test_model_scoring_retains_batch_order_and_duplicated_starts(self):
        rng = np.random.default_rng(123)
        rr = rng.uniform(.5, 1.1, 2400).astype(np.float32)
        ts = np.cumsum(rr, dtype=np.float64).astype(np.float32)
        batch = score_uncertain_windows(rr, ts, [450., 0., 450.])
        self.assertEqual(tuple(batch.columns), REVIEW_COLUMNS)
        self.assertTrue(batch.iloc[0].equals(batch.iloc[2]))
        scores = batch[["review_sinus_score", "review_af_score", "review_mixed_score"]]
        np.testing.assert_allclose(scores.sum(axis=1), 1)
        self.assertTrue(batch.review_valid_minutes.eq(15).all())


if __name__ == "__main__":
    unittest.main()
