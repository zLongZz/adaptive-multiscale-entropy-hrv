import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from modules.layer5_rhythm_detection.window_review import REVIEW_COLUMNS
from scripts import pipeline_runner as pipeline
from scripts.validate_formal_run import _check_rhythm_review


class ReviewIntegrationTests(unittest.TestCase):
    def test_review_calls_preserve_formal_window_labels_and_eligibility(self):
        calls = pd.DataFrame([{
            "review_rhythm": "Sinus", "review_minute_agreement": "Uncertain",
            "review_triage_sensitivity": "Sinus", "review_valid_minutes": 15,
            "review_sinus_score": .75, "review_af_score": .20, "review_mixed_score": .05,
            "review_5min_start_sec": 510., "review_5min_end_sec": 810.,
        }])
        baseline = ["AFib", "Uncertain", None, "Sinus"]
        rows = [dict(layer3_eligible=label is not None, rhythm_type=label,
                     start_time=450 * i, end_time=450 * i + 900,
                     entropy_eligible=label in ("Sinus", "AFib"), sinus_entropy_usable=label == "Sinus")
                for i, label in enumerate(baseline)]
        with patch.object(pipeline, "score_uncertain_windows", return_value=calls) as score:
            pipeline._attach_window_review(rows, [.801], [.801], supported_profile=True)
        xt, time, starts = score.call_args.args
        self.assertEqual(xt.dtype, np.float32)
        self.assertEqual(time.dtype, np.float32)
        np.testing.assert_equal(starts, [450.])
        frame = pd.DataFrame(rows)
        self.assertEqual(frame.rhythm_type.to_list(), baseline)
        self.assertFalse(frame.loc[1, "entropy_eligible"])
        self.assertFalse(frame.loc[1, "sinus_entropy_usable"])
        self.assertEqual(frame.loc[1, "review_rhythm"], "Sinus")
        self.assertEqual(frame.loc[2, "review_source"], "not_classifiable")
        self.assertTrue(pd.isna(frame.loc[2, "review_rhythm"]))
        checks = {}
        def check(name, passed, **details):
            checks[name] = passed
        _check_rhythm_review(frame, check)
        self.assertTrue(all(checks.values()), checks)
        frame.loc[1, "sinus_entropy_usable"] = True
        frame.loc[1, "review_5min_start_sec"] = 0.
        _check_rhythm_review(frame, check)
        self.assertFalse(checks["gray_review_excluded_from_entropy"])
        self.assertFalse(checks["review_five_minute_bounds"])

    def test_unsupported_window_configuration_does_not_call_the_model(self):
        row = dict(layer3_eligible=True, rhythm_type="Uncertain", start_time=0)
        with patch.object(pipeline, "score_uncertain_windows") as score:
            pipeline._attach_window_review([row], [], [], supported_profile=False)
        score.assert_not_called()
        self.assertEqual(row["review_source"], "unsupported_profile")
        self.assertEqual(row["review_rhythm"], "Uncertain")

    def test_rhythm_only_exports_rhythm_features_without_claiming_entropy(self):
        rr = .8 + .015 * np.sin(np.arange(1200) / 8)
        intervals = {"r_peaks": np.rint(rr.cumsum() * 200).astype(int), "rr_raw": rr, "rr_ts_raw": rr.cumsum(), "rr": rr, "rr_ts": rr.cumsum()}
        loader = Mock()
        loader.load_single_sample.return_value = {
            "hea_info": {"sampling_rate": 200., "duration_seconds": 900.,
                         "datetime": datetime(2020, 1, 1), "n_leads": 1, "lead_names": ["II"]},
            "lead_data": {"II": []}, "patient_uid": "example", "group_code": 0,
        }
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            pipeline, "_extract_rr_with_lead_policy", return_value=("II", intervals, [])
        ):
            result = pipeline.run_layer07(loader, ["test"], str(Path(tmp) / "fresh"), feature_mode="rhythm_only",
                                          export_window_rr=False, export_record_rr_cache=False)
            audit = pd.read_csv(result["window_audit_csv"])
            features = pd.read_csv(result["window_csv"])
            elig = pd.read_csv(result["record_eligibility_csv"])
            status = pd.read_csv(Path(tmp) / "fresh" / "logs" / "record_processing_status.csv")
        self.assertEqual(result["n_success"], 1)
        self.assertEqual(result["n_windows"], 0)
        self.assertEqual(result["n_windows_this_run"], 0)
        self.assertTrue(elig.n_entropy_eligible_windows.eq(0).all())
        self.assertTrue(status.n_entropy_eligible_windows.eq(0).all())
        self.assertEqual(features.rhythm_type.tolist(), ["Sinus"])
        self.assertTrue(features.MSE_long.isna().all())
        for frame in (audit, features):
            self.assertFalse(frame.entropy_eligible.any())
            self.assertFalse(frame.sinus_entropy_usable.any())
        self.assertTrue(set(REVIEW_COLUMNS).issubset(audit))
