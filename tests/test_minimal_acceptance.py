"""Necessary acceptance regression for the V3.0 formal closeout build."""
import unittest
import json
import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from scripts.validate_formal_run import (
    _check_execution_accounting, _check_peak_coverage, _check_rhythm_review,
    validate_formal_run,
)
from scripts import pipeline_runner as pipeline


def run_checks(function, *frames):
    results = {}
    def check(name, passed, **details):
        results[name] = {"pass": bool(passed), **details}
    function(*frames, check)
    return results


def reviewed_window(*, agreement="Uncertain", scores=(.75, .20, .05), final="Sinus"):
    return pd.DataFrame([{
        "review_source": "minute_then_triage5", "review_rhythm": final,
        "review_minute_agreement": agreement, "review_triage_sensitivity": "Sinus",
        "review_valid_minutes": 15, "review_sinus_score": scores[0],
        "review_af_score": scores[1], "review_mixed_score": scores[2],
        "review_5min_start_sec": np.nan, "review_5min_end_sec": np.nan,
        "start_time": 0, "end_time": 900, "layer3_eligible": True,
        "rhythm_type": "Uncertain", "entropy_eligible": False,
        "sinus_entropy_usable": False,
    }])


def covered_window(**overrides):
    return pd.DataFrame([{
        "start_time": 0, "end_time": 900, "analysis_track": "sinus_primary_v2",
        "entropy_eligible": True, "sinus_entropy_usable": True, "selected_lead": "II",
        "peak_coverage_status": "ok", "peak_gap_head_s": .8,
        "peak_gap_tail_s": .4, "peak_gap_internal_s": .9, "peak_gap_max_s": .9,
        "peak_coverage_pass": True, "peak_coverage_reason": "", **overrides,
    }])


class MinimalAcceptanceTests(unittest.TestCase):
    def _validate_empty_output_batch(self, extraction, expected_status):
        """Run the real pipeline/exports/validator with only extraction substituted."""
        loader = Mock()
        loader.load_single_sample.return_value = {
            "hea_info": {"sampling_rate": 200., "duration_seconds": 900.,
                         "datetime": datetime(2020, 1, 1), "n_leads": 1, "lead_names": ["II"]},
            "lead_data": {"II": []}, "patient_uid": "example", "group_code": 0,
        }
        with tempfile.TemporaryDirectory() as tmp:
            batch = Path(tmp) / "batch"
            batch.mkdir()
            (batch / "selected_ecg_ids.json").write_text(json.dumps(["test"]))
            with patch.object(pipeline, "_extract_rr_with_lead_policy", return_value=extraction):
                result = pipeline.run_layer07(loader, ["test"], str(batch / "stage1_layer07"))
            (batch / "entropy_extraction_summary.json").write_text(json.dumps(result, default=str))
            status = pd.read_csv(batch / "stage1_layer07/logs/record_processing_status.csv")
            self.assertEqual(status["status"].tolist(), [expected_status])
            self.assertEqual(result["n_windows"], 0)
            self.assertEqual(result["n_nominal_windows"], 1)
            report = validate_formal_run(batch)
            self.assertEqual(report["status"], "pass", report["checks"])
            self.assertEqual(report["counts"]["window_feature_rows"], 0)
            self.assertEqual(report["counts"]["window_rr_records"], 0)

    def test_full_pipeline_accepts_legitimate_no_entropy_windows(self):
        rr = np.full(1125, .8)
        peaks = np.arange(1126, dtype=np.int64) * 160
        intervals = {"rr_raw": rr, "rr_ts_raw": peaks[1:] / 200.,
                     "rr": rr, "rr_ts": peaks[1:] / 200., "r_peaks": peaks}
        attempt = {"attempt_order": 1, "lead": "II", "selected": True,
                   "status": "valid", "n_rr": len(rr), "n_r_peaks": len(peaks)}
        self._validate_empty_output_batch(("II", intervals, [attempt]),
                                          "no_entropy_eligible_windows")

    def test_full_pipeline_accepts_accounted_insufficient_rr_exclusion(self):
        attempt = {"attempt_order": 1, "lead": "II", "selected": False,
                   "status": "insufficient_rr", "n_rr": 0, "n_r_peaks": 0}
        self._validate_empty_output_batch((None, None, [attempt]), "rr_extraction_failed")

    def test_review_final_label_mutation_is_rejected(self):
        frame = reviewed_window()
        checks = run_checks(_check_rhythm_review, frame)
        self.assertTrue(all(c["pass"] for c in checks.values()), checks)
        frame.loc[0, "review_rhythm"] = "AFib"
        checks = run_checks(_check_rhythm_review, frame)
        # The old structural checks still pass; the new semantic check must fail.
        self.assertTrue(checks["window_review_calls_accounted"]["pass"])
        self.assertFalse(checks["window_review_final_decisions_reproducible"]["pass"])

    def test_review_minute_decision_has_priority_over_whole_support(self):
        frame = reviewed_window(agreement="Sinus", scores=(.1, .85, .05))
        self.assertTrue(run_checks(_check_rhythm_review, frame)
                        ["window_review_final_decisions_reproducible"]["pass"])
        frame.loc[0, "review_rhythm"] = "AFib"
        self.assertFalse(run_checks(_check_rhythm_review, frame)
                         ["window_review_final_decisions_reproducible"]["pass"])

    def test_review_frozen_cutoff_is_inclusive(self):
        for top, final in ((.679999, "Uncertain"), (.68, "Sinus"), (.680001, "Sinus")):
            with self.subTest(top=top):
                frame = reviewed_window(scores=(top, .2, .8 - top), final=final)
                self.assertTrue(run_checks(_check_rhythm_review, frame)
                                ["window_review_final_decisions_reproducible"]["pass"])

    def test_coverage_decision_and_gate_boundary(self):
        for gap, passed in ((29.995, True), (30., False), (30.005, False)):
            with self.subTest(gap=gap):
                frame = covered_window(
                    peak_gap_tail_s=gap, peak_gap_max_s=gap, peak_coverage_pass=passed,
                    peak_coverage_reason="" if passed else "peak_coverage_gap_ge_30s",
                    entropy_eligible=passed, sinus_entropy_usable=passed,
                )
                checks = run_checks(_check_peak_coverage, frame)
                self.assertTrue(all(c["pass"] for c in checks.values()), checks)
                if not passed:
                    frame.loc[0, "entropy_eligible"] = True
                    self.assertFalse(run_checks(_check_peak_coverage, frame)
                                     ["coverage_failures_excluded_from_sinus_entropy"]["pass"])

    def test_no_peaks_and_unavailable_measurements_are_distinct(self):
        empty = covered_window(
            peak_coverage_status="no_peaks", peak_gap_head_s=900., peak_gap_tail_s=900.,
            peak_gap_internal_s=np.nan, peak_gap_max_s=900., peak_coverage_pass=False,
            peak_coverage_reason="no_detected_peaks", entropy_eligible=False,
            sinus_entropy_usable=False,
        )
        absent = covered_window(
            peak_coverage_status="not_evaluated", peak_gap_head_s=np.nan, peak_gap_tail_s=np.nan,
            peak_gap_internal_s=np.nan, peak_gap_max_s=np.nan, peak_coverage_pass=False,
            peak_coverage_reason="rr_extraction_failed", entropy_eligible=False,
            sinus_entropy_usable=False, selected_lead=None,
        )
        for frame in (empty, absent):
            checks = run_checks(_check_peak_coverage, frame)
            self.assertTrue(all(c["pass"] for c in checks.values()), checks)
        absent.loc[0, "peak_coverage_pass"] = True
        self.assertFalse(run_checks(_check_peak_coverage, absent)
                         ["peak_coverage_decisions_consistent"]["pass"])

    def test_coverage_does_not_change_af_exploratory_admission(self):
        frame = covered_window(
            analysis_track="af_like_exploratory_v3", peak_gap_tail_s=31., peak_gap_max_s=31.,
            peak_coverage_pass=False, peak_coverage_reason="peak_coverage_gap_ge_30s",
            sinus_entropy_usable=False,
        )
        checks = run_checks(_check_peak_coverage, frame)
        self.assertTrue(all(c["pass"] for c in checks.values()), checks)

    def test_coverage_missing_or_inconsistent_measurements_fail(self):
        missing = covered_window().drop(columns="peak_gap_head_s")
        self.assertFalse(run_checks(_check_peak_coverage, missing)["peak_coverage_schema"]["pass"])
        for overrides in ({"peak_gap_max_s": .1}, {"peak_gap_head_s": -1},
                          {"peak_gap_max_s": np.nan}, {"peak_coverage_status": "unknown"}):
            with self.subTest(overrides=overrides):
                self.assertFalse(run_checks(_check_peak_coverage, covered_window(**overrides))
                                 ["peak_coverage_decisions_consistent"]["pass"])

    def test_window_error_is_not_hidden_by_success_or_research_exclusion(self):
        audit = pd.DataFrame([{"ecg_id": "A", "window_idx": 0, "reject_stage": ""}])
        for status_name in ("success", "no_entropy_eligible_windows"):
            status = pd.DataFrame([{"ecg_id": "A", "status": status_name,
                                    "n_nominal_windows": 1, "n_window_errors": 0}])
            checks = run_checks(_check_execution_accounting, status, audit, pd.DataFrame())
            self.assertTrue(all(c["pass"] for c in checks.values()), checks)
            status.loc[0, "n_window_errors"] = 1
            self.assertFalse(run_checks(_check_execution_accounting, status, audit, pd.DataFrame())
                             ["no_unresolved_window_or_extraction_errors"]["pass"])
            status.loc[0, "n_window_errors"] = 0
            corrupted = audit.assign(reject_stage="window_exception")
            self.assertFalse(run_checks(_check_execution_accounting, status, corrupted, pd.DataFrame())
                             ["no_unresolved_window_or_extraction_errors"]["pass"])

    def test_equal_global_totals_cannot_hide_missing_record_windows(self):
        status = pd.DataFrame([
            {"ecg_id": key, "status": "success", "n_nominal_windows": 1, "n_window_errors": 0}
            for key in ("A", "B")
        ])
        audit = pd.DataFrame([
            {"ecg_id": "A", "window_idx": idx, "reject_stage": ""} for idx in (0, 1)
        ])
        self.assertEqual(len(audit), status.n_nominal_windows.sum())
        checks = run_checks(_check_execution_accounting, status, audit, pd.DataFrame())
        self.assertFalse(checks["nominal_window_counts_match_each_record"]["pass"])

    def test_extraction_exception_and_duplicate_windows_are_rejected(self):
        status = pd.DataFrame([{"ecg_id": "A", "status": "rr_extraction_failed",
                                "n_nominal_windows": 1, "n_window_errors": 0}])
        audit = pd.DataFrame([{"ecg_id": "A", "window_idx": 0, "reject_stage": "layer2"}])
        qc = pd.DataFrame([{"ecg_id": "A", "status": "extraction_error"}])
        checks = run_checks(_check_execution_accounting, status, audit, qc)
        self.assertFalse(checks["no_unresolved_window_or_extraction_errors"]["pass"])
        duplicate = pd.concat([audit, audit], ignore_index=True)
        self.assertFalse(run_checks(_check_execution_accounting, status, duplicate, pd.DataFrame())
                         ["nominal_window_keys_unique"]["pass"])


if __name__ == "__main__":
    unittest.main()
