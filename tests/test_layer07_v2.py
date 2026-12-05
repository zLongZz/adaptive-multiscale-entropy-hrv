import os
import tempfile
import unittest
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from config.config_formal import FormalExperimentConfig
from modules.layer1_data_loader.ecg_reader import read_ecg_complete
from modules.layer1_data_loader.hea_parser import parse_hea_info
from modules.layer2_rr_extraction import AdvancedRRExtractor
from modules.layer3_segmentation import WindowSegmenter
from modules.layer5_rhythm_detection import RhythmProcessor, SinusConfidenceScorer
from modules.layer5_rhythm_detection.rhythm_classifier import RhythmClassifier
from modules.layer6_features.dfa_calculator import DFACalculator
from modules.layer6_features.feature_processor import FeatureProcessor
from modules.layer7_aggregation import (
    RecordRRExporter,
    RecordEligibilityEvaluator,
    SubjectAggregator,
    iter_record_rr,
)
from modules.layer7_aggregation.record_eligibility import ELIGIBILITY_POLICY_ID
from scripts.pipeline_runner import (
    _assess_layer6_input,
    _computation_status_fields,
    _duration_truncation_metadata,
    _csv_boolean_mask,
    _resolve_analysis_duration,
    _resolve_layer6_min_rr_required,
    _resolve_lead_min_distance,
)


class Layer07V2Tests(unittest.TestCase):
    def test_hea_parser_reads_time_duration_and_leads(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "record.hea"
            path.write_text(
                "rec 2 200 4000 09-Aug-2021 09:23:44\n"
                "rec.dat 16 200/mV 0 0 0 0 II\n"
                "rec.dat 16 200/mV 0 0 0 0 V5\n",
                encoding="utf-8",
            )
            info = parse_hea_info(str(path))
        self.assertEqual(info["datetime"], datetime(2021, 8, 9, 9, 23, 44))
        self.assertEqual(info["duration_seconds"], 10.0)
        self.assertEqual(info["lead_names"], ["II", "V5"])

    def test_selected_lead_reader_preserves_nan_rows_and_time_axis(self):
        rows = np.arange(36, dtype=float).reshape(3, 12)
        rows[1, 1] = np.nan
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "record.csv"
            pd.DataFrame(rows).to_csv(path, header=False, index=False)
            frame = read_ecg_complete(str(path), lead_names=["II", "V5"])
        self.assertEqual(list(frame.columns), ["II", "V5"])
        self.assertEqual(len(frame), 3)
        self.assertTrue(np.isnan(frame.loc[1, "II"]))
        self.assertEqual(frame.loc[2, "V5"], rows[2, 10])

    def test_rr_extractor_keeps_raw_and_filtered_series_separate(self):
        extractor = AdvancedRRExtractor(fs=100.0, detector_mode="legacy")
        extractor.find_r_peaks = lambda ecg, min_distance: np.array([0, 100, 120, 320])
        result = extractor.extract_rr(np.zeros(400), rr_range=(0.3, 2.0))
        np.testing.assert_allclose(result["rr_raw"], [1.0, 0.2, 2.0])
        np.testing.assert_allclose(result["rr"], [1.0, 2.0])
        self.assertEqual(result["rr_physiological_mask"].tolist(), [True, False, True])

    def test_window_inventory_uses_nominal_hea_duration(self):
        rr_ts = np.arange(1.0, 3601.0)
        rr = np.ones_like(rr_ts)
        segmenter = WindowSegmenter(window_sec=900, overlap_ratio=0.5, min_beats=600)
        valid, inventory = segmenter.segment_windows_with_inventory(
            rr, rr_ts, datetime(2026, 1, 1), total_duration_sec=7200
        )
        self.assertEqual(len(inventory), 15)
        self.assertEqual(len(valid), 7)
        self.assertFalse(inventory[-1]["layer3_eligible"])

    def test_high_ectopy_rejection_is_explicit(self):
        processor = RhythmProcessor()
        processor.classifier.classify_rhythm = lambda rr, rr_ts: {
            "rhythm_type": "Sinus",
            "confidence": 0.9,
            "features": {},
            "method": "test",
            "classification_policy": "non_entropy_v2",
            "score_type": "rule_score_not_probability",
        }
        processor.ectopy_detector.detect_ectopy = lambda rr: (
            np.ones(len(rr), dtype=bool),
            1.0,
        )
        processor.sinus_interpolator.interpolate = lambda rr, mask: (
            rr,
            False,
            "too_many_ectopic_beats",
        )
        result = processor.process_window({"rr": np.ones(100), "rr_ts": np.arange(100)})
        self.assertEqual(result["quality"], "rejected_high_ectopy")
        self.assertFalse(result["interpolation_success"])

    def test_interpolation_variance_collapse_is_rejected(self):
        processor = RhythmProcessor(interpolation_variance_ratio_min=0.05)
        processor.classifier.classify_rhythm = lambda rr, rr_ts: {
            "rhythm_type": "Sinus",
            "confidence": 0.9,
            "features": {},
            "method": "test",
            "classification_policy": "non_entropy_v2",
            "score_type": "rule_score_not_probability",
        }
        processor.ectopy_detector.detect_ectopy = lambda rr: (
            np.zeros(len(rr), dtype=bool),
            0.01,
        )
        processor.sinus_interpolator.interpolate = lambda rr, mask: (
            np.full_like(rr, np.mean(rr)),
            True,
            "success",
        )
        rr = 0.8 + 0.05 * np.sin(np.arange(100) / 3)
        result = processor.process_window({"rr": rr, "rr_ts": np.cumsum(rr)})
        self.assertEqual(result["quality"], "rejected_interpolation_variance_collapse")
        self.assertTrue(result["interpolation_variance_collapse"])

    def test_near_constant_rr_is_rejected_without_interpolation(self):
        processor = RhythmProcessor()
        rr = np.ones(100)
        result = processor.process_window({"rr": rr, "rr_ts": np.cumsum(rr)})
        self.assertEqual(result["quality"], "rejected_near_constant_rr")
        self.assertTrue(result["rr_near_constant_final"])

    def test_noncollapsed_interpolation_remains_accepted(self):
        processor = RhythmProcessor(interpolation_variance_ratio_min=0.05)
        processor.classifier.classify_rhythm = lambda rr, rr_ts: {
            "rhythm_type": "Sinus",
            "confidence": 0.9,
            "features": {},
            "method": "test",
            "classification_policy": "non_entropy_v2",
            "score_type": "rule_score_not_probability",
        }
        processor.ectopy_detector.detect_ectopy = lambda rr: (
            np.zeros(len(rr), dtype=bool),
            0.01,
        )
        processor.sinus_interpolator.interpolate = lambda rr, mask: (
            rr * 0.9,
            True,
            "success",
        )
        rr = 0.8 + 0.05 * np.sin(np.arange(100) / 3)
        result = processor.process_window({"rr": rr, "rr_ts": np.cumsum(rr)})
        self.assertEqual(result["quality"], "accepted")
        self.assertGreater(result["rr_variance_ratio"], 0.05)

    def test_non_entropy_rhythm_policy_does_not_compute_cosen(self):
        classifier = RhythmClassifier(classification_policy="non_entropy_v2")
        rr = 0.8 + 0.02 * np.sin(np.arange(700) / 10)
        result = classifier.classify_rhythm(rr, np.cumsum(rr))
        self.assertTrue(np.isnan(result["features"]["cosen"]))

    def test_sinus_interpolation_score_distinguishes_no_ectopy_and_failure(self):
        scorer = SinusConfidenceScorer()
        rr = np.ones(100)
        no_ectopy = scorer._score_interpolation(
            rr, rr, "Sinus", True, False, "no_ectopy"
        )
        failed = scorer._score_interpolation(
            rr, rr, "Sinus", False, False, "too_many_ectopic_beats"
        )
        self.assertEqual(no_ectopy, 1.0)
        self.assertEqual(failed, 0.0)

    def test_sinus_scorer_near_constant_rr_emits_no_precision_warning(self):
        scorer = SinusConfidenceScorer()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            score = scorer._score_rr_regularity(np.ones(100))
        self.assertTrue(np.isfinite(score))
        self.assertEqual(caught, [])

    def test_dfa_exports_alpha1_alpha2_and_legacy_slope(self):
        rng = np.random.default_rng(20260719)
        rr = 0.8 + rng.normal(0, 0.04, 1200)
        result = DFACalculator().compute(rr)
        for field in ("DFA_alpha1", "DFA_alpha2", "DFA_slope_8_64"):
            self.assertIn(field, result)
            self.assertTrue(np.isfinite(result[field]))

    def test_record_eligibility_uses_explicit_denominators(self):
        audit = pd.DataFrame(
            {
                "clock_hour": [0, 0, 1, 1],
                "layer3_eligible": [True, True, True, False],
                "rhythm_type": ["Sinus", "AFib", "Uncertain", None],
                "rhythm_quality": ["accepted", "accepted", "uncertain", None],
                "analysis_track": [
                    "sinus_primary_v2",
                    "afib_primary_v2",
                    "uncertain_unclassified",
                    None,
                ],
                "entropy_eligible": [True, True, False, False],
            }
        )
        summary = RecordEligibilityEvaluator().summarize(
            audit,
            hea_duration_seconds=21 * 3600,
            rr_span_seconds=20 * 3600,
        )
        self.assertEqual(summary["n_nominal_windows"], 4)
        self.assertEqual(summary["n_rr_eligible_windows"], 3)
        self.assertEqual(summary["n_classified_windows"], 3)
        self.assertEqual(summary["n_entropy_eligible_windows"], 2)
        self.assertAlmostEqual(summary["entropy_acceptance_ratio_rr_eligible"], 2 / 3)
        self.assertAlmostEqual(summary["entropy_acceptance_ratio_nominal"], 0.5)
        self.assertTrue(summary["duration_20h_pass"])

    def test_record_exposes_separate_window_coverage_and_ratio_diagnostics(self):
        n = 48
        audit = pd.DataFrame(
            {
                "clock_hour": np.repeat(np.arange(24), 2),
                "layer3_eligible": True,
                "rhythm_type": ["Sinus"] * 40 + ["AFib"] * 8,
                "rhythm_quality": "accepted",
                "analysis_track": ["sinus_primary_v2"] * 24
                + ["af_like_exploratory_v3"] * 24,
                "entropy_eligible": [True] * 24 + [False] * 24,
                "peak_coverage_pass": True,
                "primary_lead": "II",
                "selected_lead": "II",
            }
        )
        summary = RecordEligibilityEvaluator().summarize(
            audit,
            hea_duration_seconds=24 * 3600,
            analysis_duration_seconds=24 * 3600,
            rr_span_seconds=23.9 * 3600,
            analysis_track="sinus_primary_v2",
        )
        self.assertEqual(n, summary["n_nominal_windows"])
        self.assertTrue(summary["coverage_windows_pass"])
        self.assertTrue(summary["coverage_acceptance_pass"])
        self.assertTrue(summary["coverage_clock_hours_pass"])
        self.assertTrue(summary["sinus_predominant_primary"])
        self.assertTrue(summary["fixed_primary_lead_pass"])
        self.assertTrue(summary["eligible_primary_analysis"])
        self.assertTrue(summary["coverage_thresholds_locked"])
        self.assertEqual(summary["eligibility_policy_id"], ELIGIBILITY_POLICY_ID)
        self.assertEqual(summary["eligibility_failure_reasons"], "")
        self.assertEqual(summary["n_eligibility_failure_reasons"], 0)
        self.assertEqual(summary["duration_margin_hours"], 4.0)
        self.assertEqual(summary["entropy_window_margin"], 4.0)
        self.assertEqual(summary["acceptance_ratio_margin"], 0.0)
        self.assertEqual(summary["clock_hour_margin"], 0.0)

    def test_eligibility_failure_reasons_are_track_specific(self):
        audit = pd.DataFrame(
            {
                "clock_hour": [0, 0, 1, 1],
                "layer3_eligible": True,
                "rhythm_type": ["Sinus", "AFib", "AFib", "AFib"],
                "analysis_track": ["sinus_primary_v2", None, None, None],
                "entropy_eligible": [True, False, False, False],
                "peak_coverage_pass": True,
                "primary_lead": "II",
                "selected_lead": "V5",
            }
        )
        evaluator = RecordEligibilityEvaluator()
        overall = evaluator.summarize(
            audit,
            hea_duration_seconds=19 * 3600,
            analysis_duration_seconds=19 * 3600,
            rr_span_seconds=18 * 3600,
        )
        sinus = evaluator.summarize(
            audit,
            hea_duration_seconds=19 * 3600,
            analysis_duration_seconds=19 * 3600,
            rr_span_seconds=18 * 3600,
            analysis_track="sinus_primary_v2",
        )
        base_reasons = (
            "duration_below_20h;entropy_windows_below_20;"
            "acceptance_ratio_below_0.50;clock_hours_below_12"
        )
        self.assertEqual(overall["eligibility_failure_reasons"], base_reasons)
        self.assertEqual(
            sinus["eligibility_failure_reasons"],
            "duration_below_20h;entropy_windows_below_20;clock_hours_below_12;primary_lead_mismatch",
        )
        self.assertTrue(np.isnan(overall["sinus_ratio_margin"]))
        self.assertAlmostEqual(sinus["sinus_ratio_margin"], -0.55)

    def test_first_24h_duration_policy_caps_long_records(self):
        duration, truncated = _resolve_analysis_duration(
            48 * 3600, policy="first_24h", max_hours=24
        )
        self.assertEqual(duration, 24 * 3600)
        self.assertTrue(truncated)
        duration, truncated = _resolve_analysis_duration(
            48 * 3600, policy="full_record", max_hours=24
        )
        self.assertEqual(duration, 48 * 3600)
        self.assertFalse(truncated)

    def test_duration_truncation_separates_strict_and_meaningful_excess(self):
        slight = _duration_truncation_metadata(24 * 3600 + 0.12, 24 * 3600)
        self.assertTrue(slight["duration_truncated_strict"])
        self.assertFalse(slight["meaningful_duration_truncation"])
        self.assertAlmostEqual(slight["duration_truncation_seconds"], 0.12)
        multiday = _duration_truncation_metadata(48 * 3600, 24 * 3600)
        self.assertTrue(multiday["duration_truncated_strict"])
        self.assertTrue(multiday["meaningful_duration_truncation"])
        self.assertEqual(multiday["duration_truncation_seconds"], 24 * 3600)

    def test_layer6_precheck_uses_active_rcmse_length_gate(self):
        processor = FeatureProcessor(use_parallel=False)
        min_required = _resolve_layer6_min_rr_required(processor)
        self.assertEqual(min_required, 600)
        self.assertFalse(
            _assess_layer6_input(599, min_required)["layer6_input_eligible"]
        )
        self.assertTrue(
            _assess_layer6_input(600, min_required)["layer6_input_eligible"]
        )

    def test_computation_status_preserves_legacy_status(self):
        success = _computation_status_fields("success")
        failure = _computation_status_fields("no_entropy_eligible_windows")
        self.assertEqual(success["status"], "success")
        self.assertEqual(success["computation_status"], "success")
        self.assertTrue(success["computation_success"])
        self.assertFalse(failure["computation_success"])

    def test_layer6_reject_reason_is_granular(self):
        processor = FeatureProcessor(use_parallel=False)
        short = processor.process_window({"rr_final": np.ones(100)})
        self.assertIn("rr_below_rcmse_min", short["layer6_reject_reason"])
        constant = processor.process_window({"rr_final": np.ones(600)})
        self.assertEqual(constant["rcmse_quality"], "near_constant")
        self.assertIn("rr_near_constant", constant["layer6_reject_reason"])

    def test_record_rr_cache_roundtrip_and_resume_retention(self):
        with tempfile.TemporaryDirectory() as tmp:
            exporter = RecordRRExporter(tmp)
            exporter.append_record(
                {
                    "ecg_id": "A",
                    "rr_raw": [0.8, 0.9],
                    "rr_ts_raw": [0.8, 1.7],
                    "rr_physiological": [0.8],
                    "rr_ts_physiological": [0.8],
                    "rr_physiological_mask": [True, False],
                    "r_peaks": [10, 20, 30],
                }
            )
            exporter.append_record({"ecg_id": "B"})
            self.assertEqual(len(list(iter_record_rr(str(exporter.path)))), 2)
            self.assertEqual(exporter.retain_ecg_ids({"A"}), 1)
            records = list(iter_record_rr(str(exporter.path)))
            self.assertEqual(records[0]["rr_raw"].dtype, np.float32)
            self.assertEqual(records[0]["r_peaks"].dtype, np.int32)
            self.assertEqual(records[0]["ecg_id"], "A")

    def test_subject_aggregation_keeps_analysis_tracks_separate(self):
        frame = pd.DataFrame(
            {
                "ecg_id": ["A", "A"],
                "lead": ["II", "II"],
                "group_code": [1, 1],
                "analysis_track": ["sinus_primary_v2", "afib_primary_v2"],
                "MSE_long": [0.8, 1.2],
                "clock_hour": [1, 2],
                "n_candidate_windows": [2, 2],
                "n_nominal_windows": [3, 3],
                "rhythm_type": ["Sinus", "AFib"],
            }
        )
        result = SubjectAggregator(features_to_aggregate=["MSE_long"]).aggregate(frame)
        self.assertEqual(len(result), 2)
        self.assertEqual(set(result["analysis_track"]), {"sinus_primary_v2", "afib_primary_v2"})

    def test_lead_specific_calibration_and_config_have_no_side_effects(self):
        params = {"high_quality": 0.30, "medium_quality": 0.32, "low_quality": 0.34}
        self.assertEqual(_resolve_lead_min_distance(params, "II"), 0.30)
        self.assertEqual(_resolve_lead_min_distance(params, "I"), 0.32)
        self.assertEqual(_resolve_lead_min_distance(params, "aVR"), 0.34)
        with tempfile.TemporaryDirectory() as tmp:
            previous = Path.cwd()
            try:
                os.chdir(tmp)
                FormalExperimentConfig()
                self.assertEqual(list(Path(tmp).iterdir()), [])
            finally:
                os.chdir(previous)

    def test_resume_csv_boolean_mask_does_not_treat_false_string_as_true(self):
        values = pd.Series([True, False, "True", "False", "1", "0", None])
        self.assertEqual(
            _csv_boolean_mask(values).tolist(),
            [True, False, True, False, True, False, False],
        )


if __name__ == "__main__":
    unittest.main()
