import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd

from config.formal_run_profile import (
    FORMAL_RUN_PROFILE,
    assert_formal_config,
)
from config.formal_code_lock import iter_locked_source_paths, validate_formal_code_lock
from modules.layer5_rhythm_detection.window_review import REVIEW_COLUMNS
from modules.layer7_aggregation import RecordRRExporter, WindowRRExporter
from modules.layer7_aggregation.record_eligibility import RecordEligibilityEvaluator
from scripts.formal_run_safety import (
    assert_resume_compatible,
    selected_ids_sha256,
    write_batch_state,
)
from scripts.pipeline_runner import _strict_input_issues
from scripts.run_entropy_feature_extraction import EntropyExtractionConfig
from scripts.validate_formal_run import validate_formal_run


class ServerReadinessTests(unittest.TestCase):
    def test_formal_code_and_threshold_manifest_matches_current_tree(self):
        root = Path(__file__).resolve().parents[1]
        report = validate_formal_code_lock(root)
        self.assertEqual(report["status"], "pass", report)
        locked_paths = iter_locked_source_paths(root)
        self.assertEqual(report["source_file_count"], len(locked_paths))
        self.assertIn(root / "modules/layer7_aggregation/segment_first.py", locked_paths)
        self.assertTrue(report["checks"]["source_inventory_locked"])
        self.assertTrue(report["checks"]["source_hashes_locked"])
        self.assertTrue(report["checks"]["source_tree_hash_locked"])
        self.assertTrue(report["checks"]["active_parameters_locked"])

    def test_formal_code_lock_fails_closed_on_manifest_source_and_parameter_drift(self):
        source_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            empty_root = Path(tmp) / "missing_manifest"
            empty_root.mkdir()
            missing = validate_formal_code_lock(empty_root)
            self.assertEqual(missing["status"], "fail")
            self.assertIn("formal_code_lock_manifest_missing", missing["errors"])

            copied_root = Path(tmp) / "copied_tree"
            copied_root.mkdir()
            for name in ("config", "modules", "scripts"):
                shutil.copytree(source_root / name, copied_root / name)
            shutil.copy2(
                source_root / "FORMAL_CODE_LOCK.json",
                copied_root / "FORMAL_CODE_LOCK.json",
            )

            (copied_root / "config" / "__init__.py").write_text(
                "# deliberate test drift\n", encoding="utf-8"
            )
            source_drift = validate_formal_code_lock(copied_root)
            self.assertEqual(source_drift["status"], "fail")
            self.assertIn("config/__init__.py", source_drift["hash_mismatches"])

            shutil.copy2(
                source_root / "config" / "__init__.py",
                copied_root / "config" / "__init__.py",
            )
            manifest_path = copied_root / "FORMAL_CODE_LOCK.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["active_parameters"]["formal_run_config"]["r_factor"] = 0.20
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
            )
            parameter_drift = validate_formal_code_lock(copied_root)
            self.assertEqual(parameter_drift["status"], "fail")
            self.assertIn(
                "formal_run_config.r_factor",
                [item["path"] for item in parameter_drift["parameter_differences"]],
            )

    def test_formal_profile_matches_locked_config_and_rejects_drift(self):
        cfg = EntropyExtractionConfig(
            min_distance=0.30,
            formal_mode=True,
            strict_input=True,
        )
        assert_formal_config(cfg)
        cfg.r_factor = 0.20
        with self.assertRaisesRegex(ValueError, "r_factor"):
            assert_formal_config(cfg)

    def test_18h_sensitivity_changes_duration_only(self):
        audit = pd.DataFrame(
            {
                "clock_hour": list(range(12)) * 2,
                "layer3_eligible": True,
                "rhythm_type": "Sinus",
                "analysis_track": "sinus_primary_v2",
                "entropy_eligible": True,
                "peak_coverage_pass": True,
                "primary_lead": "II",
                "selected_lead": "II",
            }
        )
        evaluator = RecordEligibilityEvaluator()
        sinus_19h = evaluator.summarize(
            audit,
            hea_duration_seconds=19 * 3600,
            analysis_duration_seconds=19 * 3600,
            rr_span_seconds=19 * 3600,
            analysis_track="sinus_primary_v2",
        )
        overall_19h = evaluator.summarize(
            audit,
            hea_duration_seconds=19 * 3600,
            analysis_duration_seconds=19 * 3600,
            rr_span_seconds=19 * 3600,
        )
        overall_21h = evaluator.summarize(
            audit,
            hea_duration_seconds=21 * 3600,
            analysis_duration_seconds=21 * 3600,
            rr_span_seconds=21 * 3600,
        )
        self.assertFalse(sinus_19h["eligible_primary_analysis"])
        self.assertTrue(sinus_19h["eligible_primary_18h_sensitivity"])
        self.assertFalse(overall_19h["eligible_all_rhythm_20h_sensitivity"])
        self.assertEqual(
            overall_19h["eligible_all_rhythm_sensitivity"],
            overall_19h["eligible_all_rhythm_20h_sensitivity"],
        )
        self.assertTrue(overall_21h["eligible_all_rhythm_20h_sensitivity"])
        self.assertEqual(sinus_19h["sensitivity_duration_margin_hours"], 1.0)

    def test_strict_input_requires_real_hea_fields(self):
        valid = {
            "hea_info": {
                "sampling_rate": 200.0,
                "duration_seconds": 24 * 3600,
                "n_leads": 12,
                "lead_names": ["I", "II"],
            }
        }
        self.assertEqual(
            _strict_input_issues(valid, timestamp_source="hea", primary_lead="II"),
            [],
        )
        issues = _strict_input_issues(
            {"hea_info": {}}, timestamp_source="metadata:record_datetime", primary_lead="II"
        )
        self.assertIn("hea_datetime_missing_or_invalid", issues)
        self.assertIn("hea_sampling_rate_missing_or_invalid", issues)
        self.assertIn("primary_lead_absent_from_hea", issues)

    def test_resume_guard_accepts_json_tuple_normalization_and_rejects_drift(self):
        base = {
            "pipeline_version": "v",
            "eligibility_policy_id": "p",
            "formal_profile_id": FORMAL_RUN_PROFILE.profile_id,
            "formal_code_lock_id": "lock",
            "formal_code_lock_manifest_sha256": "manifest",
            "code_sha256": "code",
            "metadata_sha256": "metadata",
            "data_root": "/data",
            "n_selected": 2,
            "selected_ids_sha256": selected_ids_sha256(["A", "B"]),
            "config": {
                **FORMAL_RUN_PROFILE.locked_config,
                "formal_mode": True,
                "strict_input": True,
            },
        }
        previous = json.loads(json.dumps(base))
        assert_resume_compatible(previous, base)
        changed = {**base, "metadata_sha256": "changed"}
        with self.assertRaisesRegex(RuntimeError, "metadata_sha256"):
            assert_resume_compatible(previous, changed)
        changed_lock = {**base, "formal_code_lock_manifest_sha256": "changed"}
        with self.assertRaisesRegex(RuntimeError, "formal_code_lock_manifest_sha256"):
            assert_resume_compatible(previous, changed_lock)

    def test_batch_state_is_atomic_and_retains_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            batch = Path(tmp)
            write_batch_state(batch, "running", n_selected=2)
            write_batch_state(batch, "completed", n_records=2)
            state = json.loads((batch / "batch_state.json").read_text())
            self.assertEqual(state["status"], "completed")
            self.assertEqual(state["history"][0]["status"], "running")
            self.assertFalse((batch / "batch_state.json.tmp").exists())

    def test_corrupt_rr_stream_cannot_be_silently_truncated_on_resume(self):
        for exporter_class in (RecordRRExporter, WindowRRExporter):
            with self.subTest(exporter=exporter_class.__name__), tempfile.TemporaryDirectory() as tmp:
                exporter = exporter_class(tmp)
                if exporter_class is RecordRRExporter:
                    exporter.append_record({"ecg_id": "A"})
                else:
                    exporter.append_records([{"ecg_id": "A", "rr_final": [0.8]}])
                with exporter.path.open("ab") as handle:
                    handle.write(b"not-a-valid-pickle")
                before = exporter.path.read_bytes()
                with self.assertRaisesRegex(RuntimeError, "Corrupt"):
                    exporter.retain_ecg_ids({"A"})
                self.assertEqual(exporter.path.read_bytes(), before)

    def test_output_acceptance_cross_checks_all_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            batch = Path(tmp)
            stage = batch / "stage1_layer07"
            for relative in ("logs", "subjects", "windows", "records"):
                (stage / relative).mkdir(parents=True, exist_ok=True)
            (batch / "selected_ecg_ids.json").write_text('["A"]', encoding="utf-8")

            pd.DataFrame(
                [
                    {
                        "ecg_id": "A",
                        "status": "success",
                        "n_window_errors": 0,
                        "selected_lead": "II",
                        "n_nominal_windows": 1,
                        "eligible_sinus_segments": True,
                        "eligible_diurnal_record_coverage": False,
                        "eligible_sinus_predominant_sensitivity": False,
                        "eligible_primary_analysis": False,
                        "eligible_primary_18h_sensitivity": False,
                        "eligible_all_rhythm_20h_sensitivity": False,
                        "eligible_all_rhythm_sensitivity": False,
                    }
                ]
            ).to_csv(stage / "logs" / "record_processing_status.csv", index=False)
            pd.DataFrame(
                [
                    {
                        "ecg_id": "A",
                        "analysis_track": track,
                        "analysis_duration_seconds": 24 * 3600,
                        "eligible_sinus_segments": track == "sinus_primary_v2",
                        "eligible_diurnal_record_coverage": False,
                        "eligible_sinus_predominant_sensitivity": False,
                        "eligible_primary_analysis": False,
                        "eligible_primary_18h_sensitivity": False,
                        "eligible_all_rhythm_20h_sensitivity": False,
                        "n_entropy_eligible_windows": int(track != "af_like_exploratory_v3"),
                        "n_entropy_eligible_clock_hours": int(track != "af_like_exploratory_v3"),
                        "threshold_primary_duration_hours": 20.0,
                        "threshold_sensitivity_duration_hours": 18.0,
                    }
                    for track in (
                        "all_entropy_tracks",
                        "sinus_primary_v2",
                        "af_like_exploratory_v3",
                    )
                ]
            ).to_csv(stage / "subjects" / "record_eligibility.csv", index=False)
            window_key = {"ecg_id": "A", "analysis_track": "sinus_primary_v2", "window_idx": 0,
                          "sinus_entropy_usable": True, "sinus_run_id": 1}
            audit = pd.DataFrame([{
                **dict.fromkeys(REVIEW_COLUMNS), **window_key, "start_time": 0, "end_time": 900,
                "clock_hour": 0, "rhythm_type": "Sinus", "review_rhythm": "Sinus",
                "review_source": "baseline_rule", "reject_stage": "",
                "peak_coverage_status": "ok", "peak_gap_head_s": .8,
                "peak_gap_tail_s": .8, "peak_gap_internal_s": .8,
                "peak_gap_max_s": .8, "peak_coverage_pass": True, "peak_coverage_reason": "",
                "primary_lead": "II", "selected_lead": "II",
                "entropy_eligible": True, "layer3_eligible": True,
            }])
            audit.to_csv(stage / "windows" / "window_audit.csv", index=False)
            pd.DataFrame([{**window_key, "MSE_long": 1.0}]).to_csv(
                stage / "windows" / "window_features.csv", index=False
            )
            pd.DataFrame(
                [{"ecg_id": "A", "analysis_track": "sinus_primary_v2", "MSE_long_median": 1.0}]
            ).to_csv(stage / "subjects" / "subject_features.csv", index=False)

            RecordRRExporter(str(stage / "records")).append_record(
                {"ecg_id": "A", "rr_raw": [0.8], "rr_ts_raw": [0.8]}
            )
            WindowRRExporter(str(stage / "windows")).append_records(
                [
                    {
                        "ecg_id": "A",
                        "analysis_track": "sinus_primary_v2",
                        "window_idx": 0,
                        "rr_final": np.array([0.8]),
                    }
                ]
            )
            (batch / "entropy_extraction_summary.json").write_text(
                json.dumps({"n_records": 1, "n_windows": 1, "n_nominal_windows": 1}),
                encoding="utf-8",
            )
            report = validate_formal_run(batch, raise_on_failure=True)
            self.assertEqual(report["status"], "pass")

            # Equal row counts must not conceal a cross-track or continuity error.
            audit["rhythm_type"] = "AFib"
            audit.to_csv(stage / "windows" / "window_audit.csv", index=False)
            failed = validate_formal_run(batch)["checks"]
            self.assertFalse(failed["sinus_window_masks_and_run_ids_reproducible"]["pass"])
            self.assertFalse(failed["sinus_record_eligibility_reproducible"]["pass"])
            self.assertTrue(failed["window_feature_count_matches_audit"]["pass"])
            self.assertFalse(failed["window_review_calls_accounted"]["pass"])


if __name__ == "__main__":
    unittest.main()
