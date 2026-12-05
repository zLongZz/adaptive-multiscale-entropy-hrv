                                                    

from pathlib import Path
import json
import sys
import tempfile
import unittest
from types import SimpleNamespace

import neurokit2 as nk
import numpy as np
import pandas as pd


CORE_ROOT = Path(__file__).resolve().parents[1]
if str(CORE_ROOT) not in sys.path:
    sys.path.insert(0, str(CORE_ROOT))

from modules.layer2_rr_extraction import AdvancedRRExtractor              
from modules.layer1_5_parameter_calibration import (              
    load_calibration_cache,
    select_calibration_samples,
)
from modules.layer1_data_loader.hea_parser import parse_hea_info              
from modules.layer1_data_loader.locator_strategies import FormalLocator              
from scripts.pipeline_runner import (              
    _extract_rr_with_lead_policy,
    _resolve_formal_data_root,
    _resolve_min_beats,
    _resolve_record_datetime,
    sample_ids,
)


class RobustRRExtractorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fs = 200
        cls.ecg = np.asarray(
            nk.ecg_simulate(
                duration=120,
                sampling_rate=cls.fs,
                heart_rate=75,
                noise=0.02,
                random_state=42,
            ),
            dtype=float,
        )
                                         
        cls.ecg[: 2 * cls.fs] += 20 * np.sin(
            np.linspace(0, 10 * np.pi, 2 * cls.fs)
        )

    def build_extractor(self, mode="robust"):
        return AdvancedRRExtractor(
            fs=self.fs,
            detector_mode=mode,
            chunk_duration_sec=30,
            chunk_overlap_sec=5,
            polarity_mode="auto",
        )

    def test_robust_mode_handles_startup_transient_and_inversion(self):
        outputs = []
        for ecg in (self.ecg, -self.ecg):
            result = self.build_extractor().extract_rr(ecg, min_distance=0.30)
            outputs.append(result)
            self.assertGreater(len(result["rr"]), 140)
            self.assertAlmostEqual(float(np.median(result["rr"])), 0.8, delta=0.05)
            self.assertEqual(result["diagnostics"]["n_chunk_failures"], 0)
        self.assertLessEqual(abs(len(outputs[0]["rr"]) - len(outputs[1]["rr"])), 2)

    def test_chunk_merge_respects_global_min_distance(self):
        result = self.build_extractor().extract_rr(self.ecg, min_distance=0.30)
        peak_distance = np.diff(result["r_peaks"]) / self.fs
        self.assertGreaterEqual(float(np.min(peak_distance)), 0.30)
        self.assertEqual(
            len(result["r_peaks"]),
            len(np.unique(result["r_peaks"])),
        )

    def test_legacy_mode_remains_available(self):
        result = self.build_extractor(mode="legacy").extract_rr(
            self.ecg, min_distance=0.30
        )
        self.assertEqual(result["diagnostics"]["detector_mode"], "legacy")
        self.assertIn("rr", result)

    def test_sparse_peak_train_cannot_receive_high_quality_score(self):
        extractor = self.build_extractor()
        signal_data = np.zeros(24 * 3600 * self.fs, dtype=np.int8)
        peaks = np.asarray([0, 12 * 3600 * self.fs, len(signal_data) - 1])
        quality = extractor.assess_quality(peaks, signal_data)
        self.assertLess(quality["quality_score"], 0.01)

    def test_nonfinite_samples_are_repaired_and_audited(self):
        ecg = self.ecg.copy()
        ecg[[100, 101, 5000]] = [np.nan, np.inf, -np.inf]
        result = self.build_extractor().extract_rr(ecg, min_distance=0.30)
        self.assertEqual(result["diagnostics"]["n_nonfinite_repaired"], 3)
        self.assertTrue(np.isfinite(result["quality"]["quality_score"]))
        self.assertGreater(len(result["rr"]), 140)

    def test_fallback_is_used_only_when_explicitly_enabled(self):
        lead_data = {
            "II": np.zeros_like(self.ecg),
            "I": self.ecg,
        }
        no_fallback = _extract_rr_with_lead_policy(
            rr_extractor=self.build_extractor(),
            lead_data=lead_data,
            primary_lead="II",
            fallback_leads=[],
            min_distance=0.30,
            rr_range=(0.3, 2.0),
            min_rr_count=50,
        )
        self.assertIsNone(no_fallback[0])

        selected_lead, result, attempts = _extract_rr_with_lead_policy(
            rr_extractor=self.build_extractor(),
            lead_data=lead_data,
            primary_lead="II",
            fallback_leads=["I"],
            min_distance=0.30,
            rr_range=(0.3, 2.0),
            min_rr_count=50,
        )
        self.assertEqual(selected_lead, "I")
        self.assertGreater(len(result["rr"]), 140)
        self.assertEqual([attempt["lead"] for attempt in attempts], ["II", "I"])
        self.assertTrue(attempts[-1]["selected"])

    def test_full_entropy_min_beats_matches_physiology_and_rcmse(self):
        self.assertEqual(
            _resolve_min_beats(
                window_sec=900,
                rr_max=2.0,
                min_length=30,
                feature_mode="full",
            ),
            600,
        )
        self.assertEqual(
            _resolve_min_beats(
                window_sec=3600,
                rr_max=2.0,
                min_length=30,
                feature_mode="full",
            ),
            1800,
        )
        self.assertEqual(
            _resolve_min_beats(
                window_sec=300,
                rr_max=2.0,
                min_length=30,
                feature_mode="rhythm_only",
            ),
            150,
        )

    def test_calibration_cache_rejects_detector_config_mismatch(self):
        expected = {
            "mode": "robust",
            "chunk_sec": 3600.0,
            "chunk_overlap_sec": 10.0,
            "polarity_mode": "auto",
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "calibrated_params.json"
            cache_path.write_text(
                json.dumps(
                    {
                        "final_params": {"high_quality": 0.485},
                        "manifest": {"rr_detector_config": expected},
                    }
                ),
                encoding="utf-8",
            )
            self.assertIsNotNone(
                load_calibration_cache(
                    str(cache_path), expected_detector_config=expected
                )
            )
            mismatched = dict(expected, mode="legacy")
            self.assertIsNone(
                load_calibration_cache(
                    str(cache_path), expected_detector_config=mismatched
                )
            )

    def test_integrated_dataset_root_resolves_to_matched_ecg_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            matched_dir = root / "01_matched_clinical_ecg"
            matched_dir.mkdir()
            (matched_dir / "sample.csv").touch()
            self.assertEqual(
                Path(_resolve_formal_data_root(str(root))),
                matched_dir,
            )
            self.assertEqual(
                Path(_resolve_formal_data_root(str(matched_dir))),
                matched_dir,
            )

    def test_real_holter_hea_header_is_parsed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            hea_path = Path(tmpdir) / "TEST.hea"
            hea_path.write_text(
                "TEST 12 200 207360000 09-Aug-2021 09:23:44\n",
                encoding="utf-8",
            )
            info = parse_hea_info(str(hea_path))

            self.assertEqual(info["datetime"], pd.Timestamp("2021-08-09 09:23:44"))
            self.assertEqual(info["n_leads"], 12)
            self.assertEqual(info["sampling_rate"], 200.0)
            self.assertEqual(info["total_values"], 207360000)
            self.assertEqual(info["duration_seconds"], 24 * 3600)

    def test_hea_datetime_has_priority_and_missing_time_has_no_fake_fallback(self):
        hea_datetime = pd.Timestamp("2021-08-09 09:23:44").to_pydatetime()
        resolved, source = _resolve_record_datetime(
            {
                "hea_info": {"datetime": hea_datetime},
                "metadata": {"test_datetime": "2024-01-01 08:00:00"},
            }
        )
        self.assertEqual(resolved, hea_datetime)
        self.assertEqual(source, "hea")
        self.assertEqual(_resolve_record_datetime({}), (None, "missing"))

    def test_death_remains_an_outcome_not_a_severity_group(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            metadata_path = root / "metadata.xlsx"
            pd.DataFrame(
                [
                    {
                        "record_id": "HF_DEATH",
                        "nyha_std": "NYHA_III",
                        "group_code": 3,
                        "group_label": "Death",
                        "is_heart_failure": 0,
                        "is_healthy": 1,
                        "patient_uid": "P001",
                        "is_death": 1,
                        "center_name": "Test Center",
                    },
                    {
                        "record_id": "HEALTHY",
                        "nyha_std": "NYHA_0",
                        "group_code": 0,
                        "group_label": "Heart Failure",
                        "is_heart_failure": 1,
                        "is_healthy": 0,
                        "patient_uid": "P002",
                        "is_death": 0,
                        "center_name": "Test Center",
                    },
                ]
            ).to_excel(metadata_path, index=False)
            for record_id in ("HF_DEATH", "HEALTHY"):
                (root / f"{record_id}.csv").touch()

            locator = FormalLocator(str(root), str(metadata_path))
            death_record = locator.find_by_id("HF_DEATH")
            healthy_record = locator.find_by_id("HEALTHY")

            self.assertEqual(death_record["group"], "NYHA III")
            self.assertEqual(death_record["group_code"], 3)
            self.assertEqual(death_record["analysis_population"], "Heart Failure")
            self.assertEqual(death_record["patient_uid"], "P001")
            self.assertNotIn("clinical_group_label", death_record)
            self.assertEqual(death_record["is_death"], 1)
            self.assertEqual(healthy_record["group"], "Healthy")
            self.assertEqual(healthy_record["group_code"], 0)
            self.assertEqual(healthy_record["analysis_population"], "Healthy")

    def test_repeated_patient_records_across_nyha_are_all_retained(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            metadata_path = root / "metadata.xlsx"
            pd.DataFrame(
                [
                    {
                        "record_id": "VISIT_1",
                        "patient_uid": "PATIENT_A",
                        "nyha_std": "NYHA_I",
                    },
                    {
                        "record_id": "VISIT_2",
                        "patient_uid": "PATIENT_A",
                        "nyha_std": "NYHA_III",
                    },
                ]
            ).to_excel(metadata_path, index=False)
            for record_id in ("VISIT_1", "VISIT_2"):
                (root / f"{record_id}.csv").touch()

            locator = FormalLocator(str(root), str(metadata_path))

            self.assertEqual(locator.list_all_ids(), ["VISIT_1", "VISIT_2"])
            self.assertEqual(locator.find_by_id("VISIT_1")["group_code"], 1)
            self.assertEqual(locator.find_by_id("VISIT_2")["group_code"], 3)
            self.assertEqual(
                locator.find_by_id("VISIT_1")["patient_uid"],
                locator.find_by_id("VISIT_2")["patient_uid"],
            )

    def test_test_sampling_uses_five_severity_groups_only(self):
        rows = []
        for group_idx, nyha in enumerate(
            ("NYHA_0", "NYHA_I", "NYHA_II", "NYHA_III", "NYHA_IV")
        ):
            for record_idx in range(3):
                rows.append(
                    {
                        "record_id": f"R{group_idx}_{record_idx}",
                        "nyha_std": nyha,
                        "is_death": int(record_idx == 0),
                    }
                )
        metadata = pd.DataFrame(rows).set_index("record_id")
        loader = SimpleNamespace(
            locator=SimpleNamespace(metadata=metadata, _nyha_col="nyha_std")
        )

        selected = sample_ids(loader, n_per_group=1, random_seed=20260715)

        self.assertEqual(len(selected), 5)
        self.assertEqual(
            set(metadata.loc[selected, "nyha_std"]),
            {"NYHA_0", "NYHA_I", "NYHA_II", "NYHA_III", "NYHA_IV"},
        )

    def test_calibration_sampling_uses_five_nyha_groups_without_death_overlap(self):
        rows = []
        for group_idx, nyha in enumerate(
            ("NYHA_0", "NYHA_I", "NYHA_II", "NYHA_III", "NYHA_IV")
        ):
            for record_idx in range(4):
                rows.append(
                    {
                        "record_id": f"C{group_idx}_{record_idx}",
                        "nyha_std": nyha,
                        "group_label": "Death" if record_idx == 0 else "Other",
                        "is_death": int(record_idx == 0),
                    }
                )
        metadata = pd.DataFrame(rows).set_index("record_id")

        selected = select_calibration_samples(
            metadata,
            nyha_col="nyha_std",
            total_n=10,
            seed=20260717,
        )

        self.assertEqual(len(selected), 10)
        self.assertEqual(len(set(selected)), 10)
        self.assertEqual(
            metadata.loc[selected, "nyha_std"].value_counts().to_dict(),
            {
                "NYHA_0": 2,
                "NYHA_I": 2,
                "NYHA_II": 2,
                "NYHA_III": 2,
                "NYHA_IV": 2,
            },
        )


if __name__ == "__main__":
    unittest.main()
