                                                                             

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


@dataclass(frozen=True)
class FormalRunProfile:
    pass                                                                       

    profile_id: str = "segment_first_window_review_v3_0_20261125"
    expected_metadata_sha256: str = (
        "6b9423b5a785a33e05d883e0d4677156bc4065771aaef69274b2144af9672f33"
    )
    expected_record_count: int = 2011
    expected_patient_count: int = 1821
    minimum_free_disk_gib: float = 30.0

    @property
    def expected_nyha_counts(self) -> dict[str, int]:
        return {
            "NYHA_0": 679,
            "NYHA_I": 404,
            "NYHA_II": 530,
            "NYHA_III": 234,
            "NYHA_IV": 164,
        }

    @property
    def expected_center_counts(self) -> dict[str, int]:
        return {
            "中山大学孙逸仙纪念医院": 1289,
            "中国医学科学院北京阜外医院": 207,
            "上海交通大学瑞金医院": 197,
            "复旦大学附属中山医院": 163,
            "南京大学附属鼓楼医院": 155,
        }

    @property
    def locked_config(self) -> dict[str, Any]:
        return {
            "lead_name": "II",
            "window_sec": 900,
            "lambda_param": 500.0,
            "r_factor": 0.15,
            "interpolation_threshold": 0.20,
            "min_length": 30,
            "min_distance": 0.30,
            "skip_detrend": True,
            "quality_tier": "sinus_strict",
            "write_window_csv": True,
            "export_window_rr": True,
            "export_record_rr_cache": True,
            "rr_detector_mode": "robust",
            "rr_chunk_sec": 3600.0,
            "rr_chunk_overlap_sec": 10.0,
            "rr_polarity_mode": "auto",
            "fallback_leads": (),
            "analysis_policy": "dual_track_v2",
            "rhythm_classification_policy": "non_entropy_v2",
            "primary_duration_hours": 20.0,
            "sensitivity_duration_hours": 18.0,
            "analysis_duration_policy": "first_24h",
            "analysis_duration_hours": 24.0,
            "constant_rr_std_epsilon": 1e-8,
            "interpolation_variance_ratio_min": 0.05,
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "expected_metadata_sha256": self.expected_metadata_sha256,
            "expected_record_count": self.expected_record_count,
            "expected_patient_count": self.expected_patient_count,
            "expected_nyha_counts": self.expected_nyha_counts,
            "expected_center_counts": self.expected_center_counts,
            "minimum_free_disk_gib": self.minimum_free_disk_gib,
            "locked_config": self.locked_config,
        }


FORMAL_RUN_PROFILE = FormalRunProfile()


def formal_config_mismatches(config: Any) -> dict[str, dict[str, Any]]:
    pass                                                                      
    mismatches = {}
    for field, expected in FORMAL_RUN_PROFILE.locked_config.items():
        actual = getattr(config, field, None)
        if not _values_equal(actual, expected):
            mismatches[field] = {"expected": expected, "actual": actual}
    return mismatches


def assert_formal_config(config: Any) -> None:
    mismatches = formal_config_mismatches(config)
    if mismatches:
        details = ", ".join(
            f"{field}: expected={values['expected']!r}, actual={values['actual']!r}"
            for field, values in mismatches.items()
        )
        raise ValueError(f"Formal profile mismatch ({FORMAL_RUN_PROFILE.profile_id}): {details}")


def _values_equal(actual: Any, expected: Any) -> bool:
    if isinstance(expected, float):
        try:
            return math.isclose(float(actual), expected, rel_tol=0.0, abs_tol=1e-12)
        except (TypeError, ValueError):
            return False
    if isinstance(expected, tuple):
        try:
            return tuple(actual) == expected
        except TypeError:
            return False
    return actual == expected
