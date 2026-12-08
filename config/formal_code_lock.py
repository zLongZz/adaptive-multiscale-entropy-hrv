





   

from __future__ import annotations

from dataclasses import asdict
import hashlib
import inspect
import json
from pathlib import Path
from typing import Any, Iterable


FORMAL_CODE_LOCK_SCHEMA = "formal_code_lock_v1"
FORMAL_CODE_LOCK_ID = "entropy_v3_1_review_admission_lock_20261208"
FORMAL_CODE_LOCK_FILENAME = "FORMAL_CODE_LOCK.json"
LOCKED_SOURCE_ROOTS = ("config", "modules", "scripts")


class FormalCodeLockError(RuntimeError):
    pass                                                                       


def _normalize(value: Any) -> Any:
    if isinstance(value, range):
        return list(value)
    if isinstance(value, tuple):
        return [_normalize(item) for item in value]
    if isinstance(value, list):
        return [_normalize(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _normalize(item) for key, item in value.items()}
    return value


def _callable_defaults(callable_obj: Any, include: Iterable[str] | None = None) -> dict:
    selected = set(include) if include is not None else None
    defaults = {}
    for name, parameter in inspect.signature(callable_obj).parameters.items():
        if name == "self" or parameter.default is inspect.Parameter.empty:
            continue
        if selected is not None and name not in selected:
            continue
        defaults[name] = _normalize(parameter.default)
    return defaults


def build_active_parameter_snapshot() -> dict:
    pass                                                                          
    from config.formal_run_profile import FORMAL_RUN_PROFILE
    from modules.layer2_rr_extraction.advanced_rr_detector import AdvancedRRExtractor
    from modules.layer2_rr_extraction.quality_profiles import get_quality_config
    from modules.layer5_rhythm_detection.window_review import REVIEW_POLICY, MODEL_SHA256
    from modules.layer3_segmentation.peak_coverage import MAX_PEAK_GAP_SECONDS, PEAK_COVERAGE_POLICY_ID
    from modules.layer5_rhythm_detection.afib_filter import AFibFilter
    from modules.layer5_rhythm_detection.ectopy_detector import EctopyDetector
    from modules.layer5_rhythm_detection.rhythm_processor import RhythmProcessor
    from modules.layer5_rhythm_detection.sinus_confidence_scorer import (
        SinusConfidenceScorer,
    )
    from modules.layer5_rhythm_detection.sinus_interpolator import SinusInterpolator
    from modules.layer6_features.dfa_calculator import DFACalculator
    from modules.layer6_features.feature_processor import FeatureProcessor
    from modules.layer6_features.rcmse_numba import (
        CXI_RATIO_DENOMINATOR_MIN,
        MIN_VALID_LONG_SCALES,
        MIN_VALID_SHORT_SCALES,
    )
    from modules.layer7_aggregation.record_eligibility import (
        ELIGIBILITY_POLICY_ID,
        EligibilityThresholds,
    )
    from scripts.pipeline_runner import (
        DURATION_TRUNCATION_TOLERANCE_SECONDS,
        PIPELINE_VERSION,
    )

    locked = FORMAL_RUN_PROFILE.locked_config
    quality = get_quality_config(locked["quality_tier"])
    eligibility = EligibilityThresholds(
        primary_duration_hours=locked["primary_duration_hours"],
        sensitivity_duration_hours=locked["sensitivity_duration_hours"],
    )

    rhythm = _callable_defaults(RhythmProcessor)
    rhythm.update(
        {
            "max_ectopy_ratio": locked["interpolation_threshold"],
            "classification_policy": locked["rhythm_classification_policy"],
            "constant_rr_std_epsilon": locked["constant_rr_std_epsilon"],
            "interpolation_variance_ratio_min": locked[
                "interpolation_variance_ratio_min"
            ],
        }
    )
    feature = _callable_defaults(
        FeatureProcessor,
        include=(
            "rcmse_scales",
            "rcmse_m",
            "rcmse_r_factor",
            "rcmse_min_length",
            "dfa_n_min",
            "dfa_n_max",
        ),
    )
    feature.update(
        {
            "rcmse_r_factor": locked["r_factor"],
            "rcmse_min_length": locked["min_length"],
        }
    )
    layer3_min_beats = max(
        3,
        int(locked["window_sec"] / quality.rr_physiological_range[1] + 0.999999),
        int(locked["min_length"] * 20),
    )

    return _normalize(
        {
            "identifiers": {
                "pipeline_version": PIPELINE_VERSION,
                "formal_profile_id": FORMAL_RUN_PROFILE.profile_id,
                "eligibility_policy_id": ELIGIBILITY_POLICY_ID,
            },
            "dataset_contract": {
                key: value
                for key, value in FORMAL_RUN_PROFILE.as_dict().items()
                if key != "locked_config"
            },
            "formal_run_config": locked,
            "layer2_rr_extraction": {
                "detector": {
                    **_callable_defaults(
                        AdvancedRRExtractor,
                        include=("neurokit_method",),
                    ),
                    "detector_mode": locked["rr_detector_mode"],
                    "chunk_duration_sec": locked["rr_chunk_sec"],
                    "chunk_overlap_sec": locked["rr_chunk_overlap_sec"],
                    "polarity_mode": locked["rr_polarity_mode"],
                    "r_peak_min_distance_sec": locked["min_distance"],
                },
                "quality_profile": asdict(quality),
            },
            "layer3_windowing": {
                "peak_coverage_policy_id": PEAK_COVERAGE_POLICY_ID,
                "maximum_peak_gap_seconds_exclusive": MAX_PEAK_GAP_SECONDS,
                "window_sec": locked["window_sec"],
                "overlap_ratio": 0.5,
                "step_sec": int(locked["window_sec"] * 0.5),
                "min_beats_raw_window": layer3_min_beats,
                "min_rr_after_cleaning": quality.window_rr_min,
                "clock_strata": 24,
                "keep_all_windows": True,
                "analysis_duration_policy": locked["analysis_duration_policy"],
                "analysis_duration_hours": locked["analysis_duration_hours"],
                "duration_truncation_tolerance_seconds": (
                    DURATION_TRUNCATION_TOLERANCE_SECONDS
                ),
            },
            "layer4_preprocessing": {
                "skip_detrend": locked["skip_detrend"],
                "deprecated_lambda_recorded_only": locked["lambda_param"],
            },
            "layer5_window_review": {
                "policy": REVIEW_POLICY,
                "model_sha256": MODEL_SHA256,
                "output_use": "review_then_rr_qc_then_minute_consensus_or_whole_waveform_evidence",
            },
            "layer5_rhythm": {
                "processor": rhythm,
                "non_entropy_v2_internal_rules": {
                    "primary_af_prr31_min_percent": 68.79,
                    "primary_af_cv_min": 0.20,
                    "secondary_af_prr31_min_percent": 40.0,
                    "secondary_af_cv_min": 0.25,
                    "clear_sinus_prr31_max_percent_exclusive": 40.0,
                    "clear_sinus_cv_max_exclusive": 0.15,
                },
                "ectopy_detector": _callable_defaults(EctopyDetector),
                "sinus_interpolator": {
                    **_callable_defaults(SinusInterpolator),
                    "max_ectopy_ratio": locked["interpolation_threshold"],
                    "output_clip_rr_sec": [0.3, 2.0],
                    "minimum_normal_beats": 3,
                },
                "af_like_filter": _callable_defaults(AFibFilter),
                "sinus_confidence_score_descriptive_only": _callable_defaults(
                    SinusConfidenceScorer
                ),
            },
            "layer6_features": {
                "rcmse_and_dfa": feature,
                "rcmse_min_rr_required": int(
                    feature["rcmse_min_length"] * max(feature["rcmse_scales"])
                ),
                "rcmse_min_valid_short_scales": MIN_VALID_SHORT_SCALES,
                "rcmse_min_valid_long_scales": MIN_VALID_LONG_SCALES,
                "rcmse_constant_signal_std_epsilon": 1e-10,
                "cxi_ratio_denominator_min": CXI_RATIO_DENOMINATOR_MIN,
                "dfa": {
                    **_callable_defaults(DFACalculator),
                    "alpha1_boxes": [4, 6, 8, 12, 16],
                    "alpha2_boxes": [16, 24, 32, 48, 64],
                    "legacy_boxes": [8, 12, 16, 24, 32, 48, 64],
                    "quality_r_squared_min": 0.95,
                    "quality_slope_range": [0.0, 2.0],
                },
                "feature_quality_valid_scales": {
                    "poor_below": 10,
                    "warning_below": 15,
                },
                "range_flags_only": {
                    "mse_valid_range": quality.mse_valid_range,
                    "dfa_valid_range": quality.dfa_valid_range,
                    "cxi_af_like_threshold": quality.cxi_afib_threshold,
                },
            },
            "layer7_eligibility": {
                "policy_id": ELIGIBILITY_POLICY_ID,
                "thresholds": asdict(eligibility),
                "sinus_primary_coverage": ["fixed_lead_II", "primary_duration_hours", "min_entropy_windows", "min_clock_hours"],
                "sinus_strict_sensitivity_extra_gates": ["min_acceptance_ratio", "sinus_predominance_ratio"],
                "sinus_run_breaks": ["unusable_window", "missing_nominal_index", "nonadjacent_window_start"],
                "aggregation_method": "median",
                "variability_method": "iqr",
            },
        }
    )


def iter_locked_source_paths(root: Path) -> list[Path]:
    root = Path(root).resolve()
    paths = []
    for source_root in LOCKED_SOURCE_ROOTS:
        directory = root / source_root
        if directory.is_dir():
            paths.extend(
                path
                for path in directory.rglob("*.py")
                if "__pycache__" not in path.parts
            )
    model_dir = root / "modules/layer5_rhythm_detection/review_models"
    if model_dir.is_dir():
        paths.extend(path for path in model_dir.glob("*.joblib") if path.is_file())
    return sorted(paths, key=lambda path: path.relative_to(root).as_posix())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_tree_sha256(root: Path, relative_paths: Iterable[str] | None = None) -> str:
    root = Path(root).resolve()
    paths = (
        [root / relative_path for relative_path in sorted(relative_paths)]
        if relative_paths is not None
        else iter_locked_source_paths(root)
    )
    digest = hashlib.sha256()
    for path in paths:
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _differences(expected: Any, actual: Any, path: str = "") -> list[dict]:
    if isinstance(expected, dict) and isinstance(actual, dict):
        differences = []
        for key in sorted(set(expected) | set(actual)):
            child = f"{path}.{key}" if path else str(key)
            if key not in expected:
                differences.append({"path": child, "expected": "<absent>", "actual": actual[key]})
            elif key not in actual:
                differences.append({"path": child, "expected": expected[key], "actual": "<absent>"})
            else:
                differences.extend(_differences(expected[key], actual[key], child))
        return differences
    if isinstance(expected, list) and isinstance(actual, list):
        if expected == actual:
            return []
        return [{"path": path, "expected": expected, "actual": actual}]
    if expected != actual:
        return [{"path": path, "expected": expected, "actual": actual}]
    return []


def validate_formal_code_lock(root: Path) -> dict:
    pass                                                            
    root = Path(root).resolve()
    manifest_path = root / FORMAL_CODE_LOCK_FILENAME
    if not manifest_path.is_file():
        return {
            "status": "fail",
            "formal_code_lock_id": FORMAL_CODE_LOCK_ID,
            "manifest_path": str(manifest_path),
            "checks": {"manifest_present": False},
            "errors": ["formal_code_lock_manifest_missing"],
        }

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError) as exc:
        return {
            "status": "fail",
            "formal_code_lock_id": FORMAL_CODE_LOCK_ID,
            "manifest_path": str(manifest_path),
            "checks": {"manifest_present": True, "manifest_readable": False},
            "errors": [f"formal_code_lock_manifest_unreadable:{type(exc).__name__}"],
        }

    expected_files = manifest.get("source_files", {})
    actual_paths = iter_locked_source_paths(root)
    actual_relatives = [path.relative_to(root).as_posix() for path in actual_paths]
    expected_relatives = sorted(expected_files)
    missing_files = sorted(set(expected_relatives) - set(actual_relatives))
    extra_files = sorted(set(actual_relatives) - set(expected_relatives))
    hash_mismatches = {}
    for relative in sorted(set(expected_relatives) & set(actual_relatives)):
        actual_hash = sha256_file(root / relative)
        expected_hash = expected_files[relative]
        if actual_hash != expected_hash:
            hash_mismatches[relative] = {
                "expected": expected_hash,
                "actual": actual_hash,
            }

    actual_parameters = build_active_parameter_snapshot()
    parameter_differences = _differences(
        _normalize(manifest.get("active_parameters", {})),
        actual_parameters,
    )
    actual_tree_hash = (
        source_tree_sha256(root, actual_relatives) if not missing_files else None
    )
    checks = {
        "manifest_present": True,
        "manifest_readable": True,
        "schema_locked": manifest.get("schema") == FORMAL_CODE_LOCK_SCHEMA,
        "lock_id_locked": manifest.get("formal_code_lock_id") == FORMAL_CODE_LOCK_ID,
        "source_inventory_locked": not missing_files and not extra_files,
        "source_hashes_locked": not hash_mismatches,
        "source_tree_hash_locked": (
            actual_tree_hash is not None
            and actual_tree_hash == manifest.get("source_tree_sha256")
        ),
        "active_parameters_locked": not parameter_differences,
    }
    errors = [name for name, passed in checks.items() if not passed]
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "formal_code_lock_id": FORMAL_CODE_LOCK_ID,
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "source_file_count": len(actual_relatives),
        "source_tree_sha256": actual_tree_hash,
        "checks": checks,
        "missing_files": missing_files,
        "extra_files": extra_files,
        "hash_mismatches": hash_mismatches,
        "parameter_differences": parameter_differences,
        "errors": errors,
    }


def assert_formal_code_lock(root: Path) -> dict:
    report = validate_formal_code_lock(root)
    if report["status"] != "pass":
        details = []
        if report.get("missing_files"):
            details.append(f"missing={report['missing_files'][:5]}")
        if report.get("extra_files"):
            details.append(f"extra={report['extra_files'][:5]}")
        if report.get("hash_mismatches"):
            details.append(
                f"hash_drift={list(report['hash_mismatches'])[:5]}"
            )
        if report.get("parameter_differences"):
            details.append(
                "parameter_drift="
                + str(
                    [
                        item["path"]
                        for item in report["parameter_differences"][:5]
                    ]
                )
            )
        if not details:
            details.append(f"checks={report.get('errors', [])}")
        raise FormalCodeLockError(
            "Formal code/threshold lock failed: " + "; ".join(details)
        )
    return report
