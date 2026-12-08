                      







   

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.pipeline_runner import (
    DURATION_TRUNCATION_TOLERANCE_SECONDS,
    PIPELINE_VERSION,
    create_loader,
    run_layer07,
    sample_ids,
)
from modules.layer7_aggregation.record_eligibility import ELIGIBILITY_POLICY_ID
from modules.core.logger import init_logger
from config.formal_run_profile import (
    FORMAL_RUN_PROFILE,
    assert_formal_config,
)
from config.formal_code_lock import assert_formal_code_lock
from scripts.formal_run_safety import (
    assert_resume_compatible,
    atomic_write_json,
    run_preflight,
    selected_ids_bytes,
    selected_ids_sha256,
    write_batch_state,
)
from scripts.validate_formal_run import validate_formal_run


@dataclass
class EntropyExtractionConfig:
    sampling_mode: str = "all"
    n_per_group: int = 20
    random_seed: int = 20260420
    batch_description: str = "entropy_feature_extraction"
    output_root: str = ""
    data_root: Optional[str] = None
    metadata_excel: str = ""
    lead_name: str = "II"
    window_sec: int = 900
    lambda_param: float = 500.0
    r_factor: float = 0.15
    interpolation_threshold: float = 0.20
    min_length: int = 30
    min_distance: Optional[float] = None
    skip_detrend: bool = True
    n_processes: Optional[int] = 64
    quality_tier: str = "sinus_strict"
    write_window_csv: bool = True
    export_window_rr: bool = True
    export_record_rr_cache: bool = True
    rr_detector_mode: str = "robust"
    rr_chunk_sec: float = 3600.0
    rr_chunk_overlap_sec: float = 10.0
    rr_polarity_mode: str = "auto"
    fallback_leads: tuple[str, ...] = ()
    analysis_policy: str = "dual_track_v2"
    rhythm_classification_policy: str = "non_entropy_v2"
    primary_duration_hours: float = 20.0
    sensitivity_duration_hours: float = 18.0
    analysis_duration_policy: str = "first_24h"
    analysis_duration_hours: float = 24.0
    constant_rr_std_epsilon: float = 1e-8
    interpolation_variance_ratio_min: float = 0.05
    whole_window_evidence_csv: Optional[str] = None
    ecg_ids_file: Optional[str] = None
    resume_dir: Optional[str] = None
    formal_mode: bool = False
    formal_profile_id: str = FORMAL_RUN_PROFILE.profile_id
    strict_input: bool = False
    preflight_only: bool = False


def _build_config(args: argparse.Namespace) -> EntropyExtractionConfig:
    min_distance = (
        FORMAL_RUN_PROFILE.locked_config["min_distance"]
        if args.formal_mode and args.min_distance == "auto"
        else None
        if args.min_distance == "auto"
        else float(args.min_distance)
    )
    return EntropyExtractionConfig(
        sampling_mode=args.sampling_mode,
        n_per_group=args.n_per_group,
        random_seed=args.random_seed,
        batch_description=args.batch_description,
        output_root=args.output_root,
        data_root=args.data_root,
        metadata_excel=args.metadata_excel,
        lead_name=args.lead_name,
        window_sec=args.window_sec,
        lambda_param=args.lambda_param,
        r_factor=args.r_factor,
        interpolation_threshold=args.interpolation_threshold,
        min_length=args.min_length,
        min_distance=min_distance,
        skip_detrend=not args.enable_deprecated_detrend,
        n_processes=args.n_processes,
        quality_tier=args.quality_tier,
        write_window_csv=not args.no_window_csv,
        export_window_rr=not args.no_window_rr_export,
        export_record_rr_cache=not args.no_record_rr_cache,
        rr_detector_mode=args.rr_detector_mode,
        rr_chunk_sec=args.rr_chunk_sec,
        rr_chunk_overlap_sec=args.rr_chunk_overlap_sec,
        rr_polarity_mode=args.rr_polarity_mode,
        fallback_leads=tuple(
            lead.strip() for lead in args.fallback_leads.split(",") if lead.strip()
        ),
        analysis_policy=args.analysis_policy,
        rhythm_classification_policy=args.rhythm_classification_policy,
        primary_duration_hours=args.primary_duration_hours,
        sensitivity_duration_hours=args.sensitivity_duration_hours,
        analysis_duration_policy=args.analysis_duration_policy,
        analysis_duration_hours=args.analysis_duration_hours,
        constant_rr_std_epsilon=args.constant_rr_std_epsilon,
        interpolation_variance_ratio_min=args.interpolation_variance_ratio_min,
        whole_window_evidence_csv=args.whole_window_evidence_csv,
        ecg_ids_file=args.ecg_ids_file,
        resume_dir=args.resume_dir,
        formal_mode=args.formal_mode,
        formal_profile_id=FORMAL_RUN_PROFILE.profile_id,
        strict_input=bool(args.strict_input or args.formal_mode),
        preflight_only=args.preflight_only,
    )


def _resolve_min_distance(batch_dir: Path, loader, config_formal, cfg: EntropyExtractionConfig) -> tuple[float, dict | None]:
    if cfg.min_distance is not None:
        print(f"  [Layer 1.5] Skipped (manual min_distance = {cfg.min_distance})")
        return cfg.min_distance, {
            "status": "manual_fixed_value",
            "final_params": None,
            "manual_min_distance": cfg.min_distance,
        }

    if cfg.formal_mode:
        raise RuntimeError("Formal mode requires the fixed min_distance from its locked profile")

    from modules.layer1_5_parameter_calibration import run_calibration, load_calibration_cache
    from modules.layer1_5_parameter_calibration.pipeline_integration import save_calibration

    calibrated_min_distance = 0.30
    calib_result = None
    detector_config = {
        "mode": cfg.rr_detector_mode,
        "chunk_sec": float(cfg.rr_chunk_sec),
        "chunk_overlap_sec": float(cfg.rr_chunk_overlap_sec),
        "polarity_mode": cfg.rr_polarity_mode,
    }
    calibration_cfg = config_formal.calibration
    calibration_cfg.rr_detector_mode = cfg.rr_detector_mode
    calibration_cfg.rr_chunk_sec = cfg.rr_chunk_sec
    calibration_cfg.rr_chunk_overlap_sec = cfg.rr_chunk_overlap_sec
    calibration_cfg.rr_polarity_mode = cfg.rr_polarity_mode

    cache_namespace = f"{cfg.rr_detector_mode}_{cfg.rr_polarity_mode}"
    global_cache_path = str(
        Path(cfg.output_root) / "calibration" / cache_namespace / "calibrated_params.json"
    )
    batch_cache_path = str(
        batch_dir / "calibration" / cache_namespace / "calibrated_params.json"
    )

    cached = (
        load_calibration_cache(
            global_cache_path,
            current_metadata=loader.locator.metadata,
            expected_detector_config=detector_config,
        )
        if config_formal.calibration.use_cache_if_exists
        else None
    )
    if cached is not None:
        print(f"  [Layer 1.5] Using global cache: {global_cache_path}")
        calib_result = cached
        save_calibration(calib_result, batch_cache_path)
    else:
        try:
            calib_seed = getattr(config_formal.calibration, "random_seed", "<default>")
            print("  [Layer 1.5] Running calibration (no valid global cache)...")
            print(f"  [Layer 1.5] Calibration seed={calib_seed}")
            calib_result = run_calibration(loader, config_formal.calibration)
            save_calibration(calib_result, global_cache_path)
            save_calibration(calib_result, batch_cache_path)
        except Exception as exc:
            print(f"  [Layer 1.5] Calibration failed ({exc}), using default 0.30")
            traceback.print_exc()
            calib_result = {
                "status": "fallback_default_after_calibration_error",
                "error": f"{type(exc).__name__}: {exc}",
                "final_params": {
                    "min_distance_base": 0.32,
                    "high_quality": 0.30,
                    "medium_quality": 0.32,
                    "low_quality": 0.34,
                },
            }

    if calib_result and "final_params" in calib_result:
        calibrated_min_distance = calib_result["final_params"].get("high_quality", 0.30)
    print(f"  [Layer 1.5] min_distance = {calibrated_min_distance:.3f}")
    return calibrated_min_distance, calib_result


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_code_tree(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _package_versions() -> dict:
    versions = {}
    for package in ("numpy", "pandas", "scipy", "numba", "neurokit2", "wfdb", "openpyxl"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _select_ecg_ids(loader, cfg: EntropyExtractionConfig) -> list:
    if cfg.ecg_ids_file:
        path = Path(cfg.ecg_ids_file)
        if path.suffix.lower() == ".json":
            values = json.loads(path.read_text(encoding="utf-8"))
        else:
            values = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
        requested = [str(value).strip() for value in values if str(value).strip()]
        available = set(loader.locator.metadata.index.astype(str))
        missing = [value for value in requested if value not in available]
        if missing:
            raise ValueError(f"ECG IDs absent from metadata: {missing[:10]}")
        return requested
    if cfg.sampling_mode == "all":
        return list(loader.locator.metadata.index)
    if cfg.sampling_mode == "n_per_group":
        return sample_ids(loader, cfg.n_per_group, cfg.random_seed)
    raise ValueError(f"Unsupported sampling_mode: {cfg.sampling_mode}")


def run_entropy_extraction(cfg: EntropyExtractionConfig) -> dict:
    if cfg.resume_dir:
        raise ValueError("Resume is disabled in this formal build; use a new output directory")
    total_t0 = time.time()
    formal_code_lock_report = None
    if cfg.formal_mode:
        if cfg.formal_profile_id != FORMAL_RUN_PROFILE.profile_id:
            raise ValueError(
                f"Unknown formal profile: {cfg.formal_profile_id!r}; "
                f"expected {FORMAL_RUN_PROFILE.profile_id!r}"
            )
        if cfg.sampling_mode != "all":
            raise ValueError("Formal mode requires sampling_mode='all'; use ecg_ids_file for validation subsets")
        if not cfg.strict_input:
            raise ValueError("Formal mode requires strict_input=True")
        assert_formal_config(cfg)
        formal_code_lock_report = assert_formal_code_lock(ROOT)
    elif cfg.preflight_only:
        raise ValueError("preflight_only is available only with formal_mode=True")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_dir = (
        Path(cfg.resume_dir)
        if cfg.resume_dir
        else Path(cfg.output_root) / f"{ts}_{cfg.batch_description}"
    )
    batch_dir.mkdir(parents=True, exist_ok=False)

    print("=" * 70)
    print(f"ENTROPY FEATURE EXTRACTION: {cfg.batch_description}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Sampling: {cfg.sampling_mode}")
    print(f"Lead: {cfg.lead_name}, Window: {cfg.window_sec}s")
    print(f"Batch dir: {batch_dir}")
    print("=" * 70)

    loader, config_formal = create_loader(
        data_root=cfg.data_root,
        metadata_excel=cfg.metadata_excel,
    )
    print(f"Loader ready: {len(loader.locator.metadata)} records")

    ids = _select_ecg_ids(loader, cfg)
    print(f"Selected {len(ids)} ECG records")
    manifest_path = batch_dir / "run_manifest.json"
    selected_ids_path = batch_dir / "selected_ecg_ids.json"
    config_path = batch_dir / "entropy_extraction_config.json"
    metadata_path = Path(cfg.metadata_excel)
    metadata_hash = _sha256_file(metadata_path)
    code_hash = (
        formal_code_lock_report["source_tree_sha256"]
        if formal_code_lock_report is not None
        else _sha256_code_tree(ROOT)
    )
    manifest = {
        "pipeline_version": PIPELINE_VERSION,
        "eligibility_policy_id": ELIGIBILITY_POLICY_ID,
        "formal_mode": bool(cfg.formal_mode),
        "formal_profile_id": cfg.formal_profile_id if cfg.formal_mode else None,
        "formal_profile": FORMAL_RUN_PROFILE.as_dict() if cfg.formal_mode else None,
        "formal_code_lock_id": (
            formal_code_lock_report["formal_code_lock_id"]
            if formal_code_lock_report is not None
            else None
        ),
        "formal_code_lock_manifest_sha256": (
            formal_code_lock_report["manifest_sha256"]
            if formal_code_lock_report is not None
            else None
        ),
        "formal_code_lock": formal_code_lock_report,
        "duration_truncation_tolerance_seconds": DURATION_TRUNCATION_TOLERANCE_SECONDS,
        "created_at": datetime.now().isoformat(),
        "command": sys.argv,
        "whole_window_evidence_sha256": _sha256_file(Path(cfg.whole_window_evidence_csv)) if cfg.whole_window_evidence_csv else None,
        "working_directory": str(Path.cwd()),
        "interpreter": sys.executable,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "packages": _package_versions(),
        "code_root": str(ROOT),
        "code_sha256": code_hash,
        "metadata_excel": str(metadata_path.resolve()),
        "metadata_sha256": metadata_hash,
        "data_root": str(Path(cfg.data_root).resolve()) if cfg.data_root else None,
        "n_selected": len(ids),
        "selected_ids_sha256": selected_ids_sha256(ids),
        "calibration": None,
        "config": asdict(cfg),
        "attempt_history": [],
    }

    attempt_history = []
    if cfg.resume_dir:
        if not manifest_path.is_file():
            raise RuntimeError(f"Resume manifest is missing: {manifest_path}")
        try:
            previous_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError, TypeError) as exc:
            raise RuntimeError(f"Resume manifest is unreadable: {manifest_path}") from exc
        assert_resume_compatible(previous_manifest, manifest)
        attempt_history = list(previous_manifest.get("attempt_history", []))
        attempt_history.append(
            {key: value for key, value in previous_manifest.items() if key != "attempt_history"}
        )
        manifest["attempt_history"] = attempt_history

    init_logger(str(batch_dir / "logs"), ts)

    if cfg.formal_mode:
        preflight = run_preflight(
            loader=loader,
            data_root=cfg.data_root,
            metadata_sha256=metadata_hash,
            output_path=batch_dir / "formal_preflight.json",
            lead_name=cfg.lead_name,
            profile=FORMAL_RUN_PROFILE,
        )
        manifest["preflight"] = preflight
        if preflight["status"] != "pass":
            selected_ids_path.write_bytes(selected_ids_bytes(ids))
            atomic_write_json(config_path, asdict(cfg))
            manifest["failed_at"] = datetime.now().isoformat()
            manifest["error"] = "formal_preflight_failed"
            atomic_write_json(manifest_path, manifest)
            write_batch_state(
                batch_dir,
                "failed",
                failed_at=manifest["failed_at"],
                reason="formal_preflight_failed",
            )
            failed_checks = [
                name for name, passed in preflight["checks"].items() if not passed
            ]
            raise RuntimeError(f"Formal preflight failed: {', '.join(failed_checks)}")

    calibrated_min_distance, calib_result = _resolve_min_distance(
        batch_dir, loader, config_formal, cfg
    )
    manifest["calibration"] = calib_result
    selected_ids_path.write_bytes(selected_ids_bytes(ids))
    atomic_write_json(config_path, asdict(cfg))
    atomic_write_json(manifest_path, manifest)

    if cfg.preflight_only:
        result = {
            "status": "preflight_pass",
            "pipeline_version": PIPELINE_VERSION,
            "formal_profile_id": cfg.formal_profile_id,
            "batch_dir": str(batch_dir),
            "n_selected": len(ids),
            "preflight": manifest.get("preflight"),
        }
        atomic_write_json(batch_dir / "entropy_extraction_summary.json", result)
        write_batch_state(
            batch_dir,
            "preflight_completed",
            completed_at=datetime.now().isoformat(),
            n_selected=len(ids),
        )
        return result

    started_at = datetime.now().isoformat()
    write_batch_state(
        batch_dir,
        "running",
        started_at=started_at,
        pipeline_version=PIPELINE_VERSION,
        formal_profile_id=cfg.formal_profile_id if cfg.formal_mode else None,
        n_selected=len(ids),
    )

    try:
        result = run_layer07(
            loader,
            ids,
            str(batch_dir / "stage1_layer07"),
            lead_name=cfg.lead_name,
            window_sec=cfg.window_sec,
            batch_description=cfg.batch_description,
            lambda_param=cfg.lambda_param,
            r_factor=cfg.r_factor,
            interpolation_threshold=cfg.interpolation_threshold,
            min_length=cfg.min_length,
            min_distance=calibrated_min_distance,
            calibrated_min_distance_params=(
                calib_result.get("final_params") if calib_result else None
            ),
            n_processes=cfg.n_processes,
            skip_detrend=cfg.skip_detrend,
            quality_tier=cfg.quality_tier,
            feature_mode="full",
            whole_window_evidence_csv=cfg.whole_window_evidence_csv,
            write_window_csv=cfg.write_window_csv,
            export_window_rr=cfg.export_window_rr,
            export_record_rr_cache=cfg.export_record_rr_cache,
            rr_detector_mode=cfg.rr_detector_mode,
            rr_chunk_sec=cfg.rr_chunk_sec,
            rr_chunk_overlap_sec=cfg.rr_chunk_overlap_sec,
            rr_polarity_mode=cfg.rr_polarity_mode,
            fallback_leads=list(cfg.fallback_leads),
            analysis_policy=cfg.analysis_policy,
            rhythm_classification_policy=cfg.rhythm_classification_policy,
            primary_duration_hours=cfg.primary_duration_hours,
            sensitivity_duration_hours=cfg.sensitivity_duration_hours,
            analysis_duration_policy=cfg.analysis_duration_policy,
            analysis_duration_hours=cfg.analysis_duration_hours,
            constant_rr_std_epsilon=cfg.constant_rr_std_epsilon,
            interpolation_variance_ratio_min=cfg.interpolation_variance_ratio_min,
            resume=bool(cfg.resume_dir),
            strict_input=cfg.strict_input,
        )
        result["elapsed_sec"] = time.time() - total_t0
        result["calibrated_min_distance"] = calibrated_min_distance
        result["calib_result"] = calib_result
        result["n_selected"] = len(ids)
        result["formal_profile_id"] = cfg.formal_profile_id if cfg.formal_mode else None
        atomic_write_json(batch_dir / "entropy_extraction_summary.json", result)

        if cfg.formal_mode:
            acceptance = validate_formal_run(batch_dir, raise_on_failure=True)
            result["formal_run_acceptance"] = acceptance
            atomic_write_json(batch_dir / "entropy_extraction_summary.json", result)

        manifest["completed_at"] = datetime.now().isoformat()
        manifest["elapsed_sec"] = result["elapsed_sec"]
        manifest["result_summary"] = {
            key: result.get(key)
            for key in (
                "n_records",
                "n_success",
                "n_fail",
                "n_computation_success",
                "n_computation_fail",
                "n_processed_this_run",
                "n_resumed_skipped",
                "n_windows",
                "n_candidate_windows",
                "n_nominal_windows",
                "n_rr_exported",
                "n_record_rr_cached",
            )
        }
        atomic_write_json(manifest_path, manifest)
        write_batch_state(
            batch_dir,
            "completed",
            completed_at=manifest["completed_at"],
            elapsed_sec=result["elapsed_sec"],
            n_records=result.get("n_records"),
            n_success=result.get("n_success"),
            n_fail=result.get("n_fail"),
        )
    except Exception as exc:
        manifest["failed_at"] = datetime.now().isoformat()
        manifest["elapsed_sec"] = time.time() - total_t0
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        atomic_write_json(manifest_path, manifest)
        write_batch_state(
            batch_dir,
            "failed",
            failed_at=manifest["failed_at"],
            elapsed_sec=manifest["elapsed_sec"],
            reason=manifest["error"],
        )
        raise

    print("\nEntropy extraction done:")
    print(f"  n_success={result.get('n_success')}, n_fail={result.get('n_fail')}")
    print(f"  n_windows={result.get('n_windows')}")
    print(f"  window_csv={result.get('window_csv')}")
    print(f"  subject_csv={result.get('subject_csv')}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="V3.1 Layers 1–7: segment-first entropy with reviewed-window admission")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--metadata-excel", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--batch-description", default="entropy_feature_extraction")
    parser.add_argument(
        "--formal-mode",
        action="store_true",
        help=f"Lock the {FORMAL_RUN_PROFILE.expected_record_count}-record segment-first profile, run full preflight, and require output acceptance",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Run the real formal preflight without computing entropy",
    )
    parser.add_argument(
        "--strict-input",
        action="store_true",
        help="Require valid HEA datetime, sampling rate, duration, lead count, and primary lead",
    )
    parser.add_argument("--sampling-mode", choices=["all", "n_per_group"], default="all")
    parser.add_argument("--n-per-group", type=int, default=20)
    parser.add_argument("--lead-name", default="II")
    parser.add_argument("--window-sec", type=int, default=900)
    parser.add_argument("--lambda-param", type=float, default=500.0)
    parser.add_argument("--r-factor", type=float, default=0.15)
    parser.add_argument("--interpolation-threshold", type=float, default=0.20)
    parser.add_argument("--min-length", type=int, default=30)
    parser.add_argument("--min-distance", default="auto")
    parser.add_argument("--n-processes", type=int, default=64)
    parser.add_argument("--quality-tier", default="sinus_strict")
    parser.add_argument(
        "--analysis-policy",
        choices=["dual_track_v2", "legacy_sinus_strict"],
        default="dual_track_v2",
    )
    parser.add_argument(
        "--rhythm-classification-policy",
        choices=["non_entropy_v2", "legacy_entropy_rules"],
        default="non_entropy_v2",
    )
    parser.add_argument("--primary-duration-hours", type=float, default=20.0)
    parser.add_argument("--sensitivity-duration-hours", type=float, default=18.0)
    parser.add_argument(
        "--analysis-duration-policy",
        choices=["first_24h", "full_record"],
        default="first_24h",
    )
    parser.add_argument("--analysis-duration-hours", type=float, default=24.0)
    parser.add_argument("--constant-rr-std-epsilon", type=float, default=1e-8)
    parser.add_argument(
        "--interpolation-variance-ratio-min", type=float, default=0.05
    )
    parser.add_argument(
        "--resume-dir",
        default=None,
        help="Disabled in this formal build; rerun failed batches in a new directory",
    )
    parser.add_argument(
        "--rr-detector-mode", choices=["robust", "legacy"], default="robust"
    )
    parser.add_argument("--rr-chunk-sec", type=float, default=3600.0)
    parser.add_argument("--rr-chunk-overlap-sec", type=float, default=10.0)
    parser.add_argument(
        "--rr-polarity-mode",
        choices=["auto", "positive", "negative"],
        default="auto",
    )
    parser.add_argument(
        "--fallback-leads",
        default="",
        help="Comma-separated fallback leads tried only after the primary lead fails, e.g. I,III,V5",
    )
    parser.add_argument("--enable-deprecated-detrend", action="store_true")
    parser.add_argument("--no-window-csv", action="store_true")
    parser.add_argument("--no-window-rr-export", action="store_true")
    parser.add_argument("--no-record-rr-cache", action="store_true")
    parser.add_argument("--random-seed", type=int, default=20260420)
    parser.add_argument(
        "--ecg-ids-file",
        default=None,
        help="Optional JSON or one-ID-per-line file overriding random/all sampling",
    )
    parser.add_argument("--whole-window-evidence-csv", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = _build_config(args)
    if cfg.formal_mode:
        assert_formal_config(cfg)
    if args.dry_run:
        print(json.dumps(asdict(cfg), indent=2, ensure_ascii=False))
        return
    run_entropy_extraction(cfg)


if __name__ == "__main__":
    main()
