                      
                                                                      

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.layer5_rhythm_detection.window_review import CLASS_NAMES, REVIEW_COLUMNS
from modules.layer3_segmentation.peak_coverage import (
    MAX_PEAK_GAP_SECONDS, PEAK_COVERAGE_COLUMNS,
)
from modules.layer7_aggregation import iter_record_rr, iter_records
from modules.layer7_aggregation.record_eligibility import RecordEligibilityEvaluator
from modules.layer7_aggregation.segment_first import (
    SINUS_TRACK, STATUS_FLAGS, WINDOW_FLAGS, annotate_windows,
)
from scripts.formal_run_safety import atomic_write_json


EXPECTED_TRACKS = {
    "all_entropy_tracks",
    "sinus_primary_v2",
    "af_like_exploratory_v3",
}
FATAL_RECORD_STATUSES = {"load_failed", "record_error", "missing_record_datetime"}
COMPLETED_RECORD_STATUSES = {"success", "no_entropy_eligible_windows", "rr_extraction_failed"}


def validate_formal_run(
    batch_dir: str | Path,
    *,
    report_path: str | Path | None = None,
    raise_on_failure: bool = False,
) -> dict:
    batch = Path(batch_dir).resolve()
    stage = batch / "stage1_layer07"
    selected_path = batch / "selected_ecg_ids.json"
    selected_ids = [str(value) for value in _load_json(selected_path)]
    selected_set = set(selected_ids)

    checks: dict[str, dict[str, Any]] = {}

    def check(name: str, passed: bool, **details: Any) -> None:
        checks[name] = {"pass": bool(passed), **details}

    check(
        "selected_ids_unique",
        len(selected_ids) == len(selected_set),
        n_selected=len(selected_ids),
        n_unique=len(selected_set),
    )

    status = _read_csv(stage / "logs" / "record_processing_status.csv")
    status_ids = _id_set(status)
    check("status_one_row_per_selected_id", _one_row_per_id(status, selected_set), n_rows=len(status))
    check(
        "status_covers_selected_ids",
        status_ids == selected_set,
        missing=sorted(selected_set - status_ids)[:20],
        extra=sorted(status_ids - selected_set)[:20],
    )
    fatal_rows = (
        status[status.get("status", pd.Series(index=status.index, dtype=object)).isin(FATAL_RECORD_STATUSES)]
        if not status.empty
        else status
    )
    check(
        "no_fatal_record_errors",
        fatal_rows.empty,
        n_fatal=int(len(fatal_rows)),
        examples=(
            fatal_rows[[column for column in ("ecg_id", "status", "error") if column in fatal_rows]]
            .head(20)
            .to_dict("records")
            if not fatal_rows.empty
            else []
        ),
    )
    check(
        "records_have_completed_terminal_status",
        "status" in status and status["status"].isin(COMPLETED_RECORD_STATUSES).all(),
    )
    required_status_fields = {
        *STATUS_FLAGS,
        "eligible_primary_analysis",
        "eligible_primary_18h_sensitivity",
        "eligible_all_rhythm_20h_sensitivity",
        "eligible_all_rhythm_sensitivity",
    }
    check(
        "status_has_explicit_eligibility_fields",
        required_status_fields.issubset(status.columns),
        missing=sorted(required_status_fields - set(status.columns)),
    )

    eligibility = _read_csv(stage / "subjects" / "record_eligibility.csv")
    eligibility_ids = _id_set(eligibility)
    track_sets = (
        eligibility.groupby(eligibility["ecg_id"].astype(str))["analysis_track"]
        .agg(lambda values: set(values.astype(str)))
        .to_dict()
        if {"ecg_id", "analysis_track"}.issubset(eligibility.columns)
        else {}
    )
    bad_tracks = {
        ecg_id: sorted(values)
        for ecg_id, values in track_sets.items()
        if values != EXPECTED_TRACKS
    }
    check(
        "eligibility_three_tracks_per_selected_id",
        eligibility_ids == selected_set
        and len(eligibility) == 3 * len(selected_ids)
        and not bad_tracks,
        n_rows=len(eligibility),
        bad_track_examples=dict(list(bad_tracks.items())[:20]),
    )
    required_eligibility_fields = {
        *STATUS_FLAGS,
        "eligible_primary_analysis",
        "eligible_primary_18h_sensitivity",
        "eligible_all_rhythm_20h_sensitivity",
        "threshold_primary_duration_hours",
        "threshold_sensitivity_duration_hours",
    }
    check(
        "eligibility_has_locked_fields",
        required_eligibility_fields.issubset(eligibility.columns),
        missing=sorted(required_eligibility_fields - set(eligibility.columns)),
    )

    audit = _read_csv(stage / "windows" / "window_audit.csv")
    audit_ids = _id_set(audit)
    check(
        "window_audit_ids_are_selected",
        audit_ids.issubset(selected_set),
        extra=sorted(audit_ids - selected_set)[:20],
        n_rows=len(audit),
    )
    expected_nominal = _numeric_sum(status, "n_nominal_windows")
    check(
        "window_audit_count_matches_status",
        len(audit) == expected_nominal,
        n_audit_rows=len(audit),
        status_nominal_sum=expected_nominal,
    )

    windows = _read_csv(stage / "windows" / "window_features.csv")
    entropy_count = _boolean_sum(audit, "entropy_eligible")
    check(
        "window_feature_count_matches_audit",
        len(windows) == entropy_count,
        n_window_features=len(windows),
        n_entropy_eligible=entropy_count,
    )
    check(
        "window_features_have_no_infinity",
        not _has_infinity(windows),
        n_rows=len(windows),
    )

    _check_segment_first(audit, windows, eligibility, status, check)
    _check_rhythm_review(audit, check)
    _check_peak_coverage(audit, check)
    _check_execution_accounting(
        status, audit, _read_csv(stage / "logs" / "rr_extraction_qc.csv"), check,
    )

    subjects = _read_csv(stage / "subjects" / "subject_features.csv")
    success_ids = _status_success_ids(status)
    subject_ids = _id_set(subjects)
    check(
        "subject_ids_match_success_status",
        subject_ids == success_ids,
        missing=sorted(success_ids - subject_ids)[:20],
        extra=sorted(subject_ids - success_ids)[:20],
    )
    check(
        "subject_features_have_no_infinity",
        not _has_infinity(subjects),
        n_rows=len(subjects),
    )
    check(
        "subject_record_track_keys_unique",
        subjects.empty or (
            {"ecg_id", "analysis_track"}.issubset(subjects)
            and not subjects[["ecg_id", "analysis_track"]].isna().any().any()
            and not subjects.duplicated(["ecg_id", "analysis_track"]).any()
        ),
    )

    record_stream_path = stage / "records" / "record_rr_cache.pklstream"
    record_stream = _inspect_pickle_stream(
        record_stream_path,
        iter_record_rr,
        key_builder=lambda row: str(row.get("ecg_id")),
    )
    record_stream_keys = set(record_stream.pop("keys"))
    expected_record_cache_ids = (
        set(status.loc[status["selected_lead"].notna(), "ecg_id"].astype(str))
        if {"ecg_id", "selected_lead"}.issubset(status.columns)
        else set()
    )
    check(
        "record_rr_cache_integrity",
        (record_stream["readable"] or (
            not expected_record_cache_ids and record_stream["error"] == "missing_file"
        ))
        and not record_stream["duplicate_keys"]
        and record_stream_keys == expected_record_cache_ids,
        **record_stream,
        expected_n_records=len(expected_record_cache_ids),
        missing_ids=sorted(expected_record_cache_ids - record_stream_keys)[:20],
        extra_ids=sorted(record_stream_keys - expected_record_cache_ids)[:20],
    )

    window_stream_path = stage / "windows" / "window_rr_final.pklstream"
    window_stream = _inspect_pickle_stream(
        window_stream_path,
        iter_records,
        key_builder=lambda row: (
            str(row.get("ecg_id")),
            str(row.get("analysis_track")),
            int(row.get("window_idx", -1)),
        ),
    )
    window_stream_keys = set(window_stream.pop("keys"))
    expected_window_stream_keys = (
        set(zip(windows["ecg_id"].astype(str), windows["analysis_track"].astype(str),
                windows["window_idx"].astype(int)))
        if {"ecg_id", "analysis_track", "window_idx"}.issubset(windows) else set()
    )
    check(
        "window_rr_stream_integrity",
        (window_stream["readable"] or (
            windows.empty and window_stream["error"] == "missing_file"
        ))
        and not window_stream["duplicate_keys"]
        and window_stream["n_records"] == len(windows)
        and window_stream_keys == expected_window_stream_keys,
        **window_stream,
        expected_n_records=len(windows),
    )

    summary_path = batch / "entropy_extraction_summary.json"
    summary = _load_json(summary_path) if summary_path.is_file() else {}
    summary_matches = bool(summary) and all(
        int(summary.get(field, -1)) == expected
        for field, expected in {
            "n_records": len(status),
            "n_windows": len(windows),
            "n_nominal_windows": len(audit),
        }.items()
    )
    check(
        "summary_counts_match_outputs",
        summary_matches,
        summary_counts={
            field: summary.get(field)
            for field in ("n_records", "n_windows", "n_nominal_windows")
        },
    )

    passed = all(item["pass"] for item in checks.values())
    report = {
        "status": "pass" if passed else "fail",
        "batch_dir": str(batch),
        "checks": checks,
        "counts": {
            "selected_records": len(selected_ids),
            "status_records": len(status),
            "fatal_record_errors": len(fatal_rows),
            "window_audit_rows": len(audit),
            "window_feature_rows": len(windows),
            "subject_rows": len(subjects),
            "eligibility_rows": len(eligibility),
            "record_rr_cache_records": record_stream["n_records"],
            "window_rr_records": window_stream["n_records"],
        },
    }
    destination = Path(report_path) if report_path else batch / "formal_run_acceptance.json"
    atomic_write_json(destination, report)
    if raise_on_failure and not passed:
        failed = [name for name, item in checks.items() if not item["pass"]]
        raise RuntimeError(f"Formal run acceptance failed: {', '.join(failed)}")
    return report


def _matching_values(actual: pd.DataFrame, expected: pd.DataFrame) -> bool:
    try:
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=True)
    except AssertionError:
        return False
    return True


def _check_rhythm_review(audit, check):
    fields = {*REVIEW_COLUMNS, "review_source", "start_time", "end_time", "layer3_eligible",
              "rhythm_type", "entropy_eligible", "sinus_entropy_usable"}
    missing = sorted(fields - set(audit.columns))
    check("window_review_schema", not missing, missing=missing)
    if missing:
        return
    initial = audit.get("initial_rhythm", audit["rhythm_type"])
    classified = audit["layer3_eligible"].eq(True) & initial.notna()
    gray = classified & initial.eq("Uncertain")
    known = classified & ~gray
    source = audit["review_source"]
    call = audit["review_rhythm"]
    unavailable = source.eq("insufficient_rr_for_review")
    scored = source.eq("minute_then_triage5")
    score_fields = ["review_sinus_score", "review_af_score", "review_mixed_score"]
    support = audit.loc[scored, score_fields]
    valid_scores = np.isfinite(support.to_numpy(dtype=float)).all()
    valid_scores &= np.isclose(support.sum(axis=1), 1.0).all()
    valid_scores &= support.ge(0).all().all() and support.le(1).all().all()
    minutes = audit.loc[scored, "review_valid_minutes"]
    check(
        "window_review_calls_accounted",
        scored.eq(gray & ~unavailable).all() and unavailable.le(gray).all()
        and source[known].eq("baseline_rule").all()
        and call[known].eq(audit.loc[known, "rhythm_type"]).all()
        and call[unavailable].eq("Uncertain").all()
        and source[~classified].eq("not_classifiable").all() and call[~classified].isna().all()
        and audit.loc[scored, list(REVIEW_COLUMNS[:3])].isin([*CLASS_NAMES, "Uncertain"]).all().all()
        and valid_scores and minutes.isin(range(16)).all()
        and audit.loc[~scored, score_fields].isna().all().all(),
        n_classified=int(classified.sum()), n_gray=int(gray.sum()), n_scored=int(scored.sum()),
        n_insufficient_rr=int(unavailable.sum()),
    )
    # Reconstruct the final call independently of the production decision helper.
    # These are stored minute conclusions, not a new clinical/model evaluation.
    expected = audit.loc[scored, "review_minute_agreement"].astype(object).copy()
    expected_triage = pd.Series("Uncertain", index=expected.index, dtype=object)
    if valid_scores and not support.empty:
        scores = support.to_numpy(dtype=float)
        # np.argmax uses the first class in frozen CLASS_NAMES for ties.
        winner = np.asarray(CLASS_NAMES)[np.argmax(scores, axis=1)]
        expected_triage.loc[:] = np.where(scores.max(axis=1) >= .68, winner, "Uncertain")
    expected.loc[expected.eq("Uncertain")] = expected_triage.loc[expected.eq("Uncertain")]
    check(
        "window_review_final_decisions_reproducible",
        valid_scores and expected.isin([*CLASS_NAMES, "Uncertain"]).all()
        and audit.loc[scored, "review_rhythm"].eq(expected).all(),
        n_scored=int(scored.sum()),
        n_mismatches=int((~audit.loc[scored, "review_rhythm"].eq(expected)).sum()),
    )
    # Old fixtures and pre-revision batches have no operational review route.
    if "initial_rhythm" not in audit:
        check("gray_review_excluded_from_entropy",
              not audit.loc[gray, ["entropy_eligible", "sinus_entropy_usable"]].eq(True).any().any())
    else:
        released = gray & audit.entropy_eligible.eq(True)
        check("initial_rhythm_present_on_classifiable_windows", initial.notna().eq(audit["rhythm_type"].notna()).all())
        independent = audit.review_evidence_id.notna()
        corroborated = ((~independent & audit.review_minute_agreement.eq(call)
                         & audit.review_disposition.eq("minute_supported"))
                        | (independent & audit.review_evidence_label.eq(call)
                           & audit.review_disposition.eq("waveform_confirmed")))
        check("review_evidence_required_for_admission", corroborated[released].all())
        technical = audit.feature_qc_pass.eq(True) & gray & call.isin(["Sinus", "AFib"])
        check("review_qc_and_admission_accounted", released.equals(technical & corroborated))
        check("effective_rhythm_matches_review", audit.loc[classified, "rhythm_type"].eq(call[classified]).all())
        check("review_release_completed_qc",
              (scored & call.isin(["Sinus", "AFib"]) & audit.rhythm_quality.eq("accepted")
               & audit.layer6_input_eligible.eq(True) & audit.rcmse_quality.eq("valid")
               & audit.reject_reason.fillna("").eq(""))[released].all()
              and audit.loc[released & call.eq("Sinus"), "sinus_entropy_usable"].eq(True).all()
              and audit.loc[released & call.eq("AFib"), "analysis_track"].eq("af_like_exploratory_v3").all())
    start = audit["review_5min_start_sec"]
    end = audit["review_5min_end_sec"]
    present = start.notna()
    within_parent = start.ge(audit["start_time"]) & end.le(audit["end_time"])
    check(
        "review_five_minute_bounds",
        present.eq(end.notna()).all()
        and (scored & within_parent & (end - start).eq(300))[present].all(),
        n_candidates=int(present.sum()),
    )


def _check_segment_first(audit, windows, eligibility, status, check):
    """Reconstruct segment masks, continuity, and record decisions from nominal windows."""
    keys = ["ecg_id", "window_idx"]
    flags = [*STATUS_FLAGS, "eligible_primary_analysis", "eligible_primary_18h_sensitivity"]
    record_fields = [*flags, "n_entropy_eligible_windows", "n_entropy_eligible_clock_hours"]
    audit_fields = {
        *keys, *WINDOW_FLAGS, "start_time", "clock_hour", "layer3_eligible",
        "rhythm_type", "analysis_track", "entropy_eligible", "primary_lead", "selected_lead",
        "peak_coverage_pass",
    }
    feature_fields = [*keys, "analysis_track", *WINDOW_FLAGS]
    if windows.empty:
        windows = windows.reindex(columns=list(dict.fromkeys([*windows.columns, *feature_fields])))
    required = {
        "audit": (audit_fields, audit),
        "features": (set(feature_fields), windows),
        "eligibility": ({"ecg_id", "analysis_track", "analysis_duration_seconds", *record_fields}, eligibility),
        "status": ({"ecg_id", *flags}, status),
    }
    missing = {name: sorted(fields - set(frame)) for name, (fields, frame) in required.items()}
    ready = not any(missing.values())
    check("segment_first_output_schema", ready, missing=missing)
    if not ready:
        return

    sinus = eligibility.loc[eligibility["analysis_track"].eq(SINUS_TRACK)].set_index("ecg_id")
    status = status.set_index("ecg_id")
    valid_keys = (
        not audit[keys].isna().any().any() and not audit.duplicated(keys).any()
        and not windows[keys].isna().any().any() and not windows.duplicated(keys).any()
        and sinus.index.is_unique and status.index.is_unique
        and set(sinus.index) == set(status.index)
    )
    check("segment_first_distinct_window_and_record_keys", valid_keys)
    if not valid_keys:
        return

    audit = audit.loc[:, sorted(audit_fields)]
    by_record = audit.groupby("ecg_id", sort=False)
    evaluator = RecordEligibilityEvaluator()
    bad_masks = 0
    bad_records = 0
    for ecg_id, record in sinus.iterrows():
        nominal = by_record.get_group(ecg_id) if ecg_id in by_record.groups else audit.iloc[:0]
        if not nominal.empty:
            annotated = annotate_windows(nominal)
            exported = nominal.loc[annotated.index, list(WINDOW_FLAGS)]
            bad_masks += int(not _matching_values(exported, annotated[list(WINDOW_FLAGS)]))
        expected = evaluator.summarize(
            nominal, analysis_track=SINUS_TRACK, hea_duration_seconds=None, rr_span_seconds=None,
            analysis_duration_seconds=record["analysis_duration_seconds"],
        )
        matches = all(pd.notna(record[field]) and record[field] == expected[field] for field in record_fields)
        bad_records += int(not matches)

    check("sinus_window_masks_and_run_ids_reproducible", bad_masks == 0, failed_records=bad_masks)
    check("sinus_record_eligibility_reproducible", bad_records == 0, failed_records=bad_records)
    check(
        "sinus_status_matches_record_eligibility",
        _matching_values(status[flags].sort_index(), sinus[flags].sort_index()),
    )
    eligible_audit = audit.loc[audit["entropy_eligible"].eq(True), feature_fields]
    check(
        "window_feature_keys_tracks_and_run_ids_match_audit",
        (windows.empty and eligible_audit.empty) or _matching_values(
            windows[feature_fields].set_index(keys).sort_index(),
            eligible_audit.set_index(keys).sort_index(),
        ),
    )


def _check_peak_coverage(audit, check):
    """Check the recorded coverage decision and its formal sinus admission effect."""
    required = {*PEAK_COVERAGE_COLUMNS, "start_time", "end_time", "analysis_track",
                "entropy_eligible", "sinus_entropy_usable", "selected_lead"}
    missing = sorted(required - set(audit))
    check("peak_coverage_schema", not missing, missing=missing)
    if missing:
        return
    names = ["peak_gap_head_s", "peak_gap_tail_s", "peak_gap_internal_s", "peak_gap_max_s"]
    gaps = audit[names].apply(pd.to_numeric, errors="coerce")
    duration = pd.to_numeric(audit["end_time"], errors="coerce") - pd.to_numeric(audit["start_time"], errors="coerce")
    kind = audit["peak_coverage_status"]
    measured = kind.isin(["ok", "no_peaks"])
    absent = kind.eq("not_evaluated")
    valid = kind.isin(["ok", "no_peaks", "not_evaluated"])
    valid &= duration.gt(0) & np.isfinite(duration)
    valid &= audit["peak_coverage_pass"].isin([True, False])
    valid &= (~audit[names].notna() | gaps.notna()).all(axis=1)
    # One or zero detected peaks have no internal adjacent-peak interval.
    valid.loc[measured] &= (
        np.isfinite(gaps.loc[measured, [names[0], names[1], names[3]]]).all(axis=1)
        & gaps.loc[measured].ge(0).where(gaps.loc[measured].notna(), True).all(axis=1)
        & gaps.loc[measured].le(duration[measured], axis=0).where(gaps.loc[measured].notna(), True).all(axis=1)
        & pd.Series(np.isclose(
            gaps.loc[measured, names[3]], gaps.loc[measured, names[:3]].max(axis=1),
            rtol=0, atol=1e-9,
        ), index=audit.index[measured])
    )
    no_peaks = kind.eq("no_peaks")
    valid.loc[no_peaks] &= (
        gaps.loc[no_peaks, [names[0], names[1], names[3]]].eq(duration[no_peaks], axis=0).all(axis=1)
        & gaps.loc[no_peaks, names[2]].isna()
    )
    valid.loc[absent] &= (
        gaps.loc[absent].isna().all(axis=1)
        & audit.loc[absent, "selected_lead"].isna()
    )
    expected_pass = kind.eq("ok") & gaps["peak_gap_max_s"].lt(MAX_PEAK_GAP_SECONDS)
    valid &= audit["peak_coverage_pass"].eq(expected_pass)
    reason = audit["peak_coverage_reason"].fillna("")
    valid &= reason.eq("").eq(expected_pass)
    long_gap = kind.eq("ok") & ~expected_pass
    valid.loc[long_gap] &= reason.loc[long_gap].eq("peak_coverage_gap_ge_30s")
    valid.loc[no_peaks] &= reason.loc[no_peaks].eq("no_detected_peaks")
    check("peak_coverage_decisions_consistent", valid.all(), n_invalid=int((~valid).sum()))
    protected = audit["analysis_track"].isin([SINUS_TRACK, "sinus_strict_legacy"])
    wrongly_admitted = ~expected_pass & (
        audit["sinus_entropy_usable"].eq(True)
        | (protected & audit["entropy_eligible"].eq(True))
    )
    check("coverage_failures_excluded_from_sinus_entropy", not wrongly_admitted.any(),
          n_wrongly_admitted=int(wrongly_admitted.sum()))


def _check_execution_accounting(status, audit, rr_qc, check):
    """Do not let nominal-window totals or a record success hide execution loss."""
    status_fields = {"ecg_id", "status", "n_nominal_windows", "n_window_errors"}
    audit_fields = {"ecg_id", "window_idx", "reject_stage"}
    missing = {"status": sorted(status_fields - set(status)), "audit": sorted(audit_fields - set(audit))}
    ready = not any(missing.values())
    check("execution_accounting_schema", ready, missing=missing)
    if not ready:
        return
    completed_rr = status["status"].isin(["success", "no_entropy_eligible_windows"])
    errors = pd.to_numeric(status["n_window_errors"], errors="coerce")
    errors_valid = errors[completed_rr].eq(0).all() and errors[~completed_rr].fillna(0).eq(0).all()
    audit_errors = audit["reject_stage"].eq("window_exception")
    extraction_errors = (
        rr_qc["status"].eq("extraction_error") if "status" in rr_qc
        else pd.Series(False, index=rr_qc.index)
    )
    check("no_unresolved_window_or_extraction_errors", errors_valid and not audit_errors.any()
          and not extraction_errors.any(),
          n_record_reported_window_errors=int(errors.fillna(0).sum()),
          n_audit_window_exceptions=int(audit_errors.sum()),
          n_extraction_exceptions=int(extraction_errors.sum()))
    expected = pd.to_numeric(status["n_nominal_windows"], errors="coerce")
    actual = status["ecg_id"].map(audit.groupby("ecg_id").size()).fillna(0)
    check("nominal_window_counts_match_each_record", expected.notna().all()
          and expected.ge(0).all() and expected.eq(actual).all(),
          n_mismatches=int((~expected.eq(actual)).sum()))
    keys = ["ecg_id", "window_idx"]
    check("nominal_window_keys_unique", not audit[keys].isna().any().any()
          and not audit.duplicated(keys).any())


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, dtype={"ecg_id": "string"}, low_memory=False)


def _id_set(frame: pd.DataFrame) -> set[str]:
    if "ecg_id" not in frame.columns:
        return set()
    return set(frame["ecg_id"].dropna().astype(str))


def _one_row_per_id(frame: pd.DataFrame, expected: set[str]) -> bool:
    if "ecg_id" not in frame.columns:
        return False
    values = frame["ecg_id"].astype(str)
    return len(values) == len(expected) and values.nunique() == len(expected)


def _status_success_ids(frame: pd.DataFrame) -> set[str]:
    if not {"ecg_id", "status"}.issubset(frame.columns):
        return set()
    return set(frame.loc[frame["status"].eq("success"), "ecg_id"].astype(str))


def _numeric_sum(frame: pd.DataFrame, column: str) -> int:
    if column not in frame.columns:
        return -1
    return int(pd.to_numeric(frame[column], errors="coerce").fillna(0).sum())


def _boolean_sum(frame: pd.DataFrame, column: str) -> int:
    if column not in frame.columns:
        return -1
    values = frame[column]
    if pd.api.types.is_bool_dtype(values.dtype):
        return int(values.fillna(False).sum())
    return int(values.astype("string").str.lower().isin({"true", "1", "yes"}).sum())


def _has_infinity(frame: pd.DataFrame) -> bool:
    numeric = frame.select_dtypes(include=[np.number])
    return bool(np.isinf(numeric.to_numpy(dtype=float)).any()) if not numeric.empty else False


def _inspect_pickle_stream(
    path: Path,
    iterator: Callable[[str], Any],
    *,
    key_builder: Callable[[dict], Any],
) -> dict:
    keys = []
    error = None
    if not path.is_file():
        return {
            "path": str(path),
            "readable": False,
            "n_records": 0,
            "keys": [],
            "duplicate_keys": [],
            "error": "missing_file",
        }
    try:
        for row in iterator(str(path)):
            keys.append(key_builder(row))
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    duplicates = pd.Series(keys, dtype=object).loc[lambda values: values.duplicated()].tolist()
    return {
        "path": str(path),
        "readable": error is None,
        "n_records": len(keys),
        "keys": keys,
        "duplicate_keys": duplicates[:20],
        "error": error,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a completed formal entropy batch")
    parser.add_argument("batch_dir")
    parser.add_argument("--report-path", default=None)
    args = parser.parse_args()
    report = validate_formal_run(
        args.batch_dir,
        report_path=args.report_path,
        raise_on_failure=False,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    raise SystemExit(0 if report["status"] == "pass" else 1)


if __name__ == "__main__":
    main()
