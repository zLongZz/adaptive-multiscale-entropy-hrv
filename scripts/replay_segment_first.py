"""Apply the v3.0 Layer 7 to accepted v2.0 window results from the formal pipeline."""
import argparse
import json
import tempfile
from pathlib import Path
import sys

import pandas as pd

CORE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CORE))
from config.formal_code_lock import assert_formal_code_lock, sha256_file
from config.formal_run_profile import FORMAL_RUN_PROFILE
from modules.layer7_aggregation.record_eligibility import ELIGIBILITY_POLICY_ID, RecordEligibilityEvaluator
from modules.layer7_aggregation.segment_first import SINUS_TRACK, STATUS_FLAGS, annotate_windows

KEY = ["ecg_id", "window_idx"]
SCALES = [f"MSE_{i}" for i in range(1, 21)]
AUDIT_COLUMNS = [*KEY, "start_time", "end_time", "clock_hour", "primary_lead", "selected_lead",
                 "layer3_eligible", "rhythm_type", "rhythm_quality", "analysis_track",
                 "entropy_eligible", "reject_stage", "reject_reason"]
RECORD_FLAGS = ["eligible_primary_analysis", *STATUS_FLAGS]


def read_stage(stage, registry):
    batch = stage.parent
    manifest = json.loads((batch / "run_manifest.json").read_text())
    accepted = json.loads((batch / "formal_run_acceptance.json").read_text())
    if manifest["pipeline_version"] != "entropy_core_sampen_cxi_fix_v2_20260810" or accepted["status"] != "pass":
        raise ValueError("Expected an accepted formal v2.0 batch")
    if sha256_file(registry) != FORMAL_RUN_PROFILE.expected_metadata_sha256:
        raise ValueError("Registry differs from the v3.0 profile")
    seconds = ["hea_duration_seconds", "analysis_duration_seconds", "analysis_duration_policy", "rr_span_hours"]
    source = pd.read_csv(stage / "subjects/record_eligibility.csv",
                         usecols=["ecg_id", "analysis_track", "eligible_primary_analysis", *seconds])
    source = source.loc[source.analysis_track.eq(SINUS_TRACK)].set_index("ecg_id", verify_integrity=True)
    selected = json.loads((batch / "selected_ecg_ids.json").read_text())
    status = pd.read_csv(stage / "logs/record_processing_status.csv", usecols=["ecg_id"]).ecg_id
    if (len(set(selected)) != len(selected) or set(selected) != set(source.index)
            or status.duplicated().any() or set(status) != set(selected)):
        raise ValueError("Inconsistent record inventory")
    meta = pd.read_excel(registry, usecols=["record_id", "patient_uid", "clinical_group"])
    meta = meta.rename(columns={"record_id": "ecg_id"}).set_index("ecg_id", verify_integrity=True)
    if not source.index.isin(meta.index).all() or meta.loc[source.index].isna().any().any():
        raise ValueError("Missing patient linkage or clinical group")
    audit = pd.read_csv(stage / "windows/window_audit.csv", usecols=AUDIT_COLUMNS)
    if audit[KEY].isna().any().any() or audit.duplicated(KEY).any() or not audit.ecg_id.isin(source.index).all():
        raise ValueError("Invalid nominal window keys")
    return source, meta.loc[source.index], audit, manifest


def group_counts(records):
    rows = []
    for name, part in [("all", records), *records.groupby("clinical_group")]:
        for flag in RECORD_FLAGS:
            selected = part.loc[part[flag]]
            rows.append(dict(clinical_group=name, cohort=flag, records=len(selected),
                             patients=selected.patient_uid.nunique(),
                             sinus_windows=int(selected.n_entropy_eligible_windows.sum()),
                             records_with_af_like=int(selected.n_af_like_windows.gt(0).sum())))
    return pd.DataFrame(rows)


def replay(stage, registry, output):
    lock = assert_formal_code_lock(CORE)
    source, meta, audit, manifest = read_stage(stage, registry)
    evaluator = RecordEligibilityEvaluator()
    window_groups = audit.groupby("ecg_id").indices
    window_tables, record_rows = [], []
    for key, row in source.iterrows():
        windows = annotate_windows(audit.iloc[window_groups.get(key, [])])
        window_tables.append(windows)
        summary = evaluator.summarize(
            windows, hea_duration_seconds=row.hea_duration_seconds, rr_span_seconds=row.rr_span_hours * 3600,
            analysis_duration_seconds=row.analysis_duration_seconds, analysis_duration_policy=row.analysis_duration_policy,
            analysis_track=SINUS_TRACK,
        )
        record_rows.append(dict(ecg_id=key, **summary, n_af_like_windows=int(windows.rhythm_type.eq("AFib").sum()),
                                n_uncertain_windows=int(windows.rhythm_type.eq("Uncertain").sum())))
    records = pd.DataFrame(record_rows).set_index("ecg_id").join(meta, validate="one_to_one")
    if not records.eligible_sinus_predominant_sensitivity.equals(source.eligible_primary_analysis):
        raise ValueError("Strict sensitivity cohort differs from the original v2.0 primary cohort")
    usage = pd.concat(window_tables, ignore_index=True)
    usable = usage.loc[usage.sinus_entropy_usable].set_index(KEY, verify_integrity=True)
    metrics = [*SCALES, "MSE_short", "MSE_long", "CXI", "CXI_diff", "CXI_ratio", "DFA_alpha1", "DFA_alpha2"]
    features = pd.read_csv(stage / "windows/window_features.csv", usecols=[*KEY, "analysis_track", *metrics],
                           float_precision="round_trip")
    features = features.loc[features.analysis_track.eq(SINUS_TRACK), [*KEY, *metrics]].set_index(KEY, verify_integrity=True)
    if not usable.index.sort_values().equals(features.index.sort_values()):
        raise ValueError("Usable sinus keys differ from v2.0 sinus entropy keys")
    features = usable[["start_time", "end_time", "clock_hour", "sinus_run_id"]].join(features, validate="one_to_one")
    medians = features.groupby(level="ecg_id")[metrics].median().add_suffix("_median")
    records = records.join(medians, validate="one_to_one")
    features = features.join(records[["clinical_group", *RECORD_FLAGS]], on="ecg_id", validate="many_to_one")
    counts = group_counts(records)
    checks = dict(
        eligibility_policy_id=ELIGIBILITY_POLICY_ID, source_pipeline=manifest["pipeline_version"],
        replay_version="V3.0", component="segment_first",
        code_tree_sha256=lock["source_tree_sha256"], code_lock_manifest_sha256=lock["manifest_sha256"],
        registry_sha256=sha256_file(registry),
        source_sha256={f: sha256_file(stage / f) for f in ("subjects/record_eligibility.csv",
                      "windows/window_audit.csv", "windows/window_features.csv", "logs/record_processing_status.csv")},
        records=len(records), patients=records.patient_uid.nunique(), nominal_windows=len(usage),
        classified_windows=int(records.n_classified_windows.sum()),
        af_like_windows=int(records.n_af_like_windows.sum()), uncertain_windows=int(records.n_uncertain_windows.sum()),
        usable_sinus_windows=len(features), original_strict_flags_match_all_records=True,
        valid_window_keys_match_original_entropy=True,
        cohorts=counts.loc[counts.clinical_group.eq("all")].drop(columns="clinical_group").to_dict("records"),
    )
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".segment-first-") as tmp:
        destination = Path(tmp) / "batch"
        destination.mkdir()
        for frame, name, index in [(usage, "window_usage", False), (records, "record_analysis", True),
                                   (features, "sinus_window_features", True)]:
            frame.to_csv(destination / f"{name}.csv.gz", index=index, compression={"method": "gzip", "compresslevel": 3})
        counts.to_csv(destination / "cohort_counts.csv", index=False)
        (destination / "replay_checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
        destination.rename(output)
    print(counts.loc[counts.clinical_group.eq("all")].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, type=Path)
    parser.add_argument("--registry", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    replay(args.stage, args.registry, args.output)
