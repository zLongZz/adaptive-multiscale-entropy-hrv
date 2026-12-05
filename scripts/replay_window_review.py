"""Recompute window review from trusted cached scores and link it to segment-first output.

The minute cache contains order statistics only. It supports whole-window decisions.
Chronological five-minute intervals can be obtained with the raw ECG pipeline.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

CORE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CORE))
from config.formal_code_lock import assert_formal_code_lock, sha256_file
from modules.layer5_rhythm_detection.window_review import decide_review, score_whole_features

KEY = ["ecg_id", "window_idx"]
P = ["p_sinus", "p_af", "p_other_mixed"]
LABELS = ["Sinus", "AFib", "MixedOrOther", "Uncertain"]
METHODS = ["review_rhythm", "review_minute_agreement", "review_triage_sensitivity"]
SOURCE_LABEL = "rhythm_type"
FLAGS = ["eligible_primary_analysis", "eligible_sinus_predominant_sensitivity"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked_index(frame, keys):
    require(not frame[keys].isna().any().any(), f"Missing keys in {keys}")
    return frame.set_index(keys, verify_integrity=True)


def align(frame, index):
    require(frame.index.sort_values().equals(index.sort_values()), "Window inventories differ")
    return frame.reindex(index)


def review(frame):
    def ranks(prefix):
        columns = [f"{prefix}_{k}" for k in range(15)]
        return frame.reindex(columns=columns).to_numpy(dtype=float)

    result = decide_review(frame[P].to_numpy(), frame.valid_minutes.to_numpy(),
                           ranks("s"), ranks("a"), sorted_minutes=True)
    result.index = frame.index
    for method in METHODS:
        require(result[method].isin(LABELS).all(), f"Unknown label in {method}")
    return result


def link_study(phase1, cache):
    rec = checked_index(pd.read_csv(phase1 / "record_analysis.csv.gz",
                            usecols=["ecg_id", "patient_uid", "clinical_group", *FLAGS]), ["ecg_id"])
    usage = checked_index(pd.read_csv(phase1 / "window_usage.csv.gz", usecols=[
        *KEY, SOURCE_LABEL, "layer3_eligible", "sinus_entropy_usable"]), KEY)
    require(usage.index.get_level_values("ecg_id").isin(rec.index).all(), "Unknown record in window table")
    require(not rec.isna().any().any(), "Missing record linkage or cohort flag")
    window = usage.join(rec, on="ecg_id", validate="many_to_one")
    classifiable = window[SOURCE_LABEL].isin(["Sinus", "AFib", "Uncertain"])
    require(classifiable.equals(window.layer3_eligible), "Classification inventory differs from RR eligibility")
    require(window.loc[~classifiable, SOURCE_LABEL].isna().all(), "Unexpected technical window label")
    whole = align(checked_index(pd.read_pickle(cache / "external/study_scores.pkl"), KEY),
                  window.index[classifiable])
    for score_col, registry_col in [("group_code", "clinical_group"), ("patient_uid", "patient_uid"),
                                    (SOURCE_LABEL, SOURCE_LABEL)]:
        require(whole[score_col].eq(window.loc[whole.index, registry_col]).all(),
                f"Score cache disagrees with frozen {registry_col}")

    gray = window[SOURCE_LABEL].eq("Uncertain")
    local = align(checked_index(pd.read_pickle(cache / "minutes/cohort_scores.pkl"), KEY),
                  window.index[gray])
    require(local.group_code.eq(whole.loc[local.index, "group_code"]).all(), "Minute cache group mismatch")
    decisions = review(local.join(whole[P], validate="one_to_one"))
    for method in METHODS:
        window[method] = window[SOURCE_LABEL].copy()
        window.loc[decisions.index, method] = decisions[method]

    require(not window.loc[gray, "sinus_entropy_usable"].any(), "Review-only windows already marked entropy usable")
    return rec, window, decisions


def summarize(rec, window):
    rows = []
    for scope in ["all_records", *FLAGS]:
        records = rec if scope == "all_records" else rec.loc[rec[scope]]
        for group, part in [("all", records), *records.groupby("clinical_group")]:
            data = window.loc[window.index.get_level_values("ecg_id").isin(part.index)]
            classified = data[SOURCE_LABEL].notna()
            for method in [SOURCE_LABEL, *METHODS]:
                counts = data[method].value_counts().reindex(LABELS, fill_value=0)
                n = int(classified.sum())
                require(int(counts.sum()) == n, f"Classification total differs for {method}")
                rows.append(dict(cohort=scope, clinical_group=group, method=method, records=len(part),
                                 patients=part.patient_uid.nunique(), nominal_windows=len(data),
                                 technical_exclusions=int((~classified).sum()), classified_windows=n,
                                 sinus_entropy_usable_windows=int(data.sinus_entropy_usable.sum()),
                                 **counts.to_dict(),
                                 uncertain_pct=100 * counts.Uncertain / n if n else None,
                                 uncertain_plus_mixed_pct=100 * (counts.Uncertain + counts.MixedOrOther) / n if n else None))
    return pd.DataFrame(rows)


def reference_scores(cache, mitdb):
    keys = ["dataset", "record_id", "window_idx"]
    # LTAFDB held-out recordings and external AFDB. Exclude every development recording.
    full = checked_index(pd.read_pickle(cache / "external/reference_scores.pkl"), keys)
    local = checked_index(pd.read_pickle(cache / "minutes/reference_scores.pkl"), keys)
    full = full.loc[full.role.ne("train") & full.original_label.eq("Uncertain")]
    local = align(local.loc[local.role.ne("train")], full.index)
    require(local.truth.eq(full.truth).all() and local.role.eq(full.role).all(),
            "Reference cache disagrees on annotations or held-out status")
    reference = local.join(full[P], validate="one_to_one").reset_index()

    icentia_keys = ["record", "window_idx"]
    features = checked_index(pd.read_pickle(cache / "challenge/icentia_input.pkl"), icentia_keys)
    inc = features.loc[features.original_label.eq("Uncertain")]
    minutes = align(checked_index(pd.read_pickle(cache / "minutes/icentia_scores.pkl"), icentia_keys), inc.index)
    require(inc.truth.eq(minutes.truth).all(), "Icentia annotation mismatch")
    minutes = minutes.copy()
    minutes[P] = score_whole_features(inc)
    minutes["truth"] = minutes.truth.replace({"AF": "AFib"})
    minutes = minutes.reset_index().rename(columns={"record": "record_id"})
    minutes["dataset"] = "Icentia"
    frames = [reference, minutes]
    if mitdb:
        mit = pd.read_csv(mitdb, dtype={"record_id": str})
        frames.append(mit.loc[mit.original_label.eq("Uncertain")].copy())
    evidence = checked_index(pd.concat(frames, ignore_index=True), keys)
    require(evidence.original_label.eq("Uncertain").all(), "Non-grey reference window")
    decisions = review(evidence)
    result = evidence[["truth"]].join(decisions[METHODS], validate="one_to_one").reset_index()
    rows = []
    for dataset, sample in result.groupby("dataset"):
        known = sample.truth.isin(["Sinus", "AFib", "NonAF", "Mixed", "Other"])
        for method in METHODS:
            for dest in LABELS:
                sel = sample[method].eq(dest)
                ref_label = "NonAF" if dataset == "AFDB" and dest == "Sinus" else dest
                truth_match = sample.truth.isin(["Mixed", "Other"]) if dest == "MixedOrOther" else sample.truth.eq(ref_label)
                n = int((sel & known).sum())
                correct = int((sel & known & truth_match).sum()) if dest != "Uncertain" else None
                rows.append(dict(dataset=dataset, method=method, review_class=dest, reference_class=ref_label,
                                 calls=int(sel.sum()), fully_annotated=n, fully_annotated_records=sample.loc[sel & known, "record_id"].nunique(),
                                 incomplete=int((sel & ~known).sum()), correct=correct,
                                 ppv=correct / n if n and correct is not None else None))
    return pd.DataFrame(rows)


def replay(phase1, cache, output, mitdb):
    if output.exists():
        raise FileExistsError(output)
    lock = assert_formal_code_lock(CORE)
    phase1_checks = json.loads((phase1 / "replay_checks.json").read_text())
    require(lock["source_tree_sha256"] in phase1_checks.values(), "Segment-first replay was produced by a different source tree")
    rec, window, decisions = link_study(phase1, cache)
    table = summarize(rec, window)
    require(len(rec) == phase1_checks["records"] and len(window) == phase1_checks["nominal_windows"]
            and len(decisions) == phase1_checks["uncertain_windows"], "Stage totals disagree")
    refs = reference_scores(cache, mitdb)
    sources = [phase1 / name for name in ["window_usage.csv.gz", "record_analysis.csv.gz", "replay_checks.json"]]
    sources.extend(cache / name for name in ["external/study_scores.pkl", "minutes/cohort_scores.pkl",
                   "external/reference_scores.pkl", "minutes/reference_scores.pkl",
                   "challenge/icentia_input.pkl", "minutes/icentia_scores.pkl"])
    if mitdb:
        sources.append(mitdb)
    checks = dict(code_tree_sha256=lock["source_tree_sha256"], source_files=[
        {"path": str(p.resolve()), "sha256": sha256_file(p)} for p in sources],
        source_records=len(rec), source_patients=rec.patient_uid.nunique(), nominal_windows=len(window),
        classifiable_windows=int(window.layer3_eligible.sum()), reviewed_gray_windows=len(decisions),
        gray_sinus_entropy_usable_windows=int(window.loc[decisions.index, "sinus_entropy_usable"].sum()),
        source="Cached whole-window scores and sorted minute scores; gray windows only.",
        sensitivities={"review_minute_agreement": "minute agreement alone",
                       "review_triage_sensitivity": "whole-window triage at 0.59 alone"},
        five_minute_intervals="not recoverable from the sorted-minute cache")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "batch"
        dest.mkdir()
        decisions.to_csv(dest / "gray_window_review.csv.gz", compression={"method": "gzip", "compresslevel": 3})
        table.to_csv(dest / "group_counts.csv", index=False)
        refs.to_csv(dest / "reference_validation.csv", index=False)
        (dest / "replay_checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
        dest.rename(output)
    print(table.loc[table.cohort.eq("all_records") & table.clinical_group.eq("all")].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segment-first", required=True, type=Path)
    parser.add_argument("--score-cache", required=True, type=Path, help="Trusted local experiment cache")
    parser.add_argument("--mitdb-evidence", type=Path, help="Optional MITDB waveform feature and annotation CSV")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    replay(args.segment_first, args.score_cache, args.output, args.mitdb_evidence)
