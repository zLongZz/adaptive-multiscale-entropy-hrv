"""Qualification after gray-window rhythm review, independent of feature values."""
from pathlib import Path
import pandas as pd


def load_whole_window_evidence(path):
    if path is None:
        return {}
    fields = ["ecg_id", "start_time", "end_time", "label", "evidence_id"]
    frame = pd.read_csv(Path(path), usecols=fields, dtype={"ecg_id": str, "evidence_id": str})
    keys = ["ecg_id", "start_time", "end_time"]
    if (frame[fields].isna().any().any() or frame.duplicated(keys).any()
            or frame.evidence_id.str.strip().eq("").any()
            or not (frame.end_time - frame.start_time).eq(900).all()
            or not frame.label.isin(["Sinus", "AFib", "MixedOrOther", "Uncertain", "Unreadable"]).all()):
        raise ValueError("Invalid or ambiguous whole-window evidence")
    return {tuple(row[:3]): tuple(row[3:]) for row in frame[fields].itertuples(index=False, name=None)}


def evidence_disposition(row, evidence=None):
    if row["initial_rhythm"] != "Uncertain":
        return "baseline"
    label = row["review_rhythm"]
    if label not in ("Sinus", "AFib"):
        return "unresolved_or_mixed"
    if evidence is not None:
        return "waveform_confirmed" if evidence[0] == label else "waveform_disagrees_or_unreadable"
    if row["review_minute_agreement"] == label:
        return "minute_supported"
    return "whole_window_confirmation_pending"


RELEASE_EVIDENCE = {"baseline", "minute_supported", "waveform_confirmed"}
