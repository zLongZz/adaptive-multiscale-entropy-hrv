"""Window-level eligibility for sinus entropy, independent of record AF burden."""
import pandas as pd

SINUS_TRACK = "sinus_primary_v2"
STATUS_FLAGS = (
    "eligible_sinus_segments", "eligible_diurnal_record_coverage",
    "eligible_sinus_predominant_sensitivity",
)
WINDOW_FLAGS = ("sinus_entropy_usable", "sinus_run_id")

def sinus_mask(frame):
    return (
        frame["layer3_eligible"].eq(True)
        & frame["rhythm_type"].isin(["Sinus", "Sinus_HV"])
        & frame["analysis_track"].eq(SINUS_TRACK)
        & frame["entropy_eligible"].eq(True)
        & frame["peak_coverage_pass"].eq(True)
        & frame["primary_lead"].eq("II")
        & frame["selected_lead"].eq("II")
    ).fillna(False)

def annotate_windows(frame, *, step_seconds=450):
    """Label uninterrupted stretches in a single Holter on the original window grid."""
    if frame.empty:
        return frame.assign(sinus_entropy_usable=False, sinus_run_id=pd.NA)
    ordered = frame.sort_values("window_idx")
    if ordered["window_idx"].duplicated().any() or ordered["ecg_id"].nunique() != 1:
        raise ValueError("Expected distinct nominal windows from one Holter")
    valid = sinus_mask(ordered)
    adjacent = ordered["window_idx"].diff().eq(1) & ordered["start_time"].diff().eq(step_seconds)
    new_run = valid & ~(valid.shift(fill_value=False) & adjacent)
    return ordered.assign(sinus_entropy_usable=valid,
                          sinus_run_id=new_run.cumsum().astype("Int64").where(valid))
