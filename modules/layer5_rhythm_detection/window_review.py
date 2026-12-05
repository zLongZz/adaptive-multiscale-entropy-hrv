"""Two-timescale RR screening for previously uncertain 900-second windows.

Inputs are recording-relative seconds. Both boundaries include any RR ending
exactly there, matching the Layer 3 study windows and the minute-model training.
Output scores describe rhythm support, independent of sinus-entropy admission.
"""

from functools import lru_cache
import hashlib
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .review_rr_features import FEATURE_NAMES, extract_windows


MODEL_DIR = Path(__file__).with_name("review_models")
MODEL_SHA256 = {
    "whole_window.joblib": "3eb9584b2168a568c01957299e1f77d47d762cbbdae5896c119ae9494d25b5bf",
    "minute.joblib": "bc781a59f29fcb48210dfdf3bad2d9b50577b1a2bb5d9c426bada17df4c1b9ad",
}
CLASS_NAMES = ("Sinus", "AFib", "MixedOrOther")
REVIEW_COLUMNS = (
    "review_rhythm", "review_minute_agreement", "review_triage_sensitivity",
    "review_valid_minutes", "review_sinus_score", "review_af_score",
    "review_mixed_score", "review_5min_start_sec", "review_5min_end_sec",
)
WHOLE_FEATURE_NAMES = [name for name in FEATURE_NAMES if name != "tie_fraction"]
REVIEW_POLICY = {
    "input_label": "Uncertain",
    "window_seconds": 900,
    "minute_seconds": 60,
    "minimum_window_intervals": 600,
    "minimum_minute_intervals": 40,
    "minimum_valid_minutes": 12,
    "minimum_supporting_minute_score": .70,
    "mixed_minimum_minutes_each": 2,
    "mixed_minimum_whole_score": .80,
    "sinus_minimum_minutes": 15,
    "af_minimum_minutes": 14,
    "pure_minimum_whole_score": .50,
    "opposing_minute_score": .50,
    "maximum_opposing_minutes": 1,
    "triage_primary_cutoff": .68,
    "triage_sensitivity_cutoff": .59,
    "local_candidate_minute_score": .90,
    "local_candidate_consecutive_minutes": 5,
}
WINDOW_SECONDS = REVIEW_POLICY["window_seconds"]
MINUTE_SECONDS = REVIEW_POLICY["minute_seconds"]
MINUTES_PER_WINDOW = WINDOW_SECONDS // MINUTE_SECONDS


@lru_cache(maxsize=2)
def _load_model(filename):
    # Only the exact locally fitted artifacts can enter deserialization.
    payload = (MODEL_DIR / filename).read_bytes()
    if hashlib.sha256(payload).hexdigest() != MODEL_SHA256[filename]:
        raise ValueError(f"Window review model digest mismatch: {filename}")
    return joblib.load(BytesIO(payload))


def score_whole_features(features):
    """Predict sinus, AF-like and mixed/other support from fitted descriptors."""
    if len(features) == 0:
        return np.empty((0, 3))
    matrix = features.loc[:, WHOLE_FEATURE_NAMES]
    models = _load_model("whole_window.joblib")
    with threadpool_limits(limits=2):
        estimates = []
        for model in models:
            order = [list(model.classes_).index(name) for name in CLASS_NAMES]
            estimates.append(model.predict_proba(matrix)[:, order])
    return np.mean(estimates, axis=0)


def decide_review(whole, valid_minutes, sinus_minutes, af_minutes, *, sorted_minutes=False):
    """Apply frozen minute agreement and 3-way triage to model support arrays.

    Whole columns follow CLASS_NAMES. Minutes without 40 intervals have zero
    support. Unsorted minutes usually follow the clock. An ordered-statistic
    replay may omit unused ranks when sorted_minutes=True.
    """
    whole = np.asarray(whole, dtype=float)
    valid = np.asarray(valid_minutes)
    sinus = np.asarray(sinus_minutes, dtype=float)
    af = np.asarray(af_minutes, dtype=float)
    n = len(valid)
    if (valid.shape != (n,) or whole.shape != (n, 3)
            or sinus.shape != (n, 15) or af.shape != (n, 15)):
        raise ValueError("Window and minute score dimensions disagree.")
    if not np.all(np.isin(valid, np.arange(16))):
        raise ValueError("Valid minute counts must be integers from 0 to 15.")
    if not sorted_minutes:
        sinus = np.sort(sinus, axis=1)
        af = np.sort(af, axis=1)
    policy = REVIEW_POLICY
    mixed_rank = MINUTES_PER_WINDOW - policy["mixed_minimum_minutes_each"]
    opposing_rank = MINUTES_PER_WINDOW - 1 - policy["maximum_opposing_minutes"]
    sinus_rank = MINUTES_PER_WINDOW - policy["sinus_minimum_minutes"]
    af_rank = MINUTES_PER_WINDOW - policy["af_minimum_minutes"]
    for scores in (whole, sinus[:, [sinus_rank, mixed_rank, opposing_rank]],
                   af[:, [af_rank, mixed_rank, opposing_rank]]):
        if not np.all(np.isfinite(scores) & (scores >= 0) & (scores <= 1)):
            raise ValueError("Missing or invalid rhythm support at a required rank.")

    sinus_whole, af_whole, mixed_whole = whole.T
    # Ascending rank 13 measures the second strongest of the fifteen minutes.
    enough = valid >= policy["minimum_valid_minutes"]
    support = policy["minimum_supporting_minute_score"]
    veto = policy["opposing_minute_score"]
    pure = policy["pure_minimum_whole_score"]
    mixed = (enough & (sinus[:, mixed_rank] >= support) & (af[:, mixed_rank] >= support)
             & (mixed_whole >= policy["mixed_minimum_whole_score"]))
    clear_sinus = enough & (sinus[:, sinus_rank] >= support) & (af[:, opposing_rank] < veto) & (sinus_whole >= pure)
    clear_af = enough & (af[:, af_rank] >= support) & (sinus[:, opposing_rank] < veto) & (af_whole >= pure)

    agreement = np.select([mixed, clear_sinus, clear_af], ["MixedOrOther", "Sinus", "AFib"],
                          default="Uncertain")
    strongest = whole.max(axis=1)
    winner = np.asarray(CLASS_NAMES)[whole.argmax(axis=1)]
    triage = np.where(strongest >= policy["triage_primary_cutoff"], winner, "Uncertain")
    return pd.DataFrame({
        "review_rhythm": np.where(agreement == "Uncertain", triage, agreement),
        "review_minute_agreement": agreement,
        "review_triage_sensitivity": np.where(strongest >= policy["triage_sensitivity_cutoff"], winner, "Uncertain"),
        "review_valid_minutes": valid.astype(int),
        "review_sinus_score": sinus_whole,
        "review_af_score": af_whole,
        "review_mixed_score": mixed_whole,
    })


def _nominate_five_minutes(starts, sinus):
    strong = sinus >= REVIEW_POLICY["local_candidate_minute_score"]
    length = REVIEW_POLICY["local_candidate_consecutive_minutes"]
    runs = np.lib.stride_tricks.sliding_window_view(strong, length, axis=1).all(axis=2)
    return np.where(runs.any(axis=1), starts + MINUTE_SECONDS * runs.argmax(axis=1), np.nan)


def score_uncertain_windows(rr_raw, rr_ts_raw, starts):
    """Review original Uncertain windows from one recording in a single batch.

    Supply the original (pre-ectopy-cleaning) RR stream and timestamps of the
    ending beat. HF cohort replay uses the float32 stream specified by the
    record RR exporter. Retain the native representation for other references.
    """
    rr = np.asarray(rr_raw)
    ts = np.asarray(rr_ts_raw)
    starts = np.asarray(starts, dtype=float)
    if starts.ndim != 1 or not np.isfinite(starts).all() or (starts < 0).any():
        raise ValueError("Window starts must be a vector of finite nonnegative seconds.")
    if rr.ndim != 1 or ts.shape != rr.shape:
        raise ValueError("RR intervals and timestamps must be parallel vectors.")
    # Canonical float32 or float64 inputs preserve the feature calculation
    # used for the relevant acquisition source. Normalize integer input to seconds.
    if rr.dtype not in (np.float32, np.float64):
        rr = rr.astype(float)
    if ts.dtype not in (np.float32, np.float64):
        ts = ts.astype(float)
    if (not np.isfinite(rr).all() or not np.isfinite(ts).all() or (rr <= 0).any()
            or (np.diff(ts) <= 0).any()):
        raise ValueError("RR must be finite and positive with strictly increasing timestamps.")

    result = pd.DataFrame(index=pd.RangeIndex(len(starts)), columns=REVIEW_COLUMNS)
    result[list(REVIEW_COLUMNS[:3])] = "Uncertain"
    result["review_valid_minutes"] = 0
    result[list(REVIEW_COLUMNS[4:])] = np.nan
    counts = np.searchsorted(ts, starts + WINDOW_SECONDS, side="right") - np.searchsorted(ts, starts)
    selected = counts >= REVIEW_POLICY["minimum_window_intervals"]
    parents = starts[selected]
    if len(parents) == 0:
        return result

    values = extract_windows(rr, ts, parents, parents + WINDOW_SECONDS)
    whole = score_whole_features(pd.DataFrame(values, columns=FEATURE_NAMES))
    minute_grid = parents[:, None] + MINUTE_SECONDS * np.arange(MINUTES_PER_WINDOW)
    minute_starts, inverse = np.unique(minute_grid.ravel(), return_inverse=True)
    minute_ends = minute_starts + MINUTE_SECONDS
    valid = (np.searchsorted(ts, minute_ends, side="right") - np.searchsorted(ts, minute_starts)
             >= REVIEW_POLICY["minimum_minute_intervals"])
    minute_features = extract_windows(rr, ts, minute_starts, minute_ends)
    model = _load_model("minute.joblib")
    with threadpool_limits(limits=2):
        minute_support = model.predict_proba(minute_features)
    minute_support[~valid] = 0
    positions = inverse.reshape(minute_grid.shape)
    names = list(model.classes_)
    sinus = minute_support[:, names.index("Sinus")][positions]
    af = minute_support[:, names.index("AFib")][positions]
    decisions = decide_review(whole, valid[positions].sum(axis=1), sinus, af)
    decisions["review_5min_start_sec"] = _nominate_five_minutes(parents, sinus)
    decisions["review_5min_end_sec"] = decisions["review_5min_start_sec"] + MINUTE_SECONDS * REVIEW_POLICY["local_candidate_consecutive_minutes"]
    for column in REVIEW_COLUMNS:
        result.loc[selected, column] = decisions[column].to_numpy()
    return result
