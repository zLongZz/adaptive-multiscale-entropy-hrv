"""Native detected-peak coverage for the formal sinus entropy track.

This is an admission guard, not a rhythm decision or a gap-repair algorithm.
Window endpoints follow the existing inclusive Layer 3 convention.
"""
import numpy as np

MAX_PEAK_GAP_SECONDS = 30.0
PEAK_COVERAGE_POLICY_ID = "native_peak_gap_lt30s_v3_0_20261205"
PEAK_COVERAGE_COLUMNS = (
    "peak_coverage_status", "peak_gap_head_s", "peak_gap_tail_s",
    "peak_gap_internal_s", "peak_gap_max_s", "peak_coverage_pass",
    "peak_coverage_reason",
)


def unavailable_peak_coverage(reason="rr_extraction_failed"):
    return dict(peak_coverage_status="not_evaluated", peak_gap_head_s=np.nan,
                peak_gap_tail_s=np.nan, peak_gap_internal_s=np.nan,
                peak_gap_max_s=np.nan, peak_coverage_pass=False,
                peak_coverage_reason=reason)


def _native_peaks(r_peaks, sampling_rate):
    fs = float(sampling_rate)
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Peak coverage requires a finite positive sampling rate")
    peaks = np.asarray(r_peaks)
    if (peaks.ndim != 1 or not np.issubdtype(peaks.dtype, np.number)
            or np.iscomplexobj(peaks) or not np.isfinite(peaks).all()
            or (peaks < 0).any() or (peaks != np.floor(peaks)).any()
            or (peaks >= np.iinfo(np.int64).max).any()):
        raise ValueError("Peak coverage requires finite nonnegative integer sample coordinates")
    peaks = peaks.astype(np.int64)
    if (np.diff(peaks) <= 0).any():
        raise ValueError("Native peak coordinates must be strictly increasing")
    return peaks, fs


def _coverage(peaks, fs, start_time, end_time):
    bounds = np.asarray([start_time, end_time], dtype=float) * fs
    if (not np.isfinite(bounds).all() or bounds[0] < 0 or bounds[1] <= bounds[0]
            or not np.allclose(bounds, np.rint(bounds), rtol=0, atol=1e-7)):
        raise ValueError("Window bounds must be increasing nonnegative sample-aligned times")
    start, end = (int(value) for value in np.rint(bounds))
    left = np.searchsorted(peaks, start, side="left")
    right = np.searchsorted(peaks, end, side="right")
    inside = peaks[left:right]
    if len(inside):
        head, tail = int(inside[0]) - start, end - int(inside[-1])
        internal = int(np.diff(inside).max()) if len(inside) > 1 else None
        max_gap = max(head, tail, internal if internal is not None else 0)
        status = "ok"
    else:
        head = tail = max_gap = end - start
        internal = None
        status = "no_peaks"
    passed = bool(len(inside) and max_gap < MAX_PEAK_GAP_SECONDS * fs)
    return dict(peak_coverage_status=status, peak_gap_head_s=head / fs,
                peak_gap_tail_s=tail / fs,
                peak_gap_internal_s=internal / fs if internal is not None else np.nan,
                peak_gap_max_s=max_gap / fs, peak_coverage_pass=passed,
                peak_coverage_reason="" if passed else
                "peak_coverage_gap_ge_30s" if len(inside) else "no_detected_peaks")


def evaluate_peak_coverage(r_peaks, sampling_rate, start_time, end_time):
    peaks, fs = _native_peaks(r_peaks, sampling_rate)
    return _coverage(peaks, fs, start_time, end_time)


def coverage_for_inventory(r_peaks, sampling_rate, inventory):
    """Validate one recording once, then evaluate every nominal window."""
    peaks, fs = _native_peaks(r_peaks, sampling_rate)
    return [_coverage(peaks, fs, row["start_time"], row["end_time"]) for row in inventory]
