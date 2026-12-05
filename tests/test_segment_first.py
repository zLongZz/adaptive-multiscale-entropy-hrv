import unittest

import numpy as np
import pandas as pd

from modules.layer7_aggregation.record_eligibility import RecordEligibilityEvaluator
from modules.layer7_aggregation.segment_first import SINUS_TRACK, annotate_windows

AF_TRACK = "af_like_exploratory_v3"


def make_windows(labels):
    """Build a single-record audit on the formal 450-second grid."""
    frame = pd.DataFrame({"rhythm_type": labels})
    frame["ecg_id"] = "A"
    frame["window_idx"] = np.arange(len(frame))
    frame["start_time"] = 450 * frame["window_idx"]
    frame["clock_hour"] = (frame["start_time"] // 3600) % 24
    frame["primary_lead"] = "II"
    frame["selected_lead"] = "II"
    frame["layer3_eligible"] = frame["rhythm_type"].notna()
    frame["analysis_track"] = frame["rhythm_type"].map(
        {"Sinus": SINUS_TRACK, "Sinus_HV": SINUS_TRACK, "AFib": AF_TRACK}
    )
    frame["entropy_eligible"] = frame["analysis_track"].notna()
    frame["peak_coverage_pass"] = True
    return frame


def spread_sinus(n_sinus, bins, n_nominal=180):
    if n_sinus < bins or bins > 22:
        raise ValueError("test bins exceed available windows")
    starts_by_hour = list(range(0, 8 * bins, 8))
    repeated_hours = [8 * (i % bins) + i // bins + 1 for i in range(n_sinus - bins)]
    positions = starts_by_hour + repeated_hours
    labels = ["AFib"] * n_nominal
    for i in positions:
        labels[i] = "Sinus"
    return make_windows(labels)


def summarize(frame, hours=24, track=SINUS_TRACK):
    return RecordEligibilityEvaluator().summarize(
        frame, analysis_track=track, hea_duration_seconds=24 * 3600,
        analysis_duration_seconds=hours * 3600, rr_span_seconds=None,
    )


class SegmentFirstTests(unittest.TestCase):
    def test_af_majority_can_contribute_distributed_sinus(self):
        frame = spread_sinus(20, 12)
        summary = summarize(frame)
        self.assertEqual(summary["n_entropy_eligible_clock_hours"], 12)
        self.assertEqual(summary["n_entropy_eligible_windows"], 20)
        self.assertTrue(summary["eligible_sinus_segments"])
        self.assertTrue(summary["eligible_primary_analysis"])
        self.assertFalse(summary["eligible_sinus_predominant_sensitivity"])
        self.assertFalse(summary["eligible_diurnal_record_coverage"])
        self.assertEqual(summary["eligibility_failure_reasons"], "")
        self.assertTrue(summarize(frame, track=AF_TRACK)["eligible_af_like_exploratory"])

    def test_thresholds_apply_to_the_corresponding_analysis(self):
        for count, bins, hours, primary, early, diurnal in [
            (1, 1, 24, False, False, False), (19, 12, 24, False, False, False),
            (20, 11, 24, False, False, False), (20, 12, 17.99, False, False, False),
            (20, 12, 18, False, True, False), (20, 12, 19.99, False, True, False),
            (20, 12, 20, True, True, False), (20, 19, 24, True, True, False),
            (20, 20, 24, True, True, True),
        ]:
            with self.subTest(count=count, bins=bins, hours=hours):
                observed = summarize(spread_sinus(count, bins), hours)
                self.assertTrue(observed["eligible_sinus_segments"])
                self.assertEqual(observed["eligible_primary_analysis"], primary)
                self.assertEqual(observed["eligible_primary_18h_sensitivity"], early)
                self.assertEqual(observed["eligible_diurnal_record_coverage"], diurnal)

    def test_pure_af_unknown_mixed_or_quality_failures_contribute_no_sinus(self):
        for label in ("AFib", "Uncertain", None, "Mixed"):
            with self.subTest(label=label):
                result = summarize(make_windows([label] * 96))
                self.assertEqual(result["n_entropy_eligible_windows"], 0)
                self.assertFalse(result["eligible_sinus_segments"])
                self.assertFalse(result["eligible_primary_analysis"])
        frame = make_windows(["Sinus"] * 4 + ["Sinus_HV"])
        frame.loc[0, "layer3_eligible"] = False
        frame.loc[1, "entropy_eligible"] = False
        frame.loc[2, "analysis_track"] = AF_TRACK
        frame.loc[3, "selected_lead"] = "V5"
        self.assertEqual(annotate_windows(frame)["sinus_entropy_usable"].tolist(),
                         [False, False, False, False, True])

    def test_runs_split_at_every_rejection_missing_slot_or_time_gap(self):
        frame = make_windows(["Sinus", "Sinus_HV", "AFib", "Sinus", "Uncertain", "Sinus",
                              "Mixed", "Sinus", None, "Sinus", "Sinus", "Sinus", "Sinus"])
        frame = frame.drop(index=10)
        frame.loc[12, "start_time"] += 450
        annotated = annotate_windows(frame.sample(frac=1, random_state=21))
        ids = annotated.set_index("window_idx")["sinus_run_id"]
        self.assertEqual(ids.dropna().astype(int).to_dict(), {0: 1, 1: 1, 3: 2, 5: 3, 7: 4,
                                                               9: 5, 11: 6, 12: 7})
        self.assertTrue(ids.loc[[2, 4, 6, 8]].isna().all())
        with self.assertRaises(ValueError):
            annotate_windows(pd.concat([frame, frame.iloc[:1]]))
        with self.assertRaises(ValueError):
            annotate_windows(frame.assign(ecg_id=["B"] + ["A"] * (len(frame) - 1)))

    def test_interleaved_af_breaks_nonoverlap_grid(self):
        nominal = make_windows(["Sinus", "AFib", "Sinus"])
        disjoint = annotate_windows(nominal).iloc[::2]
        self.assertEqual(disjoint["sinus_run_id"].tolist(), [1, 2])

    def test_paper_sensitivity_has_inclusive_exact_ratio_cutoffs(self):
        frame = make_windows(["Sinus"] * 128 + ["AFib"] * 32)
        # 80% sinus among classified, and 50% usable among RR eligible.
        frame.loc[range(0, 96, 2), "entropy_eligible"] = False
        self.assertTrue(summarize(frame)["eligible_sinus_predominant_sensitivity"])
        less_usable = frame.copy()
        less_usable.loc[1, "entropy_eligible"] = False
        self.assertTrue(summarize(less_usable)["eligible_primary_analysis"])
        self.assertFalse(summarize(less_usable)["eligible_sinus_predominant_sensitivity"])
        less_sinus = frame.copy()
        less_sinus.loc[0, ["rhythm_type", "analysis_track"]] = ["AFib", AF_TRACK]
        self.assertTrue(summarize(less_sinus)["eligible_primary_analysis"])
        self.assertFalse(summarize(less_sinus)["eligible_sinus_predominant_sensitivity"])


if __name__ == "__main__":
    unittest.main()
