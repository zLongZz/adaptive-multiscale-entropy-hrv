import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from modules.layer3_segmentation.peak_coverage import evaluate_peak_coverage, coverage_for_inventory
from modules.layer7_aggregation.segment_first import annotate_windows
from scripts.formal_run_safety import create_fresh_output_directory
from scripts.pipeline_runner import run_layer07
from scripts.run_entropy_feature_extraction import EntropyExtractionConfig, run_entropy_extraction


class PeakCoverageTests(unittest.TestCase):
    def test_native_sample_boundaries_at_three_positions(self):
        for fs in (100, 200, 250):
            for gap_samples, expected in ((30*fs-1, True), (30*fs, False), (30*fs+1, False)):
                for position in ('head', 'tail', 'internal'):
                    with self.subTest(fs=fs, gap=gap_samples, position=position):
                        end = 900*fs
                        if position == 'head':
                            peaks = np.r_[np.arange(gap_samples, end, fs), end]
                        elif position == 'tail':
                            peaks = np.r_[0, np.arange(end-gap_samples, 0, -fs)[::-1]]
                        else:
                            peaks = np.r_[np.arange(0, 400*fs+1, fs),
                                          np.arange(400*fs+gap_samples, end, fs), end]
                        got = evaluate_peak_coverage(peaks, fs, 0, 900)
                        self.assertEqual(got['peak_coverage_pass'], expected)
                        self.assertEqual(got['peak_gap_max_s'], gap_samples/fs)

    def test_missing_peaks_and_invalid_inputs_do_not_pass(self):
        no_peaks = evaluate_peak_coverage([], 200, 0, 900)
        self.assertFalse(no_peaks['peak_coverage_pass'])
        self.assertEqual(no_peaks['peak_gap_max_s'], 900)
        self.assertEqual(no_peaks['peak_coverage_status'], 'no_peaks')
        single = evaluate_peak_coverage([90000], 200, 0, 900)
        self.assertEqual(single['peak_gap_max_s'], 450)
        self.assertTrue(np.isnan(single['peak_gap_internal_s']))
        for peaks, fs in ((None, 200), ([0, 0], 200), ([2, 1], 200), ([-1], 200),
                          ([.5], 200), ([np.nan], 200), ([0, 1], 0), ([0, 1], np.nan)):
            with self.subTest(peaks=peaks, fs=fs), self.assertRaises(ValueError):
                evaluate_peak_coverage(peaks, fs, 0, 900)

    def test_nominal_endpoints_and_batch_match(self):
        peaks = np.arange(0, 1800*200+1, 200)
        windows = [dict(start_time=s, end_time=s+900) for s in (0, 450, 900)]
        got = coverage_for_inventory(peaks, 200, windows)
        for row, bounds in zip(got, windows):
            self.assertEqual(row, evaluate_peak_coverage(peaks, 200, **bounds))
            self.assertEqual(row['peak_gap_head_s'], 0)
            self.assertEqual(row['peak_gap_tail_s'], 0)
            self.assertTrue(row['peak_coverage_pass'])

    def test_coverage_failure_breaks_run_but_preserves_rhythm(self):
        frame = pd.DataFrame(dict(ecg_id=['A']*3, window_idx=[0,1,2], start_time=[0,450,900],
                                  layer3_eligible=True, rhythm_type='Sinus',
                                  analysis_track='sinus_primary_v2', entropy_eligible=True,
                                  primary_lead='II', selected_lead='II',
                                  peak_coverage_pass=[True,False,True]))
        result = annotate_windows(frame)
        self.assertEqual(result.sinus_entropy_usable.tolist(), [True,False,True])
        self.assertEqual(result.sinus_run_id.dropna().tolist(), [1,2])
        self.assertEqual(result.rhythm_type.tolist(), ['Sinus']*3)
        with self.assertRaises(KeyError):
            annotate_windows(frame.drop(columns='peak_coverage_pass'))


class FreshAttemptTests(unittest.TestCase):
    def test_reused_directory_and_resume_are_refused_without_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'attempt'
            create_fresh_output_directory(path)
            sentinel=path/'retained.txt'; sentinel.write_text('unchanged')
            with self.assertRaises(FileExistsError):
                create_fresh_output_directory(path)
            with self.assertRaises(FileExistsError):
                run_layer07(None, ['A'], str(path))
            with self.assertRaises(ValueError):
                run_layer07(None, ['A'], str(Path(tmp)/'new'), resume=True)
            self.assertFalse((Path(tmp)/'new').exists())
            self.assertEqual(sentinel.read_text(), 'unchanged')

    def test_duplicate_inputs_fail_before_output_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'new'
            with self.assertRaises(ValueError):
                run_layer07(None, ['A','A'], str(path))
            self.assertFalse(path.exists())

    def test_formal_entry_refuses_resume_before_loading(self):
        cfg=EntropyExtractionConfig(resume_dir='/unused/previous')
        with self.assertRaisesRegex(ValueError, 'Resume is disabled'):
            run_entropy_extraction(cfg)
