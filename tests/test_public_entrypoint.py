"""Check the public launcher without a clinical dataset or cohort-specific gate."""
import hashlib
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

import run_entropy
from scripts import pipeline_runner


class PublicEntrypointTests(unittest.TestCase):
    def inputs(self, root):
        data = root / 'inputs'; data.mkdir()
        metadata = root / 'metadata.xlsx'; metadata.write_bytes(b'loader-mocked')
        output = root / 'outputs'
        args = ['--data-root', str(data), '--metadata-excel', str(metadata),
                '--output-root', str(output), '--record-id', 'synthetic']
        loader = Mock()
        loader.locator.metadata = pd.DataFrame(index=['synthetic'])
        return args, output, loader

    def test_single_record_empty_entropy_is_completed_and_validated(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, output, loader = self.inputs(Path(tmp))
            loader.load_single_sample.return_value = {
                'hea_info': {'sampling_rate': 200., 'duration_seconds': 900.,
                             'datetime': datetime(2020, 1, 1), 'n_leads': 12,
                             'lead_names': ['II']},
                'lead_data': {'II': []}, 'patient_uid': 'synthetic', 'group_code': 0,
            }
            peaks = np.arange(0, 180001, 160)
            rr = np.diff(peaks) / 200.
            ts = peaks[1:] / 200.
            intervals = dict(r_peaks=peaks, rr_raw=rr, rr_ts_raw=ts, rr=rr, rr_ts=ts)
            with patch.object(run_entropy, 'create_loader', return_value=(loader, None)), patch.object(
                pipeline_runner, '_extract_rr_with_lead_policy', return_value=('II', intervals, [])
            ):
                batch = run_entropy.main(args)
            state = json.loads((batch / 'batch_state.json').read_text())
            accepted = json.loads((batch / 'formal_run_acceptance.json').read_text())
            manifest = json.loads((batch / 'run_manifest.json').read_text())
            self.assertEqual(state['status'], 'completed')
            self.assertEqual(accepted['status'], 'pass')
            self.assertEqual(manifest['selected_records'], 1)
            self.assertFalse(manifest['original_cohort_preflight'])
            self.assertEqual(json.loads((batch / 'selected_ecg_ids.json').read_text()), ['synthetic'])

    def test_optional_evidence_is_forwarded_and_fingerprinted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args, output, loader = self.inputs(root)
            evidence = root / 'evidence.csv'
            evidence.write_text('ecg_id,start_time,end_time,label,evidence_id\n'
                                'synthetic,0,900,Sinus,review-1\n')
            with patch.object(run_entropy, 'create_loader', return_value=(loader, None)), patch.object(
                run_entropy, 'run_layer07', return_value={}
            ) as process, patch.object(run_entropy, 'validate_formal_run', return_value={'status': 'pass'}):
                batch = run_entropy.main(args + ['--whole-window-evidence-csv', str(evidence)])
            self.assertEqual(process.call_args.kwargs['whole_window_evidence_csv'], str(evidence))
            manifest = json.loads((batch / 'run_manifest.json').read_text())
            self.assertEqual(manifest['whole_window_evidence_sha256'], hashlib.sha256(evidence.read_bytes()).hexdigest())

    def test_failed_attempt_is_recorded_and_not_marked_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, output, loader = self.inputs(Path(tmp))
            with patch.object(run_entropy, 'create_loader', return_value=(loader, None)), patch.object(
                run_entropy, 'run_layer07', side_effect=RuntimeError('simulated execution error')
            ), self.assertRaisesRegex(RuntimeError, 'simulated execution error'):
                run_entropy.main(args)
            batches = list(output.iterdir())
            self.assertEqual(len(batches), 1)
            state = json.loads((batches[0] / 'batch_state.json').read_text())
            self.assertEqual(state['status'], 'failed')
            self.assertIn('simulated execution error', state['error'])


if __name__ == '__main__':
    unittest.main()
