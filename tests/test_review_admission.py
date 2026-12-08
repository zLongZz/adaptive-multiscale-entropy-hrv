import unittest
from modules.layer5_rhythm_detection.review_admission import evidence_disposition

class AdmissionTests(unittest.TestCase):
    def check_route(self, minute, evidence, expected, label='Sinus'):
        row=dict(initial_rhythm='Uncertain',review_rhythm=label,review_minute_agreement=minute)
        self.assertEqual(evidence_disposition(row,evidence),expected)

    def test_minute_can_qualify(self):
        self.check_route('Sinus',None,'minute_supported')

    def test_whole_only_waits(self):
        self.check_route('Uncertain',None,'whole_window_confirmation_pending')

    def test_independent_evidence_can_correct_or_support(self):
        self.check_route('Sinus',('Unreadable','recording-review'),'waveform_disagrees_or_unreadable')
        self.check_route('Uncertain',('Sinus','recording-review'),'waveform_confirmed')

    def test_af_confirmation(self):
        self.check_route('Uncertain',('AFib','recording-review'),'waveform_confirmed','AFib')

    def test_local_evidence_does_not_promote_a_mixed_window(self):
        self.check_route('MixedOrOther',('Sinus','example'),'unresolved_or_mixed','MixedOrOther')
