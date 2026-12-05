import numpy as np
from typing import Dict

class DataProfiler:

    def __init__(self):
        pass

    def quick_rhythm_screen(self, rr_segment: np.ndarray) -> Dict:
        if len(rr_segment) < 50:
            return {'likely_afib': False, 'confidence': 'low', 'cv': 0, 'pnn50': 0}
        cv = np.std(rr_segment) / np.mean(rr_segment) if np.mean(rr_segment) > 0 else 0
        diff_rr = np.abs(np.diff(rr_segment))
        pnn50 = 100.0 * np.sum(diff_rr > 0.05) / len(diff_rr) if len(diff_rr) > 0 else 0
        if cv > 0.35 and pnn50 > 40:
            likely_afib = True
            confidence = 'high'
        elif cv > 0.3 or pnn50 > 35:
            likely_afib = True
            confidence = 'low'
        else:
            likely_afib = False
            confidence = 'low'
        return {'likely_afib': likely_afib, 'confidence': confidence, 'cv': float(cv), 'pnn50': float(pnn50)}
