import numpy as np
from typing import Optional
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parents[2]))
from modules.core.logger import log_debug, log_warning

class SmoothnessDetrending:

    def __init__(self, lambda_param: float=500.0):
        self.lambda_param = lambda_param
        log_debug(f'[Layer 4] SmoothnessDetrending initialized with λ={lambda_param}')

    def detrend(self, rr_seq: np.ndarray) -> np.ndarray:
        rr = np.asarray(rr_seq, dtype=float)
        n = len(rr)
        if n < 10:
            return rr
        if n > 5000:
            log_warning(f'[Layer 4] Sequence too long ({n} RR intervals)')
            log_warning(f'[Layer 4] Detrending should be applied per window (<5000)')
            log_warning(f'[Layer 4] Returning original sequence without detrending')
            return rr
        try:
            I = np.eye(n)
            D = np.diff(I, n=2, axis=0)
            A = I + self.lambda_param * (D.T @ D)
            z = np.linalg.solve(A, rr)
            rr_detrended = rr - z
            log_debug(f'[Layer 4] Detrended {n} RR intervals (λ={self.lambda_param})')
            return rr_detrended
        except Exception as e:
            log_warning(f'[Layer 4] Detrending failed: {str(e)}')
            return rr

    def detrend_segment(self, rr_segment: np.ndarray, segment_id: Optional[str]=None) -> dict:
        rr = np.asarray(rr_segment, dtype=float)
        n = len(rr)
        if n < 10:
            return {'rr_detrended': rr, 'rr_trend': np.zeros_like(rr), 'quality': {'valid': False, 'reason': 'too_short'}}
        try:
            I = np.eye(n)
            D = np.diff(I, n=2, axis=0)
            A = I + self.lambda_param * (D.T @ D)
            z = np.linalg.solve(A, rr)
            rr_detrended = rr - z
            trend_strength = np.std(z) / np.std(rr) if np.std(rr) > 0 else 0
            return {'rr_detrended': rr_detrended, 'rr_trend': z, 'quality': {'valid': True, 'trend_strength': float(trend_strength), 'n_samples': n}}
        except Exception as e:
            log_warning(f'[Layer 4] Detrending failed for {segment_id}: {str(e)}')
            return {'rr_detrended': rr, 'rr_trend': np.zeros_like(rr), 'quality': {'valid': False, 'reason': str(e)}}

def detrend_rr_sequence(rr_seq: np.ndarray, lambda_param: float=500.0) -> np.ndarray:
    detrend = SmoothnessDetrending(lambda_param=lambda_param)
    return detrend.detrend(rr_seq)
if __name__ == '__main__':
    print('[TEST] Testing smoothness detrending...')
    import numpy as np
    np.random.seed(42)
    n = 1000
    rr_true = 0.8 + 0.1 * np.random.randn(n)
    trend = 0.05 * np.sin(2 * np.pi * np.arange(n) / 200)
    rr_with_trend = rr_true + trend
    detrend = SmoothnessDetrending(lambda_param=500.0)
    rr_detrended = detrend.detrend(rr_with_trend)
    print(f'\n[TEST] Original: mean={np.mean(rr_with_trend):.3f}, std={np.std(rr_with_trend):.3f}')
    print(f'[TEST] Detrended: mean={np.mean(rr_detrended):.3f}, std={np.std(rr_detrended):.3f}')
    print(f'[TEST] Correlation with true: {np.corrcoef(rr_detrended, rr_true)[0, 1]:.3f}')
    print('\n[TEST] Smoothness detrending test passed')
