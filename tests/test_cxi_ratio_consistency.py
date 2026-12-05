from pathlib import Path
import inspect
import sys
import unittest

import numpy as np


CORE_ROOT = Path(__file__).resolve().parents[1]
if str(CORE_ROOT) not in sys.path:
    sys.path.insert(0, str(CORE_ROOT))

from config.formal_code_lock import build_active_parameter_snapshot
from modules.layer6_features.rcmse_numba import (
    CXI_RATIO_DENOMINATOR_MIN,
    _compute_cxi_ratio,
    compute_rcmse_fast,
)
from scripts import pipeline_runner


class CXIRatioConsistencyTests(unittest.TestCase):
    def test_denominator_boundary_matrix(self):
        cases = (
            (1.0, np.nan, False),
            (1.0, -1.0, False),
            (1.0, 0.0, False),
            (1.0, 1e-12, False),
            (1.0, CXI_RATIO_DENOMINATOR_MIN, False),
            (1.0, np.nextafter(CXI_RATIO_DENOMINATOR_MIN, np.inf), True),
            (1.0, 0.5, True),
        )
        for mse_short, mse_long, should_be_finite in cases:
            with self.subTest(mse_long=mse_long):
                value = _compute_cxi_ratio(mse_short, mse_long)
                self.assertEqual(np.isfinite(value), should_be_finite)
                if should_be_finite:
                    self.assertEqual(value, mse_short / mse_long)

    def test_nonfinite_short_value_returns_nan(self):
        self.assertTrue(np.isnan(_compute_cxi_ratio(np.nan, 1.0)))

    def test_code_lock_uses_the_exported_threshold(self):
        snapshot = build_active_parameter_snapshot()
        actual = snapshot["layer6_features"]["cxi_ratio_denominator_min"]
        self.assertEqual(actual, CXI_RATIO_DENOMINATOR_MIN)

    def test_formal_runner_does_not_recompute_cxi_ratio(self):
        source = inspect.getsource(pipeline_runner)
        self.assertNotIn("mse_short / mse_long", source)
        self.assertNotIn("features.update({\"CXI\"", source)

    def test_rcmse_ratio_matches_the_single_helper(self):
        rng = np.random.default_rng(20260810)
        rr = 0.8 + rng.normal(0.0, 0.08, size=900)
        result = compute_rcmse_fast(rr)
        expected = _compute_cxi_ratio(result["MSE_short"], result["MSE_long"])
        self.assertEqual(result["CXI_ratio"], expected)


if __name__ == "__main__":
    unittest.main()
