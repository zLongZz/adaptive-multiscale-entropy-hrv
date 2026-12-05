from pathlib import Path
import sys
import unittest

import numpy as np


CORE_ROOT = Path(__file__).resolve().parents[1]
if str(CORE_ROOT) not in sys.path:
    sys.path.insert(0, str(CORE_ROOT))

from modules.layer6_features.rcmse_numba import (
    _count_matches_numba,
    compute_rcmse_fast,
)


def reference_counts(data: np.ndarray, m: int, r: float) -> tuple[int, int]:
    """按 SampEn 定义在同一组可扩展起点上计算 m 与 m+1 维匹配数。"""
    values = np.asarray(data, dtype=np.float64)
    n_starts = len(values) - m
    count_m = 0
    count_m1 = 0
    for i in range(n_starts):
        for j in range(i + 1, n_starts):
            if np.max(np.abs(values[i : i + m] - values[j : j + m])) < r:
                count_m += 1
            if np.max(np.abs(values[i : i + m + 1] - values[j : j + m + 1])) < r:
                count_m1 += 1
    return count_m, count_m1


class SampEnBoundaryFixTests(unittest.TestCase):
    def test_constant_series_has_equal_match_counts_and_zero_entropy(self):
        data = np.ones(30, dtype=np.float64)
        count_m, count_m1 = _count_matches_numba(data, m=2, r=1.0)
        self.assertEqual(count_m, 378)
        self.assertEqual(count_m1, 378)
        self.assertEqual(count_m, count_m1)

    def test_numba_counts_match_definition_reference(self):
        rng = np.random.default_rng(20260809)
        for n in (8, 15, 30, 61):
            for m in (1, 2, 3):
                data = rng.normal(size=n)
                r = 0.5 * float(np.std(data))
                expected = reference_counts(data, m=m, r=r)
                actual = _count_matches_numba(data, m=m, r=r)
                self.assertEqual(actual, expected, msg=f"n={n}, m={m}")

    def test_m_plus_one_matches_never_exceed_m_matches(self):
        rng = np.random.default_rng(20260810)
        for _ in range(20):
            data = rng.normal(size=50)
            count_m, count_m1 = _count_matches_numba(data, m=2, r=0.4)
            self.assertLessEqual(count_m1, count_m)

    def test_last_extendable_template_is_included(self):
        data = np.zeros(7, dtype=np.float64)
        expected = reference_counts(data, m=2, r=0.1)
        actual = _count_matches_numba(data, m=2, r=0.1)
        self.assertEqual(expected, (10, 10))
        self.assertEqual(actual, expected)

    def test_rcmse_output_is_finite_and_nonnegative_on_variable_rr(self):
        rng = np.random.default_rng(20260811)
        rr = 0.8 + rng.normal(0.0, 0.08, size=900)
        result = compute_rcmse_fast(rr, scales=range(1, 21), m=2, r_factor=0.15, min_length=30)
        values = np.asarray([result[f"MSE_{tau}"] for tau in range(1, 21)])
        self.assertTrue(np.all(np.isfinite(values)))
        self.assertTrue(np.all(values >= 0.0))


if __name__ == "__main__":
    unittest.main()
