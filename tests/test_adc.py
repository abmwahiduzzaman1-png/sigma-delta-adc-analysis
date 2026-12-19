import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adc import (code_density_linearity, monte_carlo_summary,  # noqa: E402
                 spectral_snr, synthetic_output)


class TestSpectral(unittest.TestCase):
    def test_enob_near_target(self):
        result = spectral_snr(synthetic_output(enob_target=11.6), osr=64)
        self.assertAlmostEqual(result.enob_bit, 11.6, delta=0.4)


class TestLinearity(unittest.TestCase):
    def test_ideal_quantiser_has_zero_dnl(self):
        bits = 8
        codes = np.repeat(np.arange(2 ** bits), 100)
        lin = code_density_linearity(codes, bits)
        self.assertLess(np.abs(lin.dnl_lsb[1:-1]).max(), 0.01)
        self.assertEqual(lin.missing_codes, [])


class TestMonteCarlo(unittest.TestCase):
    def test_summary(self):
        mc = monte_carlo_summary(np.array([11.0, 11.5, 12.0]), target_enob=11.0)
        self.assertEqual(mc.runs, 3)
        self.assertAlmostEqual(mc.mean_enob, 11.5)
        self.assertAlmostEqual(mc.yield_pct, 100.0)


if __name__ == "__main__":
    unittest.main()
