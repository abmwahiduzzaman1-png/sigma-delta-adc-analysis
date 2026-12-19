"""End-to-end demo: spectral ENOB, DNL/INL, Monte Carlo summary."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adc import (code_density_linearity, monte_carlo_summary,  # noqa: E402
                 spectral_snr, synthetic_output)

spec = spectral_snr(synthetic_output(), osr=64)
print(f"SNR {spec.snr_db:.1f} dB, ENOB {spec.enob_bit:.1f} bit (in-band, OSR 64)")

# Code-density test: ramp input through a 12-bit quantiser with a smooth
# integral nonlinearity bow, as mismatch would produce.
rng = np.random.default_rng(9)
bits = 12
ramp = np.linspace(0, 1, 400_000)
bow = 0.8 / 2 ** bits * np.sin(np.pi * ramp)  # 0.8 LSB peak INL bow
codes = np.clip(((ramp + bow) * 2 ** bits).astype(int), 0, 2 ** bits - 1)
lin = code_density_linearity(codes, bits)
print(f"DNL {lin.max_dnl[0]:+.2f}/{lin.max_dnl[1]:+.2f} LSB, "
      f"INL {lin.max_inl[0]:+.2f}/{lin.max_inl[1]:+.2f} LSB, "
      f"{'no missing codes' if not lin.missing_codes else 'missing codes!'}")

enob_runs = rng.normal(11.5, 0.18, 200)
mc = monte_carlo_summary(enob_runs, target_enob=11.0)
print(f"Monte Carlo ({mc.runs} runs): ENOB mean {mc.mean_enob:.1f} bit, "
      f"sigma {mc.sigma_enob:.2f} bit, yield vs 11 bit: {mc.yield_pct:.1f} %")
