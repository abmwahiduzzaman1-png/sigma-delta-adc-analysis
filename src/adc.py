"""Sigma-delta ADC performance analysis (demo, synthetic data).

Spectral SNR/ENOB, code-density DNL/INL and Monte Carlo summary - the same
metrics evaluated for a second-order continuous-time sigma-delta ADC lab
design, here applied to synthetic converter output.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SpectralResult:
    snr_db: float
    enob_bit: float
    signal_power: float
    noise_power: float


def spectral_snr(samples: np.ndarray, osr: int = 64) -> SpectralResult:
    """In-band SNR/ENOB from a windowed FFT.

    The signal bin (and its window leakage neighbours) count as signal;
    every other in-band bin counts as noise. DC is excluded.
    """
    n = len(samples)
    window = np.hanning(n)
    spectrum = np.fft.rfft(samples * window)
    power = np.abs(spectrum) ** 2

    in_band = max(2, n // (2 * osr))
    band = power[:in_band].copy()
    signal_bin = int(np.argmax(band[1:]) + 1)
    lo, hi = max(1, signal_bin - 2), min(in_band, signal_bin + 3)
    signal_power = float(band[lo:hi].sum())
    noise_power = float(band[1:].sum() - signal_power)
    snr_db = 10 * np.log10(signal_power / noise_power)
    enob = (snr_db - 1.76) / 6.02
    return SpectralResult(float(snr_db), float(enob), signal_power, noise_power)


@dataclass
class LinearityResult:
    dnl_lsb: np.ndarray
    inl_lsb: np.ndarray
    missing_codes: list[int]

    @property
    def max_dnl(self) -> tuple[float, float]:
        return float(self.dnl_lsb.max()), float(self.dnl_lsb.min())

    @property
    def max_inl(self) -> tuple[float, float]:
        return float(self.inl_lsb.max()), float(self.inl_lsb.min())


def code_density_linearity(codes: np.ndarray, bits: int) -> LinearityResult:
    """DNL/INL from a code-density (histogram) test with a ramp/sine input
    already converted to uniform code probabilities by the caller."""
    n_codes = 2 ** bits
    counts = np.bincount(codes, minlength=n_codes).astype(float)
    # Endpoint codes collect out-of-range input; exclude them from the fit.
    ideal = counts[1:-1].sum() / (n_codes - 2)
    dnl = counts / ideal - 1
    dnl[0] = dnl[-1] = 0.0
    inl = np.cumsum(dnl)
    inl -= np.linspace(inl[0], inl[-1], n_codes)  # endpoint correction
    missing = [int(c) for c in range(1, n_codes - 1) if counts[c] == 0]
    return LinearityResult(dnl, inl, missing)


@dataclass
class MonteCarloSummary:
    runs: int
    mean_enob: float
    sigma_enob: float
    worst_enob: float
    yield_pct: float


def monte_carlo_summary(enob_runs: np.ndarray,
                        target_enob: float = 11.0) -> MonteCarloSummary:
    return MonteCarloSummary(
        runs=len(enob_runs),
        mean_enob=float(enob_runs.mean()),
        sigma_enob=float(enob_runs.std(ddof=1)),
        worst_enob=float(enob_runs.min()),
        yield_pct=float((enob_runs >= target_enob).mean() * 100),
    )


def synthetic_output(n: int = 65536, osr: int = 64, enob_target: float = 11.6,
                     seed: int = 5) -> np.ndarray:
    """Decimated sigma-delta output: sine plus shaped, in-band noise floor
    sized to land near the target ENOB."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    signal_bin = 37  # coherent-ish tone inside the band
    signal = 0.9 * np.sin(2 * np.pi * signal_bin * t / n)
    snr_target_db = 6.02 * enob_target + 1.76
    signal_power = 0.9 ** 2 / 2
    noise_power_total = signal_power / 10 ** (snr_target_db / 10)
    # White noise spread over the full Nyquist band; only 1/OSR lands in-band.
    noise = rng.normal(0, np.sqrt(noise_power_total * osr), n)
    return signal + noise
