# Sigma-Delta ADC Analysis

Performance analysis for a second-order continuous-time sigma-delta ADC:
SNR and ENOB from the output spectrum, DNL/INL from code-density testing,
and Monte Carlo spread of the headline metrics.

This is clean-room demo code with synthetic data, written for my GitHub
profile. It is based on my TU Munich lab project on a second-order
continuous-time sigma-delta ADC in Cadence Virtuoso (StrongARM latch
comparator, SNR/ENOB/DNL/INL evaluation, Monte Carlo analysis). The analysis
methods here are the same ones applied to the simulated converter output;
no university or employer data is included.

## What the analysis does

1. **Spectral analysis** - windowed FFT of the decimated output, in-band
   signal/noise integration, SNR and ENOB.
2. **Static linearity** - code-density (histogram) test giving DNL and INL
   per code, with missing-code detection.
3. **Monte Carlo summary** - distribution of ENOB over mismatch runs:
   mean, sigma, worst case and yield against a target.

## Run the demo

```bash
python3 examples/run_demo.py
python3 -m unittest discover tests
```

Example output:

```text
SNR 71.8 dB, ENOB 11.6 bit (in-band, OSR 64)
DNL +0.00/-0.01 LSB, INL +0.00/-0.81 LSB, no missing codes
Monte Carlo (200 runs): ENOB mean 11.5 bit, sigma 0.18 bit, yield vs 11 bit: 99.5 %
```

## Layout

```text
src/adc.py          FFT SNR/ENOB, code-density DNL/INL, Monte Carlo summary
examples/run_demo.py end-to-end demo on synthetic converter output
tests/              unit tests with known-answer signals
```

## Skills shown

Mixed-signal fundamentals, sigma-delta conversion, spectral analysis,
static linearity testing, Monte Carlo / yield thinking, NumPy.
