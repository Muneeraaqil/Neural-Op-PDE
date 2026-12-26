# Neural-Op-PDE

**Does a finer grid help a neural PDE solver, or does it just avoid a bad sampling step?**

Take a Fourier neural operator trained on 64 points. Give it a rough heat-diffusion problem sampled at 256 points. If the coarse baseline keeps every fourth input, running the model directly at 256 seems to win by **6.79 percentage points**. Filter the same measurements before downsampling and the ranking flips. Now the 64-point model wins by **1.14 points**.

The strongest result comes from a control. A 48-parameter linear spectral fit reaches **0.23%** error on this case. Heat diffusion acts separately on Fourier modes, so a per-mode linear model has the right structure for the problem.

## Same weights, same targets, different inputs

Mean relative L2 error on 64 held-out rough fields at 256 points. FNO-24 uses five training seeds. Lower is better. The last column gives a paired 95% bootstrap interval for direct minus filtered error, in percentage points. Positive differences favour filtering.

| Equation | Stride to 64 | Filter to 64 | Direct at 256 | Difference in pp [95% interval] |
|:--|--:|--:|--:|--:|
| Heat diffusion | 11.01% | **3.08%** | 4.22% | +1.139 [+1.046, +1.236] |
| Advection | 51.33% | 42.99% | 42.99% | −0.004 [−0.020, +0.010] |
| Viscous Burgers | 3.72% | **3.10%** | 4.53% | +1.425 [+1.247, +1.620] |

Differences use the original, unrounded values. This table highlights one input family and grid. The benchmark also evaluates smooth, training-like and noisy inputs on 128, 256 and 512 points. The result depends on the equation and the model. For example, direct FNO-12 reaches 2.56% on rough Burgers, ahead of both filtered and direct FNO-24. A filtered periodic CNN reaches 0.85%.

### The control that changes the interpretation

Both filtered routes remove the same frequencies. One runs the network on 64 samples and interpolates its output. The other interpolates the input first and runs on 256 points. On rough heat, both round to **3.08%**. Changing just the execution grid moves the error by about −0.004 percentage points. This comparison isolates the effect of where the network runs from the effect of what it sees.

The distinction matters in practice. Filtering requires the original fine measurements. If the sensor only returns 64 point samples, frequencies that have already folded together cannot be recovered from those samples alone.

### A counterexample you can check by hand

At the 64 positions $x=j/64$, the two waves $\cos(2\pi\cdot59x)$ and $\cos(2\pi\cdot5x)$ give identical samples because $59=64-5$. Heat damps them by very different factors. Advection transports both. That is why simply discarding high frequencies has a cost for transport.

In a separate stress test, a single cosine of amplitude 0.25 moves from 25 to 63 cycles per period, with a fixed random phase per field. At frequency 40 the alias enters the linear model’s learned band at 24. At frequency 59 the FNO-24 errors are **33.48%** with striding, **3.57%** with direct inference and **2.68%** with filtering. Each value averages 32 independent base fields and five fits.

## Reproduce the experiment

The benchmark uses Python, NumPy and PyTorch on CPU. It generates all inputs locally. The recorded run used Python 3.12.14, NumPy 2.5.5 and PyTorch 2.15.0 on macOS arm64. Pin these versions for the closest comparison where available. Small differences across numerical libraries are expected.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v

# Short pipeline check in smoke/
python train.py --quick
python evaluate.py --quick

# Complete suite, including the frequency sweep
python train.py
python evaluate.py
python sweep.py
python verify.py
```

The full run trains 45 neural models across three equations. Training curves and the validation-selected checkpoints go to `runs/`. Results go to `runs/results/`. The quick run uses a single seed, two epochs and smaller test sets. Use the full run for the numbers above.

| Output | Contents |
|:--|:--|
| `scores.csv` | 900 means, seed standard deviations where applicable, 95th percentiles and spatial mean errors |
| `contrasts.csv` | 1,080 paired comparisons with bootstrap bounds and per-seed win counts |
| `fits.csv` | Model size, selected epoch, validation error and training time |
| `latency.csv` | 75 median and 90th-percentile timings in milliseconds per batch |
| `observations.npz` | Per-field errors and spatial mean discrepancies by fit, family, grid, route and field, plus raw timings |
| `sweep.csv` | 351 measurements from the frequency sweep |
| `environment.txt` | Software versions, architecture and thread count |

Errors in the CSV files are fractions. Multiply by 100 for the percentages and percentage-point differences shown here.

## Experimental design

| Route in the code | Data presented to the model | Model grid | Scoring |
|:--|:--|:--|:--|
| `stride` | Keep every N/64-th sample | 64 | Fourier interpolate to N |
| `filtered` | Project onto frequencies below 32 cycles per period | 64 | Fourier interpolate to N |
| `lifted` | Interpolate the strided measurements to N | N | Score directly |
| `matched` | Interpolate the filtered measurements to N | N | Score directly |
| `native` | All original measurements | N | Score directly |

The reference solution is shared across all five routes for each field. Projection removes the 64-point Nyquist mode. Upsampling splits a real Nyquist coefficient between its positive and negative frequencies.

**Physics.** Each input is a zero-mean field on the periodic unit interval. Heat uses diffusivity × time = 0.00018. Advection translates the profile right by 0.173. Viscous Burgers uses viscosity 0.02 at time 0.08. Heat and translation use Fourier multipliers. Burgers uses the Cole–Hopf transform. Solutions are computed in float64 on 1,024 points before subsampling. Doubling the reference resolution changed Burgers targets by less than 4 × 10⁻¹⁵ in relative L2 over the tested fields.

**Data.** The generator draws complex Gaussian coefficients with scale proportional to the inverse square root of frequency, then rescales each field to RMS 0.5. The 256 training fields and 64 validation fields contain frequencies 1–24. Test fields use 1–12, 1–24 or 1–55. The noisy condition adds independent Gaussian noise with standard deviation 0.025 to the observations of separate 1–24 fields and keeps clean targets. Each family has 64 fields reused across grids, models and equations.

**Fits.** FNO-12 and FNO-24 retain frequencies 0–12 and 0–24 respectively. Both use three width-12 Fourier blocks with a pointwise branch and GELU. The periodic CNN uses five seven-tap convolutions and 32 hidden channels. The two controls copy the input or fit one complex least-squares multiplier for each frequency 1–24. Every learned model sees the same 64-point training pairs. The neural models use float32, 60 epochs of AdamW, batch size 32, MSE loss and cosine learning-rate decay from 0.004 to 0.00015. Validation error selects the checkpoint. Seeds 11, 23, 37, 41 and 59 vary initialisation and minibatch order on a fixed split.

**Metrics.** Compute the L2 norm of the prediction error divided by the target norm separately for each field. Average these ratios over fields and then over fits. For paired differences, average within-field differences across fits and resample field indices 2,000 times. Percentile intervals condition on the fitted models. They omit training-set uncertainty and have no multiple-comparison correction. The 195,840 individual prediction errors are correlated measurements across the design.

**Timing.** On the recorded arm64 CPU run with one PyTorch thread, median heat FNO-24 latency per batch of 16 training-like inputs at 256 points was 0.907 ms filtered and 2.972 ms direct. The timing includes resampling, conversion and prediction after four warm-ups per route, using 31 interleaved repetitions and seed 11. These timings use a different input family from the error table. Hardware, system load and software versions affect timings.

## Scope and provenance

This is an exploratory synthetic benchmark with a single prediction time per equation. It does not establish performance on real sensors, irregular meshes, long rollouts or higher-dimensional systems. Input aliasing and aliasing inside nonlinear layers are different mechanisms. The experiment manipulates the input and the execution grid. It does not measure layerwise spectra.

[Li et al., ICLR 2021](https://openreview.net/forum?id=c8P9NQVtmnO) introduce the Fourier neural operator. [Colagrande et al., ICLR 2026](https://openreview.net/forum?id=7BUtdMfzay) compare direct inference and coarse inference followed by upsampling on Darcy flow. This project uses three one-dimensional equations, two matched-information comparisons and a frequency sweep to examine the role of sampling.

**Aaqil Muneer · December 2026.** AI-assisted project. OpenAI Codex generated and ran the benchmark code and prepared the analysis. The results have not been independently reproduced or peer reviewed.
