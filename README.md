# Neural-Op-PDE

**Does a finer grid help a neural PDE solver, or does it just avoid a bad sampling step?**

This repository is a reproducible one-dimensional benchmark. A model is trained on 64-point periodic fields and then scored on finer grids under five observation routes. The comparison separates two questions: what information the model sees, and which grid the model runs on.

The numbers below come from the recorded full run in `results/full/`. An earlier README draft listed unreproduced figures; those figures are not used here.

## Same weights, same targets, different inputs

Mean relative L2 error for FNO-24 on 64 held-out rough fields at 256 points. The model uses five training seeds. Lower is better. The last column is the paired difference of native minus filtered error, in percentage points, with a 95% bootstrap interval over fields. Positive differences favour filtering.

| Equation | Stride to 64 | Filter to 64 | Direct at 256 | Difference in pp [95% interval] |
|:--|--:|--:|--:|--:|
| Heat diffusion | 13.32% | **6.30%** | 11.31% | +5.012 [+4.604, +5.437] |
| Advection | 51.63% | 43.40% | 43.50% | +0.102 [+0.063, +0.144] |
| Viscous Burgers | 11.68% | **8.63%** | 15.24% | +6.604 [+5.971, +7.317] |

Differences use the original values in `results/full/contrasts.csv`. On rough heat and Burgers, filtering before the 64-point model beats both striding and direct 256-point inference. On rough advection, filtering and direct inference are close, and both beat striding.

The same FNO-24 weights on training-like fields at 256 points stay near 1.1–1.4% for all three equations. The rough-field gap is therefore about out-of-band content and sampling, not a failure to fit the training band.

### The control that changes the interpretation

Both filtered routes remove the same frequencies. One runs the network on 64 samples and interpolates its output (`filtered`). The other interpolates the filtered input first and runs on 256 points (`matched`). On rough heat, FNO-24 scores **6.30%** on both routes after rounding. The unrounded means are 0.0629845192 and 0.0630001702. Changing the execution grid after the same filter barely moves the error. The useful comparison is therefore what the model is shown, not the mere fact that a finer grid is available.

A 48-parameter linear spectral fit reaches **0.22%** error on rough heat with native or filtered inputs. Heat diffusion acts separately on Fourier modes, so a per-mode linear model has the right structure. The same linear model scores 43.34% on rough advection and 16.61% on rough Burgers.

Filtering requires the original fine measurements. If a sensor only returns 64 point samples, frequencies that have already folded together cannot be recovered from those samples alone.

### Other measured patterns from the same full run

- FNO-12 keeps modes 0–12. On rough Burgers at 256 points it scores 1.57% filtered and 1.60% native, ahead of FNO-24 on that case.
- A filtered periodic CNN scores 0.85% on rough heat. The same CNN run natively at 256 points scores 58.55% on that case. The CNN kernel covers a different physical width at 256 than at the 64-point training grid.
- On training-like native inputs at 256 points, FNO-24 scores 1.11% heat, 1.22% advection and 1.36% Burgers. FNO-12 scores 32.61% on training-like advection because modes 13–24 lie outside its retained band.
- Noisy training-like observations with standard deviation 0.025 raise FNO-24 error relative to the clean training-like case. Filtered heat is 1.87%, native heat is 2.12%, and strided heat is 3.27%.

### A counterexample you can check by hand

At the 64 positions \(x=j/64\), the two waves \(\cos(2\pi\cdot59x)\) and \(\cos(2\pi\cdot5x)\) give identical samples because \(59=64-5\). Heat damps them by very different factors. Advection transports both. That is why discarding the fine samples has a cost for transport.

`sweep.py` repeats a single cosine of amplitude 0.25 from 25 to 63 cycles per period, with a fixed random phase per field. At frequency 40 the 64-point alias enters the linear model's learned band at 24. On advection at frequency 59, FNO-24 relative error is 146.12% with striding, 99.78% with direct inference and 100.53% with filtering. Each value averages 32 fields; the FNO averages five fits.

Heat and Burgers damp those high-frequency cosines so strongly that the target L2 norm can fall below \(10^{-12}\). Relative error is then undefined or dominated by a vanishing denominator. The sweep file therefore also stores absolute L2 error and the target norm. At heat frequency 59, FNO-24 absolute error is 2.476 with striding, 0.576 with direct inference and 0.156 with filtering, while the mean target L2 norm is \(1\times10^{-10}\).

## Reproduce the experiment

The benchmark uses Python, NumPy and PyTorch. It generates all inputs locally. The recorded full run used Python 3.12.3, NumPy 2.5.5 and PyTorch 2.15.0+cpu on Linux x86_64. Pin the versions in `requirements.txt` for the closest comparison. Small differences across numerical libraries and hardware are expected.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v

# Short pipeline check in smoke/
python train.py --quick
python evaluate.py --quick
python sweep.py --quick
python verify.py --quick

# Complete suite, including the frequency sweep
python train.py
python evaluate.py
python sweep.py
python verify.py
```

On a CPU-only machine, install the CPU wheel if the default PyTorch package is too large:

```bash
python -m pip install numpy==2.5.5
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```

The full run trains 45 neural models across three equations. Training curves and the validation-selected checkpoints go to `runs/`. Results go to `runs/results/`. The recorded copies live in `results/full/` and `results/quick/`. The quick run uses one seed, two epochs and 16 test fields. Use the full run for the numbers above. The quick neural fits remain near 100% relative error after two epochs; they check that the pipeline executes.

| Output | Contents |
|:--|:--|
| `scores.csv` | 900 means, seed standard deviations where applicable, 95th percentiles and spatial mean errors |
| `contrasts.csv` | 1,080 paired neural comparisons with bootstrap bounds and per-field win counts |
| `fits.csv` | Model size, selected epoch, validation error and training time |
| `latency.csv` | 75 median and 90th-percentile timings in milliseconds per batch |
| `observations.npz` | Per-field errors and spatial mean discrepancies by fit, family, grid, route and field |
| `sweep.csv` | 702 measurements from the frequency sweep, including absolute L2 and target norms |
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

**Physics.** Each input is a zero-mean field on the periodic unit interval. Heat uses diffusivity × time = 0.00018. Advection translates the profile right by 0.173. Viscous Burgers uses viscosity 0.02 at time 0.08. Heat and translation use Fourier multipliers. Burgers uses the Cole–Hopf transform. Solutions are computed in float64 on 1,024 points before subsampling. In `verify.py`, doubling the Burgers reference resolution on a training-like field changed the 1,024-point target by \(1.767\times10^{-13}\) relative L2.

**Data.** The generator draws complex Gaussian coefficients with scale proportional to the inverse square root of frequency, then rescales each field to RMS 0.5. The 256 training fields and 64 validation fields contain frequencies 1–24. Test fields use 1–12, 1–24 or 1–55. The noisy condition adds independent Gaussian noise with standard deviation 0.025 to the observations of separate 1–24 fields and keeps clean targets. Each family has 64 fields reused across grids, models and equations. The data seed is 20261227.

**Fits.** FNO-12 and FNO-24 retain frequencies 0–12 and 0–24 respectively. Both use three width-12 Fourier blocks with a pointwise branch and GELU. The periodic CNN uses five seven-tap convolutions and 32 hidden channels. The two controls copy the input or fit one complex least-squares multiplier for each frequency 1–24 and zero the remaining modes. Every learned model sees the same 64-point training pairs. The neural models use float32, 60 epochs of AdamW, batch size 32, MSE loss, weight decay \(10^{-4}\) and cosine learning-rate decay from 0.004 to 0.00015. Validation error selects the checkpoint. Seeds 11, 23, 37, 41 and 59 vary initialisation and minibatch order on a fixed split.

**Metrics.** Compute the L2 norm of the prediction error divided by the target norm separately for each field. If the target norm is below \(10^{-12}\), the relative error is treated as undefined unless the prediction error is also below that floor. Average defined ratios over fields and then over fits. For paired differences, average within-field differences across fits and resample field indices 2,000 times. Percentile intervals condition on the fitted models. They omit training-set uncertainty and have no multiple-comparison correction.

**Timing.** On the recorded x86_64 CPU run, latency used one PyTorch thread. Median heat FNO-24 time per batch of 16 training-like inputs at 256 points was 2.305 ms filtered and 2.686 ms native. The timing includes resampling, conversion and prediction after four warm-ups per route, using 31 interleaved repetitions and seed 11. Hardware, system load and software versions affect timings.

## Scope and provenance

This is an exploratory synthetic benchmark with a single prediction time per equation. It does not establish performance on real sensors, irregular meshes, long rollouts or higher-dimensional systems. Input aliasing and aliasing inside nonlinear layers are different mechanisms. The experiment manipulates the input and the execution grid. It does not measure layerwise spectra.

[Li et al., ICLR 2021](https://openreview.net/forum?id=c8P9NQVtmnO) introduce the Fourier neural operator. [Colagrande et al., ICLR 2026](https://openreview.net/forum?id=7BUtdMfzay) compare direct inference and coarse inference followed by upsampling on Darcy flow. This project uses three one-dimensional equations, two matched-information comparisons and a frequency sweep to examine the role of sampling.

The code in this repository was written to match the benchmark interface described above. The reported errors, intervals and timings were measured by running that code. They have not been independently reproduced or peer reviewed.
