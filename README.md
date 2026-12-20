# width-debias

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24617596.svg)](https://doi.org/10.5281/zenodo.24617596)

**Correction of the noise bias in fitted profile widths, for
mean-squared-displacement (MSD) diffusion measurements.**

A width fitted to a noisy profile scatters about the true width, and squaring
it to form the mean squared width turns that scatter into a bias. On average
the fitted mean squared width exceeds the noise-free one by the width's
estimation variance, `E[sigma_hat^2] = sigma^2 + Var(sigma_hat)`. To leading
order Var(sigma_hat) is the Cramér-Rao value, which for a Gaussian profile at a
fixed pixel spacing `dx` is `(2/sqrt(pi)) sigma dx / CNR^2`, so the bias grows
as the contrast-to-noise ratio (CNR) falls. In a transient measurement the CNR
falls frame by frame as the population decays, so the bias rises over time,
tilts the MSD curve upward, and inflates the diffusion coefficient D. In
simulation (Gaussian profile, D = 0.02 sigma_0^2/tau, initial CNR 34) an
unweighted fit returns 1.20 times the reference D. Inverse-variance weighting
corrects the unequal noise across frames but cannot remove a mean bias present
in every point.

The mean squared width (`sigma^2`, `sigma2` in code) is the width quantity
the fit returns: the profile's second moment for the Gaussian,
generalized-Gaussian, and moment estimators, and the square of the Gaussian
component's width for the Voigt profile.

The package corrects each profile's fitted width, and the MSD and D follow. It
subtracts a Monte Carlo calibrated bias `sigma2_bias(CNR)` from each frame's
fitted mean squared width before the slope fit, keyed on the per-frame CNR; in
the same simulation the corrected fit returns 1.01 times the reference. The
calibration is built at D = 0, so it does not require a prior value of D.
Removing the fit's lower bound on the width does not help: above a per-frame
CNR of about 1.5 the bounded and unbounded fits are identical, and both carry
the full bias. Below a per-frame CNR of about 1 the fits spread into a broad
upper tail and the correction no longer holds (see [On real
data](#on-real-data)). The derivation of the additive form is in
[`docs/DERIVATION.md`](https://github.com/thiebes/width-debias/blob/v0.9.0/docs/DERIVATION.md).

## Install

```bash
pip install width-debias            # core: NumPy and SciPy
pip install "width-debias[cnr]"     # adds fft-cnr, for per-frame CNR from measured profiles
```

To run the experiments and tests, install from a clone of the
[repository](https://github.com/thiebes/width-debias):

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows;  source .venv/bin/activate elsewhere
pip install -e .[dev]           # core + matplotlib + pytest + fft-cnr
```

`uv.lock` in the repository records the exact environment that produced the
committed results.

## Quick start

```python
import numpy as np
from width_debias import Experiment, calibrate_d_free, evaluate

cnr0 = np.array([5, 8, 13, 21, 34, 55, 90])
lookup = calibrate_d_free(cnr0, n_runs=300)       # D-free lookup sigma2_bias(CNR)

exp = Experiment(D=0.02)                          # sigma_0^2/tau; L_D/FWHM_0 ~ 0.085
results = evaluate(exp, cnr0, lookup, n_runs=300)

r = results["subtract"]
se = np.hypot(r.spread / np.sqrt(300), r.cal_se)  # evaluation + calibration SE
print(r.mean_bias, se)                            # <D_est>/D_ref per CNR_0
```

On a measurement, the per-frame CNR for the subtraction comes from
`series_cnr` (which uses `fft-cnr`; see
[Which per-frame CNR](#which-per-frame-cnr-single-frame-or-series)), the
corrected MSD and weights from `msd_and_weights("subtract", ...)`, the slope
from `fit_D`, and the calibration's contribution to the uncertainty from
`calibration_D_se`:

```python
import numpy as np
from width_debias import (GaussianModel, calibrate_d_free, calibration_D_se,
                          fit_D, msd_and_weights, series_cnr)

# times (n_frames,); profiles (n_frames, n_pixels) cut to about +/-4 sigma_0
# around the spot; sigma2_px (n_frames,) the mean squared widths fitted with
# `model`, in px^2; sigma0_px the t = 0 width in pixels
model = GaussianModel()                          # the width fit's profile model
n_pixels = profiles.shape[1]
x = np.arange(n_pixels) / sigma0_px              # the pixel axis in units of sigma_0
v = sigma2_px / sigma0_px**2                     # in units of sigma_0^2
lookup = calibrate_d_free(cnr0, half_window=(n_pixels / 2) / sigma0_px,
                          n_pixels=n_pixels, model=model)   # the data's grid
cnr = series_cnr(profiles, x, times, model, sigma2=v).cnr
msd, w = msd_and_weights("subtract", v, cnr, lookup,
                         min_cnr=1.3)            # drop frames below the cutoff
fit = fit_D(times, msd, w)
D = fit.D * sigma0_px**2                         # px^2 per unit time
se = np.hypot(fit.D_se, calibration_D_se(times, msd, w, cnr, lookup)) * sigma0_px**2
```

For a feature of negative contrast (a dip), see
[On real data](#on-real-data).

Where the lowest per-frame CNR in the fit is about 8 or more, calibrated
weights at the single-frame CNR (`per_frame_cnr`) are enough; do not subtract
at it (see the next section).

## On real data

The validation keys the lookup on the exact per-frame CNR, uses a calibration
built for the same geometry as the data, and drops frames below the cutoff. On a
measurement each of these is a step for the user. The library records the
calibration's geometry but does not check it against the data.

- **Match the calibration to the data.** `sigma2_bias` is a bias in the mean
  squared width, in the squared length unit of the calibration, and its size
  depends on the pixel grid, the profile model and its fit bound, and the
  noise law. Work in units of the measured t = 0 width sigma_0: divide the
  pixel axis by sigma_0 and the fitted mean squared widths by sigma_0^2, build
  the calibration with the data's pixel count and half-window in those units
  (`calibrate_d_free(cnr0, half_window=(n_pixels / 2) / sigma0_px,
  n_pixels=n_pixels, model=..., noise_model=...)`), and multiply the fitted D
  and its standard error (SE) by sigma_0^2 at the end. A calibration in units
  of sigma_0 applied to widths in micrometres subtracts a bias that is off by
  the square of the unit ratio (16 for sigma_0 = 0.25 μm).
- **Use enough calibration runs.** The lookup's own Monte Carlo error is
  shared by every measurement made with it, so it does not show in their
  scatter and does not average down. For one measurement, combine
  `calibration_D_se` with the fit's SE in quadrature, as in the example above.
  For the mean of N measurements made with one lookup, combine the calibration
  SE once, in quadrature, with the statistical error of the mean, not divided
  by the square root of N; the mean of the per-measurement `calibration_D_se`
  values is an upper bound on it. The quick start does this for the mean of
  300 runs (`r.cal_se` is the mean of the per-run values), with `n_runs` equal
  to N, so there the two terms are about equal. The calibration SE of D falls
  as one over the square root of `n_runs`, the runs per initial-CNR point (400
  by default). In the validation it is at most about `s / sqrt(n_runs)`, with
  `s` the spread of D over single measurements: summed over the cells, their
  ratio is 0.92 to 0.98 per shape and window where every frame is read at a
  calibrated CNR, and 0.80 to 0.91 where the frames fall between calibrated
  CNRs, as a measurement's frames almost always do
  (`experiments/dfree-calibration`). With `n_runs` equal to N the calibration
  SE can be as large as the statistical error of the mean, so choose `n_runs`
  well above the number of measurements to be averaged: at 4N the combined SE
  of the mean is at most about 1.12 times its statistical error, so the
  default suits means of up to about 100 measurements.
- **Drop frames below the cutoff.** The correction holds above a per-frame CNR
  of about 1 (the per-profile floor is 0.89 to 1.51 depending on shape). The
  validations set the weight of
  frames below a per-frame CNR of 1.0 or 1.3 to zero before `fit_D`;
  `msd_and_weights(..., min_cnr=...)` does the same, and applies no cutoff
  unless asked. A CNR outside the calibrated grid, or for a width-aware
  lookup a width outside its width grid, takes the value at the nearest grid
  edge; nothing is extrapolated. `msd_and_weights` (for the frames the slope
  fit uses) and `corrected_sigma2` then issue a `CalibrationRangeWarning`
  that names the quantity out of range.
  `lookup.outside_calibration(cnr, sigma2)` returns the test of the bias read
  per frame as a boolean array, with `sigma2` the width the bias is read at
  (`key_sigma2`, or each frame's own fitted mean squared width), for a script
  to act on. For a lookup without a width axis, such as `calibrate_d_free`'s,
  that is the whole test. For a width-aware lookup, `msd_and_weights` also
  reads the weights at the CNR alone unless it is given `key_sigma2` and the
  lookup has per-frame variances; `lookup.outside_calibration(cnr)` tests that
  read.
- **Know what the standard error covers.** `fit_D`'s `D_se` propagates the
  calibrated per-frame variances through the weighted fit, and
  `calibration_D_se` returns the calibration's own Monte Carlo error
  separately; combine the two in quadrature. Neither includes profile-model
  mismatch, curvature of the trajectory, the choice of fit range, correlated
  or signal-dependent noise that the calibration does not model, or the
  variability between acquisitions. Their validity rests on the assumptions
  behind the calibrated variances and their propagation: a calibration whose
  noise law, geometry, and profile model match the data, independent frame
  errors, and per-frame variances that hold at each frame's own width (the
  D-free calibration measures them at sigma_0^2). In a forthcoming study, on
  measured profiles the two terms combined were well below a standard error
  from a leave-one-batch-out jackknife over the acquisition, and in
  simulations matched to the measured design their nominal 0.95 interval
  covered the nominal D far less often than that.
- **Check the uncertainty with a simulation matched to the measurement.**
  Simulate the measurement's own design (pixel grid and window in units of
  sigma_0, delays, the per-frame CNR series, a D near the estimate, and the
  noise law), pass every realisation through the same calibration, cutoff,
  and fit, and compare the spread of D with the reported standard error:

  ```python
  import numpy as np
  from width_debias import (Experiment, calibration_D_se, fit_D, msd_and_weights,
                            run_ensemble)

  # n_pixels, sigma0_px, model, and lookup as in the quick start; cnr0_data,
  # tau (in the unit of the delays), t_max (in units of tau), and n_frames from
  # the measurement; D_est the corrected D in units of sigma_0^2 per unit time
  exp = Experiment(D=D_est, tau=tau, t_max=t_max, n_frames=n_frames,
                   half_window=(n_pixels / 2) / sigma0_px, n_pixels=n_pixels)
  # a seed none of the calibration's CNR_0 points uses (calibrate_d_free with
  # its default seed=1 uses 1, 2, 3, ..., one per point), so the check does
  # not reuse the calibration's noise
  ens = run_ensemble(exp, cnr0_data, n_runs=500, seed=10**6, model=model)
  D, D_se, se = [], [], []
  for row in ens.sigma2:
      msd, w = msd_and_weights("subtract", row, ens.cnr_frame, lookup, min_cnr=1.3)
      fit = fit_D(exp.times, msd, w)
      if not fit.ok:                                # a failed fit gives D = NaN
          continue
      D.append(fit.D)
      D_se.append(fit.D_se)
      se.append(np.hypot(fit.D_se,
                         calibration_D_se(exp.times, msd, w, ens.cnr_frame, lookup)))
  D, D_se, se = np.array(D), np.array(D_se), np.array(se)
  print(np.std(D) / np.median(D_se))               # near 1 if the fit's SE matches
  print(np.mean(np.abs(D - D_est) <= 1.96 * se))   # coverage, near 0.95
  ```

  The spread is compared with `D_se` alone because every realisation shares
  one lookup, so the calibration's error does not show in it. `Experiment`
  spaces the delays evenly from 0 to `t_max * tau`; for other delays,
  subclass it, override `times`, and set `n_frames` to match. Match the
  per-frame CNR series the lookup keys on with `MultiExpExperiment` for a
  decay that is not single-exponential and `Experiment(spread_dims=...)` for
  a peak that also falls as the profile spreads. For a trajectory that is
  not linear in time, `AnomalousExperiment` (with `D` and `alpha` chosen to
  reproduce the measured one) matches it, but a straight-line fit does not
  estimate its `D`: compare each D with the fit's own target,
  `fit_D(exp.times, exp.nominal_msd, w).D`, instead of `D_est`. Pass the
  measurement's noise law as `run_ensemble(..., noise_model=...)`. This check
  keys the lookup on the nominal per-frame CNR; to include the error of an
  estimated CNR, draw the profiles as `run_ensemble` does (the model's
  `noise_free_series(exp)` plus the noise law's `sample`) and estimate the
  CNR on them as on the data. It tests the model as simulated, not the
  differences between the simulation and the measurement; where repeated
  acquisitions exist, their spread also carries the variability between
  them.
- **Invert a dip first.** The width fits and the series CNR's template take a
  feature of positive contrast. For a dip, fit the widths on the inverted
  profiles, and pass `series_cnr` either the inverted profiles or the
  profiles as measured with `contrast=-1`, which gives the same output. The
  series CNR is signed, so a frame whose fitted amplitude has the other sign
  reads a negative CNR and fails the cutoff; the single-frame CNR is a
  magnitude and passes it. When more frames read a series CNR of -1 or below
  than +1 or above, and at least two do, `series_cnr` issues an
  `OppositeContrastWarning`: the declared contrast is most likely wrong, or
  the rows carry a baseline offset that the fit has no constant for.
- **A stalled fit warns.** A width fit that stops within one step of its
  start issues a `FitStalledWarning` and returns that width with `ok` True.
  None of the profiles tried stalls, pure noise included, so a stall means the
  solver did not move and the frame's width should not be used. To find the
  frame, fit inside `warnings.catch_warnings(record=True)` with
  `warnings.simplefilter("always", FitStalledWarning)` (the default filter
  records a warning once per code line, so only the first stall in a loop),
  or turn the warning into an error; neither reaches the worker processes
  of `run_ensemble`.
- **Do not subtract at the single-frame CNR.** In a forthcoming
  study, subtracting the bias at the CNR estimated from each frame alone did
  not improve on calibrated weighting at that CNR: the root-mean-square error
  of one measurement was essentially unchanged, and from moderate initial CNRs
  the mean without the subtraction was the closer to the nominal D in every
  cell. Use one of the two methods in
  [Which per-frame CNR](#which-per-frame-cnr-single-frame-or-series) instead.
  See also
  [`experiments/wse2-strobescat`](https://github.com/thiebes/width-debias/tree/v0.9.0/experiments/wse2-strobescat).
- **Estimate the CNR on the spot.** Cut each profile to about ±4 sigma_0 around
  the spot before calling `per_frame_cnr`. Background and fringe structure in a
  full line cut corrupts the spectral CNR estimate at low signal. The cut must
  still hold the widest frame whose single-frame CNR is used: in the same
  study the median reading of `per_frame_cnr`'s generalized-Gaussian path
  stayed close to the nominal CNR only when the record held several standard
  deviations of that frame's own width on each side, and on narrower records
  it read low or fell back to the peak path more often. fft-cnr's default peak
  path needed a wider record still. Where the spot widens inside a fixed
  record, use the series CNR, which does not need this.

### Which per-frame CNR: single-frame or series

The correction needs each frame's CNR, and there are two estimates of it, both
one value per frame. The single-frame CNR (`per_frame_cnr`) comes from each
frame alone; its error is correlated with that frame's width error. The series
CNR (`series_cnr`), the series estimate of the per-frame CNR, fits each
frame's amplitude on a template whose width and centre come from the other
frames, over one noise level pooled over the series (from fft-cnr; DOI
10.5281/zenodo.20691435), so its error is uncorrelated with the width error to
first order under white noise. The tests check, with the template centre and
the noise level given, that the mean over frames of its rank correlation with
the width error stays within 0.06 of zero from a nominal per-frame CNR of 2 in
one white-noise cell (Gaussian, initial CNR 21, D = 0.02 sigma_0^2/tau;
`tests/test_series_cnr.py`).

Choose by the lowest per-frame CNR in the fit: the nominal per-frame CNR of the
last fitted frame, which the experimenter computes from the initial CNR and the
decay at that delay (and the spreading, where the peak falls as the profile
spreads). The forthcoming study placed its cells by this value. The single-frame
CNR of the last fitted frame is the practical substitute, but it was not the
quantity tested.

- **About 8 or more:** calibrated weights at the single-frame CNR are enough
  (a lowest per-frame CNR of about 8 was the boundary in that study,
  described below).
- **Lower:** use calibrated weights and the subtraction at the series CNR.
- **Either way:** do not weight by the inverse of each frame's own fit
  variance (1 / SE^2).

This guidance comes from the forthcoming study (the four profile
shapes, a range of D and initial CNR, each cell fitted over the full series
and over series truncated at earlier delays). Calibrated weighting at the
single-frame CNR read below the correction at the series CNR, by a margin that
was small when the last fitted frame's per-frame CNR was high (largest there
at small D) and that grew steadily as that CNR fell. The series correction
agreed closely with the correction at the nominal (simulated) CNR in every
combination of shape and D. Calibrated weights at the single-frame CNR read
low on the three peaked shapes, and the series correction held every cell mean
close to the nominal D from a lower initial CNR than they did. Weights from
the inverse of each frame's own fit variance read far below the nominal D,
with negative cell means on every shape at low initial CNR, and still read low
where the last fitted frame's per-frame CNR was high. A weight of the form
(sigma^2 / SE)^2 read above the nominal D, by more than calibrated weights at
the nominal CNR did.

In that study the calibration's contribution to the uncertainty,
`calibration_D_se`, matched the observed change between separately built
lookups for a correction at the nominal CNR, and overstated it for corrections
at an estimated CNR, single-frame or series.

The lookup is read at the CNR alone. In that geometry, where the mean squared
width grows far less than several-fold, the mean D from the D = 0 lookup lay
close to the mean D with the bias read at each frame's nominal width, and the
difference did not grow with D. Reading the lookup at a width taken from the
data (a line through the corrected widths, or each frame's own fit) lowered D
by more than that difference at low initial CNRs in most combinations, so do
not read it at such a width in that geometry. Where the width grows
several-fold, see `BiasLookup.sigma2_bias` ("Choice of reading width").

This guidance was observed with the three-parameter width fit in the geometry
of the default `Experiment`, at its sampling, and under white
noise, with the peak falling by the decay alone and also as the profile
spreads (a profile summed across the other axis). Between the two, the series
correction barely moved.

A second simulated geometry has narrow records (about as narrow as the window
recommended above for the CNR estimate), spots of a few samples standard
deviation, larger D, and a mean squared width that grows from modestly to
several-fold over the series, with the peak falling as in a cut through the
centre of a spot that spreads along both axes.
There, weights and the subtraction at the series CNR, with the three-parameter
fit, held every cell mean of D close to the nominal D from a much lower
initial CNR than calibrated weights at the single-frame CNR needed, and the
series correction agreed closely with the nominal-CNR correction. Calibrated
weights at the single-frame CNR read above the nominal D, and higher than on
the same noise with the peak falling by the decay alone, in every pair of spot
size and D. On the widest frames the median series CNR read slightly below the
nominal CNR. These are results in the initial CNR for that geometry's decay,
not per-frame thresholds, and the boundary of about 8 between the two methods
was not re-derived at this geometry.

The two methods, both with the per-frame cutoff (min_cnr):

```python
from width_debias import fit_D, msd_and_weights, per_frame_cnr, series_cnr

# model, x, v (the mean squared widths in units of sigma_0^2), times, profiles,
# sigma0_px and lookup (built with the data's grid and the same model) as in the
# example above

# Lowest per-frame CNR about 8 or more: calibrated weights at the single-frame CNR
cnr = per_frame_cnr(profiles)
msd, w = msd_and_weights("inverse_variance", v, cnr, lookup, min_cnr=1.0)
fit = fit_D(times, msd, w)

# Lower: calibrated weights and the subtraction at the series CNR
res = series_cnr(profiles, x, times, model, sigma2=v)   # one CNR per frame
msd, w = msd_and_weights("subtract", v, res.cnr, lookup, min_cnr=1.0)
fit = fit_D(times, msd, w)
D = fit.D * sigma0_px**2                         # back to px^2 per unit time
```

The pooled noise level of `series_cnr` is by default the median over the
frames of fft-cnr's `noise_rms`, the level the forthcoming study used under white
noise. Each frame's template centre is by default the median of the other
frames' fitted centres, one centre for a spot that does not move. The median
is the default because, in the forthcoming study's simulations of a spot that
never moved, a line through the other frames' centres moved D further from
the nominal value than the nominal centre did at low initial CNR, and matched
it when pooled over moderate and high initial CNRs. Under
signal-dependent (shot) noise pass `noise="floor"`, the level at the
profile's baseline from fft-cnr's noise model. For a spot that drifts over
the acquisition pass `centre_model="line"`, which follows a linear drift but
lets a poorly fitted late frame tilt the template centres; a template left
0.2 sigma off a Gaussian spot lowers its amplitude by about 0.01 of its
value.

Under shot noise the boundary of about 8 between the two methods was not
established. With `noise="floor"`, the constant in both fits, the template
centre taken from the other frames, and the peak falling as the profile
spreads (Gaussian and p = 1.5 profiles), the series CNR with the subtraction
stayed close to the result with the nominal floor-referenced CNR at every read
noise tested, from none to large, though under most shot-noise combinations
it read slightly low, by more than its combined standard error. Its gain over
calibrated weights at the single-frame CNR is largest where the constant part
of the noise is large (white noise, or a large read noise) and small where the
signal's own shot noise dominates, because there the bias itself is small.

With a free constant baseline in both fits (`ConstantBaselineModel`), the
series CNR with the subtraction reproduced the nominal-CNR result within the
combined standard error in every combination tested, with either amplitude
bound (the range bound that `ConstantBaselineModel` uses was re-scored on the
Gaussian profile only). The boundary of about 8 between the two methods was
derived with three-parameter fits only. Fit the constant only where the data
carry a background that cannot be removed beforehand, and then use a higher
per-frame cutoff than the three-parameter fit needs in any unweighted fit (for
example a fit of the anomalous exponent to the averaged trajectory): near the
cutoff the fit with a constant runs away more often, and its calibrated bias
there is far larger. On narrow records the constant is not usable. On the
narrow records of the second geometry above, the root-mean-square error of one
measurement's D was clearly larger with it than without it, and with it the
series CNR read well above the nominal-CNR result in a sizeable share of cells
at large D (but not with the peak falling by the decay alone). So remove the
background beforehand and use the three-parameter fit there. The advice above
comes from records as wide as the default `Experiment` window, and no record
width between those narrow records and that window was tested. The
`ConstantBaselineModel` docstring gives the details.

The per-frame cutoff (min_cnr) is needed because far below it the fitted width
is dominated by noise, the calibrated mean is dominated by rare fits at the
edge of the window, and a single subtraction can drive the corrected mean
squared width negative; a cutoff of 1 lies close to where the additive bias
model itself departs from its leading 1/CNR^2 term (per-frame CNR about 1.2,
about 0.85 for Voigt). This repository's measured-data analysis used
`min_cnr=1.3`, which was not tuned; the examples above use 1.3 or 1.0. A frame
whose series CNR is NaN could not get a template or holds a non-finite pixel;
leave it out like a frame below the cutoff.

Limits:

- The initial CNR from which every cell mean of the series correction lies
  close to the nominal D depends on the diffusion length: it is higher for a
  short diffusion length, and higher still for calibrated weights at the
  single-frame CNR. Below the tested range the series CNR can fail badly: one
  shot-noise cell at a low initial CNR, with a large read noise and the
  constant in both fits, gave a mean many times the nominal D from a heavy
  upper tail, far above the result with the nominal CNR. Neither measures D
  there: only a small share of the realizations lie close to the nominal D.
- With a calibration made for white noise, no fit recovered D under noise
  correlated over many pixels along the profile (all read above the nominal
  D); under noise correlated over only a few pixels the fits read close to it.
- Every fit here corrects the mean over measurements, and one measurement
  scatters widely. In that study, with the series correction, a
  large share of single measurements on the three peaked shapes lie far from
  the nominal D at moderate initial CNRs, fewer as the initial CNR rises; the
  root-mean-square error of one measurement is comparable to the nominal D
  at the lowest of those initial CNRs.
- `series_cnr` needs a delay series whose width changes smoothly with delay, and
  fft-cnr 0.4.3 or later for its noise level and centres. If the width fit
  carries a free constant baseline (`ConstantBaselineModel`), the amplitude fit
  carries it too; a constant in one fit only biases the result.

## What the validation shows

- Above a per-frame CNR of about 1.5 the bounded and unbounded fits agree:
  they return the same widths and the same biased D
  (`experiments/estimator-comparison`). Down to a per-frame CNR of 1, the
  lowest the diagnostic tests, the bounded fit reflects rather than clips at
  the bound: the fitted mean squared widths stay interior, right-skewed at low
  CNR and near-Gaussian at high CNR, and a small pile-up at the bound appears
  only at CNR 1, for Voigt and generalized-Gaussian p = 1.5
  (`experiments/boundary-diagnostic`).
- With the calibration's own Monte Carlo error included, 4 of 140 cells lie
  beyond two combined standard errors of the reference, about 6 expected by
  chance (Gaussian, Voigt, and generalized-Gaussian p = 1.5 and p = 4
  profiles; D = 0.005 to 0.1 sigma_0^2/tau; initial CNR 5 to 90; frames with
  per-frame CNR >= 1), and the corrected D pooled over each shape's cells is
  within 0.4 combined standard errors of the reference. The uncorrected fit
  has 46 of 140. One calibration serves every cell of a shape, so the count is
  indicative rather than a test against a binomial null. At small D and low
  initial CNR the combined SE is large, so those cells constrain the bias only
  loosely (`experiments/dfree-calibration`). With a peak that also falls as the
  summed profile spreads (`Experiment.spread_dims`), so that the late frames
  reach a lower per-frame CNR, and a 5000-run calibration, 6 of 140 cells lie
  beyond two combined standard errors and the uncorrected fit has 45 of 140:
  the D = 0 lookup, read at each frame's CNR, still corrects D. The corrected
  counts are not like for like with the 4 of 140 above, whose 300-run
  calibration gives a larger combined SE.
- The correction holds above a per-frame CNR of about 1 (the per-profile floor,
  0.89 to 1.51 depending on shape: walking down from high per-profile CNR, the
  deepest CNR reached while every
  cell satisfies |residual| + 2 combined SE <= 0.3 x 2 D t_max, which is
  0.036 sigma_0^2 at D = 0.02 sigma_0^2/tau), where the leading-order bias model
  `sigma2_bias = A / CNR^2` itself breaks (`experiments/correction-floor`). With
  single-exponential decay to 3 tau, every frame stays above a per-frame CNR of
  about 1 from an initial CNR of about 20 when the peak falls with the decay
  alone; a peak that also falls as the profile spreads needs a higher initial
  CNR, the more so at larger D.
- It corrects the anomalous exponent of subdiffusive transport as well as D
  (`experiments/subdiffusive-alpha`). On one de-noised nanocrystal-solid map
  (the small C16 map, in a June 2026 run) the corrected exponent stays within
  0.009 of the reference from an initial CNR of 30 up; on the raw maps, whose
  finite walker count adds sampling noise of its own, the correction does not
  rescue the low-CNR cells (`experiments/nc-solid`).

[`docs/REPO_MAP.md`](https://github.com/thiebes/width-debias/blob/v0.9.0/docs/REPO_MAP.md)
lists every experiment set with its result, and each set's README gives the
details and how to run it.

## Profile models

The bias affects any non-negative width estimator, so the profile model is
pluggable (`width_debias.models`): `GaussianModel`, `VoigtModel` (a diffusing
Gaussian convolved with a fixed Lorentzian point-spread function), and
`GeneralizedGaussianModel` (shape exponent p; p = 2 is the Gaussian).
`model_from_spec("generalized_gaussian:1.5")` builds a model from a spec
string. The experiment scripts in the repository take a model spec; name the
generalized-Gaussian shape explicitly:

```bash
python experiments/poc-bias-correction/poc_demo.py voigt
python experiments/boundary-diagnostic/diagnose_boundary.py generalized_gaussian:1.5
```

## Tests

```bash
pytest
```

`tests/test_quoted_numbers.py` checks the copies it lists of the validation
numbers quoted in this README, the docs, the set READMEs and the docstrings
against the committed tables they come from; a copy it does not list is not
checked. When you quote a number outside its set folder, add the copy to a
claim there, so a rerun that changes the table fails the tests until the copy
is updated.

## Layout

| Path | Role |
| ------- | ------- |
| `src/width_debias/simulate.py` | profile geometry: diffusion, decay, noise |
| `src/width_debias/noise.py` | noise laws: white, shot, Poisson, read noise |
| `src/width_debias/models.py` | profile models and `model_from_spec` |
| `src/width_debias/fit.py` | per-frame width fit; MSD to D linear fit |
| `src/width_debias/montecarlo.py` | Monte Carlo ensembles |
| `src/width_debias/bias_lookup.py` | per-frame statistics; `BiasLookup` lookups and their SE |
| `src/width_debias/calibration.py` | single-frame calibration cells; joint (CNR, sigma^2) calibration |
| `src/width_debias/fisher.py` | Fisher-information variance of the fitted mean squared width, leading-order bias, CRLB on D |
| `src/width_debias/smoothing.py` | P-spline smoother for the calibration residual |
| `src/width_debias/weights.py` | the four schemes; calibration SE of D |
| `src/width_debias/validate.py` | calibration and evaluation sweeps |
| `src/width_debias/cnr.py` | per-frame CNR from measured profiles via `fft-cnr` |
| `experiments/` | one folder per experiment set (see `docs/REPO_MAP.md`) |
| `illustrations/` | schematic figures |
| `scripts/` | shared calibration tooling and figure rendering |

## Related work

- **DICE**: Monte Carlo engine for optical diffusion measurements (Thiebes and
  Grumstrup, *J. Chem. Phys.* 2024).
- **fft-cnr**: single-profile CNR estimation
  ([PyPI](https://pypi.org/project/fft-cnr/)).

## Citation

If you use width-debias in published work, please cite it with the concept DOI
below, which always resolves to the latest release, and report the version you
used (`pip install width-debias==0.9.0`).

> Joseph J. Thiebes. width-debias: correction of the noise bias in fitted
> profile widths for MSD diffusion measurements. Zenodo.
> https://doi.org/10.5281/zenodo.24617596

```bibtex
@software{thiebes_width_debias,
  author    = {Thiebes, Joseph J.},
  title     = {width-debias: correction of the noise bias in fitted profile widths for MSD diffusion measurements},
  version   = {0.9.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24617596},
  url       = {https://doi.org/10.5281/zenodo.24617596}
}
```

Citation metadata is in
[CITATION.cff](https://github.com/thiebes/width-debias/blob/master/CITATION.cff);
GitHub's "Cite this repository" button generates APA and BibTeX from it.

## License

MIT, see [`LICENSE`](https://github.com/thiebes/width-debias/blob/v0.9.0/LICENSE).
