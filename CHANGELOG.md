# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `UnusableCNRWarning` (#10): `msd_and_weights` and `corrected_sigma2` warn
  once per call, with the number of frames, when they leave out frames whose
  per-frame CNR is not finite or not positive (the rule under Fixed). A frame
  that `min_cnr` would leave out anyway is not counted, except frame 0 under
  `subtract` or `mas`, and a NaN CNR does not warn. When frame 0 is one of
  them under `subtract` or `mas`, the message says that no frame is fitted,
  since every MSD point is measured from frame 0's corrected width, and says
  to drop frame 0 and fit from the first usable frame. The message gives
  advice only for the kinds of CNR it counts: check the noise level for an
  infinite CNR; a series CNR between -1 and 0 is usually noise on a faded
  frame, which `min_cnr` leaves out; check `contrast` for one at -1 or below.

### Changed

- For a per-frame CNR that is not finite or not positive, `msd_and_weights`
  and `corrected_sigma2` raise `UnusableCNRWarning` and not
  `CalibrationRangeWarning`, which they raised for an infinite, zero, or
  negative CNR (#10). A filter set on `CalibrationRangeWarning` no longer sees
  these frames. A series with no usable frame no longer raises numpy's
  "All-NaN slice" `RuntimeWarning` from the weights' scale or `mas`'s bias
  scale.

### Fixed

- `msd_and_weights` and `corrected_sigma2` treat a per-frame CNR that is not
  finite or not positive as an unusable frame, as they already treated a NaN
  CNR, with or without `min_cnr` (#10). The lookup took its edge value there,
  so such a frame entered the slope fit with a finite bias and weight. A zero
  noise estimate gives an infinite CNR, which read the grid's largest weight
  and could dominate the fit. A series CNR is negative where the feature has
  the sign opposite to the declared contrast, and a negative or zero CNR read
  the grid's largest bias. Every scheme that reads the lookup now gives such
  a frame a NaN MSD point or weight, so `fit_D` and `calibration_D_se` leave
  it out; `ols` reads no lookup and keeps it unless `min_cnr` is set. Under
  `subtract` and `mas` an unusable frame 0 leaves no frame fitted, as a NaN
  CNR at frame 0 does. On a lookup saved without per-frame variances, where
  frame 0 is at weight 0, a frame-0 CNR that was not finite or not positive
  formerly still gave a D, since its edge bias shifted every MSD point by one
  constant. `BiasLookup` itself is unchanged, so `outside_calibration` still
  flags an infinite CNR as read at the grid's edge. A series whose every CNR
  is finite and positive, or NaN, gives the same output as before.

## [0.9.1] - 2026-12-30

The repository holds the package alone: its source and tests, the method and
calibration documentation, and the calibration and release tooling. The
experiment sets, the tests that read them, and the poster figures moved out.
The validation is part of a forthcoming study and lives with its validation
record. `scripts/build_calibration.py` takes the width cap as `--max-sigma2`,
deprecates `--max-var`, and reports the bound the fit applies. CI and the
publish workflow move to uv 0.13.12, past two uv security advisories. The
package's code is unchanged; its docstrings and the `plot` and `dev` extras
change. No result changes: the 1317 outputs of `scripts/release_identity_check.py` are
byte-identical to 0.9.0.

### Added

- `tests/test_repository.py`: the check that no tracked text file names a
  location on a group drive (formerly in `test_data_root.py`), and checks that
  documented numbers the package itself determines match the code: the default
  calibration runs, the measurements they serve and the combined SE at four
  times the runs, and the free-constant Fisher variance ratio.

### Changed

- `scripts/release_identity_check.py` reads its joint calibration from
  `scripts/fixtures/`. The file is the same, so the check's outputs are too;
  `scripts/README.md` records how it was built.
- The `plot` and `dev` extras require curved-text 0.9.1 or later, and
  `uv.lock` pins 0.9.1.
- CI and the publish workflow use setup-uv v10.4.2 and check uv 0.13.12
  against its SHA-256, pinned in the workflow files. uv 0.13.0 fell inside two
  uv advisories, GHSA-hq85-5cpj-mr62 (its bundled certificate store) and
  GHSA-vjvj-3m3f-fgmm (ZIP parsing). Dependabot proposes an action update once
  its release is 14 days old; the uv pin is raised by hand.
- `scripts/plot_calibration.py` uses the current attribute names.
- `scripts/build_calibration.py`:
  - uses the current attribute names, has generic examples, and saves the
    calibration before printing its summary;
  - takes the width cap as `--max-sigma2` and passes it as
    `GaussianModel(max_sigma2=...)`.

  With this, the names renamed in 0.7.0 remain only in the release check and
  its fixture's field names, the former-name tests, the package's aliases and
  readers of former names, and the deprecated `--max-var`.

### Deprecated

- `scripts/build_calibration.py --max-var`, the former name of `--max-sigma2`.
  Until at least 1.0.0 it still works and raises a `DeprecationWarning`. It is
  left out of `--help`, and giving both options stops the run.

### Removed

- `experiments/` (every experiment set), `illustrations/`, the poster figure
  scripts (`scripts/poster_figures.py`, `poster_fftcnr_dense.py`,
  `poster_style.py`), `scripts/collaborator_data.py`, `docs/REPO_MAP.md`,
  `docs/VALIDATION_DESIGN.md`, and the tests that read experiment files
  (`test_quoted_numbers.py`, `test_validate_d_zero.py`,
  `test_collapse_diffmaps.py`, `test_run_instances.py`, and the data-root
  tests of `test_data_root.py`). The v0.9.0 tag holds them as released.
  Commit 4fe2f11 holds the last state of all of them except four experiment
  sets removed before it, whose last state is the v0.9.0 tag. The
  source distribution's tests are `test_basic.py`, `test_repository.py`, and
  `test_series_cnr.py`.
- The overlay of `scripts/plot_calibration.py` that read an experiment's
  reaction-diffusion model.

### Fixed

- `scripts/build_calibration.py` reports in its run summary the fit's upper
  bound on the mean squared width (`sigma2_max`): for the Gaussian, the cap,
  or span^2 without one; for the Voigt fit, (0.45 span)^2, from its width
  bound; for the generalized-Gaussian fit, that times the shape's factor, from
  its scale bound; span^2 for the unbounded Gaussian, where it clips; none for
  the moment estimator. Its pinch warning is computed from that bound, and a
  cap warns only when it is at or below sigma_max^2, where it clips the largest
  calibrated widths at every CNR. The summary formerly reported span^2, as
  `var_max`, whatever the cap or model.
- A width cap given to `scripts/build_calibration.py` with a model other than
  the Gaussian, none of which takes one, stops with a message instead of a
  `TypeError` from the model.

### Documentation

- The README, `docs/DERIVATION.md`, and the docstrings state the validation
  results in words and no longer point to experiment files; coarse operating
  thresholds (a per-frame CNR of about 1 and about 1.5) are attributed to a
  forthcoming study. The derivation itself is unchanged.
- `docs/calibration_runs.md` describes how to choose a dataset's parameters in
  place of dataset presets, and no longer names a dataset or points to an
  experiment script. `scripts/README.md` describes the release check's fixture
  and how it was built.

## [0.9.0] - 2026-12-17

`BiasLookup.outside_calibration` reports, per frame, where the correction
reads a calibration lookup at an edge value, and `CalibrationRangeWarning`
covers every lookup read on the CNR and width axes. The docstrings and README
say what the standard error of D includes and leaves out, and how to check it
with a simulation matched to the measurement. No result changes: the 1317
outputs of `scripts/release_identity_check.py` are byte-identical to 0.8.0.

### Added

- `BiasLookup.outside_calibration(cnr, sigma2=None)`: True per frame where
  `sigma2_bias` reads the lookup at an edge value, given the CNR and the
  reading width. That is a CNR outside the CNR grid (for a width table, the
  width-equivalent CNR the curve is read at), or, for a width-aware lookup,
  the noise-free width the fixed-point iteration reads at outside the width
  grid. Every lookup takes its edge value there; nothing is extrapolated. A
  NaN CNR, or a NaN width on a width-aware lookup, reads False. A script can
  act on this array instead of on the warning.

### Changed

- `CalibrationRangeWarning` covers every lookup read the correction makes,
  each tested at its own point: the bias as `outside_calibration` tests it,
  and in `msd_and_weights` also the weights, at the point it read them (the
  CNR alone, unless `key_sigma2` is given to a width-aware lookup with
  per-frame variances). It now covers the width axis of a width-aware lookup,
  and `corrected_sigma2` raises it too (for `subtract` and `mas`, so also
  through `per_frame_diagnostic`). It reports only frames whose value counts:
  in `msd_and_weights`, those `fit_D` fits (finite MSD, positive weight), as
  an edge value on any other frame cannot change D; in `corrected_sigma2`,
  those with a finite corrected width. The per-frame CNR, a width table's
  width-equivalent CNR, and the noise-free width each have their own message.
  An infinite CNR now raises it; the former check skipped non-finite values
  (#10 still covers treating such a frame as unusable). A lookup that is not
  a `BiasLookup` is tested on its CNR grid alone. No value changes.

### Documentation

- What the standard error covers. `fit_D` (and `DFit.D_se`),
  `calibration_D_se`, `msd_and_weights`, and the README's "On real data" say
  that `D_se` propagates the calibrated per-frame variances, that
  `calibration_D_se` is the calibration's own term, what neither includes
  (profile-model mismatch, curvature of the trajectory, the choice of fit
  range, noise the calibration does not model, the variability between
  acquisitions), and the assumptions their validity rests on, with a
  forthcoming study's findings on measured profiles.
- The README's "On real data" shows how to check the uncertainty with a
  simulation matched to the measurement.

## [0.8.0] - 2026-12-16

`series_cnr` takes a feature of negative contrast (a dip) with `contrast=-1`,
and warns when a series reads as the opposite contrast to the one declared.
No result changes for positive contrast: the 1317 outputs of
`scripts/release_identity_check.py`, including its `series` group, are
byte-identical to 0.7.0.

### Added

- `series_cnr(contrast=-1)` for a feature of negative contrast (a dip). It
  inverts the rows once and the template keeps its positive peak, so a dip's
  frames read a positive series CNR, and a frame whose feature has the other
  sign still reads a negative one and fails the per-frame cutoff. It is the
  same as inverting the profiles first: every step sees the inverted rows, so
  every output but `SeriesCNR.contrast` is identical. The steps are the width
  fit when `sigma2=None`, the fft-cnr noise level and centres, and the
  amplitude fit; the width fit needs the peak because the width fits bound
  the amplitude at zero. The default, `contrast=1`, gives the same output as
  0.7.0, byte for byte: 440 of 440 outputs in the `series` group of
  `scripts/release_identity_check.py`, and every output of its other three
  groups. `SeriesCNR.contrast` records the sign.
- `OppositeContrastWarning`: `series_cnr` warns when more frames read a
  series CNR of -1 or below than +1 or above, and at least two do. That most
  likely means a dip passed with `contrast=1` (or a peak with
  `contrast=-1`), or a baseline offset fitted without a constant. Frames
  between -1 and +1 do not count, so a dip whose late frames have faded into
  the noise still warns. Without the warning, `series_cnr` returned such a
  series with every frame below the cutoff and `fit_D` returned NaN with no
  message.
- A `series` group in `scripts/release_identity_check.py`: every field of
  `series_cnr`'s result on the four validation shapes, with given inputs and,
  when fft-cnr 0.4.3 or later is installed, with its own width fit and
  fft-cnr's noise level and centres. The group is reported as not compared
  when the reference tree predates `series_cnr`; the check also fails on an
  output that falls in no group.

### Documentation

- The docstrings of `series_cnr` and `per_frame_cnr`, the `min_cnr` entry of
  `msd_and_weights`, and the README state the sign convention: the series CNR
  is signed, its template has a positive peak, and a dip is inverted first;
  the single-frame CNR from fft-cnr is a magnitude. The single-frame CNR of a
  dip matches the mirrored peak's to the optimiser's rounding at high CNR;
  near the noise fft-cnr's fit can be refused in one orientation, or converge
  to a different amplitude, and the two can then differ widely.

## [0.7.0] - 2026-12-07

The width quantity a fit returns is named the mean squared width, written
`sigma2` in code, and a simulation input is named nominal. No result changes:
the 877 outputs of `scripts/release_identity_check.py` are byte-identical to
0.6.0. Every former name
still works until at least 1.0.0: it gives the same result and raises a
`DeprecationWarning` that names its replacement.

### Changed

- The terms. The mean squared width sigma^2 is the width quantity the fit
  returns: the profile's second moment for the Gaussian, generalized-Gaussian,
  and moment estimators, and the square of the Gaussian component's width for
  the Voigt profile. Its growth under transport is the MSD. A simulation's
  inputs are nominal: its sigma^2(t), MSD, and D are the nominal mean squared
  width, MSD, and D. "Variance" is kept for noise and for the variance of an
  estimate, so `frame_variance` (the variance of the fitted sigma^2),
  `rel_variance` (the variance of an MSD point for a lookup built from an
  ensemble sweep, and of the fitted sigma^2 for one built from cells or a
  `CalibrationGrid`), the `inverse_variance` scheme, and the noise
  variances keep their names.
- Renamed, with each former name kept as a deprecated alias:

  | Former name | Current name |
  | ------- | ------------- |
  | `fit_variance` (the function and every model's method), `fit_series_variance` | `fit_sigma2`, `fit_series_sigma2` |
  | `FrameFit.variance`, `Ensemble.variance` | `sigma2` |
  | `max_var=` (`fit_variance`, `GaussianModel`), `GaussianModel.max_var` | `max_sigma2=`, `max_sigma2` |
  | `Experiment.true_variance`, `FrameDiagnostic.true_variance` | `nominal_sigma2` |
  | `Experiment.true_msd`, `FrameStats.true_msd` | `nominal_msd` |
  | `Ensemble.true_D` | `nominal_D` |
  | `BiasLookup.var_bias`, `var_bias_se`, `var_bias_cov`, `var_bias_factor` | `sigma2_bias`, `sigma2_bias_se`, `sigma2_bias_cov`, `sigma2_bias_factor` |
  | `FrameStats.var_bias`, `var_bias_se`; `CalibrationGrid.var_bias` | `sigma2_bias`, `sigma2_bias_se` |
  | `BiasLookup.implied_true_variance` | `implied_sigma2` |
  | `variance=` in the lookup methods | `sigma2=` |
  | `BiasLookup.varbias_grid`, `variance_grid`, `varbias_2d`, `varbias_se_grid`, `varbias_se_2d`, `varbias_cov_factor`, `width_variance_grid`, `calibration_variance` | `sigma2_bias_grid`, `sigma2_grid`, `sigma2_bias_2d`, `sigma2_bias_se_grid`, `sigma2_bias_se_2d`, `sigma2_bias_cov_factor`, `width_sigma2_grid`, `calibration_sigma2` |
  | `CalibrationGrid.variance_grid`, `calibrate_cnr_sigma2(variance_grid=)` | `sigma2_grid` |
  | `CalibrationCells.variance_cal`, `calibrate_cells(variance_cal=)`, `LeadingOrderTerms.variance_cal`, `leading_order_terms(variance_cal=)` | `sigma2_cal` |
  | `LeadingOrderTerms.variance_grid`, `leading_order_terms(variance_grid=)` | `sigma2_grid` |
  | `corrected_variance` (also importable from `width_debias.validate`) | `corrected_sigma2` |
  | `variance_row=`, `key_variance=` (in `corrected_sigma2`, `msd_and_weights`, and `calibration_D_se`) | `sigma2_row=`, `key_sigma2=` |
  | `var_of_fitted_variance`; `variance` in it and in `profile_jacobian` | `var_of_fitted_sigma2`; `sigma2` |
  | `GeneralizedGaussianModel.var_factor` | `sigma2_factor` |
  | `series_cnr(variances=)`, `SeriesCNR.template_variance`, `SeriesCNR.variance` | `sigma2=`, `template_sigma2`, `sigma2` |

- Lookups are saved in archive format 2, with the current field names.
  `BiasLookup.load` also reads format 1 and maps its field names, so lookups
  saved with earlier releases load unchanged; 0.6.0 refuses a format-2 lookup
  with an error that names the format. `CalibrationGrid` and `CalibrationCells`
  save the current names and read the former ones. Their files carry no format
  version, and 0.6.0 cannot read the files this version saves.
- The model description recorded with a lookup (`BiasLookup.model_spec`) and
  with calibration cells names `max_sigma2` where it named `max_var`.
- `dataclasses.fields`, `asdict`, and `repr` give the current field names.

### Deprecated

- The former names in the table above. Each warns at the caller's line, also
  for code run with `python -c` or `exec`, so the warning shows under Python's
  default filters in a script, a notebook, or a test run. Called from a module
  of the user's own library, it is hidden by those filters, as is any
  `DeprecationWarning` raised in a library module.
- Code written for 0.6.0 keeps working, with a warning:
  - a subclass of a package model, experiment, lookup, or ensemble that
    overrides a former method or property warns at its class statement, once
    for each former name it overrides. The package's own calls then use the
    override;
  - a subclass part-way through the change, which uses both names (for
    example a former override that calls the current name on `self`), runs
    without recursion. While the override runs, by either name, the current
    name gives the parent classes' implementation, including a parent's own
    former override. An override that recurses on purpose must therefore
    call itself by its former name;
  - a stand-in object with only a former name is read through it: a model
    with only `fit_variance`, a fit result with only `variance`, a lookup with
    only the former methods (`var_bias` and the others in the table), and an
    experiment with only `true_variance` or `true_msd`;
  - a model whose `noise_free_series` reads `exp.true_variance` works in the
    Fisher and cell calibrations, which pass it their own experiment, and
    warns there as well;
  - setting a former attribute sets the current one;
  - an object pickled with 0.6.0 loads into the current attribute names, as
    does a subclass that adds `__slots__`;
  - `dataclasses.replace` accepts a former field name.
- A subclass that overrides a former name with a static or class method, or
  with a plain value (such as `var_factor = 2.0`), is not used by the
  package's own calls under the current name, so its results can differ from
  0.6.0. It raises a `UserWarning` at its class statement, which the default
  filters show; define the current name instead.
- Passing a former keyword and its replacement together is a TypeError, except
  in a dataclass constructor, which takes the former name's value so that
  `dataclasses.replace` works.
- A dataclass subclass of a renamed dataclass does not accept the former
  keywords in its own constructor.
- The experiment scripts and the scripts in `scripts/` still call the former
  names, through the aliases; `scripts/release_identity_check.py` keeps them
  because it also runs against earlier releases.

### Documentation

- The README, `docs/`, and the docstrings use these terms, and the README and
  `docs/DERIVATION.md` define the mean squared width. The experiment folders'
  READMEs and captions keep the former names, as their scripts do.

## [0.6.0] - 2026-12-02

This release adds `series_cnr`, a per-frame CNR for a delay series, and
`ConstantBaselineModel`, a width fit with a free constant baseline. It fixes
the width fits, which no longer depend on the units of the signal or of the
length axis (#35): on data whose numbers are small, or with lengths in units
such as metres, they had stopped before converging and still reported
success. A new `FitStalledWarning` flags a fit that stops within one step of
its start, and the `cnr` and `dev` extras require fft-cnr 0.4.3 or later. At
the package's own simulation scales the fix moves results by the amounts
under Changed; the recommended path matches the 0.4.0 values within 4.4e-6
relative, and adding `series_cnr` and `ConstantBaselineModel` changes no
existing output.

### Added

- `series_cnr(profiles, x, times, model, *, variances=None, centres=None,
  fit_constant=None, centre_model="median", noise="noise_rms",
  noise_level=None, ...)`, with its result `SeriesCNR`: a per-frame CNR for a
  delay series whose error is uncorrelated with the width error to first
  order under white noise. Each frame's amplitude is fitted on the profile
  model at unit peak, with the template's variance taken from the other
  frames by a Theil-Sen line and its centre the median of the other frames'
  fitted centres (`centre_model="line"` takes a Theil-Sen line instead, for a
  spot that drifts), and divided by one noise level pooled over the series:
  by default the median of fft-cnr's `noise_rms`, the level a forthcoming
  study used under white noise. A frame with a non-finite pixel gets a NaN
  amplitude and CNR, as the width fits treat such a frame as unusable.
  `SeriesCNR` holds the series CNR, the amplitudes, the template variances
  and centres, how many frames entered each centre, the pooled and per-frame
  noise levels, the single-frame CNR from the same `fft-cnr` call,
  `fft-cnr`'s `status` for each frame, the variances used and
  `fit_constant`. It replaces the single-frame CNR (`per_frame_cnr`) in the
  subtracted bias, the weight and the per-frame cutoff (min_cnr) where the
  lowest per-frame CNR in the fit is below about 8, the boundary in that
  study; above it, calibrated weights at the single-frame CNR are enough. The
  definition and its validation come from the same study; on a fixture
  regenerated from its cells the template variances, centres (with
  `centre_model="line"`, the form the fixture was made with) and series CNRs
  equal its reference values. It needs fft-cnr 0.4.3 or later for the noise
  level and centres, because 0.4.3 fits the generalized-Gaussian profile
  scaled to unit range, so the fitted centres the series CNR smooths do not
  depend on the profile's units. The floor-referenced noise level
  (`noise="floor"`, for signal-dependent noise) is the square root of the
  noise model's stored baseline variance, 0 for a frame where that variance
  is not positive; when half the frames or more have level 0, so that the
  pooled level is 0 or biased low, `series_cnr` raises ValueError and asks
  for `noise="noise_rms"` or a known positive `noise_level`; it also raises
  when no frame has a finite noise level.
- `ConstantBaselineModel`: the Gaussian, Voigt (fixed gamma) or
  generalized-Gaussian width fit with a free constant baseline, equivariant
  under a constant added to the profile. It needs its own calibration
  (`calibrate_d_free(..., model=ConstantBaselineModel(base))`); no tables
  ship. `fit_variance` returns the width fit, and `fit_with_constant` returns
  it with the fitted constant. It is meant for a background that cannot be
  removed beforehand, on records as wide as the default `Experiment` window;
  on narrow records a forthcoming study found it not usable. Model specs take
  a `+constant` suffix, and the Fisher-information functions count the
  constant as a nuisance parameter. Its amplitude is bounded by twice the
  profile's range, not by the base fits' twice max|y|, which cuts off the
  peak on narrow windows. Fits made with the base fits' bound form differ
  slightly from these even where neither bound binds, because scipy's 'trf'
  solver scales each parameter by its distance to its bounds. Like the base
  fits it works on the profile and its parameters scaled to order one, with
  the constant scaled like the amplitude. The test fixture's fits with a
  constant use the range bound and were made unscaled; from nominal CNR 2 up
  the package reproduces them within 5e-5 of the variance.
- `scripts/release_identity_check.py`, which byte-compares the outputs of the
  paths a forthcoming study used, of the Fisher-information functions, and of
  the calibration-to-D pipeline under each noise law between two git refs,
  to measure what a release changes.
- `FitStalledWarning`: a width fit warns when the solver stops within one step
  of its start, after one or two evaluations. The fit still returns that
  width, with `ok` True. The warning catches only such gross stalls; a fit
  that stops early after several steps near the answer does not trigger it.
  None of the profiles tried stalls: noisy profiles from per-frame CNR 0.1
  up, including fits that end at the lower bound, pure noise, spikes, steps,
  and constant, negative or edge peaks. A stall therefore means the solver
  did not move.

### Changed

- The `cnr` and `dev` extras require `fft-cnr>=0.4.3,<0.5`, the release
  whose generalized-Gaussian fit does not depend on the profile's units;
  `per_frame_cnr` alone still runs on 0.3.3.
- At the package's own simulation scales, the width-fit fix under Fixed (#35)
  changes results materially only where single fits at low per-frame CNR stop
  at a different point; every other converged fit moves within the solver's
  tolerance. With 1000 fits per cell on four shapes, the mean fitted variance
  agrees with 0.5.0 within Monte Carlo noise from per-frame CNR 0.25 to 1.5:
  the largest difference is 0.10 sigma_0^2, at CNR 0.25, where the SD is 20
  sigma_0^2, and from CNR 1 up it is 0.004 sigma_0^2. The recommended path,
  whose frames all lie above per-frame CNR 1.8, matches the 0.4.0 values
  within 4.4e-6 relative.
- Over the 877 outputs of the release probe against 0.5.0, the lookups' bias
  from per-frame CNR 1 up moves by at most 0.00026 sigma_0^2 and their frame
  variances by at most 0.0013 relative; fitted D moves by at most 0.0045
  relative. The exceptions are two p = 4 values of D, which apply a 20-run
  lookup without a per-frame cutoff; single fits changed that lookup's cells
  below per-frame CNR 1, and the two values move by 0.23 and 0.36 relative.
  The cell of `experiments/estimator-comparison/unbounded_fit_comparison.txt`
  at per-frame CNR 0.52 reproduces: the bounded fit's mean is 2.6406 against
  2.6418 sigma_0^2, and the unbounded fit's 1.7576 against 1.7612. From
  per-frame CNR 1 up, the synthetic beds' committed tables therefore stand
  within Monte Carlo noise; rows below CNR 1 change by about their own
  standard error, because single fits there land at different points.
- The WSe2 and alloy stroboSCAT results in `experiments/wse2-strobescat`
  change: their profiles' largest absolute values are 7e-5 to 8e-3, and the
  naive widths move by a median of 0.0009 to 0.031 relative per measurement.
  The README's corrected over naive D ratios, the alloy panel and the
  repository map's row were made with the former fit; #40 regenerates them.
  The fitted frames of the high-N halide bed peak at 0.002 or more, and their
  noise-free widths move by at most 0.00015 relative. The Mn trapping bed's
  fitted frames peak at 0.0023 or more, and their noise-free widths move by
  at most 0.0008 relative; the Saha bed's profiles stay in physical units,
  with peaks of 0.13 or more. The legacy halide, quantum-dot and CsPbBr3
  profiles also lie above the affected range, and so do the nanocrystal-solid
  profiles, which peak at 0.0017 or more and whose noise-free widths move by
  at most 6.2e-6 relative.
- Adding `series_cnr` and `ConstantBaselineModel` changes none of the outputs
  of the release probe (`scripts/release_identity_check.py`); the
  Fisher-information functions count a fitted constant only for a model that
  fits one.

### Fixed

- The width fits (`fit_variance`, and the Gaussian, unbounded Gaussian, Voigt
  and generalized-Gaussian models) work on the profile, its length axis and
  their parameters scaled to order one, and return the parameters in the
  data's units (#35). The solver's gradient tolerance is absolute, and its
  step tolerance compares a step with the whole parameter vector, so fits
  stopped before they converged and reported success:
  - On small signals, a noise-free Gaussian of nominal variance 1 gave 1.0043
    at peaks of 2e-4 and 1e-4, 5.50 at 3e-5, and its starting width, 9.0, at
    1e-5. The Voigt fit was off by 0.038 at 1e-4, p = 4 by 0.0034 and p = 1.5
    by 0.0006, and all three sat at their starting width from 1e-5.
  - On small or large lengths, the Gaussian gave 0.926 of the nominal variance
    with lengths in metres, and the unbounded Gaussian gave 0.018 with a spot
    width of 1e5 length units.

  Fitted widths now match the nominal width within 1.1e-9 relative at peaks
  from 1e-6 to 1e3 and spot widths from 1e-9 to 1e6 length units, with the
  same result in every unit and on axes that start at zero or far from it. A
  length axis that runs downward is not fitted: the fit falls back with `ok`
  False, as it did before.

### Documentation

- The README gives the concept DOI, 10.5281/zenodo.24617596, which resolves
  to the latest release on Zenodo, in a badge and a citation section, and
  `CITATION.cff` gives it as well. The changelog dates 0.5.0 2026-11-28, the
  day it was released.
- The README, the documentation and the docstrings call the per-frame CNR cut
  the per-frame cutoff (`min_cnr`) and the constant detector term read noise.
  Identifiers, printed labels and table headers keep their former names.

## [0.5.0] - 2026-11-28

One opt-in addition to the package, the spreading peak
(`Experiment.spread_dims`). With default settings every numeric output of the
package is byte-identical to 0.4.1: a probe of 877 outputs across the
calibration, the Monte Carlo, the four correction schemes, the D fit and the
Fisher bounds, kept outside the package, gives the same bytes under both
versions, and `tests/test_basic.py` pins the recommended path's outputs to the
0.4.0 values. `Experiment`'s repr, fields and `asdict` gain the three new
fields. The other entries concern the experiment scripts, their tables and
the documentation.

### Added

- `Experiment.spread_dims` selects the spreading peak, which falls as the
  simulated profile spreads, at a population that changes only by the decay: 1 for a profile
  summed over the other axis, 2 for a cut through the centre of a spot that
  also spreads along y (`D_y`, default `D`). For the Voigt profile the peak
  depends on `psf_hwhm`, which must equal the `VoigtModel`'s `gamma` (0 for
  every other model); every built-in model's `noise_free_series`,
  `run_ensemble` and the Fisher bounds refuse a mismatch
  (`models.check_spreading_peak`, with `models.lorentzian_hwhm` giving a
  model's Lorentzian half-width; these two and `psf_hwhm` are provisional,
  expected to change with issue #27). The three fields are keyword-only, so the positional fields of
  `AnomalousExperiment` and `MultiExpExperiment` keep their order, and
  settings the peak cannot honour (`spread_dims=True`, a negative, NaN or
  infinite `D_y` or `psf_hwhm`, `D_y` without a centre cut, `psf_hwhm`
  without `spread_dims`) raise `ValueError`; with D = 0 a given `D_y` has no
  effect, since neither axis spreads. The default (`None`) keeps the peak at
  the decay alone, so every output is unchanged. The option leaves the peak
  unchanged at t = 0 and at every t when D = 0, and draws the same white noise
  from the same seed. `Experiment.decay_amplitude` and
  `Experiment.spread_factor` give the two factors of the peak (a subclass with
  its own decay law overrides `decay_amplitude`, as `MultiExpExperiment`
  does; one that overrides `amplitude` instead keeps the decay-alone peak
  under `spread_dims`), and with the option on `cnr_per_frame` returns the
  CNR of the simulated frames, for white noise and a profile centred on a
  pixel.
- `experiments/dfree-calibration/validate_d_zero.py` takes `--spread-dims`,
  to evaluate with a peak that also falls as the profile spreads, and
  `--cal-runs`, to set the calibration runs per initial-CNR point apart from
  the evaluation runs. A falling peak takes the late frames to a lower
  per-frame CNR than the D = 0 calibration reaches, so each window names, for
  each `--spread-dims`, initial-CNR points that extend its calibration grid
  down (for the short window, initial CNR 1.8 for a summed profile and 1.6 for
  a centre cut),
  and the script stops before calibrating if a frame kept at CNR >= 1 would
  still lie below the calibrated range. Each run saves its cell statistics
  and its lookup as `.npz` files, and `--report` rebuilds a report from saved
  statistics (a test rebuilds the committed ones). Reports print the SEs and
  the spread to five decimals and the mean to four, so a large calibration's
  SE at large D is not printed as 0.000. The falling-peak tables for both
  windows (summed profile, 5000-run calibration) are committed with their
  statistics and lookups. The corrected fit (CNR >= 1) has 6 of 140 cells
  beyond 2 combined SE in the standard window and 7 of 96 in the short window, and its pooled bias is within 0.8
  combined SE on every shape; the naive all-frames fit has 45 of 140 and 43 of
  96. With the decay alone, at 300 and 2000 calibration runs, the corrected
  fit has 4 of 140 and 5 of 96 and the naive fit 46 of 140 and 41 of 96; the
  smaller calibration gives the corrected fit a larger combined SE, so its
  counts are not a like-for-like comparison.
- `experiments/halide-mixing-brI-legacy/rerun/collapse_diffmaps.py` collapses an
  averaged 2-D map of the high-N Br-I re-run into the 1-D profile file that
  `experiments/halide-mixing-highn/` reads. It refuses to replace an existing
  profile file, to collapse a map whose frame count is not tmax / tsamp + 1,
  and to record instance counts that the map does not hold (missing instances,
  copies of one realisation, or a variance file that is not their mean). With
  `--check` it compares chosen frames with an existing profile file and the
  averaged variance file with the kept instances' variance files; it refuses
  more complete kept instances than the `n_unique` the profile file records. The script
  that made the profile files is not kept, and `collapse_check.txt` shows that
  the averaged maps that are kept, from a first run with only 5 distinct
  realisations per fraction, do not reproduce them, so the script's profiles
  cannot be verified against them. `tests/test_collapse_diffmaps.py` pins the
  file's keys, axes and grid, the refusals and the variance comparison on small
  hand-built instances averaged by `average_diffmaps.py`. The top-up scripts
  `rerun_unique.sh` and `rerun_all_unique.sh`, which brought the re-run to 16
  distinct realisations per fraction, are added, `rerun_unique.sh` with one
  comment reworded. The rerun README and the high-N `DATASETS.md` describe the
  full chain and which of its inputs are not kept.
- `experiments/halide-mixing-highn/axis_check.py` compares the x and y
  projections of the high-N Br-I maps with the halved 2-D moment that the
  experiment takes as its reference, and writes `axis_check.txt`: per Br
  fraction and at seven frames, each projection's centroid, binned second
  moment, excess kurtosis and window-edge fraction; the extremes over all
  frames with their times; and, over the usable band at initial CNR 15, the
  D/D_ref of each axis from the noise-free fit and from the binned moments,
  with the fit checks. With M the binned second moment of each projection
  about its own centroid, on the bin centres, and V the walkers' 2-D moment,
  M/(V/2) is within 0.0123 of 1 on each axis and M_x/M_y within 0.0143 of 1;
  walker sampling alone gives about 0.003, a lower bound, since the 16
  disorder realisations add scatter the averaged files cannot show, so the
  table does not test isotropy. (M_x + M_y)/V
  departs from 1 by up to 0.0108, growing with time. The noise-free fit of
  `prof_y` gives D/D_ref 1.009, 0.992 and 0.984 against 0.992, 0.958 and 0.960
  for `prof_x`; the binned moments, whose D is within 0.006 of D_ref on both
  axes, account for 0.004, -0.001 and 0.012 of that difference and the
  profile shape for the rest, and these files cannot tell whether it comes
  from the transport or from the finite set of realisations. The loader still reads `prof_x`, and no result of the
  experiment changes. Its docstrings had stated without a table that the axes
  agree to within one part in a hundred: the projections differ by up to
  0.0143, more than that, and the isotropy of the transport is not tested.
  They had also given the binned moment's offset from the reference to bin
  width alone; part of it is the files' x axis, whose spacing is 600/599 of
  the bin width. Both now give the table's values.

### Changed

- Experiment scripts read collaborator data from a data root instead of fixed
  shared-drive paths: the folder `WIDTH_DEBIAS_DATA_ROOT` names (`~` and
  relative paths are resolved), or else `data/` at the repository root, which
  git ignores. `scripts/collaborator_data.py` holds the folders
  (`stroboscat_scans/`, `simulated_map/`, `halide_mixing/`,
  `halide_mixing_highn/`, `cspbbr_sample_1/`). The loaders in `nc-solid`,
  `halide-mixing-brI-legacy`, `halide-mixing-highn` and `wse2-strobescat` read
  their folders there, and `cspbbr-strobescat/run_all.py` takes its
  `--sample-root` default from it. `nc_data.load_case` and `load_all` take a
  keyword-only `map_dir` that overrides the folder. With each folder mapped to
  its old location the scripts resolve the same folders, files and keys in the
  same order, so no result changes. When data is missing, the scripts name the
  folder they searched and the variable that sets it. Each set's `DATASETS.md`
  and README and the repository map name the data-root folders, and
  `.gitignore` ignores `data/`. `tests/test_data_root.py` checks how the root
  resolves, the folder names, and that no tracked text file names a drive
  path.
- The build backend is setuptools 84.2.1, pinned with hashes in
  `.github/build-constraints.txt`; 84.0.0 carried an advisory for its legacy
  egg install on Windows, a path this build does not use. CI and the publish
  workflow use setup-uv v10.3.3 and check uv 0.13.0 against its SHA-256,
  pinned in the workflow files.
- The source distribution carries five more test modules, which check the
  repository's experiment scripts, tables and documents; outside a full
  checkout they skip, and the package's own tests run.

### Fixed

- `experiments/halide-mixing-brI-legacy/rerun/run_instances.sh` starts instance k
  after k times a gap (2 s by default, an optional fifth argument), because the
  simulator seeds from the wall clock at one-second resolution. Its random 0 to
  4 s stagger gave at most five distinct realisations when the instances
  started together. When the instances are done, it lists one instance per
  distinct complete variance file, by hash, in `unique_instances.txt`, as the
  top-up scripts do, and names the incomplete ones. When fewer than asked are
  distinct it prints the `rerun_unique.sh` command first, and it prints the
  averaging command only for distinct instances; its closing hint averaged
  every instance, copies included. It also exports the walker count to the
  instances, which it did not: each instance's parameter file got an `N` line
  with no value unless the caller had exported it. It refuses a folder that
  already holds `inst_*` folders, a walker count or a gap that is not a
  positive whole number, and a parameter file that does not give both tmax and
  tsamp.
  `tests/test_run_instances.py` runs it with a stub simulator.
- `experiments/halide-mixing-highn/br_halide_highn_validation.py`, the test of
  the 1-D D-free lookup on the high-N halide bed, caps the fitted width at 12
  sigma_0 = 300 nm in the calibration and in the application, as the rest of
  the set does. With the fit's default bound, the 3000 nm window, low-CNR
  calibration fits wandered toward the window, the lookup's bias at low
  per-frame CNR grew far beyond the variance it corrects, and the corrected
  arm collapsed. The script
  also leaves out frames below per-frame CNR 1.3, divides each arm's D by the
  noise-free fit's D over the same frames, gives SEs of D and of the residuals
  from 200 seeds and from 200 draws of the lookup's own error, prints an arm
  whose power-law exponent ends at a fit bound as "at bound", and counts
  failed fits. A residual is a frame's fitted variance, averaged over the
  seeds, minus the variance fitted to the same frame's noise-free profile,
  averaged over a band of frames. The exponent bounds are defined once, as
  `ALPHA_BOUNDS` beside `fit_msd_powerlaw` in
  `experiments/halide-mixing-brI-legacy/br_halide_validation.py`, and the
  at-bound marks read them there. It adds the corrected fit restricted to
  per-frame CNR >= 3 beside the naive one, and its header gives the lookup at
  sigma_0, with its propagated SE, next to its leading term, the width's
  Fisher variance on the calibration grid. It applies the correction through
  `corrected_variance` and
  caches the lookup with `BiasLookup.save`, under a name that carries the run
  count. Its table is committed as `br_halide_highn_validation.txt`. The set
  README said this lookup under-corrects on the bed because the width grows
  26- to 61-fold; the table shows that, read down to the floor, it
  over-subtracts. Between per-frame CNR 1.3 and 3 its residual is -4066 to
  -3548 nm^2 at initial CNR 15 and 20, and its exponent sits at the fit's 0.2
  bound on 4 of those 6 cells, because the lookup at sigma_0 is 14 to 132
  times its leading term between per-frame CNR 3 and 1.3. Kept to per-frame
  CNR >= 3, it gives D at 0.96 to 1.02 of the noise-free fit's.
  `br_halide_highn_perframe.py` imports the cap, the bounded fit and the
  per-frame CNR floor from it, with unchanged fits.

### Documentation

- The README's "On real data" list and the `calibrate_d_free` and
  `calibration_D_se` docstrings say that the calibration's own error is shared
  by every measurement made with a lookup and does not average down. A mean of
  N measurements carries the full calibration SE, combined once in quadrature
  with the statistical error of the mean (the mean of the per-measurement
  values is an upper bound), and the calibration runs per initial-CNR point
  should be well above N. The D-free calibration README gives the calibration
  SE against the single-measurement spread of D divided by the square root of
  the calibration runs, summed over the cells of each table: at most about 1,
  close to 1 at the smallest D and lower where the width grows more, since the
  lookup's error does not grow with the width, and lower again (0.80 to 0.91)
  with a peak that also falls as the profile spreads, which moves the frames
  between the calibrated CNRs. The `--n-runs` entry of
  `docs/calibration_runs.md` says that the joint lookup's error is shared in
  the same way and links the README, whose numbers are for the 1-D lookup.
  `docs/DERIVATION.md`, `docs/REPO_MAP.md` and the D-free calibration README
  say the calibration SE is at most about the evaluation SE at equal runs,
  where they said about equal, and the first two say the calibration runs
  should be well above the number of measurements averaged, where they said
  exceed.
- The high-N halide README, `br_halide_highn_perframe.py`,
  `key_sensitivity.py`, `docs/DERIVATION.md` and the `BiasLookup.var_bias`
  docstring give the width growth over the fitted frames, 11- to 24-fold at
  initial CNR 15 and 20 (13- to 24-fold at 20), where they said about 64-fold.
  The README and `br_halide_highn_perframe.py` say that at a given CNR the
  bias grows in proportion to sigma to leading order, where they said with
  sigma^2. The README, the per-frame caption, `br_halide_highn_perframe.py`,
  `key_sensitivity.py` and the opening of the `render_perframe_figure.py`
  docstring call the offset between the noise-free fit and the carrier
  reference the shape gap: these profiles are linear in the carrier density,
  so there is no emission-to-carrier gap. The per-frame figure's legend, its
  table line and the colour note that describes them keep the label "carrier
  gap". The set README gives the 1-D lookup's result its own section and says
  that the bounded width fit, its cap and the per-frame CNR floor live in
  `br_halide_highn_validation.py`, which `br_halide_highn_perframe.py`
  imports and the set's other scripts read through it.
- Scripts that read a forthcoming study's result files
  (`experiments/fft-cnr-recovery/build_fft_cnr_recovery_figure.py`,
  `experiments/dfree-calibration/calibration_se_check.py` and
  `scripts/poster_figures.py`) take the directory from
  `WIDTH_DEBIAS_EXTERNAL_RESULTS`, which has no default, and name the file and
  the directory when a file they need is missing. `scripts/poster_fftcnr_dense.py`
  writes its sweeps as `output/gengauss_cnr_sweep_{dense,shot}.npz`, the names
  `scripts/poster_figures.py` reads.
- The fft-cnr recovery summary and figure are rebuilt from fft-cnr 0.4.0
  estimates: in every (N, CNR) cell the median over 1000 trials lies on the
  true CNR. The summary records the fft-cnr version and
  the SHA-256 of its source array, and the build script checks that hash
  whenever the source is available.
- `tests/test_quoted_numbers.py` recomputes validation numbers that the
  README, `docs/DERIVATION.md`, `docs/REPO_MAP.md`, set READMEs, captions and
  library docstrings restate, from the committed tables that produced them,
  and checks each copy it lists; a copy it does not list is not checked. It
  also keeps superseded values out of tracked documents other than the
  changelog. A rerun that changes a table fails the test until each listed
  copy, and its snippet in the test, are updated.
- The high-N halide README, `docs/DERIVATION.md` and the `BiasLookup`
  docstring give the measurement-level (smoothed) key's agreement with the
  exact key as within 0.004 from initial CNR 15, and the iterated key's as
  within 0.002, as `key_sensitivity.txt` gives them; they said 0.003.
- The `bias_lookup` module docstring, `BiasLookup.var_bias`, the
  `calibrate_cnr_sigma2` docstring, `docs/calibration_runs.md` and
  `docs/DERIVATION.md` say that keying the joint (CNR, sigma^2) lookup on each
  frame's own fitted variance over-corrects when the width grows several-fold,
  as `key_sensitivity.txt` shows: at initial CNR 15 and 20 on the two
  slower-spreading high-N halide maps, that key leaves D at 0.892 to 0.957 of
  the reference, against 0.972 to 0.985 with the exact key, and its residuals
  below CNR 2 are negative. They said it under-corrects. `BiasLookup.var_bias`
  and `docs/DERIVATION.md` give that key's D on the fastest-spreading map as
  0.99 to 1.00, where they said 0.99, and the high-N halide per-frame caption
  names the own-width key as the exception to D not depending on the key from
  initial CNR 15.
- The validation numbers in the README, `docs/DERIVATION.md`, and the
  docstrings of `calibrate_d_free` and `msd_and_weights` come from the
  regenerated experiment sets, whose seeds are independent per profile shape:
  4 of 140 cells beyond two combined standard errors, keeping frames with
  per-frame CNR >= 1 (5 of 140 with every frame), in place of the 4 of 96 the
  `calibrate_d_free` docstring quoted from an earlier run on seeds shared
  across shapes; 0.95 to 1.10 x sqrt(CRLB) from initial CNR 21 (formerly 0.98
  to 1.08); and a per-profile CNR floor of 0.89 to 1.51 depending on shape.
- `docs/DERIVATION.md` builds the model on the fitted width's estimation
  variance; the bounded and unbounded fits agree above a per-frame CNR of
  about 1.5, and the bound itself carries negligible mass above about 1 (the
  `fit` module docstring says the same). Its
  floor section counts the lookup's own error and sets the tolerance
  relative to the end-point MSD.
- The README and `docs/DERIVATION.md` state the floor rule in full and the
  criterion (two combined standard errors) behind the deciles where `subtract`
  reads low; the `calibrate_d_free` docstring states the frame filter behind
  "4 of 140"; and the `UnboundedGaussianModel` docstring gives the unbounded
  fit's mean and spread at per-frame CNR 0.52 as the regenerated tables give
  them.
- The experiment tables and figures, regenerated with the current library,
  name the corrected arm `subtract`, the scheme's name, instead of
  "folded-normal". Their numbers are unchanged except in the unbounded-fit
  comparison and the noise-law tables.
- The unbounded-fit comparison and the noise-law tables use the per-frame slope
  weights in their corrected arms: half the former spread at initial CNR 34 in
  the unbounded-fit comparison, and under shot noise with a matched
  calibration a mean error of 0.025 against 0.046. The read-floor figure places
  read 0 at its true position on a symmetric-logarithmic axis.
- The coverage check runs 13 initial CNR values at 8000 runs each, with
  standard errors and pooled values printed by the script. The `fit_D`
  covariance interval covers 0.944 at D = 0.02 sigma_0^2/tau (nominal 0.95),
  because the D-free lookup's per-frame variances are calibrated at the
  initial width while the width grows, as the `fit_D` docstring notes. A
  parametric bootstrap with 2000 resamples and per-frame variances measured
  over the ensemble covers 0.951; its resampled D is exactly normal, so its
  coverage tests those per-frame variances, not the interval's form. The
  narrowness is pooled as a plain mean over the cells whose every frame has
  per-frame CNR >= 1 (0.967 of the realised spread), beside the coverage
  measured in those cells (0.942). `narrowness_attribution.py`, with its table,
  compares each frame's measured variance of the fitted width with the
  lookup's and attributes the narrowness to the width's growth.
- The method comparison commits its table (`method_comparison.txt`), and its
  figure keeps the legacy D-aware calibration, which its caption states. Its
  script prints both corrected schemes' mean |bias - 1| and their largest
  per-cell difference from initial CNR 8 up, instead of naming the lower one,
  whose order depends on the draw, and its docstring matches the table.
- The nc-solid table header says that frames below the per-frame CNR floor
  are dropped from the fit, where the Mn table only scores above it. The
  read-floor script names its white-calibration and white-noise results
  apart, and the unbounded-fit script gives its correct run path.
- The Mn-trapping bed names its reference as the emission-weighted PL second
  moment, not the carrier moment, and its generalized-Gaussian arm as p = 2.
  Where every frame has per-frame CNR >= 1.8, the raw and corrected widths lie
  within 0.0054 square micrometres of the noiseless fit, so the bed bounds the
  correction's error rather than resolving it.
- The p = 2 proof-of-concept figure and table from 2026-06 are removed: a
  Gaussian profile under the generalized-Gaussian fitter's tighter
  `var_max`, run with the earlier labels and the legacy calibration path,
  and superseded by the p = 1.5 and p = 4 runs.
- The `MomentModel` docstring no longer calls the moment estimator unbiased to
  leading order: it is a ratio of two sums linear in the data, taken about an
  estimated centroid, so its bias is of order 1/CNR^2, the same order as a
  fitted width's.
- The README's estimated-CNR item and the `cnr` module and `per_frame_cnr`
  docstrings say in words where an estimated CNR can key the lookup; the
  initial-CNR thresholds they gave are removed. The README's headline gives
  the corrected fit as 1.01 times the reference, as the regenerated tables do.
- The `calibration_D_se` docstring quotes `slope_fit_check.txt` for the
  observed over predicted variance of the cell mean, 0.89 over 16 independent
  calibrations, and `calibration_se_check.txt` for the weight term, at most
  0.04 of the prediction from initial CNR 5 up and 0.22 at initial CNR 3. The `fit_D` docstring gives the
  interval's coverage as 0.93 to 0.96 for D <= 0.02 sigma_0^2/tau and 0.89 to
  0.95 at D = 0.1, as `slope_fit_check.txt` gives it.
- The package docstring and the repository map describe the derivation by
  the scatter of the fitted width, as `docs/DERIVATION.md` does. The README
  and `docs/DERIVATION.md` give the falling-peak result beside the decay-alone
  one, call the floor values per-profile, and say that the design rule of an
  initial CNR of about 20 holds for a peak that falls with the decay alone;
  `docs/DERIVATION.md` also gives the run budget of the short-window counts.

## [0.4.1] - 2026-11-11

Fixes from the review of 0.4.0. The recommended path (`calibrate_d_free`, then
`msd_and_weights("subtract")`, then `fit_D`) gives the same results for valid
input: a probe of that path and the calls around it gives 105 of 105 outputs
byte-identical to 0.4.0, and a test pins the path's outputs to the 0.4.0
values.

### Fixed

- The joint (CNR, sigma^2) and width-scaled lookups read their slope weights at
  the true width a key implies, or average them over width when no key is
  given. They read them at each frame's own fitted variance, a weight tied to
  that frame's error, which biases the slope at the order being corrected. On a
  500-run joint calibration with Gaussian fits (D 0.02 and 0.1 sigma_0^2/tau,
  initial CNR 8 to 34), corrected D/D_true was 0.39 to 0.96 with the former
  weights and is 0.88 to 1.09 (evaluation SE 0.004 to 0.12;
  `experiments/dfree-calibration/joint_weights_check.py`).
- `calibrate_cnr_sigma2` fits every cell with the model instance passed, so the
  shape exponent of a generalized-Gaussian model, a Voigt `gamma`, or a
  `max_var` is the one calibrated. The model was rebuilt from its name, which
  calibrated `GeneralizedGaussianModel(shape=1.5)` as p = 2. Passing
  `model_kwargs` keeps the former rebuild.
- `calibrate_cnr_sigma2` keeps every fit in a cell's bias mean, as the
  application keeps a failed fit's fallback value. Pass
  `filter_threshold=5 * variance_grid.max()` to reproduce a grid built with the
  former default.
- Calibration profiles (`calibrate_cells`, `calibrate_cnr_sigma2`) and the
  leading-order Fisher terms are placed at the pixel grid's midpoint. On a grid
  that does not run from minus its end to its end (one from 0 to 12), the
  calibration profile had a quarter of the true variance and the Fisher terms
  were centred on the grid's edge, so both gave a wrong bias. `per_frame_crlb`
  and `sequence_fisher_information` place the profile at the experiment's
  centre (`Experiment.mean`), which they took as 0.
- A profile with a non-finite pixel or grid point gives a NaN variance, an
  unusable frame, in every model, not the broad fallback width.
- `BiasLookup.load` accepts the path given to `save` (`save("cal")` writes
  `cal.npz`, and a directory named `cal` does not shadow it), and every
  calibration loader closes its archive; an open archive kept the file locked
  on Windows.
- `calibration_D_se` raises for a width-aware lookup given neither
  `variance_row` nor `key_variance`, where it took the SE from the
  width-averaged grid.

### Added

- `msd_and_weights(..., min_cnr=...)` sets the weight of frames below a
  per-frame CNR to zero, the floor the validations apply.
- `CalibrationRangeWarning`: `msd_and_weights` warns when a frame it keeps lies
  outside the lookup's calibrated CNR range, where the lookup takes its edge
  value.
- `calibrate_d_free` records the calibration's pixel grid, profile model, and
  lowest CNR (`pixel_x`, `model_spec`, `lowest_calibrated_cnr`).
- `BiasLookup.implied_true_variance` gives the true width an observed fitted
  variance or key implies, the point at which `var_bias`, the slope weights,
  and the calibration SE are read; `BiasLookup.is_width_aware` says whether a
  width argument changes the lookup.
- `BiasLookup` archives carry a format version (`format_version`). `load`
  refuses a newer format, and warns when a 1-D lookup has no `framevar_grid`
  (its weights then fall back to the MSD-point variance).
- `per_frame_cnr` passes extra keyword arguments to `fft_cnr.fft_cnr` (for
  example `roi`).
- The package root exports `fit_D`, `DFit`, `per_frame_cnr`, `WhiteNoise`, and
  `ShotNoise`.

### Changed

- `BiasLookup.cnr_floor` is `lowest_calibrated_cnr`, so it is not mistaken for
  the correction floor (`min_cnr`); `load` reads archives that use either name.
- `msd_and_weights` takes one realisation and refuses a 2-D batch, which it
  differenced against the batch's first row, and a `key_variance` of another
  shape than `variance_row`.
- `calibrate_cnr_sigma2` refuses a `noise_model` other than `"gaussian"` or
  `"poisson"` (any other value ran white noise), and its default worker count
  follows `WIDTH_DEBIAS_WORKERS` like `run_ensemble` (it used every core but
  one).
- `scripts/build_calibration.py` keeps every fit in the bias mean unless
  `--filter-threshold` is given, and passes the configured model to
  `calibrate_cnr_sigma2`. The NC-solid calibration preset passes the filter it
  ran with, so a rebuild reproduces its grid.
- CI runs on `ubuntu-24.04` with setup-uv v10.3.2 and the PyPI publish action
  v1.14.3, installs the package non-editable for the tests, and fails a
  release whose tag does not match `__version__`.

### Documentation

- Docstrings, docs, and experiment READMEs describe the bias as the noise bias
  of the fitted width, its estimation variance, not a truncation or wall
  effect.
- The tests check what the release notes promise: the exact subtraction and
  calibrated bias, the recommended path's outputs against 0.4.0, the saved
  weights, worker-count independence, failed fits kept in the bias, and
  closed archives. They import the installed package.

## [0.4.0] - 2026-11-06

The first release.

### Added

- `BiasLookup.frame_variance` (with `framevar_grid` in cached 1-D
  calibrations) gives the per-frame width variance used for the slope weights.
- `width_debias.fisher` computes the leading-order bias of the fitted variance,
  the width's Fisher-information variance, from the profile model and pixel
  grid alone (`leading_order_terms`, `var_of_fitted_variance` with Cramer-Rao
  or least-squares-sandwich forms). The whole-sequence Fisher matrix and
  `crlb_D` move here from `experiments/crlb-precision`.
- `calibrate_fisher` builds a D-free 1-D calibration from that exact leading
  term and a P-spline smooth of the higher-order residual over single-frame
  Monte Carlo cells (`calibrate_cells`, `CalibrationCells`,
  `BiasLookup.from_cells`). The smoothed lookup carries the sampling
  covariance of the smooth as a factor (`BiasLookup.var_bias_factor`,
  `var_bias_cov`), and `calibration_D_se` uses it. With `width_scaling=True` a width table rescales
  the bias to each frame's width (it grows as sigma at a fixed pixel grid and
  peak CNR). It is not yet the recommended path.
- `msd_and_weights`, `corrected_variance`, and `calibration_D_se` take an
  optional `key_variance`, a measurement-level width key. A 1-D model with a
  width table scales its weights only with such a key; a joint (CNR, sigma^2)
  model keys its weights on each frame's own fitted variance.
- `BiasLookup.save` and `BiasLookup.load`.

### Changed

- The package is named for what it corrects, the noise bias in each fitted
  profile width, from which the MSD and D corrections follow: the distribution
  `folded-debias` is `width-debias` (import `width_debias`), the
  `folded_normal` scheme is `subtract`, the `truncation` module and
  `TruncationModel` are `bias_lookup` and `BiasLookup`, and
  `FOLDED_DEBIAS_WORKERS` is `WIDTH_DEBIAS_WORKERS`. In the regime where the
  correction holds, the fit's lower bound does not bind, and the bias is the
  width's estimation variance; the folded-normal model is one derivation of it.
- The weighted schemes weight every frame, t = 0 included, by
  `1 / Var(sigma_hat_i^2)`. The MSD fit is then the same as fitting the
  corrected widths against time and reaches the Cramer-Rao bound on D (0.98 to
  1.08 x sqrt(CRLB) from initial CNR 21 on four profile shapes). A 1-D model
  saved without `framevar_grid` keeps the MSD-point weights with frame 0 at
  weight 0.
- The `cnr` extra requires `fft-cnr>=0.3.3`, the first release that refuses
  degenerate generalized-Gaussian fits below CNR 1.
- `license` uses the SPDX expression form (`"MIT"`) with `license-files`.

### Documentation

- The README gives the installation from PyPI, a worked example on a
  measurement, and the conditions for real data: a calibration that matches the
  data's geometry and units, the per-frame CNR floor, and the narrower range
  over which an estimated CNR holds.
- `docs/DERIVATION.md` states the leading-order bias as growing with sigma at a
  fixed pixel grid and peak CNR, matching `width_debias.fisher`.

## [0.3.0] - 2026-10-21

Not tagged or published; 0.4.0 is the first release. The code at commit
2836e6c, on which a forthcoming study first ran.

### Added

- Profile models (`GaussianModel`, `VoigtModel`, `GeneralizedGaussianModel`,
  `MomentModel`, `UnboundedGaussianModel`), the Monte Carlo ensemble
  (`run_ensemble`), and the MSD slope fit (`fit_D`, with the covariance
  standard error `DFit.D_se`).
- Simulation beds: `Experiment`, `AnomalousExperiment` (subdiffusive spreading),
  and `MultiExpExperiment` (multi-exponential decay), with the noise laws in
  `folded_debias.noise` (`WhiteNoise`, `ShotNoise`).
- `evaluate` (bias curves per scheme over a CNR sweep), `per_frame_diagnostic`,
  and `cnr.per_frame_cnr` (per-frame CNR from measured profiles through
  `fft-cnr`).
- Four slope-fit schemes in `msd_and_weights`: `ols`, `inverse_variance`,
  `folded_normal`, and `mas`. `folded_normal` subtracts the calibrated per-frame
  variance bias `var_bias(CNR)` and weights each MSD point by its inverse
  variance, with frame 0 at weight 0.
- `calibrate_d_free`, the D-free 1-D calibration: the standard sweep at D = 0,
  so the lookup is keyed on per-frame CNR alone. `calibrate_cnr_sigma2` builds
  the experimental joint (CNR, sigma^2) lookup.
- `calibration_D_se` (in `weights`) propagates the calibration's own Monte Carlo
  error into the corrected D, through the slope fit's linear map.
  `TruncationModel.var_bias_se` gives the standard error of each looked-up bias,
  `frame_stats` records it, and `SchemeResult.cal_se` reports it per cell. The
  propagated value matches the scatter across 16 independent calibrations
  (observed/predicted 0.98).
- `model_from_spec` and `spec_tag` build a profile model from a string such as
  `"generalized_gaussian:1.5"`, so scripts and worker processes can name the
  generalized-Gaussian shape exponent.
- Packaging: the version is defined once, in `folded_debias.__version__`;
  published dependencies carry compatible upper bounds, and `uv.lock` records
  the environment that produced the committed results. MIT license.

### Documentation

- `TruncationModel.var_bias` and `calibrate_cnr_sigma2` document the choice of
  key for the joint (CNR, sigma^2) lookup: keying each frame on its own fitted
  variance under-corrects when the width grows several-fold over the
  measurement.
