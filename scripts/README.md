# `scripts/` -- calibration and release tooling

All scripts run from the repository root with `.venv/Scripts/python.exe` on
Windows. Outputs go to `output/` with matching base names.

## Calibration tooling

- **`build_calibration.py --tag <name> ...`** -- builds a geometry-specific joint
  `sigma2_bias(CNR, sigma^2)` calibration for an arbitrary experiment (measured or
  simulated): pass the pixel grid, sigma range, CNR range, profile model, and
  Monte Carlo budget. Saves `output/calibration_<tag>.npz`, loadable with
  `CalibrationGrid.load()`. Wall time ~2.5-4 h for a 100x100-cell,
  1000-runs/cell build.
- **`plot_calibration.py <calibration.npz>`** -- diagnostic heatmaps of a saved
  joint calibration (the `sigma2_bias` and `rel_variance` surfaces).
- **`run_calibration.sh`** -- the generic calibration runner: it pins the BLAS
  threads and forwards its arguments to `build_calibration.py`. See
  [`docs/calibration_runs.md`](../docs/calibration_runs.md).

## Release checks

- **`release_identity_check.py <ref_a> <ref_b>`** -- extracts `src/` at two git
  refs and byte-compares the outputs of the calibration, ensemble, scheme and
  fit paths (105 outputs), of the Fisher-information functions (28 outputs),
  of the calibration-to-D pipeline under each noise law, with a NaN frame
  and a save and load round trip (744 outputs), and of `series_cnr` on the
  four validation shapes (440 outputs with fft-cnr 0.4.3 or later, 176
  without), under each. Run it against the previous release (for example
  `v0.6.0`) before a release: a change that should leave those paths alone
  must give every output byte-identical, and a change that moves them (such
  as the width-fit scaling in 0.6.0) has its differences stated in the
  changelog. Exit status 1 on any difference. A reference before 0.6.0 has
  no `series_cnr`, and its `series` group is then reported as not compared.
  It takes about 4 minutes on one core.
- **`fixtures/calibration_nc_solid_gaussian.npz`** -- the joint (CNR, sigma^2)
  calibration that the `paths` group reads (its `paths/2d` outputs). It was
  built with `build_calibration.py --tag nc_solid_gaussian --n-pixels 250
  --half-window 0.75 --sigma-min 0.15 --sigma-max 0.35 --n-sigma 100
  --cnr-min 1 --cnr-max 250 --n-cnr 120 --n-runs 8000 --model gaussian
  --filter-threshold 0.6125` at the default seed (2026), with lengths in
  micrometres; the builder wrote `output/calibration_nc_solid_gaussian.npz`,
  copied here. It dates from commit 0b51700 and keeps the field names of that
  time (`var_bias`, `variance_grid`). The builder now writes the current names,
  and the width fits have changed since (#35), so a rebuild does not reproduce
  the file. The check reads the file as is, so keep it unchanged.
