# `scripts/` -- shared tooling and summary figures

Each experiment's own scripts live in its folder under `experiments/` (see
[`docs/REPO_MAP.md`](../docs/REPO_MAP.md)). `scripts/` holds what several sets
share.

All scripts run from the repository root with `.venv/Scripts/python.exe` on
Windows. Outputs go to `output/` with matching base names.

## Collaborator data

- **`collaborator_data.py`** -- where the experiment sets read collaborator
  data: the folder `WIDTH_DEBIAS_DATA_ROOT` names (`~` and relative paths are
  resolved), or else `data/` at the repository root (ignored by git), and the
  fixed folders inside it (`stroboscat_scans/`, `simulated_map/`,
  `halide_mixing/`, `halide_mixing_highn/`, `cspbbr_sample_1/`). The loaders of
  `nc-solid`, the two halide-mixing sets and `wse2-strobescat`, and the
  `cspbbr-strobescat` driver, import it; each set's `DATASETS.md` lists the
  files its folder holds. Result files of a forthcoming study are read
  from `WIDTH_DEBIAS_EXTERNAL_RESULTS` instead (below).

## Calibration tooling

- **`build_calibration.py --tag <name> ...`** -- builds a geometry-specific joint
  `sigma2_bias(CNR, sigma^2)` calibration for an arbitrary experiment (measured or
  simulated): pass the pixel grid, sigma range, CNR range, profile model, and
  Monte Carlo budget. Saves `output/calibration_<tag>.npz`, loadable with
  `CalibrationGrid.load()`. The transport-simulation beds
  (`experiments/mn-trapping/`) use calibrations built this way. Wall time
  ~2.5-4 h for a 100x100-cell, 1000-runs/cell build.
- **`plot_calibration.py <calibration.npz>`** -- diagnostic heatmaps of a saved
  joint calibration (the `sigma2_bias` and `rel_variance` surfaces, with a data
  trajectory overlaid when applicable).
- **`run_calibration.sh`** -- the generic calibration runner the per-set runners
  call (for example `experiments/cspbbr-strobescat/run_cspbbr_calibration.sh`).
  See [`docs/calibration_runs.md`](../docs/calibration_runs.md).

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

## Summary figures

- **`poster_style.py`** -- shared figure primitives (the colour palette, axis
  style, and the dense-calibration / per-profile-floor report parsers) that the
  per-experiment render scripts import. No figures here.
- **`poster_figures.py`** -- renders the summary figures by importing each
  figure's builder from its home (schematics in `illustrations/`, data figures in
  their experiments). It defines only the two fft-cnr recovery figures, whose
  sweeps come from `poster_fftcnr_dense.py`; Panel 4 falls back to a
  forthcoming study's sweep (`WIDTH_DEBIAS_EXTERNAL_RESULTS`).
- **`poster_fftcnr_dense.py`** -- the dense fft-cnr recovery-ratio figure.
