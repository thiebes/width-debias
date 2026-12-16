"""Byte-compare the outputs of the package's established paths between two git refs.

A forthcoming study's results describe this package only as far as the
paths it used are unchanged, so a release states which of their outputs it
changes. This script measures that: it extracts ``src/`` at two refs,
evaluates the same probe under each tree in a fresh interpreter, and reports
how many outputs are byte-identical, in four groups:

* ``paths`` -- calibration, ensembles, the four schemes and the slope fit for
  the four validation shapes, a joint (CNR, sigma^2) lookup, the noise models
  and the anomalous bed (105 outputs).
* ``fisher`` -- the Fisher-information functions for the same four model
  specs: ``profile_jacobian``, ``var_of_fitted_variance`` (both estimators),
  ``sequence_fisher_information``, ``per_frame_crlb``, ``crlb_D``, and
  ``spec_tag`` (28 outputs).
* ``pipeline`` -- calibration to D for the same four shapes under every noise
  law: ``calibrate_d_free`` under the default (white) and the shot-noise law,
  each lookup's ``var_bias``, ``var_bias_se``, ``frame_variance`` and
  ``rel_variance`` before and after a save and load, and ``run_ensemble`` on a
  Fickian and an anomalous bed under each law with one NaN frame per
  realisation, through all four schemes, ``fit_D`` with the library's own
  weights, ``calibration_D_se``, and a lookup without ``framevar_grid``
  (744 outputs). It runs after the paths and fisher groups with its own
  seeds, so it cannot change their outputs.
* ``series`` -- every field of ``series_cnr``'s result for the same four
  shapes at two initial CNRs on one seeded noisy series each: with the
  widths, centres and noise level given (both centre models), and, when
  fft-cnr 0.4.3 or later is installed (the same installation serves both
  trees), with the function's own width fit and fft-cnr's ``noise_rms`` level
  and centres, with a constant in both fits, and with fft-cnr's floor level
  (440 outputs with fft-cnr, 176 without). It runs last with its own seeds.

Usage, from the repository root::

    .venv/Scripts/python.exe scripts/release_identity_check.py v0.5.0 HEAD

Every random draw is seeded, so identical code gives identical bytes. Exit
status 1 if any output differs or is missing from either side, or falls in no
group. The one exception: when the reference tree (the first ref) predates
``series_cnr`` (before 0.6.0) it records no ``series`` outputs, and that group
is reported as not compared; a checked tree that records none fails.
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.metadata
import re
import shutil
import subprocess
import sys
import tempfile
import warnings
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NC_SOLID_CALIBRATION = ROOT / "experiments" / "nc-solid" / "calibration_nc_solid_gaussian.npz"
SPECS = ("gaussian", "voigt", "generalized_gaussian:1.5", "generalized_gaussian:4")
PIPELINE_CAL_CNR0 = np.array([5.0, 8.0, 13.0, 21.0])
PIPELINE_NAN_FRAME = 4
SERIES_CNR0 = (8.0, 21.0)
SERIES_FFT_CNR_MIN = (0, 4, 3)   # the fft-cnr series_cnr needs for its own readings
GROUPS = ("paths", "fisher", "pipeline", "series")
OPTIONAL_GROUPS = ("series",)    # absent from a reference tree that predates its function


def probe(src: str, out: str) -> None:
    """Evaluate every probed output under the package in ``src``; save them to ``out``."""
    sys.path.insert(0, src)
    import width_debias as wd
    from width_debias import fisher
    from width_debias import noise as nz
    from width_debias.bias_lookup import BiasLookup
    from width_debias.calibration import CalibrationGrid
    from width_debias.fit import fit_D
    from width_debias.weights import corrected_variance, msd_and_weights

    if not Path(wd.__file__).resolve().is_relative_to(Path(src).resolve()):
        raise RuntimeError(f"imported {wd.__file__}, not the tree under {src}")
    outputs = {}
    rng = np.random.default_rng(123)
    exp = wd.Experiment(D=0.02)
    for spec in SPECS:
        tag = spec.replace(":", "_")
        model = wd.model_from_spec(spec)
        lookup = wd.calibrate_d_free(np.array([5.0, 21.0]), n_runs=20, seed=1, model=model)
        for field in ("cnr_grid", "p_grid", "relvar_grid", "varbias_grid",
                      "varbias_se_grid", "framevar_grid"):
            value = getattr(lookup, field, None)
            if value is not None:
                outputs[f"paths/{tag}/cal/{field}"] = np.asarray(value)
        outputs[f"paths/{tag}/var_bias_1d"] = lookup.var_bias(rng.uniform(0.3, 60, 200))
        ens = wd.run_ensemble(exp, 13.0, n_runs=8, seed=7, model=model, workers=1)
        outputs[f"paths/{tag}/ens_variance"] = ens.variance
        outputs[f"paths/{tag}/ens_cnr"] = ens.cnr_frame
        for scheme in ("subtract", "mas", "ols", "inverse_variance"):
            row = ens.variance[0]
            msd, w = msd_and_weights(scheme, row, ens.cnr_frame, lookup)
            outputs[f"paths/{tag}/{scheme}/corrected"] = corrected_variance(
                scheme, row, ens.cnr_frame, lookup)
            outputs[f"paths/{tag}/{scheme}/msd"] = msd
            outputs[f"paths/{tag}/{scheme}/weights"] = w
            fit = fit_D(exp.times, msd, np.r_[0.0, np.ones(exp.n_frames - 1)])
            outputs[f"paths/{tag}/{scheme}/fitD_fixed_w"] = np.array(
                [fit.D, getattr(fit, "D_se", np.nan)])
        outputs[f"fisher/{tag}/jac"] = fisher.profile_jacobian(model, exp.x, 1.3)
        outputs[f"fisher/{tag}/var_ls"] = np.array(
            [fisher.var_of_fitted_variance(model, exp.x, 1.3, 0.01)])
        outputs[f"fisher/{tag}/var_ml"] = np.array(
            [fisher.var_of_fitted_variance(model, exp.x, 1.3, 0.01, estimator="ml")])
        outputs[f"fisher/{tag}/seq"] = fisher.sequence_fisher_information(model, exp, 0.05)
        outputs[f"fisher/{tag}/crlb_frames"] = fisher.per_frame_crlb(model, exp, 0.05)
        outputs[f"fisher/{tag}/crlb_D"] = np.array([fisher.crlb_D(model, exp, 21.0)])
        outputs[f"fisher/{tag}/spec_tag"] = np.array([wd.spec_tag(spec)])

    joint = BiasLookup.from_calibration(CalibrationGrid.load(NC_SOLID_CALIBRATION))
    cnr = rng.uniform(0.5, 40, 300)
    variance = rng.uniform(float(np.min(joint.variance_grid)),
                           float(np.max(joint.variance_grid)), 300)
    outputs["paths/2d/var_bias"] = joint.var_bias(cnr, variance)
    outputs["paths/2d/corrected"] = corrected_variance("subtract", variance[:12], cnr[:12], joint)
    clean = np.exp(-np.linspace(-5, 5, 101) ** 2 / 2)
    for name in ("WhiteNoise", "ShotNoise"):
        outputs[f"paths/noise/{name}"] = np.asarray(
            getattr(nz, name)().sample(clean, 5.0, np.random.default_rng(3)))
    outputs["paths/anomalous/true_variance"] = wd.AnomalousExperiment(D=0.02, alpha=0.8).true_variance
    probe_pipeline(wd, outputs)
    probe_series(wd, outputs)
    np.savez(out, **outputs)


def probe_pipeline(wd, outputs: dict) -> None:
    """Add the ``pipeline`` group: calibration to D under each noise law and experiment.

    Runs after the paths and fisher groups, with its own seeds, so it cannot change
    their outputs. Per shape it calibrates under the default (white) and the
    shot-noise law, applies each lookup to a Fickian and an anomalous bed under
    every noise law with one NaN frame per realisation, and records what each
    scheme returns, D under the library's own weights, its calibration SE, a
    lookup without ``framevar_grid``, and a save and load round trip.
    """
    from width_debias.noise import ShotNoise, WhiteNoise

    probe_cnr = np.random.default_rng(456).uniform(0.3, 60, 200)
    experiments = {"fick": wd.Experiment(D=0.02),
                   "anomalous": wd.AnomalousExperiment(D=0.02, alpha=0.8)}
    noise_laws = {"default": None, "white": WhiteNoise(), "shot": ShotNoise()}
    with warnings.catch_warnings(), tempfile.TemporaryDirectory() as tmp:
        warnings.simplefilter("ignore")   # range warnings do not change outputs
        for spec in SPECS:
            tag = spec.replace(":", "_")
            model = wd.model_from_spec(spec)
            lookups = {law: wd.calibrate_d_free(PIPELINE_CAL_CNR0, n_runs=20, seed=1,
                                                model=model, noise_model=noise_laws[law])
                       for law in ("default", "shot")}
            for law, lookup in lookups.items():
                _record_lookup(outputs, f"pipeline/{tag}/lookup_{law}", lookup, probe_cnr,
                               Path(tmp) / f"{tag}_{law}.npz")
            for exp_name, exp in experiments.items():
                for law, noise in noise_laws.items():
                    lookup = lookups["shot" if law == "shot" else "default"]
                    ens = wd.run_ensemble(exp, 13.0, n_runs=4, seed=7, model=model,
                                          workers=1, noise_model=noise)
                    row = ens.variance[0].copy()
                    row[PIPELINE_NAN_FRAME] = np.nan   # an unusable frame must propagate
                    key = f"pipeline/{tag}/{exp_name}/{law}"
                    outputs[f"{key}/variance"] = ens.variance
                    outputs[f"{key}/cnr"] = ens.cnr_frame
                    for scheme in ("ols", "inverse_variance", "subtract", "mas"):
                        _record_scheme(outputs, f"{key}/{scheme}", scheme, exp.times, row,
                                       ens.cnr_frame, lookup)
                    if (exp_name, law) == ("fick", "default"):
                        # A lookup saved without framevar_grid weights by rel_variance.
                        _record_scheme(outputs, f"{key}/no_framevar", "subtract", exp.times,
                                       row, ens.cnr_frame,
                                       dataclasses.replace(lookup, framevar_grid=None))


def _record_lookup(outputs, key, lookup, probe_cnr, save_path: Path) -> None:
    """A lookup's grids and readouts, and its readouts after a save and load."""
    from width_debias.bias_lookup import BiasLookup

    for field in ("cnr_grid", "p_grid", "relvar_grid", "varbias_grid",
                  "varbias_se_grid", "framevar_grid"):
        value = getattr(lookup, field, None)
        if value is not None:
            outputs[f"{key}/{field}"] = np.asarray(value)
    outputs[f"{key}/var_bias"] = lookup.var_bias(probe_cnr)
    outputs[f"{key}/var_bias_se"] = lookup.var_bias_se(probe_cnr)
    outputs[f"{key}/frame_variance"] = lookup.frame_variance(probe_cnr)
    outputs[f"{key}/rel_variance"] = lookup.rel_variance(probe_cnr)
    lookup.save(save_path)
    reloaded = BiasLookup.load(save_path)
    outputs[f"{key}/reloaded_var_bias"] = reloaded.var_bias(probe_cnr)
    outputs[f"{key}/reloaded_frame_variance"] = reloaded.frame_variance(probe_cnr)


def _record_scheme(outputs, key, scheme, times, row, cnr, lookup) -> None:
    """One realisation through one scheme: corrected widths, MSD, weights, D, calibration SE."""
    from width_debias.fit import fit_D
    from width_debias.weights import calibration_D_se, corrected_variance, msd_and_weights

    outputs[f"{key}/corrected"] = corrected_variance(scheme, row, cnr, lookup)
    msd, weights = msd_and_weights(scheme, row, cnr, lookup)
    outputs[f"{key}/msd"] = msd
    outputs[f"{key}/weights"] = weights
    fit = fit_D(times, msd, weights)
    outputs[f"{key}/fitD"] = np.array([fit.D, fit.intercept, fit.D_se, float(fit.ok)])
    fixed = fit_D(times, msd, np.r_[0.0, np.ones(len(times) - 1)])
    outputs[f"{key}/fitD_fixed_w"] = np.array([fixed.D, fixed.D_se])
    outputs[f"{key}/calibration_D_se"] = np.asarray(
        calibration_D_se(times, msd, weights, cnr, lookup, variance_row=row))


def probe_series(wd, outputs: dict) -> None:
    """Add the ``series`` group: the series CNR's outputs on each shape (module docstring).

    Records nothing for a tree without ``series_cnr``. The calls use the
    former keyword ``variances`` and the former field names, which every
    release with ``series_cnr`` accepts.
    """
    if not hasattr(wd, "series_cnr"):
        return
    from width_debias import cnr as cnr_module

    own_readings = cnr_module.HAVE_FFT_CNR and _series_fft_cnr_installed()
    exp = wd.Experiment(D=0.02)
    centres = np.full(exp.n_frames, exp.mean)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # deprecation and fit warnings do not change outputs
        for spec in SPECS:
            tag = spec.replace(":", "_")
            model = wd.model_from_spec(spec)
            clean = model.noise_free_series(exp)
            for cnr0 in SERIES_CNR0:
                sigma = exp.amplitude0 / cnr0
                rows = clean + np.random.default_rng(789).normal(0.0, sigma, clean.shape)
                widths = np.array([model.fit_variance(exp.x, row).variance for row in rows])
                key = f"series/{tag}/cnr{cnr0:g}"
                for centre_model in ("line", "median"):
                    _record_series(outputs, f"{key}/given_{centre_model}", wd.series_cnr(
                        rows, exp.x, exp.times, model, variances=widths, centres=centres,
                        noise_level=sigma, centre_model=centre_model))
                if own_readings:
                    _record_series(outputs, f"{key}/own_fit",
                                   wd.series_cnr(rows, exp.x, exp.times, model))
                    _record_series(outputs, f"{key}/own_fit_constant", wd.series_cnr(
                        rows, exp.x, exp.times, wd.ConstantBaselineModel(model)))
                    _record_series(outputs, f"{key}/own_fit_floor",
                                   wd.series_cnr(rows, exp.x, exp.times, model, noise="floor"))


def _series_fft_cnr_installed() -> bool:
    """Whether the installed fft-cnr is recent enough for ``series_cnr``'s own readings."""
    try:
        text = importlib.metadata.version("fft-cnr")
    except importlib.metadata.PackageNotFoundError:
        return False
    match = re.match(r"(\d+)\.(\d+)\.(\d+)", text)
    return match is not None and tuple(map(int, match.groups())) >= SERIES_FFT_CNR_MIN


def _record_series(outputs, key, result) -> None:
    """Every field of one series CNR result that 0.6.0 has, read by its former name."""
    for field in ("cnr", "amplitude", "template_variance", "template_centre", "centre_frames",
                  "frame_noise", "single_frame_cnr", "variance"):
        outputs[f"{key}/{field}"] = np.asarray(getattr(result, field))
    outputs[f"{key}/noise_level"] = np.array([result.noise_level])
    outputs[f"{key}/status"] = np.array(result.status, dtype=str)
    outputs[f"{key}/fit_constant"] = np.array([result.fit_constant])


def extract_src(ref: str, dest: Path) -> Path:
    """``src/`` of ``ref`` unpacked under ``dest`` (git archive, no checkout)."""
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / "src.zip"
    subprocess.run(["git", "-C", str(ROOT), "archive", "-o", str(archive), ref, "src"],
                   check=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(dest)
    return dest / "src"


def compare(a: Path, b: Path) -> bool:
    with np.load(a) as x, np.load(b) as y:
        keys_a, keys_b = set(x.files), set(y.files)
        ok = True
        for group in GROUPS:
            in_a = {k for k in keys_a if k.startswith(group + "/")}
            in_b = {k for k in keys_b if k.startswith(group + "/")}
            if group in OPTIONAL_GROUPS and not in_a:
                # Only the reference may predate the function; a checked tree
                # that records none fails below, as "only on one side".
                print(f"{group}: not compared, the reference tree records none "
                      "(it predates the function)")
                continue
            keys = sorted(in_a & in_b)
            same = [k for k in keys if x[k].dtype == y[k].dtype and x[k].shape == y[k].shape
                    and x[k].tobytes() == y[k].tobytes()]
            print(f"{group}: {len(same)} of {len(keys)} outputs byte-identical")
            for k in sorted(set(keys) - set(same)):
                print(f"  differs: {k}")
            for k in sorted(in_a ^ in_b):
                print(f"  only on one side: {k}")
            ok &= len(same) == len(keys) and in_a == in_b
        prefixes = tuple(group + "/" for group in GROUPS)
        stray = sorted(k for k in keys_a | keys_b if not k.startswith(prefixes))
        for k in stray:
            print(f"  in no group: {k}")
        ok &= not stray
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ref_a", help="reference ref, e.g. v0.4.0")
    parser.add_argument("ref_b", help="ref to check, e.g. HEAD")
    parser.add_argument("--probe", nargs=2, metavar=("SRC", "OUT"), help=argparse.SUPPRESS)
    if "--probe" in sys.argv:
        i = sys.argv.index("--probe")
        probe(sys.argv[i + 1], sys.argv[i + 2])
        return 0
    args = parser.parse_args()
    work = Path(tempfile.mkdtemp(prefix="identity_check_"))
    try:
        outs = []
        for name, ref in (("a", args.ref_a), ("b", args.ref_b)):
            src = extract_src(ref, work / name)
            out = work / f"{name}.npz"
            subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), "--probe",
                            str(src), str(out)], check=True)
            outs.append(out)
        print(f"{args.ref_a} against {args.ref_b}:")
        return 0 if compare(*outs) else 1
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
