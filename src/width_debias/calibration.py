"""Single-frame calibration cells and the 2-D per-frame calibration -- experimental.

The recommended D-free calibration is :func:`width_debias.calibrate_d_free`,
a 1-D lookup that runs the CNR-sweep calibration at ``D = 0``. It
captures the bias at ``sigma^2 = sigma_0^2``, which is the relevant region
for the low-D regime (sigma^2(t) barely changes across the measurement when D
is small); see
``experiments/dfree-calibration/validate_d_zero.py`` for its validation.

:func:`calibrate_cells` supplies the single-frame Monte Carlo cells that
:func:`width_debias.calibrate_fisher` smooths. The 2-D calibration
(:func:`calibrate_cnr_sigma2`) is a more general construction kept
for future work: it generates **single-frame** noisy profiles on a
(CNR, mean squared width) grid, so the lookup is indexed by both the per-frame
CNR and the observed width. The intended use is **heterogeneous transport** where
the per-realisation sigma^2 spread is large enough that the 1-D-at-sigma_0^2
approximation breaks down.

**Status: experimental.** In the low-CNR cells (CNR < 1), the Monte Carlo
noise per cell dominates the per-cell bias estimate and the resulting lookup
is too noisy to use without substantial additional sample budget (n_runs
>~ 5000 per cell, plus post-hoc smoothing). The fixed-point inversion in
:meth:`BiasLookup.sigma2_bias` compensates for the lookup-at-biased-sigma^2
issue but cannot rescue the underlying MC noise.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._deprecation import call_fit_sigma2
from .bias_lookup import _resolve_npz_path
from .models import MODELS, ConstantBaselineModel, GaussianModel
from .montecarlo import _resolve_workers
from .simulate import Experiment


@dataclass
class CalibrationGrid:
    """A 2-D lookup of ``sigma2_bias`` and ``rel_variance`` over (CNR, sigma^2).

    Built by :func:`calibrate_cnr_sigma2`. ``sigma2_bias[i, j]`` is the empirical
    ``E[sigma_hat^2] - sigma^2_nom`` from ``n_runs`` fits at
    ``cnr_grid[i]`` and ``sigma2_grid[j]``. ``rel_variance[i, j]`` is the
    sample variance of those fits -- the per-frame ``Var(sigma_hat^2)``.

    The grids are 1-D and ascending; bilinear interpolation between cells is
    handled by :class:`~width_debias.bias_lookup.BiasLookup`.

    Also carries the calibration's pixel grid (``pixel_x``) so saved
    calibrations can be reloaded without re-deriving the geometry the lookup
    is conditional on. Applications must match this pixel grid (in absolute
    units) for the lookup to apply.
    """

    cnr_grid: np.ndarray         # (n_cnr,), ascending
    sigma2_grid: np.ndarray    # (n_sigma2,), ascending
    sigma2_bias: np.ndarray         # (n_cnr, n_sigma2)
    rel_variance: np.ndarray     # (n_cnr, n_sigma2)
    n_runs: int
    model_name: str
    pixel_x: np.ndarray | None = None    # the calibration's spatial axis
    amplitude: float = 1.0
    noise_model: str = "gaussian"        # "gaussian" (additive) or "poisson"
    background: float = 0.0              # Poisson baseline count floor
    read_noise: float = 0.0             # Gaussian read-noise std (counts)
    gain: float = 1.0                   # photon-transfer slope (shot var/signal)

    def save(self, path: str | os.PathLike) -> None:
        """Save the calibration to a single ``.npz`` archive."""
        np.savez_compressed(
            str(path),
            cnr_grid=self.cnr_grid,
            sigma2_grid=self.sigma2_grid,
            sigma2_bias=self.sigma2_bias,
            rel_variance=self.rel_variance,
            pixel_x=(np.asarray(self.pixel_x, float)
                     if self.pixel_x is not None else np.array([])),
            n_runs=np.array([self.n_runs]),
            model_name=np.array([self.model_name]),
            amplitude=np.array([self.amplitude]),
            noise_model=np.array([self.noise_model]),
            background=np.array([self.background]),
            read_noise=np.array([self.read_noise]),
            gain=np.array([self.gain]),
        )

    @classmethod
    def load(cls, path: str | os.PathLike) -> "CalibrationGrid":
        """Load a calibration previously saved with :meth:`save`."""
        with np.load(_resolve_npz_path(path)) as z:
            px = z["pixel_x"]
            return cls(
                cnr_grid=z["cnr_grid"],
                sigma2_grid=z["sigma2_grid" if "sigma2_grid" in z.files else "variance_grid"],
                sigma2_bias=z["sigma2_bias" if "sigma2_bias" in z.files else "var_bias"],
                rel_variance=z["rel_variance"],
                n_runs=int(z["n_runs"][0]),
                model_name=str(z["model_name"][0]),
                pixel_x=px if px.size > 0 else None,
                amplitude=float(z["amplitude"][0]),
                noise_model=(str(z["noise_model"][0])
                             if "noise_model" in z.files else "gaussian"),
                background=(float(z["background"][0])
                            if "background" in z.files else 0.0),
                read_noise=(float(z["read_noise"][0])
                            if "read_noise" in z.files else 0.0),
                gain=(float(z["gain"][0]) if "gain" in z.files else 1.0),
            )


NOISE_MODELS = ("gaussian", "poisson")


def _check_noise_model(noise_model) -> str:
    """The calibration's noise law, refused unless it is one this module draws."""
    if not isinstance(noise_model, str):
        raise TypeError("noise_model takes 'gaussian' or 'poisson' here; the "
                        "width_debias.noise objects drive run_ensemble, not this "
                        f"calibration (got {noise_model!r})")
    if noise_model not in NOISE_MODELS:
        raise ValueError(f"unknown noise_model {noise_model!r}; expected one of "
                         f"{NOISE_MODELS}")
    return noise_model


def _single_frame_profile(model, pixel_x: np.ndarray, sigma2: float,
                          amplitude: float) -> np.ndarray:
    """A noise-free single-frame profile of nominal mean squared width ``sigma2``.

    The profile is evaluated on the given pixels and centred on the grid's
    midpoint, so a grid that does not start at minus its end (one from 0 to 12,
    say) still holds the whole profile in the middle of the window, where the
    application's fits expect it.
    """
    from .fisher import _profile_stack

    centre = 0.5 * float(pixel_x[0] + pixel_x[-1])
    return _profile_stack(model, pixel_x, np.array([float(sigma2)]),
                          np.array([float(amplitude)]), centre)[0]


def _cell_fits(model, pixel_x: np.ndarray, cnr: float, sigma2: float,
               amplitude: float, n_runs: int, seed, noise_model: str,
               background: float, read_noise: float, gain: float) -> np.ndarray:
    """Fitted mean squared widths at one cell: ``n_runs`` noisy single-frame profiles.

    The noise models are described in :func:`_cell_worker`. Every fit is kept,
    including a failed fit's fallback value, as the application keeps it.
    """
    rng = np.random.default_rng(seed)
    fits = np.empty(n_runs)
    if noise_model == "poisson":
        b = float(background)
        rn = float(read_noise)
        g = float(gain)
        base_noise = np.sqrt(g * b + rn * rn)   # shot(gain*signal) + read noise
        peak = float(cnr) * base_noise          # CNR = peak / baseline noise
        clean = _single_frame_profile(model, pixel_x, sigma2, peak)
        edge = max(3, pixel_x.size // 8)
        for k in range(n_runs):
            noisy = g * rng.poisson((clean + b) / g).astype(float)  # var = g*signal
            if rn > 0:
                noisy += rng.normal(0.0, rn, size=clean.shape)
            base = np.median(np.concatenate([noisy[:edge], noisy[-edge:]]))
            ff = call_fit_sigma2(model, pixel_x, noisy - base)
            fits[k] = ff.sigma2
    else:
        clean = _single_frame_profile(model, pixel_x, sigma2, amplitude)
        noise_sigma = float(amplitude) / float(cnr)
        for r in range(n_runs):
            noise = rng.normal(0.0, noise_sigma, size=clean.shape)
            ff = call_fit_sigma2(model, pixel_x, clean + noise)
            fits[r] = ff.sigma2
    return fits


def _cell_worker(args):
    """Top-level worker (picklable) for a single (CNR, mean squared width) cell.

    The bias is the mean over every finite fit, a failed fit's fallback value
    included, as the application keeps it. Only an explicit
    ``filter_threshold`` drops fits above it from the mean. The rel_variance is
    computed over all finite fits either way.

    Two noise models. ``gaussian`` adds zero-mean white noise of standard
    deviation ``amplitude / cnr`` to a clean profile of peak ``amplitude`` --
    the idealised additive-noise regime (signal-independent), kept for the
    simulation studies.

    ``poisson`` is the realistic detector model following the photon-transfer
    relation ``var = gain * signal + read_noise^2``: per pixel,
    ``gain * Poisson((clean_counts + background) / gain) + Normal(0, read_noise)``
    -- shot noise that rides on the signal (slope ``gain``) plus a constant
    Gaussian read/electronic noise. The two are independent, not a fraction:
    ``gain = 1, read_noise = 0`` is pure photon counting (TCSPC/APD); ``gain > 1``
    is an excess-noise/conversion factor; a large ``read_noise`` is
    read-noise-dominated (camera-like). ``gain`` and ``read_noise`` are detector
    constants (estimate them once from fft-cnr's photon-transfer fit on a bright,
    high-dynamic-range frame). The baseline standard deviation is
    ``sqrt(gain * background + read_noise^2)``, so a requested per-frame ``cnr``
    fixes the peak counts at ``cnr * baseline_noise`` (CNR = peak / baseline
    noise). The baseline is estimated from the outer pixels and subtracted
    before the fit, exactly as the application does, so the bias the lookup
    records matches the data's.
    """
    (i, j, cnr, sigma2, pixel_x, amplitude, n_runs, seed,
     model, filter_threshold, noise_model, background, read_noise, gain) = args
    fits = _cell_fits(model, pixel_x, cnr, sigma2, amplitude, n_runs, seed,
                      noise_model, background, read_noise, gain)
    good = np.isfinite(fits)
    if good.sum() > 1:
        # rel_variance uses all finite fits (broken fits should drive this up).
        rv = float(np.var(fits[good], ddof=1))
        keep = good if filter_threshold is None else good & (fits < filter_threshold)
        if keep.sum() > 1:
            vb = float(fits[keep].mean() - sigma2)
        else:
            vb = float("nan")
    else:
        vb = float("nan")
        rv = float("nan")
    return i, j, vb, rv


def calibrate_cnr_sigma2(model=None, *, pixel_x: np.ndarray | None = None,
                         sigma2_grid: np.ndarray | None = None,
                         sigma_grid: np.ndarray | None = None,
                         cnr_grid: np.ndarray | None = None,
                         amplitude: float = 1.0, n_runs: int = 300,
                         seed: int = 0,
                         n_workers: int | None = None,
                         model_kwargs: dict | None = None,
                         filter_threshold: float | None = None,
                         noise_model: str = "gaussian",
                         background: float = 0.0,
                         read_noise: float = 0.0,
                         gain: float = 1.0,
                         verbose: bool = False) -> CalibrationGrid:
    """Build the joint (CNR, sigma^2) calibration of the fit bias.

    The lookup has two scalar parameter axes -- per-frame CNR and the nominal
    mean squared width sigma^2 -- producing a surface ``bias(CNR, sigma^2)``.
    The "2D" refers to those two parameter axes (not anything spatial or
    temporal); the calibration's Monte Carlo is static, with the data the
    lookup will be applied to remaining 1-D spatial profiles measured over
    time.

    The lookup must be read at a width that stands in for the unknown true
    sigma^2. Reading each frame at its own fitted sigma_hat^2 over-corrects
    when sigma^2 grows several-fold over the measurement; see
    :meth:`BiasLookup.sigma2_bias` ("Choice of reading width") before applying
    this calibration to fast-spreading data.

    Cells can run in parallel (``n_workers``). Each cell's RNG is seeded from
    a :class:`numpy.random.SeedSequence` spawn, so the calibration is the same
    for any worker count and completion order.

    Parameters
    ----------
    model : profile model instance (see :mod:`width_debias.models`).
        Defaults to :class:`~width_debias.models.GaussianModel`. Every cell
        fits with this instance as passed, so its settings (the shape exponent
        of :class:`GeneralizedGaussianModel`, the Voigt ``gamma``,
        ``max_sigma2``) are the ones calibrated. The grid records the model's
        name only.
    pixel_x : the spatial axis on which the fit will run. Must match the
        application's pixel grid for the calibration to apply. Defaults to
        the standard :class:`Experiment` grid.
    sigma2_grid : the nominal sigma^2 values to span. Mutually exclusive with
        ``sigma_grid``. Defaults to ``np.linspace(0.6, 3.5, 12)`` (in units
        consistent with ``pixel_x``).
    sigma_grid : alternative way to specify the mean squared width axis --
        linear-in-sigma spacing, which gives denser sampling at small sigma^2
        (where the bias changes fastest with sigma^2). Internally converted to
        ``sigma2_grid = sigma_grid ** 2``. Pass either this or
        ``sigma2_grid``, not both.
    cnr_grid : the per-frame CNR values to span. Defaults to log-spaced
        ``np.logspace(np.log10(0.15), np.log10(120), 22)``.
    amplitude : the noise-free peak amplitude. Only its ratio to noise (=
        CNR) affects the bias, so the value is conventional; left at 1.0.
    n_runs : Monte-Carlo runs per grid cell.
    seed : root random seed; each cell gets an independent stream.
    n_workers : number of worker processes. ``None`` (the default) reads
        ``WIDTH_DEBIAS_WORKERS`` like :func:`~width_debias.montecarlo.run_ensemble`
        (serial when unset); 0 or less uses every core.
    model_kwargs : when given, the model is rebuilt once from its registered
        name and these kwargs, and the instance's own settings are dropped.
        For a :class:`~width_debias.models.ConstantBaselineModel` the kwargs
        rebuild its base model, which is wrapped again. Kept so scripts
        written for that behaviour reproduce their grids; pass a configured
        instance instead.
    filter_threshold : when given, the mean bias of each cell leaves out fits
        whose sigma_hat^2 exceeds it. The default (``None``) keeps every fit,
        failed fits' fallback values included, because the application keeps
        them: dropping the high fits removes the upper tail that carries the
        bias. To reproduce a grid built with a filter, pass the threshold it
        used (the committed grids used ``5 * sigma2_grid.max()``).
        rel_variance is computed over every finite fit either way.
    noise_model : ``"gaussian"`` (additive white noise of standard deviation
        ``amplitude / cnr``) or ``"poisson"`` (the photon-transfer model of
        :func:`_cell_worker`). Any other value raises. The Poisson CNR here is
        the peak over the baseline noise ``sqrt(gain * background +
        read_noise^2)``; :class:`~width_debias.noise.ShotNoise` defines it as
        the peak over the noise at the peak, so the two CNR definitions are
        not interchangeable.
    verbose : print per-completion progress every tenth of the cells.

    Returns
    -------
    :class:`CalibrationGrid`
        The 2-D ``sigma2_bias`` and ``rel_variance`` lookups plus the
        calibration's geometry (``pixel_x``, ``amplitude``) and metadata.
    """
    if model is None:
        model = GaussianModel()
    if pixel_x is None:
        pixel_x = Experiment().x
    if sigma2_grid is not None and sigma_grid is not None:
        raise ValueError("pass either sigma2_grid or sigma_grid, not both")
    if sigma_grid is not None:
        sigma2_grid = np.asarray(sigma_grid, float) ** 2
    elif sigma2_grid is None:
        sigma2_grid = np.linspace(0.6, 3.5, 12)
    if cnr_grid is None:
        cnr_grid = np.logspace(np.log10(0.15), np.log10(120.0), 22)
    if model_kwargs is not None:
        if isinstance(model, ConstantBaselineModel):
            # The kwargs configure the base fit; the constant wraps the rebuilt base.
            model = ConstantBaselineModel(MODELS[model.base.name](**model_kwargs))
        else:
            model = MODELS[model.name](**model_kwargs)
    noise_model = _check_noise_model(noise_model)

    pixel_x = np.asarray(pixel_x, float)
    cnr_grid = np.asarray(cnr_grid, float)
    sigma2_grid = np.asarray(sigma2_grid, float)

    n_cnr = cnr_grid.size
    n_sigma2 = sigma2_grid.size
    sigma2_bias = np.full((n_cnr, n_sigma2), np.nan)
    rel_var = np.full((n_cnr, n_sigma2), np.nan)

    seed_seq = np.random.SeedSequence(seed)
    child_seeds = seed_seq.spawn(n_cnr * n_sigma2)

    args_list = []
    for i, cnr in enumerate(cnr_grid):
        for j, sigma2 in enumerate(sigma2_grid):
            args_list.append((
                i, j, float(cnr), float(sigma2), pixel_x,
                float(amplitude), int(n_runs), child_seeds[i * n_sigma2 + j],
                model, None if filter_threshold is None else float(filter_threshold),
                noise_model, float(background), float(read_noise), float(gain),
            ))

    total = len(args_list)
    n_workers = _resolve_workers(n_workers, total)
    milestones = max(1, total // 10)
    done = 0
    t0 = time.time()

    if n_workers == 1:
        for args in args_list:
            i, j, vb, rv = _cell_worker(args)
            sigma2_bias[i, j] = vb
            rel_var[i, j] = rv
            done += 1
            if verbose and (done % milestones == 0 or done == total):
                _progress(done, total, t0)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futures = [ex.submit(_cell_worker, args) for args in args_list]
            for fut in as_completed(futures):
                i, j, vb, rv = fut.result()
                sigma2_bias[i, j] = vb
                rel_var[i, j] = rv
                done += 1
                if verbose and (done % milestones == 0 or done == total):
                    _progress(done, total, t0)

    return CalibrationGrid(
        cnr_grid=cnr_grid, sigma2_grid=sigma2_grid,
        sigma2_bias=sigma2_bias, rel_variance=rel_var,
        n_runs=int(n_runs), model_name=model.name,
        pixel_x=pixel_x, amplitude=float(amplitude),
        noise_model=noise_model, background=float(background),
        read_noise=float(read_noise), gain=float(gain),
    )


@dataclass
class CalibrationCells:
    """Single-frame Monte Carlo cells at one nominal width, over per-frame CNR.

    Built by :func:`calibrate_cells`. ``mean_bias[k]`` is the unfiltered
    ``E[sigma_hat^2] - sigma2_cal`` over the finite fits of cell k and
    ``bias_sd[k]`` their standard deviation, so ``bias_sd**2`` is the frame's
    ``Var(sigma_hat^2)``. The cells are the raw material that
    :meth:`~width_debias.bias_lookup.BiasLookup.from_cells` smooths.
    """

    cnr: np.ndarray
    mean_bias: np.ndarray
    bias_sd: np.ndarray
    n_finite: np.ndarray
    n_runs: np.ndarray
    sigma2_cal: float
    pixel_x: np.ndarray
    model_spec: str
    noise_model: str = "gaussian"
    seed: int = 0

    def save(self, path: str | os.PathLike) -> None:
        """Save the cells to a single ``.npz`` archive."""
        np.savez_compressed(
            str(path), cnr=self.cnr, mean_bias=self.mean_bias,
            bias_sd=self.bias_sd, n_finite=self.n_finite, n_runs=self.n_runs,
            sigma2_cal=np.array([self.sigma2_cal]), pixel_x=self.pixel_x,
            model_spec=np.array([self.model_spec]),
            noise_model=np.array([self.noise_model]),
            seed=np.array([self.seed]))

    @classmethod
    def load(cls, path: str | os.PathLike) -> "CalibrationCells":
        """Load cells previously saved with :meth:`save`."""
        with np.load(_resolve_npz_path(path)) as z:
            return cls(cnr=z["cnr"], mean_bias=z["mean_bias"], bias_sd=z["bias_sd"],
                       n_finite=z["n_finite"], n_runs=z["n_runs"],
                       sigma2_cal=float(z["sigma2_cal" if "sigma2_cal" in z.files
                                          else "variance_cal"][0]),
                       pixel_x=z["pixel_x"], model_spec=str(z["model_spec"][0]),
                       noise_model=str(z["noise_model"][0]), seed=int(z["seed"][0]))


class _Described(str):
    """A model description that prints without quotes inside a container's repr."""

    def __repr__(self) -> str:
        return str(self)


def _describe_model(model) -> str:
    """Model class and settings, recorded because the deep-CNR bias depends on them.

    The base model of a :class:`~width_debias.models.ConstantBaselineModel`
    is described the same way, so the string names its settings and carries
    no memory address.
    """
    settings = dict(vars(model))
    if isinstance(model, ConstantBaselineModel):
        settings["base"] = _Described(_describe_model(model.base))
    return f"{type(model).__name__}({settings})"


def _cells_worker(args):
    """Top-level worker (picklable): reduce one cell's fits to its moments."""
    k, model, pixel_x, cnr, sigma2, n_runs, seed = args
    fits = _cell_fits(model, pixel_x, cnr, sigma2, 1.0, n_runs, seed,
                      "gaussian", 0.0, 0.0, 1.0)
    good = fits[np.isfinite(fits)]
    if good.size < 2:
        return k, float("nan"), float("nan"), int(good.size)
    return k, float(good.mean() - sigma2), float(good.std(ddof=1)), int(good.size)


def calibrate_cells(cnr_grid: np.ndarray, *, model=None,
                    pixel_x: np.ndarray | None = None,
                    sigma2_cal: float = 1.0,
                    n_runs: int | np.ndarray = 300, seed: int = 0,
                    workers: int | None = None,
                    verbose: bool = False) -> CalibrationCells:
    """Single-frame Monte Carlo of the bias of sigma_hat^2 over per-frame CNR.

    Each cell fits ``n_runs`` (a scalar, or one count per cell to spend more
    runs where the bias is noisiest) white-noise profiles at the nominal mean
    squared width ``sigma2_cal`` and peak CNR ``cnr_grid[k]``. As in the default of
    :func:`calibrate_cnr_sigma2`, no outlier filter is applied: the mean is the
    raw mean the application's subtraction must match, as in
    :func:`~width_debias.validate.calibrate_d_free`. Cells are seeded from one
    :class:`numpy.random.SeedSequence`, so the result depends only on
    ``(seed, n_runs)``; ``workers`` follows ``WIDTH_DEBIAS_WORKERS`` like
    :func:`~width_debias.montecarlo.run_ensemble`.
    """
    if model is None:
        model = GaussianModel()
    if pixel_x is None:
        pixel_x = Experiment().x
    pixel_x = np.asarray(pixel_x, float)
    cnr_grid = np.asarray(cnr_grid, float)
    runs_per_cell = np.broadcast_to(np.asarray(n_runs, int), cnr_grid.shape).copy()
    child_seeds = np.random.SeedSequence(seed).spawn(cnr_grid.size)
    tasks = [(k, model, pixel_x, float(c), float(sigma2_cal),
              int(runs_per_cell[k]), child_seeds[k])
             for k, c in enumerate(cnr_grid)]

    n_workers = _resolve_workers(workers, len(tasks))
    t0 = time.time()
    if n_workers == 1:
        results = [_cells_worker(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(_cells_worker, tasks))
    if verbose:
        print(f"    [calibrate_cells] {len(tasks)} cells, {int(runs_per_cell.sum())} "
              f"fits in {time.time() - t0:.0f}s ({n_workers} workers)", flush=True)

    _, mean_bias, bias_sd, n_finite = (np.array(column) for column in zip(*results))
    return CalibrationCells(cnr=cnr_grid, mean_bias=mean_bias, bias_sd=bias_sd,
                            n_finite=n_finite, n_runs=runs_per_cell,
                            sigma2_cal=float(sigma2_cal), pixel_x=pixel_x,
                            model_spec=_describe_model(model), seed=int(seed))


def _progress(done: int, total: int, t0: float) -> None:
    """Print one progress line: pct, elapsed, ETA."""
    pct = 100.0 * done / total
    dt = time.time() - t0
    eta = dt * (total - done) / max(done, 1)
    print(f"    [calibrate_cnr_sigma2] {done}/{total} ({pct:3.0f}%)  "
          f"elapsed {dt:6.0f}s  ETA {eta:6.0f}s", flush=True)


# Former names (deprecated); each warns and gives the same result.
from ._deprecation import renamed_kwargs, with_renamed_fields  # noqa: E402

with_renamed_fields(CalibrationGrid, {"variance_grid": "sigma2_grid", "var_bias": "sigma2_bias"})
with_renamed_fields(CalibrationCells, {"variance_cal": "sigma2_cal"})
calibrate_cnr_sigma2 = renamed_kwargs({"variance_grid": "sigma2_grid"})(calibrate_cnr_sigma2)
calibrate_cells = renamed_kwargs({"variance_cal": "sigma2_cal"})(calibrate_cells)
