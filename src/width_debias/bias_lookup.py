"""Per-frame statistics of the fitted widths, and the bias lookup indexed by per-frame CNR.

For each frame, the Monte Carlo ensemble gives the sampling distribution of the
fitted MSD increment.  Three quantities summarise that distribution:

* ``trunc_fraction`` -- the fraction of realisations with MSD <= 0, the share
  of fitted increments the noise puts at or below zero.
* ``rel_variance``   -- the variance of the MSD point, the input the *standard*
  inverse-variance scheme already uses.
* ``skew``           -- the sample skewness of the MSD point, which a
  symmetric-error model of the slope fit ignores.

All three are monotone in per-frame CNR.  :class:`BiasLookup` packages
them against CNR so a weighting scheme can look them up from a per-frame CNR
alone (measured, on real data, with the ``fft-cnr`` package).

The class supports **two calibration modes** with the same API:

* **1-D** (recommended when built at D = 0): built from :func:`frame_stats`
  via :meth:`BiasLookup.from_stats`. Looks up ``sigma2_bias`` and the
  per-frame Var(sigma_hat^2) from CNR alone.
  :func:`~width_debias.validate.calibrate_d_free` builds it at D = 0, so the
  lookup carries no reference to the application's D;
  :func:`~width_debias.validate.calibrate` builds it at a given D (legacy,
  D-aware) -- see ``docs/DERIVATION.md``.
* **2-D, joint (CNR, sigma^2)** (experimental): built from a
  :class:`~width_debias.calibration.CalibrationGrid` via
  :meth:`BiasLookup.from_calibration`. Looks up ``sigma2_bias`` and
  per-frame ``rel_variance`` from (CNR, sigma^2) jointly. Its low-CNR
  cells need far more Monte Carlo runs than the 1-D path, and keying each frame
  on its own fitted width over-corrects when the width grows several-fold
  (see :meth:`sigma2_bias`); see :mod:`width_debias.calibration`.

The selection between the two is automatic: pass a ``sigma2`` argument to
:meth:`sigma2_bias` or :meth:`rel_variance` to trigger the 2-D lookup when the
2-D table is present; otherwise the 1-D fallback runs. The two read
``sigma2`` on different scales. :meth:`sigma2_bias` (and :meth:`sigma2_bias_se`,
:meth:`sigma2_bias_factor`) take an observed fitted mean squared width, or
another width on that scale at which to read the lookup, and find the noise-free
width it implies by a fixed-point iteration;
:meth:`rel_variance` and :meth:`frame_variance` take a noise-free width, which
:meth:`implied_sigma2` computes from an observed one.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np

from ._deprecation import nominal_sigma2_of, renamed_value
from .montecarlo import Ensemble

# Version of the archive layout :meth:`BiasLookup.save` writes. Version 1 is the
# first versioned layout (archives without the key predate it); version 2 names
# the fields of the mean squared width with sigma2 (``sigma2_bias_grid`` for
# ``varbias_grid`` and the others in _FORMER_LOOKUP_FIELDS).
LOOKUP_FORMAT_VERSION = 2

# Field names an archive may hold from an earlier release, and their current
# names: cnr_floor before 0.4.1, and the variance names before the rename to
# the mean squared width (sigma2), in archives of format 1.
_FORMER_LOOKUP_FIELDS = {
    "varbias_grid": "sigma2_bias_grid", "variance_grid": "sigma2_grid",
    "varbias_2d": "sigma2_bias_2d", "varbias_se_grid": "sigma2_bias_se_grid",
    "varbias_se_2d": "sigma2_bias_se_2d",
    "varbias_cov_factor": "sigma2_bias_cov_factor",
    "width_variance_grid": "width_sigma2_grid",
    "calibration_variance": "calibration_sigma2",
}
_RENAMED_FIELDS = {"cnr_floor": "lowest_calibrated_cnr", **_FORMER_LOOKUP_FIELDS}


def _resolve_npz_path(path) -> Path:
    """The file ``np.savez`` wrote for ``path``: it appends ``.npz`` when missing."""
    given = Path(os.fspath(path))
    if given.is_file() or given.suffix == ".npz":
        return given
    return given.with_name(given.name + ".npz")


@dataclass
class FrameStats:
    """Per-frame summary of the MSD sampling distribution."""

    cnr: np.ndarray              # per-frame CNR
    trunc_fraction: np.ndarray   # P(MSD <= 0) per frame
    at_wall_fraction: np.ndarray # fraction of fits pinned at the width wall
    rel_variance: np.ndarray     # Var(MSD) per frame
    skew: np.ndarray             # sample skewness of MSD per frame
    mean_msd: np.ndarray         # mean fitted MSD per frame
    nominal_msd: np.ndarray      # nominal MSD per frame
    sigma2_bias: np.ndarray         # E[sigma_hat^2] - sigma^2_nom per frame
    #                              (the additive bias of the mean squared width;
    #                              see DERIVATION.md)
    sigma2_bias_se: np.ndarray | None = None  # Monte Carlo SE of sigma2_bias per frame
    frame_variance: np.ndarray | None = None  # Var(sigma_hat^2) per frame


def _skew(a: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    if a.size < 3:
        return np.nan
    d = a - a.mean()
    s2 = (d ** 2).mean()
    if s2 == 0:
        return 0.0
    return float((d ** 3).mean() / s2 ** 1.5)


def frame_stats(ens: Ensemble) -> FrameStats:
    """Reduce a Monte Carlo ensemble to per-frame distribution statistics."""
    n_frames = ens.exp.n_frames
    trunc = np.full(n_frames, np.nan)
    rel_var = np.full(n_frames, np.nan)
    skew = np.full(n_frames, np.nan)
    mean_msd = np.full(n_frames, np.nan)
    sigma2_bias = np.full(n_frames, np.nan)
    sigma2_bias_se = np.full(n_frames, np.nan)
    frame_var = np.full(n_frames, np.nan)
    nominal_sigma2 = nominal_sigma2_of(ens.exp)

    for f in range(n_frames):
        col = ens.msd[:, f]
        col = col[np.isfinite(col)]
        if col.size:
            trunc[f] = float(np.mean(col <= 0.0))
            rel_var[f] = float(np.var(col, ddof=1)) if col.size > 1 else np.nan
            skew[f] = _skew(col)
            mean_msd[f] = float(np.mean(col))
        # Additive bias of the mean squared width, E[sigma_hat^2] - sigma^2_nom
        # (DERIVATION.md s.2).
        vcol = ens.sigma2[:, f]
        vcol = vcol[np.isfinite(vcol)]
        if vcol.size:
            sigma2_bias[f] = float(np.mean(vcol)) - float(nominal_sigma2[f])
        if vcol.size > 1:
            # The lookup's own Monte Carlo error; propagated into D by
            # weights.calibration_D_se.
            sigma2_bias_se[f] = float(np.std(vcol, ddof=1) / np.sqrt(vcol.size))
            # Var(sigma_hat^2) of this frame alone, a function of its own
            # CNR. rel_variance above also carries this ensemble's t = 0 frame,
            # which belongs to the calibration's CNR_0, not the application's.
            frame_var[f] = float(np.var(vcol, ddof=1))

    at_wall_frac = np.nanmean(ens.at_wall.astype(float), axis=0)
    return FrameStats(cnr=ens.cnr_frame, trunc_fraction=trunc,
                      at_wall_fraction=at_wall_frac, rel_variance=rel_var,
                      skew=skew, mean_msd=mean_msd,
                      nominal_msd=renamed_value(ens.exp, "nominal_msd", "true_msd"),
                      sigma2_bias=sigma2_bias, sigma2_bias_se=sigma2_bias_se,
                      frame_variance=frame_var)


def _bilinear(x_grid: np.ndarray, y_grid: np.ndarray, table: np.ndarray,
              x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear interpolation of ``table[i, j]`` defined on ``x_grid`` x ``y_grid``.

    ``x_grid`` and ``y_grid`` are 1-D ascending; ``table`` has shape
    ``(x_grid.size, y_grid.size)``. Queries outside the grid are clipped to the
    boundary value (i.e. nearest-edge extrapolation in each axis).
    """
    x_arr = np.atleast_1d(np.asarray(x, float))
    y_arr = np.atleast_1d(np.asarray(y, float))

    xc = np.clip(x_arr, x_grid[0], x_grid[-1])
    yc = np.clip(y_arr, y_grid[0], y_grid[-1])

    i = np.clip(np.searchsorted(x_grid, xc) - 1, 0, x_grid.size - 2)
    j = np.clip(np.searchsorted(y_grid, yc) - 1, 0, y_grid.size - 2)

    x_lo = x_grid[i]; x_hi = x_grid[i + 1]
    y_lo = y_grid[j]; y_hi = y_grid[j + 1]
    fx = (xc - x_lo) / np.maximum(x_hi - x_lo, 1e-30)
    fy = (yc - y_lo) / np.maximum(y_hi - y_lo, 1e-30)

    v00 = table[i, j]
    v01 = table[i, j + 1]
    v10 = table[i + 1, j]
    v11 = table[i + 1, j + 1]
    out = (v00 * (1 - fx) * (1 - fy)
           + v10 * fx * (1 - fy)
           + v01 * (1 - fx) * fy
           + v11 * fx * fy)
    # Return scalar if scalar inputs were passed.
    if np.ndim(x) == 0 and np.ndim(y) == 0:
        return float(out[0])
    return out


def _interp_se(x, xp: np.ndarray, sp: np.ndarray) -> np.ndarray:
    """SE of ``np.interp(x, xp, fp)`` when each ``fp[k]`` has independent SE ``sp[k]``.

    The interpolant is ``(1 - f) fp[k] + f fp[k+1]``, so its SE is
    ``sqrt((1 - f)^2 sp[k]^2 + f^2 sp[k+1]^2)``; outside the grid it is the
    edge point's SE, matching np.interp's edge clamping.
    """
    xa = np.clip(np.atleast_1d(np.asarray(x, float)), xp[0], xp[-1])
    k = np.clip(np.searchsorted(xp, xa) - 1, 0, xp.size - 2)
    f = (xa - xp[k]) / np.maximum(xp[k + 1] - xp[k], 1e-30)
    out = np.sqrt((1 - f) ** 2 * sp[k] ** 2 + f ** 2 * sp[k + 1] ** 2)
    return float(out[0]) if np.ndim(x) == 0 else out


def _interp_matrix(x: np.ndarray, xp: np.ndarray) -> np.ndarray:
    """Weights W with ``W @ fp == np.interp(x, xp, fp)``, edges clamped as np.interp does."""
    xa = np.clip(np.atleast_1d(np.asarray(x, float)), xp[0], xp[-1])
    k = np.clip(np.searchsorted(xp, xa) - 1, 0, xp.size - 2)
    f = (xa - xp[k]) / np.maximum(xp[k + 1] - xp[k], 1e-30)
    weights = np.zeros((xa.size, xp.size))
    rows = np.arange(xa.size)
    weights[rows, k] = 1.0 - f
    weights[rows, k + 1] = f
    return weights


def _fixed_point_read(sigma2_obs: np.ndarray, bias_at, sigma2_lo: float,
                      sigma2_hi: float, n_iter: int) -> tuple[np.ndarray, np.ndarray]:
    """Bias read at the implied noise-free mean squared width, v = v_obs - b(v), and where.

    The lookup is calibrated against the nominal mean squared width but only the
    biased observed one is known, so a few fixed-point steps refine the width
    at which the lookup is read. The iterate is clipped to the calibrated
    range each step (no extrapolation). Returns the bias and the width of the
    last read before clipping, which says whether the bias is an edge value
    on the width axis.
    """
    sigma2_free = sigma2_obs.copy()
    read = sigma2_free
    for _ in range(int(n_iter)):
        read = sigma2_free
        bias = bias_at(np.clip(read, sigma2_lo, sigma2_hi))
        sigma2_free = sigma2_obs - bias
    return sigma2_obs - sigma2_free, read


def _bilinear_se(x_grid: np.ndarray, y_grid: np.ndarray, se_table: np.ndarray,
                 x, y) -> np.ndarray:
    """SE of :func:`_bilinear` when each table cell has an independent SE."""
    xc = np.clip(np.atleast_1d(np.asarray(x, float)), x_grid[0], x_grid[-1])
    yc = np.clip(np.atleast_1d(np.asarray(y, float)), y_grid[0], y_grid[-1])
    i = np.clip(np.searchsorted(x_grid, xc) - 1, 0, x_grid.size - 2)
    j = np.clip(np.searchsorted(y_grid, yc) - 1, 0, y_grid.size - 2)
    fx = (xc - x_grid[i]) / np.maximum(x_grid[i + 1] - x_grid[i], 1e-30)
    fy = (yc - y_grid[j]) / np.maximum(y_grid[j + 1] - y_grid[j], 1e-30)
    var = (((1 - fx) * (1 - fy)) ** 2 * se_table[i, j] ** 2
           + (fx * (1 - fy)) ** 2 * se_table[i + 1, j] ** 2
           + ((1 - fx) * fy) ** 2 * se_table[i, j + 1] ** 2
           + (fx * fy) ** 2 * se_table[i + 1, j + 1] ** 2)
    out = np.sqrt(var)
    return float(out[0]) if (np.ndim(x) == 0 and np.ndim(y) == 0) else out


@dataclass
class BiasLookup:
    """Per-frame CNR (+ optional mean squared width) -> (p, rel_variance, sigma2_bias).

    Two calibration modes share one API; see module docstring.

    Attributes
    ----------
    cnr_grid, p_grid, relvar_grid, sigma2_bias_grid : the 1-D lookup arrays
        (always present; the 2-D path also fills them with the ``sigma2_grid``
        mean of each row so 1-D queries still work).
    sigma2_grid, sigma2_bias_2d, relvar_2d : the 2-D lookups (``None`` for a
        1-D calibration).
    sigma2_bias_se_grid, sigma2_bias_se_2d : Monte Carlo SE of each sigma2_bias point
        (``None`` for a model built or saved without it). They give the
        calibration's own error, which :func:`~width_debias.weights.calibration_D_se`
        propagates into D.
    framevar_grid : per-frame ``Var(sigma_hat^2)`` on ``cnr_grid`` (1-D
        models from :meth:`from_stats`; ``None`` for models built or saved
        without it, which weight by the ``relvar_grid`` MSD-point variance).
        See :meth:`frame_variance`.
    sigma2_bias_cov_factor : (n_grid, p) factor F of the covariance F F^T of the
        smoothed ``sigma2_bias_grid`` (models from :meth:`from_cells`). Smoothed
        values are correlated, so the calibration SE of D needs the full
        covariance, not per-point SEs.
    width_sigma2_grid, width_scale_grid, calibration_sigma2 : the
        leading-order bias at a noise-free mean squared width over its value at
        ``calibration_sigma2`` and equal CNR (:meth:`from_cells` with a width
        table). When present, a mean squared width passed to :meth:`sigma2_bias`
        rescales the lookup to that width; see :meth:`_width_lookup_point`.
    lowest_calibrated_cnr : the lowest CNR the calibration covers, for
        provenance. It does not mark where the correction stops holding; drop
        those frames with the per-frame cutoff, ``min_cnr``, of
        :func:`~width_debias.weights.msd_and_weights`. Every lookup takes the
        edge value outside ``cnr_grid`` (and outside a width grid), and
        :meth:`outside_calibration` says, per frame, where it does.
    pixel_x, model_spec : the calibration's pixel grid and profile model, for
        provenance; an application must match both. :meth:`from_cells` and
        :func:`~width_debias.validate.calibrate_d_free` record these and
        ``lowest_calibrated_cnr``; other constructors leave them ``None``, and
        the match is then the caller's to keep. Nothing checks them
        automatically.
    format_version : the archive layout a loaded model was saved with
        (``None`` for a model built in memory or saved before versioning).
    """

    cnr_grid: np.ndarray
    p_grid: np.ndarray
    relvar_grid: np.ndarray
    sigma2_bias_grid: np.ndarray
    # Optional 2-D extensions, set by from_calibration().
    sigma2_grid: np.ndarray | None = None
    sigma2_bias_2d: np.ndarray | None = None
    relvar_2d: np.ndarray | None = None
    sigma2_bias_se_grid: np.ndarray | None = None
    sigma2_bias_se_2d: np.ndarray | None = None
    framevar_grid: np.ndarray | None = None
    # Optional Fisher-anchored extensions, set by from_cells().
    sigma2_bias_cov_factor: np.ndarray | None = None
    width_sigma2_grid: np.ndarray | None = None
    width_scale_grid: np.ndarray | None = None
    calibration_sigma2: float | None = None
    lowest_calibrated_cnr: float | None = None
    pixel_x: np.ndarray | None = None
    model_spec: str | None = None
    format_version: int | None = None

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------
    @classmethod
    def from_stats(cls, stats_list: list[FrameStats]) -> "BiasLookup":
        """1-D calibration from a CNR sweep of full experiments (``calibrate_d_free``'s path)."""
        cnr = np.concatenate([s.cnr for s in stats_list])
        p = np.concatenate([s.trunc_fraction for s in stats_list])
        rv = np.concatenate([s.rel_variance for s in stats_list])
        vb = np.concatenate([s.sigma2_bias for s in stats_list])
        good = (np.isfinite(cnr) & np.isfinite(p) & np.isfinite(rv)
                & np.isfinite(vb) & (cnr > 0))
        order = np.argsort(cnr[good])
        se = fv = None
        if all(s.sigma2_bias_se is not None for s in stats_list):
            se = np.concatenate([s.sigma2_bias_se for s in stats_list])[good][order]
        if all(s.frame_variance is not None for s in stats_list):
            fv = np.concatenate([s.frame_variance for s in stats_list])[good][order]
        return cls(cnr_grid=cnr[good][order],
                   p_grid=p[good][order],
                   relvar_grid=rv[good][order],
                   sigma2_bias_grid=vb[good][order],
                   sigma2_bias_se_grid=se,
                   framevar_grid=fv)

    @classmethod
    def from_calibration(cls, calib) -> "BiasLookup":
        """2-D, D-free calibration from a :class:`CalibrationGrid`.

        Stores the 2-D lookup directly; also computes a 1-D marginal (mean
        over the ``sigma2_grid``) so 1-D queries still work as a fallback.
        ``p_grid`` is set to zeros: the truncation-fraction quantity is a
        relic of the 1-D mode and is unused by ``subtract`` / ``mas``.
        """
        cnr = np.asarray(calib.cnr_grid, float)
        sigma2_axis = np.asarray(calib.sigma2_grid, float)
        bias_2d = np.asarray(calib.sigma2_bias, float)
        rv2 = np.asarray(calib.rel_variance, float)
        # 1-D marginals: mean over the sigma2 grid, for calls without a sigma2.
        bias_1d = np.nanmean(bias_2d, axis=1)
        rv_1d = np.nanmean(rv2, axis=1)
        p_1d = np.zeros_like(cnr)
        # Per-cell SE of the mean bias from the cell's sample variance. A grid
        # built with a filter threshold drops the fits above it from the bias
        # mean, and this unfiltered spread then makes the SE slightly
        # conservative.
        se2 = np.sqrt(rv2 / max(int(calib.n_runs), 1))
        n_sigma2 = np.sum(np.isfinite(se2), axis=1)
        se_1d = np.sqrt(np.nansum(se2 ** 2, axis=1)) / np.maximum(n_sigma2, 1)
        order = np.argsort(cnr)
        return cls(
            cnr_grid=cnr[order],
            p_grid=p_1d[order],
            relvar_grid=rv_1d[order],
            sigma2_bias_grid=bias_1d[order],
            sigma2_grid=sigma2_axis,
            sigma2_bias_2d=bias_2d[order, :],
            relvar_2d=rv2[order, :],
            sigma2_bias_se_grid=se_1d[order],
            sigma2_bias_se_2d=se2[order, :],
        )

    @classmethod
    def from_cells(cls, cells, terms, *, knee_cnr: float = 6.0,
                   asymptote: float | None = 1.0, n_grid: int = 256,
                   cnr_max: float = 1e3) -> "BiasLookup":
        """Fisher-anchored, smoothed 1-D calibration from single-frame cells.

        ``cells`` is a :class:`~width_debias.calibration.CalibrationCells`;
        ``terms`` the :class:`~width_debias.fisher.LeadingOrderTerms` of the
        same model and pixel grid. The bias is written sigma2_bias = L(CNR)
        rho(CNR): L = ``terms.bias_coef`` / CNR^2 is the leading-order bias (the
        width's Fisher variance), and rho, the ratio of the Monte Carlo bias to
        L, is smoothed over every cell with a P-spline that equals
        ``asymptote`` above ``knee_cnr``.

        The asymptote is fixed (1 by default) because the Monte Carlo cannot
        pin it: at high CNR the mean bias is only about 0.06/CNR of one fit's
        spread, so an affordable budget leaves the high-CNR ratio uncertain by
        more than its own size. 1 is the exact leading order for scale families
        (Gaussian, generalized-Gaussian); the second-order bias of the Voigt fit
        is 0.91 of the Fisher variance, a difference the free spline absorbs
        below the knee and that is below 2e-4 sigma_0^2 above it.
        ``asymptote=None`` fits it instead. Pooling replaces one cell's Monte
        Carlo error with the error of a curve fitted to all cells; that error is
        correlated along the grid, so its covariance factor is stored for
        :func:`~width_debias.weights.calibration_D_se`. Lookups below the lowest
        cell clamp to it (``lowest_calibrated_cnr``); nothing is extrapolated.
        """
        from .smoothing import pspline_fit

        if cells.noise_model != "gaussian":
            raise NotImplementedError("the Fisher leading term is implemented for "
                                      "white noise only")
        good = (np.isfinite(cells.mean_bias) & np.isfinite(cells.bias_sd)
                & (cells.n_finite > 1))
        cnr = cells.cnr[good]
        u = np.log(cnr)
        n_fits = cells.n_finite[good]
        knee = float(np.log(knee_cnr))
        leading = terms.bias_coef / cnr ** 2

        fit_asymptote = asymptote is None
        offset = 0.0 if fit_asymptote else float(asymptote)

        # A cell mean's SE is its RMS spread over sqrt(n). Deep-CNR spreads are
        # heavy-tailed, so one cell's sample spread is too noisy to weight by:
        # smooth the sample variance relative to its Fisher value. A smooth of
        # its log (the pilot) estimates a geometric mean, which sits below the
        # arithmetic one where the tail is heavy (near CNR 1 it understated the
        # variance of the cell means a few-fold); it only sets the weights
        # and a floor for the smooth of the variance itself.
        framevar_ratio = cells.bias_sd[good] ** 2 / (terms.framevar_coef / cnr ** 2)
        pilot = np.exp(pspline_fit(u, np.log(framevar_ratio), np.ones_like(u)).evaluate(u))
        spread = pspline_fit(u, framevar_ratio, pilot * np.sqrt(2.0 / (n_fits - 1)))
        cell_var = np.maximum(spread.evaluate(u), pilot) * terms.framevar_coef / cnr ** 2
        ratio_se = np.sqrt(cell_var / n_fits) / leading
        ratio_fit = pspline_fit(u, cells.mean_bias[good] / leading - offset,
                                ratio_se, knee=knee, intercept=fit_asymptote)
        # The weights need Var(sigma_hat^2) only to leading accuracy: smooth its
        # log ratio to the Fisher value (which the fit attains at high CNR, so
        # the log asymptote is 0), with the normal-theory SE of a log sample
        # variance.
        framevar_fit = pspline_fit(u, np.log(framevar_ratio),
                                   np.sqrt(2.0 / (n_fits - 1)), knee=knee,
                                   intercept=fit_asymptote)

        grid = np.geomspace(cnr.min(), cnr_max, n_grid)
        grid_u = np.log(grid)
        grid_leading = terms.bias_coef / grid ** 2
        design = ratio_fit.design(grid_u)
        eigval, eigvec = np.linalg.eigh(ratio_fit.coef_cov)
        factor = grid_leading[:, None] * (design @ (eigvec * np.sqrt(np.clip(eigval, 0.0, None))))
        framevar = terms.framevar_coef / grid ** 2 * np.exp(framevar_fit.evaluate(grid_u))
        return cls(cnr_grid=grid, p_grid=np.zeros_like(grid),
                   relvar_grid=framevar,
                   sigma2_bias_grid=grid_leading * (offset + design @ ratio_fit.coef),
                   sigma2_bias_se_grid=np.linalg.norm(factor, axis=1),
                   framevar_grid=framevar,
                   sigma2_bias_cov_factor=factor,
                   width_sigma2_grid=terms.sigma2_grid,
                   width_scale_grid=terms.bias_scale,
                   calibration_sigma2=terms.sigma2_cal,
                   lowest_calibrated_cnr=float(cnr.min()),
                   pixel_x=cells.pixel_x,
                   model_spec=cells.model_spec)

    # ------------------------------------------------------------------
    # Lookups
    # ------------------------------------------------------------------
    @property
    def is_2d(self) -> bool:
        return self.sigma2_grid is not None and self.sigma2_bias_2d is not None

    @property
    def is_width_scaled(self) -> bool:
        return (self.width_scale_grid is not None
                and self.width_sigma2_grid is not None
                and self.calibration_sigma2 is not None)

    @property
    def is_width_aware(self) -> bool:
        """Whether a width argument changes the lookup (2-D, or 1-D with a width table)."""
        return self.is_2d or self.is_width_scaled

    def implied_sigma2(self, cnr, sigma2, n_iter: int = 4) -> np.ndarray:
        """The noise-free width that an observed sigma_hat^2 (or a reading width) implies.

        ``sigma2 - sigma2_bias(cnr, sigma2)``, the point the fixed-point
        iteration of :meth:`sigma2_bias` reads the bias at. The weights
        (:meth:`rel_variance`, :meth:`frame_variance`) and the calibration SE
        are read at the same point, so they take it from here.
        """
        sigma2 = np.asarray(sigma2, float)
        return sigma2 - self.sigma2_bias(cnr, sigma2, n_iter)

    def outside_calibration(self, cnr, sigma2=None, n_iter: int = 4) -> np.ndarray:
        """Where :meth:`sigma2_bias` reads the lookup at an edge value: True per frame.

        Every lookup takes its edge value outside its grids; nothing is
        extrapolated. ``cnr`` and ``sigma2`` are the arguments the bias is read
        with: the per-frame CNR, and the reading width (``key_sigma2``, or each
        frame's own fitted mean squared width). A frame is True when the read
        lies outside the CNR grid or, for a width-aware lookup, outside the
        width grid. A joint lookup reads the CNR axis at the CNR itself; a
        width table reads it at the width-equivalent CNR, so a CNR just
        outside the grid can be read inside it and one just inside can be
        read outside it. The width axis is read at the noise-free width the
        fixed-point iteration settles on, not at ``sigma2`` itself, so a
        fitted width inside the grid can still be read outside it. A lookup
        without a width axis, such as one from
        :func:`~width_debias.validate.calibrate_d_free`, ignores ``sigma2``.
        The test is of this class's read; a subclass that overrides
        :meth:`sigma2_bias` reads where its override does.

        A frame with a NaN CNR is False, and so is one with a NaN width on a
        width-aware lookup: its bias is NaN, so the frame is unusable, not out
        of range.

        :class:`~width_debias.weights.CalibrationRangeWarning` covers every
        read the correction makes, for the frames the slope fit uses, and
        :func:`~width_debias.weights.msd_and_weights` also reads the weights.
        For a lookup without a width axis both are read at the CNR, so for a
        finite positive CNR this array is exactly the warning's test. The
        correction reads no lookup at a CNR that is not finite or not
        positive: it leaves such a frame out
        (:class:`~width_debias.weights.UnusableCNRWarning`), although this
        array flags an infinite CNR, or one at or below zero, as read at the
        grid's edge. For a width-aware lookup the
        weights are read at the CNR alone unless ``key_sigma2`` is given and
        the lookup has per-frame variances; ``outside_calibration(cnr)``
        tests that read.
        """
        cnr_out, width_out = self._outside_calibration_by_axis(cnr, sigma2, n_iter)
        return np.asarray(cnr_out | width_out)

    def _outside_calibration_by_axis(self, cnr, sigma2=None,
                                     n_iter: int = 4) -> tuple[np.ndarray, np.ndarray]:
        """:meth:`outside_calibration` by axis: (CNR axis, width axis) of the bias read."""
        if sigma2 is None or not self.is_width_aware:
            return self._outside_at(cnr, None)
        lo, hi = float(self._width_grid[0]), float(self._width_grid[-1])
        _, read = _fixed_point_read(np.asarray(sigma2, float), self._bias_at_width(cnr),
                                    lo, hi, n_iter)
        return self._outside_at(cnr, read)

    def _outside_at(self, cnr, sigma2_free) -> tuple[np.ndarray, np.ndarray]:
        """(CNR axis, width axis) outside flags of one read at a noise-free width.

        ``sigma2_free`` None, or a lookup without a width axis, reads the CNR
        alone. A NaN CNR or width reads False on both axes, as its value is NaN.
        """
        cnr = np.asarray(cnr, float)
        lo, hi = float(self.cnr_grid[0]), float(self.cnr_grid[-1])
        if sigma2_free is None or not self.is_width_aware:
            cnr_out = (cnr < lo) | (cnr > hi)          # NaN compares False
            return cnr_out, np.zeros_like(cnr_out)
        sigma2_free = np.asarray(sigma2_free, float)
        width_out = (sigma2_free < self._width_grid[0]) | (sigma2_free > self._width_grid[-1])
        if self.is_2d:
            cnr_out = (cnr < lo) | (cnr > hi)
        else:
            # A width table reads the 1-D curve at the width-equivalent CNR.
            _, cnr_eq = self._width_lookup_point(cnr, sigma2_free)
            cnr_out = (cnr_eq < lo) | (cnr_eq > hi)
        usable = ~np.isnan(sigma2_free) & ~np.isnan(cnr)
        return cnr_out & usable, width_out & usable

    def p(self, cnr) -> np.ndarray:
        """Interpolated truncation fraction at the given per-frame CNR."""
        return np.interp(cnr, self.cnr_grid, self.p_grid,
                         left=self.p_grid[0], right=self.p_grid[-1])

    def sigma2_bias(self, cnr, sigma2=None, n_iter: int = 4):
        """Interpolated additive bias of the mean squared width.

        ``E[sigma_hat^2] - sigma^2_nom``. To leading order it is the width's
        estimation variance Var(sigma_hat) (``docs/DERIVATION.md``,
        :mod:`width_debias.fisher`); subtracting it per frame removes the bias
        the MSD slope would otherwise inherit.

        With a 2-D calibration **and** a ``sigma2`` argument (the observed
        raw fitted mean squared width), looks up the bias at
        (CNR, noise-free sigma^2) jointly; otherwise falls back to the 1-D lookup on
        CNR alone.

        **Subtlety: the lookup is calibrated against the nominal mean squared
        width, but the application only knows the biased observed one.**
        Querying directly at the observed value evaluates the bias at the wrong
        point, which distorts the per-frame correction (especially badly at low
        CNR, where the bias is largest). The fix is a short fixed-point
        iteration: starting from the observed mean squared width, subtract the
        lookup at the current estimate to refine an estimate of the noise-free mean
        squared width, and re-query. Three or four iterations suffice; the bias
        used for the correction is the lookup at the converged estimate.

        **Choice of reading width.** ``sigma2`` is the width at which the
        lookup is read, standing in for the unknown noise-free sigma^2, and any
        array can be passed. Reading each frame at its own sigma_hat^2 (the
        usual call) over-corrects when sigma^2 grows several-fold over the
        measurement: at low CNR a frame whose fit scatters high reads the
        lookup near the grid edge, and the mean is over-subtracted. On
        simulated diffusion maps whose width grows many-fold over the fitted
        frames, this left D low on two of three maps, where a measurement-level
        reading width (a robust line through the measurement's own sigma_hat^2)
        matched reading at the nominal width closely from moderate initial CNR;
        at the lowest initial CNR no reading width determined D. That reading
        width assumes a form for sigma^2(t), so it is not the default here.

        With a width table (:meth:`from_cells`) and a ``sigma2``, the 1-D
        lookup is rescaled to that width (:meth:`_width_lookup_point`), with
        the same fixed-point iteration. Because the leading bias scales as
        sigma, not sigma^2, an error in the reading width moves it about half
        as much as in the 2-D lookup. A model with neither ignores ``sigma2``.
        """
        if sigma2 is None or not self.is_width_aware:
            return np.interp(cnr, self.cnr_grid, self.sigma2_bias_grid,
                             left=self.sigma2_bias_grid[0],
                             right=self.sigma2_bias_grid[-1])
        return _fixed_point_read(np.asarray(sigma2, float), self._bias_at_width(cnr),
                                 float(self._width_grid[0]), float(self._width_grid[-1]),
                                 n_iter)[0]

    @property
    def _width_grid(self) -> np.ndarray:
        """The width axis of a width-aware lookup: the joint grid's, or the width table's."""
        return self.sigma2_grid if self.is_2d else self.width_sigma2_grid

    def _bias_at_width(self, cnr):
        """The bias at a given noise-free width, for a width-aware lookup."""
        if self.is_2d:
            def bias_at(sigma2):
                return _bilinear(self.cnr_grid, self.sigma2_grid,
                                 self.sigma2_bias_2d, cnr, sigma2)
        else:
            def bias_at(sigma2):
                scale, cnr_eq = self._width_lookup_point(cnr, sigma2)
                return scale * np.interp(cnr_eq, self.cnr_grid, self.sigma2_bias_grid)
        return bias_at

    def _width_lookup_point(self, cnr, sigma2):
        """Scale q and equivalent CNR at which the calibration curve is read.

        The leading bias at noise-free mean squared width v is r(v) A_cal / CNR^2,
        with r the width table. Reading the calibrated curve at
        c_eq = CNR sqrt(q / r), q = v / v_cal, and multiplying by q reproduces
        that exactly, and puts the higher-order residual at the CNR of equal
        relative width precision, Var(sigma_hat) / sigma^2, which is what it
        depends on in the continuum limit. ``sigma2`` is clipped to the table.
        """
        sigma2 = np.clip(np.asarray(sigma2, float), self.width_sigma2_grid[0],
                           self.width_sigma2_grid[-1])
        ratio = np.interp(sigma2, self.width_sigma2_grid, self.width_scale_grid)
        scale = sigma2 / self.calibration_sigma2
        return scale, np.asarray(cnr, float) * np.sqrt(scale / ratio)

    def sigma2_bias_factor(self, cnr, sigma2=None, n_iter: int = 4) -> np.ndarray:
        """Rows M with Cov(looked-up sigma2_bias) = M M^T (needs ``sigma2_bias_cov_factor``).

        The interpolation weights of the lookup applied to the grid's
        covariance factor, rescaled by the width table when one is used.
        """
        cnr_arr = np.atleast_1d(np.asarray(cnr, float))
        if sigma2 is None or not self.is_width_scaled:
            return _interp_matrix(cnr_arr, self.cnr_grid) @ self.sigma2_bias_cov_factor
        sigma2_free = self.implied_sigma2(
            cnr_arr, np.atleast_1d(np.asarray(sigma2, float)), n_iter)
        scale, cnr_eq = self._width_lookup_point(cnr_arr, sigma2_free)
        return scale[:, None] * (_interp_matrix(cnr_eq, self.cnr_grid)
                                 @ self.sigma2_bias_cov_factor)

    def sigma2_bias_cov(self, cnr, sigma2=None, n_iter: int = 4) -> np.ndarray:
        """Covariance of the looked-up biases at several frames.

        Smoothed calibrations correlate neighbouring lookups; a raw per-cell
        lookup does not, so without a covariance factor this is diagonal.
        """
        if self.sigma2_bias_cov_factor is None:
            return np.diag(np.atleast_1d(self.sigma2_bias_se(cnr, sigma2, n_iter)) ** 2)
        rows = self.sigma2_bias_factor(cnr, sigma2, n_iter)
        return rows @ rows.T

    def sigma2_bias_se(self, cnr, sigma2=None, n_iter: int = 4):
        """Monte Carlo SE of the looked-up :meth:`sigma2_bias`.

        The calibration is a finite Monte Carlo, so every subtracted bias
        carries an error the measurement's own SE does not see. Every
        measurement made with one lookup shares that error, so it does not
        average down: for the mean of as many measurements as the calibration
        has runs, it can be as large as the statistical error of the mean. The
        SE is propagated through the same interpolation weights as the lookup
        (independent cells assumed; for the D-free 1-D grid each point is its
        own ensemble frame, the frames of one ensemble are uncorrelated, and
        the per-point SE matches the spread over independent calibrations).
        With a 2-D model and a ``sigma2``, it is evaluated at the same
        fixed-point estimate of the noise-free sigma^2 that
        :meth:`sigma2_bias` uses.
        A smoothed model (:meth:`from_cells`) takes the SE from its covariance
        factor, which also covers the correlation between grid neighbours.
        Returns NaN when the model carries no SE (a model built or saved
        without it).
        """
        cnr_arr = np.asarray(cnr, float)
        if self.sigma2_bias_cov_factor is not None:
            se = np.linalg.norm(self.sigma2_bias_factor(cnr_arr, sigma2, n_iter), axis=1)
            return float(se[0]) if np.ndim(cnr_arr) == 0 else se
        if sigma2 is None or not self.is_2d:
            if self.sigma2_bias_se_grid is None:
                return np.full(np.shape(cnr_arr), np.nan) if np.ndim(cnr_arr) else np.nan
            return _interp_se(cnr_arr, self.cnr_grid, self.sigma2_bias_se_grid)
        if self.sigma2_bias_se_2d is None:
            return np.full(np.shape(cnr_arr), np.nan) if np.ndim(cnr_arr) else np.nan
        sigma2_free = np.clip(self.implied_sigma2(cnr_arr, sigma2, n_iter),
                              float(self.sigma2_grid[0]),
                              float(self.sigma2_grid[-1]))
        return _bilinear_se(self.cnr_grid, self.sigma2_grid,
                            self.sigma2_bias_se_2d, cnr_arr, sigma2_free)

    def frame_variance(self, cnr, sigma2=None):
        """Interpolated per-frame ``Var(sigma_hat^2)`` at the given CNR (1-D).

        With a width table and an explicit ``sigma2`` (a noise-free width), the
        lookup is rescaled to that width (Var(sigma_hat^2) = 4 v Var(sigma_hat)
        to leading order, so the same table serves).
        :func:`~width_debias.weights.msd_and_weights` passes the noise-free width a
        measurement-level reading width implies, never a frame's own fitted
        mean squared width: a weight that depends on its own point's noise
        biases the slope at the order being corrected.

        The slope weights are ``1 / Var(sigma_hat_i^2)`` at the application's
        own frame CNR, frame 0 included (see
        :func:`~width_debias.weights.msd_and_weights`). The 1-D
        ``relvar_grid`` holds a different quantity, the MSD-point variance
        ``Var(sigma_hat_i^2) + Var(sigma_hat_0^2)`` measured inside each
        calibration ensemble, whose t = 0 frame sits at the calibration's
        CNR_0. Neighbouring grid points come from different ensembles, so that
        lookup is jagged, and each ensemble's own t = 0 point reads exactly 0:
        a frame whose CNR lay next to a calibration CNR_0 drew many times its
        proper weight. Returns ``None`` when the model carries no such grid.
        """
        if self.framevar_grid is None:
            return None
        if sigma2 is None or not self.is_width_scaled:
            return np.interp(cnr, self.cnr_grid, self.framevar_grid,
                             left=self.framevar_grid[0], right=self.framevar_grid[-1])
        scale, cnr_eq = self._width_lookup_point(cnr, sigma2)
        return scale ** 2 * np.interp(cnr_eq, self.cnr_grid, self.framevar_grid)

    def rel_variance(self, cnr, sigma2=None):
        """Interpolated variance of the point made from fitted mean squared widths.

        With a 1-D calibration from :meth:`from_stats` this is the MSD-point
        variance ``Var(sigma_hat^2(t) - sigma_hat^2(0))`` empirically measured
        per CNR; from :meth:`from_cells` it is the per-frame ``Var(sigma_hat^2)``
        (a copy of ``framevar_grid``). With a 2-D calibration and a
        ``sigma2`` (a noise-free width) it is the per-frame ``Var(sigma_hat^2)`` at
        that width; without one, its average over the ``sigma2_grid``.
        :func:`~width_debias.weights.msd_and_weights` weights by it, read at the
        noise-free width a reading width implies, or averaged, never at a frame's
        own fitted mean squared width.
        """
        if sigma2 is None or not self.is_2d:
            return np.interp(cnr, self.cnr_grid, self.relvar_grid,
                             left=self.relvar_grid[0],
                             right=self.relvar_grid[-1])
        return _bilinear(self.cnr_grid, self.sigma2_grid, self.relvar_2d,
                         cnr, sigma2)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path) -> None:
        """Save every field that is set to one ``.npz`` archive.

        Unset fields are omitted rather than written empty: an empty
        ``sigma2_grid`` would read back as a 2-D model, and scripts that pass
        an archive's keys straight to the constructor keep working. Like
        ``np.savez``, a path without the ``.npz`` suffix gets one; :meth:`load`
        accepts the path as given here.
        """
        arrays = {f.name: np.asarray(getattr(self, f.name)) for f in fields(self)
                  if getattr(self, f.name) is not None}
        arrays["format_version"] = np.asarray(LOOKUP_FORMAT_VERSION)
        np.savez_compressed(str(path), **arrays)

    @classmethod
    def load(cls, path) -> "BiasLookup":
        """Load a model saved with :meth:`save` (or any archive of its fields).

        A 1-D lookup saved without ``framevar_grid`` loads with a warning:
        :func:`~width_debias.weights.msd_and_weights` then uses the MSD-point
        weights, with frame 0 at weight 0.
        """
        known = {f.name for f in fields(cls)}
        values = {}
        with np.load(_resolve_npz_path(path)) as archive:
            for key in archive.files:
                name = _RENAMED_FIELDS.get(key, key)
                if name in known:
                    values[name] = (archive[key].item() if archive[key].ndim == 0
                                    else archive[key])
        version = values.get("format_version")
        if version is not None and int(version) > LOOKUP_FORMAT_VERSION:
            raise ValueError(f"{path} has archive format {version}; this version of "
                             f"width-debias reads up to {LOOKUP_FORMAT_VERSION}")
        model = cls(**values)
        if not model.is_2d and model.framevar_grid is None:
            warnings.warn(f"{path} has no framevar_grid, so msd_and_weights uses the "
                          "MSD-point weights (frame 0 at weight 0) for this lookup",
                          stacklevel=2)
        return model


# Former names (deprecated); each warns and gives the same result.
from ._deprecation import (bridge_former_names, renamed_kwargs,  # noqa: E402
                           renamed_method, with_renamed_fields)

with_renamed_fields(FrameStats, {"var_bias": "sigma2_bias", "var_bias_se": "sigma2_bias_se",
                                 "true_msd": "nominal_msd"})
with_renamed_fields(BiasLookup, _FORMER_LOOKUP_FIELDS)
for _old, _new in (("var_bias", "sigma2_bias"), ("var_bias_se", "sigma2_bias_se"),
                   ("var_bias_cov", "sigma2_bias_cov"), ("var_bias_factor", "sigma2_bias_factor"),
                   ("implied_true_variance", "implied_sigma2")):
    setattr(BiasLookup, _old, renamed_method(_old, _new, {"variance": "sigma2"}))
del _old, _new
BiasLookup.frame_variance = renamed_kwargs({"variance": "sigma2"})(BiasLookup.frame_variance)
BiasLookup.rel_variance = renamed_kwargs({"variance": "sigma2"})(BiasLookup.rel_variance)
bridge_former_names(BiasLookup, {"var_bias": "sigma2_bias", "var_bias_se": "sigma2_bias_se",
                                 "var_bias_cov": "sigma2_bias_cov",
                                 "var_bias_factor": "sigma2_bias_factor",
                                 "implied_true_variance": "implied_sigma2"},
                    kwargs={"variance": "sigma2"})
