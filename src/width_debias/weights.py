"""Schemes for the MSD -> D linear fit.

Four schemes are compared:

* ``ols``               -- ordinary least squares; every frame weighted equally.
* ``inverse_variance``  -- the field-standard scheme, w_i = 1 / Var(sigma_hat_i^2).
                           It corrects for the unequal noise across frames but
                           leaves the bias intact.
* ``subtract``          -- the derived scheme and the recommended one. It
                           subtracts the additive bias s^2 of the mean squared
                           width from each frame before forming the MSD, then
                           weights each frame by the inverse of the variance of
                           its fitted mean squared width.
* ``mas``               -- a Plaszczynski-MAS-style variant of ``subtract``.
                           The subtraction is smoothly gated so it vanishes,
                           rather than overshooting, when a frame is noise
                           dominated -- it cannot drive the corrected mean
                           squared width below zero. The gate also switches
                           the correction off below an initial CNR of about 4,
                           where ``mas`` leaves the raw inflation in place.

The fitted mean squared width carries an additive upward bias equal to the
width's estimation variance (``docs/DERIVATION.md`` derives it from the
scatter of the fitted width), and that bias -- not extra scatter -- is what
inflates D. A reweighting of the slope fit cannot remove a mean bias present
in every point; only the per-frame subtraction in ``subtract`` / ``mas`` can.
They differ from ``inverse_variance`` *only* by that subtraction, so the
comparison isolates the effect of the bias correction.

Every scheme takes the *per-frame CNR* as input. In the Monte Carlo validation
the CNR is the nominal value set by the simulation; on real data it is measured from each profile with
the ``fft-cnr`` package (see :mod:`width_debias.cnr`).

The ``model`` (a :class:`~width_debias.bias_lookup.BiasLookup`) can be
a 1-D calibration (recommended: :func:`~width_debias.validate.calibrate_d_free`,
built at D = 0, so it carries no reference to the application's D) or the
experimental joint (CNR, sigma^2) calibration from
:func:`~width_debias.calibration.calibrate_cnr_sigma2`. With the joint
calibration the per-frame raw fitted mean squared width is also passed into
the lookup, so the correction is width-aware.
"""
from __future__ import annotations

import numpy as np

from ._deprecation import renamed_value, warn_outside
from .bias_lookup import BiasLookup

SCHEMES = ("ols", "inverse_variance", "subtract", "mas")


class CalibrationRangeWarning(UserWarning):
    """A frame is read outside the lookup's calibrated range.

    The lookup takes its edge value there instead of extrapolating: the
    frame's CNR lies outside the CNR grid (for a width table, the
    width-equivalent CNR it reads the curve at), or, for a width-aware lookup,
    the noise-free width it is read at lies outside the width grid. The
    subtracted bias, the weight, or both are then edge values. Extend the
    calibration's grid; leave such frames out with ``min_cnr`` where the CNR
    is below the grid; or, on the width axis, read the lookup at a smoothed
    ``key_sigma2`` (the "Choice of reading width" in
    :meth:`~width_debias.bias_lookup.BiasLookup.sigma2_bias`).
    :func:`msd_and_weights` raises it for the frames that enter the fit and
    :func:`corrected_sigma2` for every frame it corrects;
    :meth:`~width_debias.bias_lookup.BiasLookup.outside_calibration` returns
    the test of the bias read per frame, for a script to act on.
    """


_SUBTRACTING = ("subtract", "mas")    # the schemes that read the bias


def _lookup_read_axes(scheme: str, sigma2_row: np.ndarray, cnr: np.ndarray,
                      model: BiasLookup, key_sigma2: np.ndarray | None, *,
                      weights: bool) -> tuple[np.ndarray, np.ndarray]:
    """Per frame, whether a lookup read the scheme makes is an edge value: (CNR axis, width axis).

    The bias (``subtract``, ``mas``) is read at the reading width,
    ``key_sigma2`` or each frame's own fitted width. With ``weights``, so
    for :func:`msd_and_weights`, every scheme but ``ols`` also reads the
    weights: at the noise-free width ``key_sigma2`` implies for a
    width-aware lookup with per-frame variances, and at the CNR alone
    otherwise, as the weights block there does. A lookup that is not a
    :class:`BiasLookup` is tested on its ``cnr_grid`` alone, if it has one.
    """
    cnr = np.asarray(cnr, float)
    reads_bias = scheme in _SUBTRACTING
    reads_weights = weights and scheme != "ols"
    no = np.zeros(cnr.shape, bool)
    if not isinstance(model, BiasLookup):
        grid = getattr(model, "cnr_grid", None)
        if grid is None or not (reads_bias or reads_weights):
            return no, no
        return (cnr < grid[0]) | (cnr > grid[-1]), no
    cnr_out, width_out = no, no
    if reads_bias:
        reading = sigma2_row if key_sigma2 is None else key_sigma2
        c, w = model._outside_calibration_by_axis(cnr, np.asarray(reading, float))
        cnr_out, width_out = cnr_out | c, width_out | w
    if reads_weights:
        width = None
        if (key_sigma2 is not None and model.is_width_aware
                and (model.is_2d or model.framevar_grid is not None)):
            width = model.implied_sigma2(cnr, np.asarray(key_sigma2, float))
        c, w = model._outside_at(cnr, width)
        cnr_out, width_out = cnr_out | c, width_out | w
    return cnr_out, width_out


def _warn_outside_calibration(cnr_out: np.ndarray, width_out: np.ndarray,
                              model: BiasLookup) -> None:
    """Warn once per axis on which a frame is read outside the calibrated range."""
    # Each message names only the model's range, so a loop over many
    # realisations warns once per lookup and axis, not once per call.
    if np.any(cnr_out):
        lo, hi = float(model.cnr_grid[0]), float(model.cnr_grid[-1])
        warn_outside(f"per-frame CNR (for a width table, the width-equivalent CNR) outside "
                     f"the calibrated range [{lo:.3g}, {hi:.3g}]; the lookup takes its edge "
                     "value there", CalibrationRangeWarning)
    if np.any(width_out):
        grid = model._width_grid
        warn_outside(f"noise-free mean squared width outside the calibrated range "
                     f"[{float(grid[0]):.3g}, {float(grid[-1]):.3g}]; the lookup takes its "
                     "edge value there", CalibrationRangeWarning)


def corrected_sigma2(scheme: str, sigma2_row: np.ndarray,
                       cnr_frame: np.ndarray,
                       model: BiasLookup,
                       key_sigma2: np.ndarray | None = None) -> np.ndarray:
    """Apply a scheme's per-frame bias correction to the fitted mean squared widths.

    Returns the corrected per-frame mean squared widths sigma_tilde^2(t). For
    ``ols`` and ``inverse_variance`` this is the input unchanged -- those
    schemes do not correct the points, only the weights. For ``subtract`` it is the
    hard subtraction ``sigma_hat^2 - sigma2_bias(CNR)``; for ``mas`` the smoothly
    gated subtraction (see module docstring).

    The correction itself is applied in one place, which this function and
    :func:`msd_and_weights` share; :func:`width_debias.validate.per_frame_diagnostic`
    calls this function to report the per-frame residual bias. Because the
    slope fit is linear in these corrected mean squared widths and the
    weights are deterministic in CNR, the per-frame residual
    ``E[sigma_tilde^2] - sigma^2_nom`` fully determines the bias in the final
    D (see ``docs/DERIVATION.md``).

    ``key_sigma2`` is the width at which a width-aware model (2-D, or 1-D
    with a width table) reads the bias; by default each frame's own fitted
    mean squared width, refined by the lookup's fixed-point iteration. A model with no
    width dependence ignores it.

    ``subtract`` and ``mas`` warn (:class:`CalibrationRangeWarning`) when a
    frame with a finite corrected width is read outside the calibrated range;
    this function has no cutoff, so every such frame counts.
    :func:`msd_and_weights` warns only for the frames that enter the fit.
    """
    corrected = _corrected_sigma2(scheme, sigma2_row, cnr_frame, model, key_sigma2)
    if scheme in _SUBTRACTING:
        cnr_out, width_out = _lookup_read_axes(scheme, sigma2_row, cnr_frame, model,
                                               key_sigma2, weights=False)
        usable = np.isfinite(corrected)
        _warn_outside_calibration(cnr_out & usable, width_out & usable, model)
    return corrected


def _corrected_sigma2(scheme: str, sigma2_row: np.ndarray, cnr_frame: np.ndarray,
                      model: BiasLookup, key_sigma2: np.ndarray | None = None) -> np.ndarray:
    """:func:`corrected_sigma2` without its range warning, for callers that warn themselves."""
    sigma2_row = np.asarray(sigma2_row, float)
    cnr = np.asarray(cnr_frame, float)
    key = sigma2_row if key_sigma2 is None else np.asarray(key_sigma2, float)
    if scheme in ("ols", "inverse_variance"):
        return sigma2_row
    if scheme == "subtract":
        return sigma2_row - renamed_value(model, "sigma2_bias", "var_bias")(cnr, key)
    if scheme == "mas":
        # Plaszczynski-MAS-style gated subtraction. The gate (1 - exp(-u)),
        # u = sigma_hat^2 / s^2, is ~1 when the frame is well above the noise
        # (full s^2 subtraction, matching subtract) and ~0 when it is
        # noise dominated (no subtraction). corrected = s^2 * (u - 1 + e^-u)
        # is >= 0 for all u >= 0 -- the correction can never overshoot.
        s2 = renamed_value(model, "sigma2_bias", "var_bias")(cnr, key)
        hi = np.nanmax(s2)
        floor = hi * 1e-6 if np.isfinite(hi) and hi > 0 else 1e-12
        s2 = np.clip(s2, floor, None)
        u = np.clip(sigma2_row, 0.0, None) / s2
        return sigma2_row - s2 * (1.0 - np.exp(-u))
    raise ValueError(f"unknown scheme {scheme!r}; expected one of {SCHEMES}")


def msd_and_weights(scheme: str, sigma2_row: np.ndarray,
                    cnr_frame: np.ndarray, model: BiasLookup,
                    key_sigma2: np.ndarray | None = None,
                    min_cnr: float | None = None):
    """Return ``(msd, weights)`` for one realisation's MSD-vs-t fit.

    Parameters
    ----------
    scheme : one of :data:`SCHEMES`.
    sigma2_row : array, shape (n_frames,)
        The fitted mean squared widths sigma_hat^2(t) for a single realisation.
    cnr_frame : array, shape (n_frames,)
        Per-frame CNR (known in Monte Carlo; measured with ``fft-cnr`` on real
        data).
    model : calibrated :class:`~width_debias.bias_lookup.BiasLookup`.
    key_sigma2 : optional array, shape (n_frames,)
        A measurement-level width at which to read the lookup, on the scale
        of the fitted mean squared widths, for a width-aware lookup; see Notes.
    min_cnr : optional per-frame cutoff. Frames below it get weight 0, so
        :func:`~width_debias.fit.fit_D` and :func:`calibration_D_se` leave
        them out. A negative series CNR, which marks a frame whose feature
        has the sign opposite to the declared contrast
        (:func:`~width_debias.cnr.series_cnr`), is below any positive
        cutoff. Off by default; the validations use 1 (1.3 on measured
        data), set near the per-profile floor below which the correction no
        longer holds (README, "On real data").
        This is not the lookup's ``lowest_calibrated_cnr``, the edge of its
        grid, which usually lies well below the cutoff. A scheme that consults
        the lookup warns (:class:`CalibrationRangeWarning`) when a frame that
        enters the fit is read outside the calibrated range, on the CNR axis
        or, for a width-aware lookup, the width axis.

    Notes
    -----
    ``subtract`` subtracts the calibrated additive bias of the mean squared
    width, ``model.sigma2_bias(CNR, sigma_hat^2)``, from each frame before
    differencing. ``mas`` subtracts the same bias through a smooth gate that
    switches the correction off in deep noise (so the corrected mean squared
    width never crosses zero). ``ols`` and ``inverse_variance`` leave the mean
    squared widths uncorrected.

    The weighted schemes weight every frame, t = 0 included, by
    ``1 / Var(sigma_hat_i^2)``. The MSD points all share ``sigma_hat^2(0)``,
    so they are not independent; but a constant shift does not change a
    free-intercept slope, so fitting ``msd = corrected - corrected[0]`` with
    these weights is the same as fitting the corrected widths against time,
    whose points are independent. That fit reaches the Cramer-Rao bound on D
    (0.95 to 1.10 x sqrt(CRLB) from CNR_0 21 on four shapes;
    ``experiments/crlb-precision/efficiency_check.py``), and ``fit_D``'s
    covariance SE is then the right one. MSD-point weights,
    ``1 / (Var_i + Var_0)`` with frame 0 at weight 0, treat the points as
    independent and leave the best-measured frame out of the slope: 1.30 to
    1.43 x sqrt(CRLB). ``ols`` keeps unit weights on the MSD points with frame
    0 at weight 0, and a 1-D model saved without a ``framevar_grid`` uses the
    MSD-point weights (it has no per-frame variance to weight by).

    ``key_sigma2`` is a measurement-level stand-in for each frame's fitted
    width, smoothed across the measurement (for example a robust line through
    sigma_hat^2(t)). For a width-aware lookup (2-D, or 1-D with a width table)
    the bias is read at it, and the weights at the noise-free width it implies,
    ``key_sigma2 - sigma2_bias(CNR, key_sigma2)``, the point the bias is read
    at. Without it the bias is read at each frame's own fitted mean squared
    width and the weights do not depend on width (a 2-D lookup uses its
    width-averaged 1-D ``rel_variance``). A weight read at a frame's own noisy
    width would correlate with that frame's error and bias the slope at
    O(1/CNR^2), the order being corrected: on a joint calibration with
    Gaussian fits it left D/D_nom at 0.39 to 0.96 over CNR_0 8 to 34, against
    0.88 to 1.09 for the width-averaged weight
    (``experiments/dfree-calibration/joint_weights_check.py``). A bias read
    at the frame's own width errs only at O(1/CNR^4).

    Because the weights are the inverses of the calibrated per-frame
    variances, the covariance SE of :func:`~width_debias.fit.fit_D`
    propagates those variances and nothing else; its docstring says what
    that leaves out.

    Every lookup takes its edge value outside its grids, and
    :class:`CalibrationRangeWarning` reports the frames that enter the fit
    (kept, with a finite MSD) where a read does. The bias is read at the
    reading width (``key_sigma2``, or ``sigma2_row`` for ``subtract`` and
    ``mas``), which
    :meth:`~width_debias.bias_lookup.BiasLookup.outside_calibration` tests
    per frame. The weights are read at the CNR alone, which
    ``outside_calibration(cnr_frame)`` tests, unless ``key_sigma2`` is given
    to a width-aware lookup; they are then read at the noise-free width it
    implies, the point the bias read settles on. ``inverse_variance`` reads
    only the weights.
    """
    sigma2_row = np.asarray(sigma2_row, float)
    cnr = np.asarray(cnr_frame, float)
    if sigma2_row.ndim != 1 or cnr.shape != sigma2_row.shape:
        # A 2-D batch would be differenced against its first row, not each
        # realisation's own t = 0 frame.
        raise ValueError("msd_and_weights takes one realisation: sigma2_row and "
                         f"cnr_frame of shape (n_frames,), got {sigma2_row.shape} "
                         f"and {cnr.shape}")
    if key_sigma2 is not None and np.shape(key_sigma2) != sigma2_row.shape:
        raise ValueError("key_sigma2 must match sigma2_row, shape "
                         f"{sigma2_row.shape}; got {np.shape(key_sigma2)}")

    # --- bias correction ------------------------------------------------
    corrected = _corrected_sigma2(scheme, sigma2_row, cnr, model, key_sigma2)
    msd = corrected - corrected[0]

    # --- weights --------------------------------------------------------
    # 1 / Var(sigma_hat_i^2), looked up at this measurement's own frame CNR:
    # the 2-D calibration's rel_variance or the 1-D frame_variance, at the
    # noise-free width key_sigma2 implies, when a width-aware lookup is given
    # one. A 1-D model
    # without a frame_variance grid falls back to rel_variance, the MSD-point
    # variance measured inside each calibration ensemble (jagged in CNR; see
    # BiasLookup.frame_variance), with frame 0 at weight 0.
    if scheme == "ols":
        w = np.ones_like(cnr)
        per_frame = False
    else:
        width = None
        if key_sigma2 is not None and model.is_width_aware:
            width = renamed_value(model, "implied_sigma2", "implied_true_variance")(cnr, key_sigma2)
        per_frame = model.is_2d or model.framevar_grid is not None
        if model.is_2d:
            rv = model.rel_variance(cnr, width)
        elif per_frame:
            rv = model.frame_variance(cnr, width)
        else:
            rv = model.rel_variance(cnr)
        hi = np.nanmax(rv)
        tiny = hi * 1e-12 if np.isfinite(hi) and hi > 0 else 1e-12
        w = 1.0 / np.clip(rv, tiny, None)

    w = np.asarray(w, float).copy()
    if not per_frame:
        w[0] = 0.0   # the MSD origin, which these weights cannot place
    kept = np.ones(cnr.shape, bool) if min_cnr is None else cnr >= min_cnr
    w = np.where(kept, w, 0.0)
    if scheme != "ols":
        # The frames that enter the fit: kept by the cutoff and with a finite
        # MSD. Frame 0 counts even at weight 0, as every MSD point uses it.
        entering = kept & np.isfinite(msd)
        cnr_out, width_out = _lookup_read_axes(scheme, sigma2_row, cnr, model,
                                               key_sigma2, weights=True)
        _warn_outside_calibration(cnr_out & entering, width_out & entering, model)
    return msd, w


def calibration_D_se(times: np.ndarray, msd: np.ndarray, weights: np.ndarray,
                     cnr_frame: np.ndarray, model: BiasLookup,
                     sigma2_row: np.ndarray | None = None,
                     key_sigma2: np.ndarray | None = None) -> float:
    """SE of a corrected D from the calibration's own Monte Carlo error.

    :func:`~width_debias.fit.fit_D` is a weighted straight-line fit, so its
    slope is a fixed linear combination of the MSD points, ``b = sum c_i m_i``
    with ``c_i = w_i (S_w t_i - S_wt) / (S_w S_wtt - S_wt^2)``. A calibration
    error ``e_i`` in frame i's subtracted bias moves ``m_i`` by
    ``-(e_i - e_0)``. Since ``sum c_i = 0`` over the fitted frames, the common
    ``e_0`` shift cancels (the intercept absorbs it), and frame 0's own error
    enters through ``c_0`` when frame 0 is fitted. With independent
    calibration cells, summing over the fitted frames,

        Var_cal(D) = (1/4) sum_i c_i^2 s_i^2,   s_i = model.sigma2_bias_se(CNR_i).

    Pass the same ``times``, ``msd``, and ``weights`` given to ``fit_D`` so the
    frame set matches, and ``sigma2_row`` (the raw fitted mean squared widths)
    when the model is a joint (CNR, sigma^2) calibration. Combine with the
    fit's own SE as ``sqrt(D_se**2 + calibration_D_se**2)``. The calibration error is
    shared by every measurement made with the lookup, so for a mean of N
    measurements combine the calibration SE once, in the same way, with the
    statistical SE of the mean, not divided by sqrt(N); the mean of the
    per-measurement values is an upper bound on it. The propagation is exact
    for ``subtract``; for ``mas`` it ignores the gate's dependence on the bias
    and is approximate. The weights' own dependence on the calibration is
    second order and not included. Sixteen independent calibrations on a
    48-point CNR_0 grid confirm the prediction: observed / predicted variance
    of the cell mean 0.89 over the 16 draws
    (``experiments/dfree-calibration/slope_fit_check.txt``); the weight term is
    at most 0.04 of it from CNR_0 5 up and 0.22 of it at CNR_0 3
    (``calibration_se_check.txt``). Returns NaN when the model has no SE.
    The two terms together still leave out what
    :func:`~width_debias.fit.fit_D` lists under "What D_se includes".

    A smoothed model (:meth:`~width_debias.bias_lookup.BiasLookup.from_cells`)
    correlates the biases of neighbouring frames, so the sum uses the full
    covariance, ``Var_cal(D) = (1/4) c^T M M^T c`` with M from
    :meth:`~width_debias.bias_lookup.BiasLookup.sigma2_bias_factor`.
    ``key_sigma2`` is the reading width passed to ``msd_and_weights``, if any.
    A width-aware lookup (2-D, or 1-D with a width table) needs
    ``sigma2_row`` or ``key_sigma2``, and raises when neither is given.
    """
    t = np.asarray(times, float)
    m = np.asarray(msd, float)
    w = np.asarray(weights, float)
    cnr = np.asarray(cnr_frame, float)
    if sigma2_row is None and key_sigma2 is None and model.is_width_aware:
        # The correction read this lookup at each frame's width; without it the
        # SE would come from the width-averaged grid and understate the error.
        raise ValueError("a width-aware lookup needs sigma2_row (or the "
                         "key_sigma2 given to msd_and_weights)")
    good = np.isfinite(t) & np.isfinite(m) & np.isfinite(w) & (w > 0)
    if good.sum() < 2:
        return np.nan
    tg, wg = t[good], w[good]
    sw, swt, swtt = wg.sum(), (wg * tg).sum(), (wg * tg * tg).sum()
    denom = sw * swtt - swt ** 2
    if denom == 0:
        return np.nan
    c = wg * (sw * tg - swt) / denom
    key = sigma2_row if key_sigma2 is None else key_sigma2
    key = None if key is None else np.asarray(key, float)[good]
    if model.sigma2_bias_cov_factor is not None:
        # Smoothed lookups are correlated: Var_cal(D) = (1/4) c^T M M^T c.
        rows = renamed_value(model, "sigma2_bias_factor", "var_bias_factor")(cnr[good], key)
        return float(np.linalg.norm(c @ rows) / 2.0)
    s = np.asarray(renamed_value(model, "sigma2_bias_se", "var_bias_se")(cnr[good], key), float)
    if not np.all(np.isfinite(s)):
        return np.nan
    return float(np.sqrt(np.sum(c ** 2 * s ** 2)) / 2.0)


# Former names (deprecated); each warns and gives the same result.
from ._deprecation import renamed_function, renamed_kwargs  # noqa: E402

_FORMER_KWARGS = {"variance_row": "sigma2_row", "key_variance": "key_sigma2"}
corrected_sigma2 = renamed_kwargs(_FORMER_KWARGS)(corrected_sigma2)
msd_and_weights = renamed_kwargs(_FORMER_KWARGS)(msd_and_weights)
calibration_D_se = renamed_kwargs(_FORMER_KWARGS)(calibration_D_se)
corrected_variance = renamed_function(corrected_sigma2, "corrected_variance")
