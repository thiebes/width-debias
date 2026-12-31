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
                           squared width below zero. At low initial CNR the
                           gate also switches the correction off, so ``mas``
                           then fails in a direction set by the profile shape:
                           high where it leaves the raw inflation in place,
                           low on the flat-topped p = 4. ``subtract`` is the
                           recommended scheme (``docs/DERIVATION.md``,
                           Section 7).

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
    frame's CNR lies outside the CNR grid, a width table's width-equivalent
    CNR (where it reads the calibration curve) does, or, for a width-aware
    lookup, the noise-free width it is read at lies outside the width grid.
    The subtracted bias, the weight, or both are then edge values. Extend the
    calibration's grid; leave such frames out with ``min_cnr`` where the CNR
    is below the grid; or, on the width axis, read the lookup at a smoothed
    ``key_sigma2`` (the "Choice of reading width" in
    :meth:`~width_debias.bias_lookup.BiasLookup.sigma2_bias`). Each message
    names the quantity tested. :func:`msd_and_weights` raises it for the
    frames the slope fit uses and :func:`corrected_sigma2` for every frame it
    corrects; :meth:`~width_debias.bias_lookup.BiasLookup.outside_calibration`
    returns the test of the bias read per frame, for a script to act on.
    """


class UnusableCNRWarning(UserWarning):
    """Frames are left out because their per-frame CNR is not finite or not positive.

    Such a CNR describes no frame the lookup was calibrated on.
    :func:`msd_and_weights` and :func:`corrected_sigma2` treat these frames as
    they treat a NaN CNR, and warn with the number of frames the rule leaves
    out, so a data problem does not pass unseen. The count leaves out a frame
    the rule does not decide: one whose fitted width is NaN, one that ``ols``,
    which reads no lookup, keeps, and one whose CNR alone fails ``min_cnr``
    (a CNR of 0 or below), which the cutoff drops anyway. A NaN CNR, the
    package's mark of an unusable frame, does not warn.

    Under ``subtract`` and ``mas`` every MSD point is measured from frame 0's
    corrected width, so an unusable frame 0 leaves no frame fitted. The
    warning counts it even when ``min_cnr`` would leave frame 0 out, since the
    cutoff alone keeps the origin, and says to drop frame 0 and fit from the
    first usable frame.

    The message gives advice for the kinds of CNR it counts. An infinite CNR
    usually means a zero noise estimate (a constant or saturated region). A
    series CNR (:func:`~width_debias.cnr.series_cnr`) between -1 and 0 is
    usually noise on a frame that has faded, which ``min_cnr`` leaves out
    without this warning; at -1 or below it usually means a feature of the
    sign opposite to the declared contrast.

    The message carries the count, the number of frames, and the frame-0
    clause, so the default filter shows one warning per distinct message and
    call site; ``warnings.simplefilter("always", UnusableCNRWarning)`` shows
    every call.
    """


_SUBTRACTING = ("subtract", "mas")    # the schemes that read the bias


def _unusable_cnr_mask(cnr_frame) -> np.ndarray:
    """True where the per-frame CNR is a number but not a finite positive one.

    A CNR that is not finite or not positive marks a frame the lookup cannot
    describe: a zero noise estimate gives +inf, and a series CNR is negative
    where the feature has the sign opposite to the declared contrast, and can
    be negative on a frame that has faded into the noise. Read as it stands, the
    lookup takes its edge value there, so the frame would enter the slope fit
    with a finite bias and weight: at +inf the largest weight in the grid, at
    or below zero the largest bias. NaN is left out of the mask: it is the
    package's mark of an unusable frame, and it does not warn.
    """
    cnr = np.asarray(cnr_frame, float)
    return ~np.isnan(cnr) & ~(np.isfinite(cnr) & (cnr > 0))


def _usable_cnr(cnr_frame) -> np.ndarray:
    """The per-frame CNR, with NaN wherever :func:`_unusable_cnr_mask` is True.

    As NaN the frame is unusable, as a NaN CNR is: the schemes that read the
    lookup give it a NaN corrected width or weight, and
    :func:`~width_debias.fit.fit_D` drops it.
    """
    cnr = np.asarray(cnr_frame, float)
    return np.where(_unusable_cnr_mask(cnr), np.nan, cnr)


def _warn_unusable_cnr(counted: np.ndarray, cnr_frame, outcome: str,
                       origin: str | None = None) -> None:
    """Warn for the frames in ``counted``, those the unusable-CNR rule leaves out.

    ``cnr_frame``, broadcast to ``counted``, selects the advice: only the kinds
    of CNR among the counted frames get it. ``origin`` is None, or, when frame
    0 is one of them under a scheme that corrects it (every MSD point is
    measured from its corrected width, so no frame is fitted), ``"refit"`` if
    at least two later frames are usable and ``"too few"`` otherwise.
    """
    count = int(np.count_nonzero(counted))
    if not count:
        return
    cnr = np.broadcast_to(np.asarray(cnr_frame, float), np.shape(counted))[counted]
    one = count == 1
    # The count is in the text on purpose (one warning per call, with its count),
    # unlike CalibrationRangeWarning's fixed text, so the default filter shows a
    # warning again whenever the message differs.
    text = (f"{count} of {np.size(counted)} frames {'has' if one else 'have'} a "
            "per-frame CNR that is not finite or not positive, and "
            f"{'is' if one else 'are'} {outcome}")
    if origin is not None:
        text += (f"; {'it is' if one else 'one is'} frame 0, and every MSD point is "
                 "measured from its corrected width, so no frame is fitted")
        text += (": drop frame 0 and fit from the first usable frame" if origin == "refit"
                 else ", and too few other frames have a usable CNR to fit")
    advice = []
    if np.any(np.isposinf(cnr)):
        advice.append("An infinite CNR usually means a zero noise estimate: check the "
                      "noise level.")
    if np.any((cnr > -1.0) & (cnr <= 0.0)):
        advice.append("A series CNR between -1 and 0 is usually noise on a faded frame, "
                      "which a per-frame cutoff (min_cnr) leaves out without this "
                      "warning.")
    if np.any(cnr <= -1.0):
        advice.append("A series CNR of -1 or below usually means a feature of the sign "
                      "opposite to the declared contrast: check series_cnr's contrast "
                      "argument.")
    warn_outside(" ".join([text + "."] + advice), UnusableCNRWarning)


def _nanmax(values: np.ndarray) -> float:
    """``np.nanmax``, but NaN without a warning when every value is NaN.

    A series with no usable frame (a dip passed without ``contrast=-1`` reads a
    negative CNR on every frame) reads NaN everywhere, and the scale this sets
    is then never used.
    """
    values = np.asarray(values, float)
    return np.nanmax(values) if np.any(~np.isnan(values)) else np.nan


def _reads_outside_calibration(scheme: str, sigma2_row: np.ndarray, cnr: np.ndarray,
                               model: BiasLookup, key_sigma2: np.ndarray | None, *,
                               reads_weights: bool = False,
                               weight_width: np.ndarray | None = None
                               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per frame, whether a lookup read of the correction takes an edge value.

    Returns three flags: the CNR axis read at the CNR itself, the CNR axis a
    width table reads at its width-equivalent CNR, and the width axis. The
    bias (``subtract``, ``mas``) is read at the reading width, ``key_sigma2``
    or each frame's own fitted width. With ``reads_weights`` the weights read
    is tested too, at ``weight_width``: the noise-free width
    :func:`msd_and_weights` read the weights at, or None where it read them
    at the CNR alone. A lookup that is not a :class:`BiasLookup` is tested on
    its ``cnr_grid`` alone, if it has one.
    """
    cnr = np.asarray(cnr, float)
    reads_bias = scheme in _SUBTRACTING
    no = np.zeros(cnr.shape, bool)
    if not (reads_bias or reads_weights):
        return no, no, no
    if not isinstance(model, BiasLookup):
        grid = getattr(model, "cnr_grid", None)
        if grid is None:
            return no, no, no
        return (cnr < grid[0]) | (cnr > grid[-1]), no, no
    table = model.is_width_scaled and not model.is_2d     # reads at the equivalent CNR
    at_cnr, at_equivalent, at_width = no, no, no
    if reads_bias:
        reading = sigma2_row if key_sigma2 is None else key_sigma2
        cnr_hit, width_hit = model._outside_calibration_by_axis(
            cnr, np.asarray(reading, float))
        if table:
            at_equivalent = at_equivalent | cnr_hit
        else:
            at_cnr = at_cnr | cnr_hit
        at_width = at_width | width_hit
    if reads_weights:
        cnr_hit, width_hit = model._outside_at(cnr, weight_width)
        if table and weight_width is not None:
            at_equivalent = at_equivalent | cnr_hit
        else:
            at_cnr = at_cnr | cnr_hit
        at_width = at_width | width_hit
    return at_cnr, at_equivalent, at_width


def _warn_outside_calibration(at_cnr: np.ndarray, at_equivalent: np.ndarray,
                              at_width: np.ndarray, model: BiasLookup) -> None:
    """Warn once per quantity read outside the calibrated range."""
    # Each message names only the model's range, so a loop over many
    # realisations warns once per lookup and quantity, not once per call.
    if np.any(at_cnr) or np.any(at_equivalent):
        lo, hi = float(model.cnr_grid[0]), float(model.cnr_grid[-1])
    if np.any(at_cnr):
        warn_outside(f"per-frame CNR outside the calibrated range [{lo:.3g}, {hi:.3g}]; "
                     "the lookup takes its edge value there", CalibrationRangeWarning)
    if np.any(at_equivalent):
        warn_outside(f"width-equivalent CNR, where the width table reads the calibration "
                     f"curve, outside the calibrated range [{lo:.3g}, {hi:.3g}]; the lookup "
                     "takes its edge value there", CalibrationRangeWarning)
    if np.any(at_width):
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
    :func:`msd_and_weights` warns only for the frames the slope fit uses.

    A CNR that is not finite or not positive marks an unusable frame, as a
    NaN CNR does: ``subtract`` and ``mas`` return NaN for it instead of
    reading the lookup at its edge, and warn (:class:`UnusableCNRWarning`).
    """
    cnr = _usable_cnr(cnr_frame)
    corrected = _corrected_sigma2(scheme, sigma2_row, cnr, model, key_sigma2)
    if scheme in _SUBTRACTING:
        usable = np.isfinite(corrected)
        # Broadcast against the corrected widths, so a CNR applied over a row,
        # or over a batch of rows, counts each frame it applies to, and only
        # where the result is NaN.
        unusable = _unusable_cnr_mask(cnr_frame) & ~usable
        _warn_unusable_cnr(unusable, cnr_frame, "given a NaN corrected width")
        hits = _reads_outside_calibration(scheme, sigma2_row, cnr, model, key_sigma2)
        _warn_outside_calibration(*(hit & usable for hit in hits), model)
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
        hi = _nanmax(s2)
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
        data). A CNR that is not finite or not positive marks an unusable
        frame, as a NaN CNR does, with or without ``min_cnr``: a zero noise
        estimate gives +inf, and a series CNR is negative where the feature
        has the sign opposite to the declared contrast
        (:func:`~width_debias.cnr.series_cnr`). Every scheme that reads the
        lookup gives such a frame a NaN MSD point or weight, so
        :func:`~width_debias.fit.fit_D` leaves it out. ``ols`` reads no
        lookup, so it keeps such a frame unless ``min_cnr`` is set; with a
        cutoff every such frame gets weight 0, +inf included. Under
        ``subtract`` and ``mas`` every MSD point is measured from frame 0's
        corrected width, so an unusable frame 0 leaves no frame fitted. A
        call that leaves such frames out warns once
        (:class:`UnusableCNRWarning`). The count leaves out a frame whose CNR
        alone fails ``min_cnr`` (0 or below), since the cutoff drops it
        anyway; it includes +inf and a lost frame-0 origin. A NaN CNR does
        not warn.
    model : calibrated :class:`~width_debias.bias_lookup.BiasLookup`.
    key_sigma2 : optional array, shape (n_frames,)
        A measurement-level width at which to read the lookup, on the scale
        of the fitted mean squared widths, for a width-aware lookup; see Notes.
    min_cnr : optional per-frame cutoff. Frames below it get weight 0, so
        :func:`~width_debias.fit.fit_D` and :func:`calibration_D_se` leave
        them out, ``ols`` included. Off by default; the validations use 1 (1.3 on measured
        data), set near the per-profile floor below which the correction no
        longer holds (README, "On real data").
        This is not the lookup's ``lowest_calibrated_cnr``, the edge of its
        grid, which usually lies well below the cutoff. A scheme that consults
        the lookup warns (:class:`CalibrationRangeWarning`) when a frame the
        slope fit uses is read outside the calibrated range, on the CNR axis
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
    whose points are independent. In simulation that fit reaches the
    Cramer-Rao bound on D from moderate initial CNR on four shapes, and
    ``fit_D``'s covariance SE is then the right one. MSD-point weights,
    ``1 / (Var_i + Var_0)`` with frame 0 at weight 0, treat the points as
    independent and leave the best-measured frame out of the slope: even with
    the exact per-frame Cramer-Rao variances they stay well above the bound.
    ``ols`` keeps unit weights on the MSD points with frame 0 at weight
    0, and a 1-D model saved without a ``framevar_grid`` uses the MSD-point
    weights (it has no per-frame variance to weight by).

    ``key_sigma2`` is a measurement-level stand-in for each frame's fitted
    width, smoothed across the measurement (for example a robust line through
    sigma_hat^2(t)). For a width-aware lookup (2-D, or 1-D with a width table)
    the bias is read at it, and the weights at the noise-free width it implies,
    ``key_sigma2 - sigma2_bias(CNR, key_sigma2)``, the point the bias is read
    at. Without it the bias is read at each frame's own fitted mean squared
    width and the weights do not depend on width (a 2-D lookup uses its
    width-averaged 1-D ``rel_variance``). A weight read at a frame's own noisy
    width would correlate with that frame's error and bias the slope at
    O(1/CNR^2), the order being corrected: on a joint calibration with Gaussian
    fits it left D below the nominal value in every cell, far below it at low
    initial CNR and the smaller D tested; the width-averaged weight stayed much
    closer. A bias read at the frame's own width errs only at O(1/CNR^4).

    Because the weights are the inverses of the calibrated per-frame
    variances, the covariance SE of :func:`~width_debias.fit.fit_D`
    propagates those variances and nothing else; its docstring says what
    that leaves out.

    Every lookup takes its edge value outside its grids, and
    :class:`CalibrationRangeWarning` reports the frames the slope fit uses
    (finite MSD, positive weight) where a read does; an edge value on any
    other frame cannot change D. ``subtract`` and ``mas`` read the bias at
    ``key_sigma2``, or at ``sigma2_row`` without one, which
    :meth:`~width_debias.bias_lookup.BiasLookup.outside_calibration` tests
    per frame; ``inverse_variance`` reads only the weights. The weights are
    read at the CNR alone, which ``outside_calibration(cnr_frame)`` tests,
    unless ``key_sigma2`` is given to a width-aware lookup with per-frame
    variances; they are then read at the noise-free width the key implies.
    """
    sigma2_row = np.asarray(sigma2_row, float)
    cnr = _usable_cnr(cnr_frame)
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
    weight_width = None      # the noise-free width the weights are read at (None: CNR alone)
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
            weight_width = width
        elif per_frame:
            rv = model.frame_variance(cnr, width)
            weight_width = width
        else:
            rv = model.rel_variance(cnr)
        hi = _nanmax(rv)
        tiny = hi * 1e-12 if np.isfinite(hi) and hi > 0 else 1e-12
        w = 1.0 / np.clip(rv, tiny, None)

    w = np.asarray(w, float).copy()
    if not per_frame:
        w[0] = 0.0   # the MSD origin, which these weights cannot place
    kept = np.ones(cnr.shape, bool) if min_cnr is None else cnr >= min_cnr
    w = np.where(kept, w, 0.0)
    # The frames fit_D fits (as its own mask selects them). An edge value
    # anywhere else cannot change D: a frame 0 at weight 0 only shifts every
    # MSD point by one constant, which the fit's free intercept absorbs.
    fitted = np.isfinite(msd) & np.isfinite(w) & (w > 0)
    unusable = _unusable_cnr_mask(cnr_frame)
    width_finite = np.isfinite(sigma2_row)
    # Under a scheme that corrects the points every MSD point is measured from
    # frame 0's corrected width, so an unusable frame 0 leaves no frame fitted.
    origin_lost = scheme in _SUBTRACTING and bool(unusable[0]) and bool(width_finite[0])
    # Count the frames the unusable-CNR rule itself leaves out, not one left out
    # for another reason: a NaN width; ols, which reads no lookup and keeps
    # such a frame without a cutoff (it is then fitted); a CNR that alone fails
    # min_cnr (0 or below; +inf passes it), which the cutoff drops anyway; or
    # a frame 0 that these weights put at weight 0 whatever its CNR. A lost MSD
    # origin is counted in every case.
    counted = unusable & ~fitted & width_finite
    if min_cnr is not None:
        counted &= np.asarray(cnr_frame, float) >= min_cnr
    if not per_frame:
        counted[0] = False
    counted[0] |= origin_lost
    origin = None
    if origin_lost:
        later = np.isfinite(cnr[1:]) & width_finite[1:]
        if min_cnr is not None:
            later &= cnr[1:] >= min_cnr
        origin = "refit" if np.count_nonzero(later) >= 2 else "too few"
    _warn_unusable_cnr(counted, cnr_frame, "left out of the slope fit", origin)
    if scheme != "ols":
        hits = _reads_outside_calibration(scheme, sigma2_row, cnr, model, key_sigma2,
                                          reads_weights=True, weight_width=weight_width)
        _warn_outside_calibration(*(hit & fitted for hit in hits), model)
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
    second order and not included. Independent calibration draws confirm the
    prediction, and the weight term is small against it except at the lowest
    initial CNR. Returns NaN when the model has no SE.
    The two terms together still leave out what
    :func:`~width_debias.fit.fit_D` lists under "What D_se includes and leaves
    out".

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
