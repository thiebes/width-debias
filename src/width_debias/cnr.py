"""Per-frame CNR estimation -- the input the whole correction rests on.

The per-frame CNR sets three things in the correction: the subtracted bias
``sigma2_bias(CNR)``, the slope weight, and the per-frame cutoff (min_cnr) below
which a frame is left out. In a Monte Carlo it is the simulation's own value,
the nominal CNR (see ``Ensemble.cnr_frame`` from
:func:`width_debias.montecarlo.run_ensemble`). In a measurement it must be
estimated from the profiles, with no repeated frames and no separate background
region. This module offers two estimates; both use the ``fft-cnr`` package,
which separates slowly varying signal from rapid noise in the spatial frequency
domain, and both degrade gracefully when it is not installed, so the
simulation-only path has no hard dependency on it.

Single-frame CNR (:func:`per_frame_cnr`)
    Each frame's CNR from that frame alone, with ``fft-cnr``'s
    generalized-Gaussian amplitude fit. Its error is correlated with the error
    of the frame's own fitted width, and a failed or refused fit falls back to
    the peak path, which reads well above zero on pure noise and can pass a
    per-frame cutoff of 1. Near the cutoff it scatters more widely than the
    series CNR, and far below it it reads well above the nominal value.
    Subtracting the bias at it is therefore reliable only where every fitted
    frame stays well above the cutoff; how far above depends on the profile
    shape and the diffusion length.
    Estimate it on a window of about +/-4 sigma_0 around the spot: background
    and fringe structure in a full line cut corrupt the spectral estimate at
    low signal. The window must still hold the widest frame whose single-frame
    CNR is used: in a forthcoming study the generalized-Gaussian path
    read close to the nominal CNR only when the record held several standard
    deviations of that frame's own width on each side, and on narrower records
    it read low or fell back to the peak path more often; fft-cnr's default
    peak path needed a wider record still. The series CNR does not need this:
    it read close to the nominal CNR on frames that the record held to only a
    few of their own standard deviations.

Series CNR (:func:`series_cnr`)
    The series estimate of the per-frame CNR: one value per frame, like the
    single-frame CNR; "series" names where its template and noise level come
    from, not a single CNR for the whole series. From the frame itself it
    takes only its amplitude, fitted on a fixed-shape template; from the
    other frames of the delay series it takes the template's width and
    centre, and from the whole series one pooled noise level that divides the
    amplitude. The amplitude on a template fixed in advance is uncorrelated
    with the width error to first order under white noise, so, to that order
    and under that noise, the estimate does not carry the width error into the
    bias it sets. It needs a series whose width changes smoothly with delay.
    It is signed: the template has a positive peak, as for a feature of
    positive contrast, and a frame whose fitted amplitude is negative reads a
    negative CNR, which the correction leaves out as an unusable frame; a
    feature of negative contrast is inverted first (``contrast=-1``). The
    single-frame CNR is a magnitude and cannot fail a frame on its sign.

Which to use. Choose by the lowest per-frame CNR in the fit: the nominal
per-frame CNR of the last fitted frame, which the experimenter computes from
the initial CNR and the decay at that delay (and the spreading, where the peak
falls as the profile spreads). The single-frame CNR of that frame is the
practical substitute, but it was not the quantity tested. When it is about 8
or more (the boundary in that study), calibrated weights at
the single-frame CNR are enough. When the series reaches lower per-frame CNRs,
use calibrated weights and the subtraction at the series CNR. Do not subtract
at the single-frame CNR, and do not weight by the inverse of each frame's own
fit variance (1 / SE^2) with either estimate. This guidance comes from that
study, in its geometry, at its sampling, and under white noise.

The evidence, from that study (Gaussian, Voigt and generalized-Gaussian
profiles, a range of D and initial CNR, the full series and series truncated
at earlier delays, white noise, the peak falling by the decay alone and
also as the profile spreads). Calibrated weighting at the single-frame CNR read
below the correction at the series CNR, by a margin that was small when the
last fitted frame's per-frame CNR was high and grew steadily as that CNR fell.
The series correction agreed closely with the correction at the nominal CNR
for every shape and D. Subtracting at the single-frame CNR did not improve on
calibrated weighting at it. Weights from each frame's own fit variance read
far below the nominal D on every shape, and still read low where the last
fitted frame's per-frame CNR was high.

Limits of the series CNR, from the same study:

- The initial CNR it needs depends on the diffusion length: it is higher for
  a short diffusion length.
- Under noise correlated over many pixels the correction fails at any
  per-frame CNR: the ``fft-cnr`` noise level reads well below the noise
  standard deviation, and a calibration made for white noise does not describe
  the bias.
- Under shot noise the error of the series CNR is correlated with the width
  error, but the series correction stayed close to the correction at the
  nominal floor-referenced CNR, because the bias to subtract is small there.

Use fft-cnr 0.3.3 or later for :func:`per_frame_cnr` (the first PyPI release
with commit 69cd361, which refuses degenerate generalized-Gaussian fits below
CNR 1 instead of reporting runaway CNRs), and 0.4.3 or later for
:func:`series_cnr`, because 0.4.3 fits the generalized-Gaussian profile scaled
to unit range, so the fitted centres the series CNR smooths do not depend on
the profile's units.
"""
from __future__ import annotations

import importlib.metadata
import re
from dataclasses import dataclass

import numpy as np
from scipy.stats import theilslopes

from ._deprecation import call_fit_sigma2, renamed_kwargs, warn_outside, with_renamed_fields
from .fisher import _profile_stack
from .models import ConstantBaselineModel, _require_fixed_shape

__all__ = ["HAVE_FFT_CNR", "OppositeContrastWarning", "SERIES_FFT_CNR_MIN",
           "SeriesCNR", "per_frame_cnr", "series_cnr"]

try:  # optional dependency -- only needed for real experimental data
    from fft_cnr import fft_cnr as _fft_cnr
    HAVE_FFT_CNR = True
except ImportError:  # pragma: no cover - exercised only without the package
    _fft_cnr = None
    HAVE_FFT_CNR = False

_INSTALL_HINT = "install it with `pip install width-debias[cnr]`."
# The fft-cnr that series_cnr needs: 0.4.3 fits the generalized-Gaussian
# profile scaled to unit range, so the fitted centres series_cnr smooths do
# not depend on the profile's units.
SERIES_FFT_CNR_MIN = (0, 4, 3)
_SERIES_MIN = ".".join(map(str, SERIES_FFT_CNR_MIN))
_NOISE_LEVELS = ("noise_rms", "floor")
_CENTRE_MODELS = ("median", "line")
# fft-cnr options series_cnr sets itself (see series_cnr, fft_cnr_kwargs). A
# template would switch fft-cnr to its matched filter, which fits no centre.
_RESERVED_FFT_CNR_OPTIONS = ("fit_model", "estimate_noise_model", "roi", "template")


def per_frame_cnr(profiles: np.ndarray,
                  fit_model: str = "generalized_gaussian",
                  **fft_cnr_kwargs) -> np.ndarray:
    """Estimate the single-frame CNR of every row of ``profiles`` with ``fft-cnr``.

    The rows are passed as given: window them to about +/-4 sigma_0 around the
    spot first (slice the stack, or pass fft-cnr's ``roi``), as the validated
    real-data path does, but wide enough to hold several standard deviations
    of the widest frame used on each side; on a narrower record this estimate
    reads low (module docstring).

    The single-frame CNR is a magnitude (``fft-cnr`` returns the absolute
    amplitude over the noise level), so it has no sign: a dip passes a
    per-frame cutoff, and so does a frame whose feature has the opposite sign
    to the rest of the series. The series CNR is signed, so the correction
    leaves such a frame out (:func:`series_cnr`, ``contrast``). At high CNR
    the value for a dip matches the mirrored peak's to the optimiser's
    rounding. Near the noise ``fft-cnr``'s generalized-Gaussian fit can be
    refused in one orientation
    and kept in the other, or converge to a different amplitude, and the two
    values can then differ widely. This package's width fits bound the
    amplitude at zero and so take a peak: fit the widths of a dip on the
    inverted rows.

    Parameters
    ----------
    profiles : array, shape (n_frames, n_pixels)
        Stack of 1-D spatial profiles, one per time point.
    fit_model : str
        The ``fft-cnr`` amplitude estimator. Defaults to
        ``"generalized_gaussian"`` because this project's primary profiles are
        Voigt and generalized-Gaussian, and the amplitude (hence CNR) must be
        estimated without shape bias. A fixed Gaussian template -- or fft-cnr's
        default peak method -- is accurate on a true Gaussian but biased on the
        heavy-tailed / flat-topped shapes that bracket Voigt and
        generalized-Gaussian, while the generalized-Gaussian fit stays accurate
        across that kurtosis range, with the Gaussian falling out as the p=2
        special case. Because the noise bias scales as ~A/CNR^2, a biased CNR
        feeds straight into a biased correction, so the shape-robust estimator
        matters here. The generalized-Gaussian fit returns a finite confidence
        interval (it falls back to the peak method if the fit fails), so there
        is no missing-CI pathology.
    **fft_cnr_kwargs
        Passed to ``fft_cnr.fft_cnr`` for every row (for example ``roi``,
        ``window`` or ``rng``).

    Returns
    -------
    cnr : array, shape (n_frames,)

    Raises
    ------
    ImportError
        If the optional ``fft-cnr`` dependency is not installed.  Install it
        with ``pip install width-debias[cnr]``.
    """
    if not HAVE_FFT_CNR:
        raise ImportError(
            "fft-cnr is required for CNR estimation from real data; "
            + _INSTALL_HINT
        )
    profiles = np.atleast_2d(np.asarray(profiles, float))
    return np.array(
        [float(_fft_cnr(row, fit_model=fit_model, **fft_cnr_kwargs).cnr)
         for row in profiles])


# --------------------------------------------------------------------------
# Series CNR
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class SeriesCNR:
    """The series CNR of a delay series and the quantities it was built from.

    Attributes
    ----------
    cnr : (n_frames,) series CNR, dimensionless: ``amplitude / noise_level``.
        Signed, with the sign of ``amplitude``: negative for a frame whose
        feature, in the rows as given, has the sign opposite to ``contrast``,
        or whose noise outweighs it. NaN for a frame that could not get a
        template.
    amplitude : (n_frames,) least-squares amplitude of each frame, after the
        inversion that ``contrast=-1`` applies, on its template, in the
        profile's units.
    template_sigma2, template_centre : (n_frames,) the template's mean squared
        width (units of x squared) and centre (units of x), each from the
        other frames only.
    centre_frames : (n_frames,) how many other frames' centres entered each
        template centre (0 where it is NaN).
    noise_level : the pooled noise level of the series, in the profile's
        units: the median over the frames of ``frame_noise``, or the value the
        caller passed.
    frame_noise : (n_frames,) the per-frame noise level from ``fft-cnr`` (NaN
        throughout when the caller passed ``noise_level``).
    single_frame_cnr : (n_frames,) the single-frame CNR from the same
        ``fft-cnr`` call (generalized-Gaussian path), for comparison; NaN when
        ``fft-cnr`` was not called.
    status : the reason ``fft-cnr`` gave for refusing each frame's
        generalized-Gaussian fit (``"not_refused"`` when kept, ``"fit_failed"``
        when the fit failed without a stated reason, ``"estimator_failed"``
        when ``fft-cnr`` raised, ``""`` when not called). Where the fit was
        refused or failed, ``single_frame_cnr`` holds ``fft-cnr``'s peak-path
        fallback, which reads well above zero on pure noise and can pass a
        cutoff of 1.
    sigma2 : (n_frames,) the fitted mean squared widths the templates were
        built from.

    The former names ``template_variance`` and ``variance`` still read, with a
    DeprecationWarning.
    fit_constant : whether the amplitude fit carried a free constant.
    contrast : the declared sign of the feature: 1 for a peak, -1 for a dip.
    """

    cnr: np.ndarray
    amplitude: np.ndarray
    template_sigma2: np.ndarray
    template_centre: np.ndarray
    centre_frames: np.ndarray
    noise_level: float
    frame_noise: np.ndarray
    single_frame_cnr: np.ndarray
    status: tuple[str, ...]
    sigma2: np.ndarray
    fit_constant: bool
    # The default lets a SeriesCNR pickled before the field existed load, as a peak.
    contrast: int = 1


class OppositeContrastWarning(UserWarning):
    """More frames of a delay series read a series CNR of -1 or below than +1 or above.

    The rule also asks that at least two frames read -1 or below (the Warns
    section of :func:`series_cnr`). The template has a positive peak and
    ``contrast=-1`` inverts the rows first, so such a series most likely has
    the other sign: a dip passed with ``contrast=1``, or a peak with
    ``contrast=-1``. A baseline offset left in the rows, fitted
    without a constant, can also pull the amplitudes negative; subtract it or
    use :class:`~width_debias.models.ConstantBaselineModel`. Every frame at -1
    or below is left out of the correction, with or without a per-frame
    cutoff, as every negative CNR is
    (:class:`~width_debias.weights.UnusableCNRWarning`). The warning changes
    nothing: :func:`series_cnr` returns the same values with or without it.
    """


# OppositeContrastWarning: a series warns when more frames read a series CNR of
# -_OPPOSITE_CNR or below than +_OPPOSITE_CNR or above, and at least
# _OPPOSITE_MIN_FRAMES do. 1 mirrors the per-frame cutoff of 1 the validations
# use. Under white noise alone a frame's series CNR has a standard deviation of
# 1 / sqrt(sum(G**2)) for the unit-peak template G, 0.17 on the default
# Experiment grid (with a free constant 1 / sqrt(sum((G - mean(G))**2)), 0.20),
# so noise rarely reaches 1; two frames, not one, because a width fit that
# collapses on pure noise narrows the template and widens that spread. The
# warning's text is built from these values.
_OPPOSITE_CNR = 1.0
_OPPOSITE_MIN_FRAMES = 2


def _warn_if_opposite_contrast(cnr: np.ndarray, contrast: int) -> None:
    """Warn when the series reads negative more often than positive (see the constants above)."""
    opposite = int(np.count_nonzero(cnr <= -_OPPOSITE_CNR))   # NaN compares False
    if opposite >= _OPPOSITE_MIN_FRAMES and opposite > np.count_nonzero(cnr >= _OPPOSITE_CNR):
        # One fixed text per contrast, so the default filter shows it once per call site.
        other = "dip" if contrast == 1 else "peak"
        low, high = f"{-_OPPOSITE_CNR:g}", f"{_OPPOSITE_CNR:+g}"
        warn_outside(f"more frames read a series CNR of {low} or below than {high} or above "
                     f"with contrast={contrast}, and every one at {low} or below is left "
                     f"out of the correction; if the feature is a {other}, pass "
                     f"contrast={-contrast}, and if the rows carry a baseline offset, "
                     "subtract it or fit a constant", OppositeContrastWarning)


@renamed_kwargs({"variances": "sigma2"})
def series_cnr(profiles: np.ndarray, x: np.ndarray, times: np.ndarray, model, *,
               sigma2: np.ndarray | None = None,
               centres: np.ndarray | None = None,
               fit_constant: bool | None = None,
               contrast: int = 1,
               centre_model: str = "median",
               noise: str = "noise_rms",
               noise_level: float | None = None,
               n_neighbours: int = 6,
               clip: tuple[float, float] = (0.5, 2.0),
               min_neighbours: int = 3,
               **fft_cnr_kwargs) -> SeriesCNR:
    """The series CNR: one CNR per frame, uncorrelated with the width error to first order under white noise.

    Only the frame's amplitude comes from the frame itself; the template's
    width and centre come from the other frames, and the noise level is
    pooled over the whole series. For frame i of a delay series:

    1. Template. The profile model at unit positive peak (with
       ``contrast=-1`` the rows are inverted first, so a dip is fitted as a
       peak), with
       - mean squared width: a Theil-Sen line through the fitted mean
         squared widths of the ``n_neighbours`` other frames nearest in time
         that have a finite one (ties to the earlier frame), evaluated at
         frame i's time and clipped to ``clip`` times their median; NaN when
         fewer than ``min_neighbours`` such frames exist;
       - centre: the median of the other frames' finite centres (every frame
         whose centre fit succeeded, with no CNR threshold); NaN when there
         are none. Clipped to the window. ``centre_model="line"`` instead
         allows the spot to drift (see ``centre_model``).
       Frame i's own fit enters neither.
    2. Amplitude. The least-squares amplitude of the frame on that template,
       ``sum(G y) / sum(G G)``; with ``fit_constant``, the least-squares ``a`` of
       ``y = a G + c`` with a free constant ``c`` (both mean-subtracted). No
       taper and no other mean subtraction.
    3. Noise level. One level for the series: the median over the frames of
       the per-frame noise level from ``fft-cnr`` (``noise``, by default its
       ``noise_rms``), or the value passed as ``noise_level``. When half the
       frames or more have level 0 (usually the floor level at low read noise)
       the median is 0 or biased low, and when no frame has a finite level
       there is none; the function raises in both cases (see ``noise``).
    4. Series CNR = amplitude / noise level (dimensionless). Use it in place of
       the single-frame CNR wherever the correction takes a per-frame CNR: the
       subtracted bias, the weight, and the per-frame cutoff (``msd_and_weights(...,
       cnr_frame=result.cnr, min_cnr=...)``). A frame whose series CNR is NaN cannot
       set the bias, and every scheme that reads the lookup leaves it out, as
       it does a frame whose CNR is 0 or below (a forthcoming study read NaN
       as 0). Never fill it.

    Sign. The series CNR is signed, and the sign is kept on purpose: a frame
    whose fitted amplitude is negative reads a negative CNR, which every
    scheme that reads the lookup leaves out as an unusable frame, with or
    without a cutoff. A magnitude cannot fall below zero, so it would let the
    frame in. The template has a positive peak, as for a feature of positive
    contrast. For a dip, invert the profiles first or pass ``contrast=-1``,
    which does the same, so the dip's frames read a positive CNR and a frame
    that rises instead is left out. A dip passed with the default reads a
    negative CNR on every frame with signal (exactly the negative of the
    mirrored peak's, given the same ``sigma2`` and centres), so every such
    frame is left out; :class:`OppositeContrastWarning` flags such a series
    (the rule is under Warns). The single-frame CNR is a magnitude and does not
    see the sign (:func:`per_frame_cnr`).

    Why it differs from the single-frame CNR. A joint fit's amplitude error is
    correlated with its width error (for the Gaussian, to first order
    -1/sqrt(3)), so a CNR taken from the frame's own fit is high exactly when
    its fitted width is low, and the subtraction it sets follows the width
    error. An amplitude on a template fixed by the other frames is
    uncorrelated with the width error to first order under white noise,
    because the width direction of the fit is orthogonal to the profile. In
    that study (white noise, the four shapes, a range of D
    and initial CNR) the series CNR with the subtraction agreed closely with
    the nominal CNR with the subtraction in every combination of shape and D.

    Constant baseline. The width fit and the amplitude fit must both carry a
    free constant, or neither. With the constant in the amplitude fit only,
    the series CNR correlates negatively with the width error and the
    corrected D falls below the nominal value.
    ``fft-cnr``'s matched-filter path cannot serve for the same reason: it
    subtracts the mean of the data and applies a taper. Of this package's
    width fits only :class:`~width_debias.models.ConstantBaselineModel` carries
    a constant; :class:`GaussianModel`, :class:`VoigtModel` and
    :class:`GeneralizedGaussianModel` fit amplitude, centre and width only.
    Under noise correlated over many pixels the variant with the constant is
    the more fragile: in that study the uncorrected fit read far above the
    nominal D without the constant, and further above it with the constant.

    Parameters
    ----------
    profiles : (n_frames, n_pixels) the noisy profiles, one per delay time,
        on the same samples the width fit used. At least four frames.
    x : (n_pixels,) the sample axis, finite and strictly increasing.
    times : (n_frames,) the delay time of each frame, finite.
    model : the profile model: :class:`GaussianModel`, :class:`VoigtModel`
        (fixed ``gamma``), :class:`GeneralizedGaussianModel`, or a
        :class:`ConstantBaselineModel` of one of them. Its noise-free profile
        at unit peak is the template.
    sigma2 : (n_frames,) the fitted mean squared widths of the frames, in
        units of x squared; NaN marks an unusable frame. ``None`` fits them
        with ``model.fit_sigma2``. The former keyword ``variances`` still
        works, with a DeprecationWarning.
    centres : (n_frames,) the frames' fitted centres in units of x, NaN where
        unknown. ``None`` takes them from ``fft-cnr``'s generalized-Gaussian
        fit in the call that gives the noise level (NaN where that fit is
        refused or fails). Either way a centre outside the window
        ``[x[0], x[-1]]`` counts as unknown, so it enters no template centre
        and the two forms give the same templates.
    fit_constant : whether the amplitude fit carries a free constant. ``None``
        follows the model (true for a :class:`ConstantBaselineModel`). When
        the function fits the widths itself it must match the model. With
        caller-supplied ``sigma2`` it must match the width fit that made
        them, which this function cannot check.
    contrast : the sign of the feature: ``1`` (the default) for a peak, a
        feature of positive contrast, or ``-1`` for a dip. ``-1`` inverts
        the rows once and the template keeps its positive peak, so
        ``contrast=-1`` is the same as inverting the profiles and passing
        them with the default: every step sees the inverted rows (the width
        fit when ``sigma2`` is ``None``, the ``fft-cnr`` noise level and
        centres, and the amplitude fit), so every output but
        ``SeriesCNR.contrast`` is identical. Caller-supplied ``sigma2`` for a
        dip must likewise come from a fit of the inverted rows, because this
        package's width fits bound the amplitude at zero and so take a peak.
    centre_model : how the other frames' centres set the template centre.
        ``"median"`` (the default) takes their median: one centre for a spot
        that does not move. One poorly fitted low-CNR frame barely moves a
        median. ``"line"`` takes a Theil-Sen line through them against time,
        evaluated at the frame's time, when there are at least three (their
        median when there are one or two): use it for data with known drift.
        A template misplaced by d from the spot lowers a Gaussian's fitted
        amplitude by about d^2 / (4 sigma^2), so a drift of 0.2 sigma left in
        the median lowers it by about 0.01 of its value. The line pays for the
        drift with a slope fitted through every other frame's centre, so a
        wayward centre of a late, low-CNR frame tilts it. In that study,
        for a spot that never moved, the corrected D with the
        line read further above the nominal D than with the nominal centre at
        low initial CNR, and matched it when pooled over moderate and high
        initial CNRs.
    noise : which per-frame ``fft-cnr`` noise level is pooled.
        ``"noise_rms"`` (the default) is ``fft-cnr``'s spatially averaged
        noise, the level of the method under white noise in that
        study. ``"floor"`` is the noise at the profile's baseline from
        ``fft-cnr``'s noise model: ``sqrt(baseline_variance)`` as the noise
        model stores it (the photon-transfer variance at the mean of the outer
        ``n_pixels // 4`` samples at each end). A frame whose baseline
        variance is finite but not positive gets level 0: the photon-transfer
        intercept is a noisy estimate of read^2, so with little read noise it falls
        below zero on many profiles (more often the lower the read noise, in
        that study), and the floor is not resolved there.
        Falling back to ``noise_rms`` instead would put the mean-rate level,
        several times the floor level at low read noise, into the median. When
        half the frames or more get level 0 the pooled level is 0 or biased
        low, which would make every series CNR infinite or too high, so
        ``series_cnr`` raises instead: pass ``noise="noise_rms"`` or a known ``noise_level``. A
        frame whose noise model declines (fit skipped, a dim frame) uses its
        own ``noise_rms``. ``peak_snr`` is not used. Under signal-dependent
        (shot) noise the same study provisionally preferred the floor level:
        at low read noise ``noise_rms`` moved D further from the nominal
        value. It runs ``fft-cnr``'s noise-model significance test, which adds
        many spectral decompositions per frame.
    noise_level : a known noise level of the series in the profile's units.
        When given, ``noise`` is ignored and ``fft-cnr`` is called only if
        ``centres`` is ``None``, without its noise model; ``frame_noise`` is
        then NaN. It must be positive: a level of 0 would make every series
        CNR infinite, and the correction leaves out a frame whose CNR is
        infinite, so no frame would be fitted. A pooled level of 0 is refused
        for the same reason.
    n_neighbours, clip : the number of other frames in the width line (6)
        and the range of the template's mean squared width as multiples of
        their median ((0.5, 2.0)). Both were fixed once in that
        study and not tuned.
    min_neighbours : the fewest other frames with a finite mean squared width
        a template needs (3).
    **fft_cnr_kwargs : passed to ``fft_cnr.fft_cnr`` for every frame (for
        example ``window`` or ``rng``). ``fit_model``, ``estimate_noise_model``
        and ``roi`` are set here, and ``template`` is refused because it
        switches ``fft-cnr`` to its matched filter, which fits no centre;
        window the rows by slicing instead of ``roi``, so the amplitude fit
        and the noise level see the same samples.

    Returns
    -------
    :class:`SeriesCNR`

    Raises
    ------
    ValueError
        On inputs of the wrong shape, fewer than four frames, non-finite or
        unordered ``x``, non-finite times or times that are all equal (no
        line through them), too few finite mean squared widths for any
        frame to get a template, a ``fit_constant`` that contradicts the
        model's own fit, a ``contrast`` other than 1 or -1, an unknown
        ``noise``, ``min_neighbours`` and ``n_neighbours`` that do not
        satisfy ``2 <= min_neighbours <= n_neighbours``, a ``clip`` that does
        not satisfy ``0 < low <= high``, a ``noise_level`` that is not positive
        and finite, an ``fft_cnr_kwargs`` key that ``series_cnr`` sets or
        refuses (``fit_model``, ``estimate_noise_model``, ``roi``,
        ``template``), ``fft-cnr`` failing on every frame, or half the
        frames or more with an ``fft-cnr`` noise level of 0, which makes the
        pooled level 0 or biased low.
    TypeError
        For a model with no fixed template (moment, unbounded, Voigt with a
        fitted ``gamma``).
    ImportError
        When ``fft-cnr`` is needed and is missing or older than 0.4.3.

    A frame on which ``fft-cnr`` raises gets NaN for its noise level, centre
    and single-frame CNR (``status`` ``"estimator_failed"``); when it raises
    on every frame, usually an input error such as rows too short for its
    spectral estimate, ``series_cnr`` raises ValueError with the first error.

    Warns
    -----
    OppositeContrastWarning
        When more frames read a series CNR of -1 or below than +1 or above,
        and at least two do (a frame at exactly -1 or +1 counts; NaN frames
        count on neither side): a feature of the declared contrast does not
        do that, so it most likely has the other sign. Frames between -1 and
        +1 do not count, so a dip whose late frames have faded into the noise
        still warns. Under white noise alone a frame's series CNR has a
        standard deviation of ``1 / sqrt(sum(G**2))`` for the unit-peak
        template G, 0.17 on the default ``Experiment`` grid, and of
        ``1 / sqrt(sum((G - mean(G))**2))``, 0.20, with a free constant, so
        noise alone rarely reaches -1. The function only
        warns: it returns the same :class:`SeriesCNR` as without the warning,
        with no value changed and no frame dropped.
    """
    profiles, x, times = _check_series(profiles, x, times)
    n_frames = profiles.shape[0]
    base_model = _template_model(model)
    fit_constant = _resolve_fit_constant(model, fit_constant, fitting=sigma2 is None)
    contrast = _resolve_contrast(contrast)
    if noise not in _NOISE_LEVELS:
        raise ValueError(f"noise must be one of {_NOISE_LEVELS}, got {noise!r}")
    if centre_model not in _CENTRE_MODELS:
        raise ValueError(f"centre_model must be one of {_CENTRE_MODELS}, "
                         f"got {centre_model!r}")
    if not 2 <= min_neighbours <= n_neighbours:
        raise ValueError("need 2 <= min_neighbours <= n_neighbours, got "
                         f"{min_neighbours} and {n_neighbours}")
    if np.ndim(clip) != 1 or len(clip) != 2:
        raise ValueError(f"clip must be a pair (low, high), got {clip!r}")
    lo, hi = (float(c) for c in clip)
    if not 0.0 < lo <= hi:
        raise ValueError(f"clip must satisfy 0 < low <= high, got {clip!r}")
    if noise_level is not None and not (np.isfinite(noise_level) and noise_level > 0):
        raise ValueError(f"noise_level must be finite and positive, got {noise_level!r}")
    reserved = sorted(set(fft_cnr_kwargs) & set(_RESERVED_FFT_CNR_OPTIONS))
    if reserved:
        raise ValueError(f"series_cnr sets or refuses fft-cnr's {reserved}: it sets the "
                         "fit model and noise model itself, needs the fitted centre a "
                         "template gives up, and takes windowed rows; slice the rows "
                         "to window them")

    if contrast == -1:
        # Every step below sees the dip as a peak, so contrast=-1 is the same as
        # passing the inverted profiles: the width fits, which bound the
        # amplitude at zero, need the peak, and fitting the inverted rows on the
        # unit-peak template is fitting the rows as given on the template times -1.
        profiles = -profiles
    if sigma2 is None:
        sigma2 = np.array([call_fit_sigma2(model, x, row).sigma2 for row in profiles])
    sigma2 = _per_frame("sigma2", sigma2, n_frames)
    if centres is not None:
        centres = _in_window(_per_frame("centres", centres, n_frames), x)
    if np.isfinite(sigma2).sum() < min_neighbours + 1:
        raise ValueError(f"no frame can get a template: {np.isfinite(sigma2).sum()} "
                         f"finite mean squared widths, and each frame needs "
                         f"{min_neighbours} among the other frames")

    frame_noise = np.full(n_frames, np.nan)
    single = np.full(n_frames, np.nan)
    status = ("",) * n_frames
    if noise_level is None or centres is None:
        _require_series_fft_cnr()
        # With a known noise level only the centres are read, and fft-cnr's
        # noise model, which adds many spectral decompositions per frame, is
        # skipped.
        level_to_read = noise if noise_level is None else None
        readings = [_fft_cnr_reading(row, x, level_to_read, fft_cnr_kwargs)
                    for row in profiles]
        if all(r.status == "estimator_failed" for r in readings):
            raise ValueError("fft-cnr failed on every frame, so the series has no noise "
                             f"level or centres; first error: {readings[0].error}"
                             ) from readings[0].exception
        frame_noise = np.array([r.noise for r in readings])
        single = np.array([r.cnr for r in readings])
        status = tuple(r.status for r in readings)
        if centres is None:
            centres = np.array([r.centre for r in readings])
    if noise_level is not None:
        pooled = float(noise_level)
    elif np.isfinite(frame_noise).any():
        finite = frame_noise[np.isfinite(frame_noise)]
        # A median over half or more zero levels is 0, or the mean of 0 and the
        # smallest positive level, which would inflate every series CNR.
        if 2 * np.count_nonzero(finite == 0.0) >= finite.size:
            raise ValueError(_zero_pooled_level_message(noise, frame_noise))
        pooled = float(np.nanmedian(frame_noise))
    else:
        raise ValueError(f"fft-cnr gave no finite {noise} level on any frame, so the "
                         "series has no noise level; pass a known noise_level")

    tpl_sigma2 = _template_sigma2(times, sigma2, n_neighbours=n_neighbours,
                                       clip=(lo, hi), min_neighbours=min_neighbours)
    tpl_centre, centre_frames = _template_centres(times, centres, centre_model=centre_model,
                                                  window=(float(x[0]), float(x[-1])))
    templates = _unit_peak_templates(base_model, x, tpl_sigma2, tpl_centre)
    amplitude = _template_amplitude(profiles, templates, fit_constant=fit_constant)
    cnr = _over_noise(amplitude, pooled)
    _warn_if_opposite_contrast(cnr, contrast)
    return SeriesCNR(cnr=cnr, amplitude=amplitude,
                     template_sigma2=tpl_sigma2, template_centre=tpl_centre,
                     centre_frames=centre_frames,
                     noise_level=pooled, frame_noise=frame_noise,
                     single_frame_cnr=single, status=status,
                     sigma2=sigma2, fit_constant=fit_constant, contrast=contrast)


def _zero_pooled_level_message(noise: str, frame_noise: np.ndarray) -> str:
    """Why a pooled fft-cnr noise level of 0 is refused, and what to pass instead."""
    zeros = int(np.sum(frame_noise == 0.0))
    finite = int(np.sum(np.isfinite(frame_noise)))
    if noise == "floor":
        return (f"the floor noise level is not resolved: {zeros} of {finite} frames have a "
                "non-positive baseline variance (little read noise), so the pooled level "
                "is 0 or biased low and every series CNR would be too high; pass noise='noise_rms' or a "
                "known noise_level")
    return (f"fft-cnr's noise level is 0 on {zeros} of {finite} frames, so the pooled level "
            "is 0 or biased low and every series CNR would be too high; pass a known noise_level")


def _theil_sen(t: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Robust line through (t, y): (slope, intercept), NaN for both when all t are equal.

    ``scipy.stats.theilslopes`` in its joint form (the intercept is the median
    of ``y - slope * t``), so one wild frame moves neither. scipy raises when
    no pair of points has distinct t; the template helpers read NaN there as
    "no line".
    """
    t = np.asarray(t, float)
    if np.all(t == t[0]):
        return float("nan"), float("nan")
    fit = theilslopes(np.asarray(y, float), t, method="joint")
    return float(fit.slope), float(fit.intercept)


def _template_sigma2(times: np.ndarray, sigma2: np.ndarray, *,
                       n_neighbours: int = 6, clip: tuple[float, float] = (0.5, 2.0),
                       min_neighbours: int = 3) -> np.ndarray:
    """Each frame's template mean squared width from the other frames' fitted ones only.

    For frame i: the ``n_neighbours`` other frames with a finite mean squared
    width nearest in time (ties to the earlier frame), a Theil-Sen line through
    their widths against time, evaluated at frame i's time and clipped to
    ``clip`` times their median. NaN when fewer than ``min_neighbours`` other
    frames have a finite one, or their times are all equal.
    """
    times = np.asarray(times, float)
    sigma2 = np.asarray(sigma2, float)
    frames = np.arange(times.size)
    out = np.full(times.size, np.nan)
    for i in frames:
        others = frames[(frames != i) & np.isfinite(sigma2)]
        if others.size < min_neighbours:
            continue
        order = np.lexsort((others, np.abs(times[others] - times[i])))
        nb = np.sort(others[order[:n_neighbours]])
        slope, icpt = _theil_sen(times[nb], sigma2[nb])
        med = float(np.median(sigma2[nb]))
        out[i] = np.clip(icpt + slope * times[i], clip[0] * med, clip[1] * med)
    return out


def _template_centres(times: np.ndarray, centres: np.ndarray, *,
                      centre_model: str = "median",
                      window: tuple[float, float] = (-np.inf, np.inf)
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Each frame's template centre from the other frames' centres only, and their count.

    ``centre_model="median"``: the median of the other frames' finite centres.
    ``centre_model="line"``: a Theil-Sen line through them against time, evaluated at
    the frame's time, when there are at least three (their median when there
    are one or two, or when their times are all equal). NaN when there are
    none. Clipped to ``window``.
    """
    times = np.asarray(times, float)
    centres = np.asarray(centres, float)
    out = np.full(times.size, np.nan)
    count = np.zeros(times.size, dtype=int)
    for i in range(times.size):
        use = np.isfinite(centres)
        use[i] = False
        idx = np.flatnonzero(use)
        count[i] = idx.size
        if not idx.size:
            continue
        value = float(np.median(centres[idx]))
        if centre_model == "line" and idx.size >= 3:
            slope, icpt = _theil_sen(times[idx], centres[idx])
            if not np.isnan(slope):            # all times equal: keep the median
                value = icpt + slope * times[i]
        out[i] = np.clip(value, window[0], window[1])
    return out, count


def _template_amplitude(profiles: np.ndarray, templates: np.ndarray, *,
                        fit_constant: bool) -> np.ndarray:
    """Least-squares amplitude of each row on its template, with or without a free constant.

    Without the constant, ``sum(G y) / sum(G G)``. With it, the ``a`` of
    ``y = a G + c``, which is the projection of the mean-subtracted row on the
    mean-subtracted template. A row with a non-finite pixel gets NaN, as the
    width fits treat such a frame as unusable: an infinite pixel would
    otherwise give an infinite amplitude and CNR.
    """
    g = np.asarray(templates, float)
    y = np.asarray(profiles, float)
    usable = np.isfinite(y).all(axis=-1)
    y = np.where(usable[..., None], y, 0.0)     # no inf - inf on unusable rows
    if fit_constant:
        g = g - g.mean(axis=-1, keepdims=True)
        y = y - y.mean(axis=-1, keepdims=True)
    amplitude = np.sum(g * y, axis=-1) / np.sum(g * g, axis=-1)
    return np.where(usable, amplitude, np.nan)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _check_series(profiles, x, times) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    profiles = np.asarray(profiles, float)
    x = np.asarray(x, float)
    times = np.asarray(times, float)
    if profiles.ndim != 2:
        raise ValueError(f"profiles must be 2-D (n_frames, n_pixels), got shape {profiles.shape}")
    if x.ndim != 1 or x.size != profiles.shape[1]:
        raise ValueError(f"x must be 1-D with {profiles.shape[1]} samples (one per profile "
                         f"column), got shape {x.shape}")
    if times.ndim != 1 or times.size != profiles.shape[0]:
        raise ValueError(f"times must be 1-D with {profiles.shape[0]} values (one per "
                         f"frame), got shape {times.shape}")
    if profiles.shape[0] < 4:
        raise ValueError(f"the series CNR needs at least four frames, got {profiles.shape[0]}")
    if not (np.all(np.isfinite(x)) and np.all(np.diff(x) > 0)):
        raise ValueError("x must be finite and strictly increasing")
    if not np.all(np.isfinite(times)):
        raise ValueError("times must be finite")
    if np.all(times == times[0]):
        raise ValueError("times are all equal, so no template line can be drawn through them")
    return profiles, x, times


def _per_frame(name: str, values, n_frames: int) -> np.ndarray:
    values = np.asarray(values, float)
    if values.shape != (n_frames,):
        raise ValueError(f"{name} must have shape ({n_frames},), got {values.shape}")
    return values


def _template_model(model):
    """The model whose noise-free profile is the template (the base of a constant model)."""
    base = model.base if isinstance(model, ConstantBaselineModel) else model
    _require_fixed_shape(base, "the series CNR's template (no fixed template otherwise)")
    return base


def _in_window(centres: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The centres with those outside ``[x[0], x[-1]]`` set to NaN, as fft-cnr's are read."""
    with np.errstate(invalid="ignore"):
        inside = (centres >= x[0]) & (centres <= x[-1])
    return np.where(inside, centres, np.nan)


def _resolve_fit_constant(model, fit_constant: bool | None, *, fitting: bool) -> bool:
    """Whether the amplitude fit carries a constant: it must match the width fit's.

    A constant in one fit only correlates the series CNR with the width error.
    When the function fits the widths itself the model fixes the answer; with
    caller-supplied widths only a constant model's refusal can be checked.
    """
    model_constant = isinstance(model, ConstantBaselineModel)
    if fit_constant is None:
        return model_constant
    fit_constant = bool(fit_constant)
    if model_constant and not fit_constant:
        raise ValueError("a ConstantBaselineModel width fit carries a constant, so the "
                         "amplitude fit must carry it too (fit_constant=True)")
    if fitting and fit_constant and not model_constant:
        raise ValueError(f"{type(model).__name__}'s width fit carries no constant, so the "
                         "amplitude fit must not either; pass a ConstantBaselineModel, or "
                         "sigma2 from a width fit with a constant")
    return fit_constant


def _resolve_contrast(contrast) -> int:
    """``contrast`` as the int 1 or -1; anything else raises ValueError.

    It is a sign, not a flag, so a bool is refused although True == 1; an
    array and a complex value are refused because neither is one sign.
    """
    value = np.asarray(contrast)
    if value.ndim != 0 or value.dtype.kind not in "iuf" or value not in (1, -1):
        raise ValueError(f"contrast must be 1 (a peak) or -1 (a dip), got {contrast!r}")
    return int(value)


def _unit_peak_templates(model, x: np.ndarray, sigma2: np.ndarray,
                         centre: np.ndarray) -> np.ndarray:
    """The model's noise-free profile at unit peak, one row per (sigma2, centre)."""
    out = np.full((sigma2.size, x.size), np.nan)
    for i, (v, c) in enumerate(zip(sigma2, centre)):
        if np.isfinite(v) and np.isfinite(c) and v > 0:
            out[i] = _profile_stack(model, x, [float(v)], [1.0], float(c))[0]
    return out


def _over_noise(amplitude: np.ndarray, level: float) -> np.ndarray:
    """Amplitude over the pooled level; all NaN when no level could be pooled.

    A level of 0 never reaches here: series_cnr refuses it.
    """
    if np.isnan(level):
        return np.full(amplitude.shape, np.nan)
    return amplitude / level


_SERIES_INSTALL_HINT = f"install it with `pip install \"fft-cnr>={_SERIES_MIN}\"`."
# fft-cnr 0.3.x names a refused fit with this boolean diagnostics key, where
# later versions give gaussian_fit_rejection_reason, which series_cnr reads.
_FFT_CNR_03_KEY = "gaussian_fit_rejected"


def _installed_fft_cnr_version() -> tuple[int, int, int] | None:
    """The installed fft-cnr version as (major, minor, patch), or None if unrecorded.

    Missing parts count as 0 and a local or pre-release suffix is ignored, so
    "0.4" and "0.4.0+local" read as (0, 4, 0). An fft-cnr imported from a source
    tree without distribution metadata returns None; the diagnostics check in
    :func:`_fft_cnr_reading` then catches a 0.3.x layout.
    """
    try:
        text = importlib.metadata.version("fft-cnr")
    except importlib.metadata.PackageNotFoundError:
        return None
    match = re.match(r"(\d+)(?:\.(\d+))?(?:\.(\d+))?", text)
    if match is None:
        return None
    return tuple(int(part or 0) for part in match.groups())


def _require_series_fft_cnr() -> None:
    if not HAVE_FFT_CNR:
        raise ImportError(f"series_cnr needs fft-cnr {_SERIES_MIN} or later for the noise "
                          "level or the centres (or pass noise_level and centres); "
                          + _SERIES_INSTALL_HINT)
    version = _installed_fft_cnr_version()
    if version is not None and version < SERIES_FFT_CNR_MIN:
        found = ".".join(map(str, version))
        raise ImportError(f"series_cnr needs fft-cnr {_SERIES_MIN} or later, found {found}; "
                          + _SERIES_INSTALL_HINT)


@dataclass(frozen=True)
class _Reading:
    noise: float
    centre: float
    cnr: float
    status: str
    error: str = ""
    exception: BaseException | None = None


def _fft_cnr_reading(row: np.ndarray, x: np.ndarray, noise: str | None,
                     fft_cnr_kwargs: dict) -> _Reading:
    """One frame's noise level, fitted centre (x units) and single-frame CNR from ``fft-cnr``.

    ``noise=None`` reads only the centre and the single-frame CNR (the caller
    supplied the noise level), so the noise model is not estimated. An
    estimator failure on one frame is data, not a crash: every value is NaN,
    the reason is ``"estimator_failed"``, and the error is kept so that
    :func:`series_cnr` can report it when every frame fails.

    ``status`` is ``fft-cnr``'s reason for refusing the generalized-Gaussian
    fit, ``"fit_failed"`` when the fit failed without a reason (``fft-cnr``
    then reports the peak-path value as the CNR), and ``"not_refused"`` when
    the fit was kept.
    """
    try:
        est = _fft_cnr(row, fit_model="generalized_gaussian",
                       estimate_noise_model=noise == "floor", **fft_cnr_kwargs)
    except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as err:
        return _Reading(np.nan, np.nan, np.nan, "estimator_failed",
                        f"{type(err).__name__}: {err}", err)
    diagnostics = est.diagnostics
    if _FFT_CNR_03_KEY in diagnostics:
        raise ImportError(f"series_cnr needs fft-cnr {_SERIES_MIN} or later (this fft-cnr reports "
                          f"the 0.3.x diagnostics key {_FFT_CNR_03_KEY!r}); "
                          + _SERIES_INSTALL_HINT)
    index = float(diagnostics.get("gaussian_fit_params", {}).get("center", np.nan))
    inside = np.isfinite(index) and 0.0 <= index <= row.size - 1
    centre = float(np.interp(index, np.arange(row.size), x)) if inside else np.nan
    if "gaussian_fit_rejection_reason" in diagnostics:
        reason = str(diagnostics["gaussian_fit_rejection_reason"])
    elif diagnostics.get("amplitude_method") == "generalized_gaussian_fit_fallback":
        reason = "fit_failed"
    else:
        reason = "not_refused"
    cnr = float(est.cnr)
    level = np.nan if noise is None else _noise_level(est, noise)
    return _Reading(level, centre, cnr if np.isfinite(cnr) else np.nan, reason)


def _noise_level(est, noise: str) -> float:
    """The per-frame noise level: noise_rms, or the floor-referenced level of the noise model.

    The floor-referenced level is the square root of the variance at the
    baseline that fft-cnr's noise model stores (``NoiseModel.baseline_variance``);
    see :func:`series_cnr`, ``noise``.
    """
    noise_rms = float(est.noise_rms)
    if noise == "noise_rms":
        return noise_rms
    nm = est.noise_model
    if nm is None:
        return noise_rms
    if not hasattr(nm, "baseline_variance"):
        raise ImportError(f"series_cnr's noise='floor' needs fft-cnr {_SERIES_MIN} or later (this "
                          "fft-cnr's noise model stores no baseline_variance); "
                          + _SERIES_INSTALL_HINT)
    variance = float(nm.baseline_variance)
    if not (np.isfinite(variance) and np.isfinite(float(nm.gain))):
        return noise_rms             # the noise model declined (fit skipped)
    # A non-positive variance means the floor is not resolved from zero on
    # this profile: its level is 0.
    return float(np.sqrt(variance)) if variance > 0 else 0.0


with_renamed_fields(SeriesCNR, {"template_variance": "template_sigma2", "variance": "sigma2"})
