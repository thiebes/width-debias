"""Per-frame CNR estimation -- the input the whole correction rests on.

The per-frame CNR sets three things in the correction: the subtracted bias
``var_bias(CNR)``, the slope weight, and the per-frame cutoff (min_cnr) below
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
    shape and the diffusion length (see ``experiments/wse2-strobescat/README.md``).
    Estimate it on a window of about +/-4 sigma_0 around the spot: background
    and fringe structure in a full line cut corrupt the spectral estimate at
    low signal. The window must still hold the widest frame whose single-frame
    CNR is used: in an external simulation study the generalized-Gaussian path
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
    with the width error to first order under white noise, so the estimate
    does not carry the width error into the bias it sets. It needs a series
    whose width changes smoothly with delay.

Which to use. Choose by the lowest per-frame CNR in the fit: the nominal
per-frame CNR of the last fitted frame, which the experimenter computes from
the initial CNR and the decay at that delay (and the spreading, where the peak
falls as the profile spreads). The single-frame CNR of that frame is the
practical substitute, but it was not the quantity tested. When it is about 8
or more (the boundary in an external simulation study), calibrated weights at
the single-frame CNR are enough. When the series reaches lower per-frame CNRs,
use calibrated weights and the subtraction at the series CNR. Do not subtract
at the single-frame CNR, and do not weight by the inverse of each frame's own
fit variance (1 / SE^2) with either estimate. This guidance comes from an external simulation study,
in its geometry, at its sampling, and under white noise.

The evidence, from that study (Gaussian, Voigt and generalized-Gaussian
profiles, a range of D and initial CNR, the full series and series truncated
at one or two lifetimes, white noise, the peak falling by the decay alone and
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
CNR 1 instead of reporting runaway CNRs), and 0.4.2 or later for
:func:`series_cnr`: its fit diagnostics and the noise model's stored baseline
variance date from 0.4.0 and 0.4.1, and 0.4.2 adds a second start to the
generalized-Gaussian fit, which moves the fitted centres the series CNR
smooths.
"""
from __future__ import annotations

import importlib.metadata
import re
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from .models import (ConstantBaselineModel, GaussianModel,
                     GeneralizedGaussianModel, VoigtModel)
from .smoothing import theil_sen

try:  # optional dependency -- only needed for real experimental data
    from fft_cnr import fft_cnr as _fft_cnr
    HAVE_FFT_CNR = True
except ImportError:  # pragma: no cover - exercised only without the package
    _fft_cnr = None
    HAVE_FFT_CNR = False

_INSTALL_HINT = "install it with `pip install width-debias[cnr]`."
SERIES_FFT_CNR_MIN = (0, 4, 2)
_SERIES_MIN = ".".join(map(str, SERIES_FFT_CNR_MIN))
NOISE_LEVELS = ("floor", "noise_rms")
# fft-cnr options series_cnr sets itself (see series_cnr, fft_cnr_kwargs).
_RESERVED_FFT_CNR_OPTIONS = ("fit_model", "estimate_noise_model", "roi")


def per_frame_cnr(profiles: np.ndarray,
                  fit_model: str = "generalized_gaussian",
                  **fft_cnr_kwargs) -> np.ndarray:
    """Estimate the single-frame CNR of every row of ``profiles`` with ``fft-cnr``.

    The rows are passed as given: window them to about +/-4 sigma_0 around the
    spot first (slice the stack, or pass fft-cnr's ``roi``), as the validated
    real-data path does, but wide enough to hold several standard deviations
    of the widest frame used on each side; on a narrower record this estimate
    reads low (module docstring).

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
        NaN for a frame that could not get a template.
    amplitude : (n_frames,) least-squares amplitude of each frame on its
        template, in the profile's units.
    template_variance, template_centre : (n_frames,) the template's variance
        (units of x squared) and centre (units of x), each from the other
        frames only.
    noise_level : the pooled noise level of the series, in the profile's
        units: the median over the frames of ``frame_noise``, or the value the
        caller passed.
    frame_noise : (n_frames,) the per-frame noise level from ``fft-cnr`` (NaN
        throughout when the caller passed ``noise_level``).
    single_frame_cnr : (n_frames,) the single-frame CNR from the same
        ``fft-cnr`` call (generalized-Gaussian path), for comparison; NaN when
        ``fft-cnr`` was not called.
    refusal : the reason ``fft-cnr`` gave for refusing each frame's
        generalized-Gaussian fit (``"not_refused"`` when kept, ``"fit_failed"``
        when the fit failed without a stated reason, ``"estimator_failed"``
        when ``fft-cnr`` raised, ``""`` when not called). Where the fit was
        refused or failed, ``single_frame_cnr`` holds ``fft-cnr``'s peak-path
        fallback, which reads well above zero on pure noise and can pass a
        cutoff of 1.
    variance : (n_frames,) the fitted variances the templates were built from.
    baseline : whether the amplitude fit carried a free constant.
    """

    cnr: np.ndarray
    amplitude: np.ndarray
    template_variance: np.ndarray
    template_centre: np.ndarray
    noise_level: float
    frame_noise: np.ndarray
    single_frame_cnr: np.ndarray
    refusal: tuple[str, ...]
    variance: np.ndarray
    baseline: bool


def series_cnr(profiles: np.ndarray, x: np.ndarray, delays: np.ndarray, model, *,
               variances: np.ndarray | None = None,
               centres: np.ndarray | None = None,
               baseline: bool | None = None,
               noise: str = "floor",
               noise_level: float | None = None,
               n_neighbours: int = 6,
               clip: tuple[float, float] = (0.5, 2.0),
               min_neighbours: int = 3,
               **fft_cnr_kwargs) -> SeriesCNR:
    """The series CNR: one CNR per frame, built so that its error does not follow the width's.

    It returns one value per frame, uncorrelated with the width error to first
    order under white noise. Only the frame's amplitude comes from the
    frame itself; the template's width and centre come from the other frames,
    and the noise level is pooled over the whole series. For frame i of a
    delay series:

    1. Template. The profile model at unit peak, with
       - variance: a Theil-Sen line through the fitted variances of the
         ``n_neighbours`` other frames nearest in delay that have a finite
         variance (ties to the earlier frame), evaluated at frame i's delay and
         clipped to ``clip`` times the median of those variances; NaN when
         fewer than ``min_neighbours`` such frames exist;
       - centre: a Theil-Sen line through the other frames' finite centres
         against delay, evaluated at frame i's delay, when there are at least
         three; their median when there are one or two; NaN when there are
         none. Clipped to the window.
       Frame i's own fit enters neither.
    2. Amplitude. The least-squares amplitude of the frame on that template,
       ``sum(G y) / sum(G G)``; with ``baseline``, the least-squares ``a`` of
       ``y = a G + c`` with a free constant ``c`` (both mean-subtracted). No
       taper and no other mean subtraction.
    3. Noise level. One level for the series: the median over the frames of
       the per-frame noise level from ``fft-cnr`` (``noise``), or the value
       passed as ``noise_level``.
    4. Series CNR = amplitude / noise level (dimensionless). Use it in place of
       the single-frame CNR wherever the correction takes a per-frame CNR: the
       subtracted bias, the weight, and the per-frame cutoff (``msd_and_weights(...,
       cnr_frame=result.cnr, min_cnr=...)``). A frame whose series CNR is NaN cannot
       set the bias: treat it as below the cutoff (an external simulation study read it
       as 0), never fill it.

    Why it differs from the single-frame CNR. A joint fit's amplitude error is
    correlated with its width error (for the Gaussian, to first order
    -1/sqrt(3)), so a CNR taken from the frame's own fit is high exactly when
    its fitted width is low, and the subtraction it sets follows the width
    error. An amplitude on a template fixed by the other frames is
    uncorrelated with the width error to first order under white noise,
    because the width direction of the fit is orthogonal to the profile. In
    an external simulation study (white noise, the four shapes, a range of D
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
    profiles : (n_frames, n_pixels) the noisy profiles, one per delay, on the
        same samples the width fit used. At least four frames.
    x : (n_pixels,) the sample axis, finite and strictly increasing.
    delays : (n_frames,) the delay of each frame, finite.
    model : the profile model: :class:`GaussianModel`, :class:`VoigtModel`
        (fixed ``gamma``), :class:`GeneralizedGaussianModel`, or a
        :class:`ConstantBaselineModel` of one of them. Its noise-free profile
        at unit peak is the template.
    variances : (n_frames,) the fitted variances of the frames, in units of x
        squared; NaN marks an unusable frame. ``None`` fits them with
        ``model.fit_variance``.
    centres : (n_frames,) the frames' fitted centres in units of x, NaN where
        unknown. ``None`` takes them from ``fft-cnr``'s generalized-Gaussian
        fit in the call that gives the noise level (NaN where that fit is
        refused or fails, or the centre lies outside the window).
    baseline : whether the amplitude fit carries a free constant. ``None``
        follows the model (true for a :class:`ConstantBaselineModel`). When
        the function fits the variances itself it must match the model. With
        caller-supplied ``variances`` it must match the width fit that made
        them, which this function cannot check.
    noise : which per-frame ``fft-cnr`` noise level is pooled.
        ``"floor"`` (the default) is the noise at the profile's baseline from
        ``fft-cnr``'s noise model: ``sqrt(baseline_variance)`` as the noise
        model stores it (the photon-transfer variance at the mean of the outer
        ``n_pixels // 4`` samples at each end). A frame whose baseline
        variance is finite but not positive gets level 0: the photon-transfer
        intercept is noise about read^2, so with little read noise it falls
        below zero on many profiles (more often the lower the read noise, in
        an external simulation study), and the floor is not resolved there.
        Falling back to ``noise_rms`` instead would put the mean-rate level,
        several times the floor level at low read noise, into the median. A
        frame whose noise model declines (fit skipped, a dim frame) uses its
        own ``noise_rms``. ``peak_snr`` is not used. That study first formed
        the level from the noise model's gain and read noise, as fft-cnr 0.4.0
        stores no baseline variance; with this form its series correction
        moved only slightly on its noise laws. It was the study's primary
        noise level on every noise law, white noise included, where it agreed
        closely with the pooled ``noise_rms``. It runs ``fft-cnr``'s
        noise-model significance test, about 200 extra spectral
        decompositions per frame. ``"noise_rms"`` is ``fft-cnr``'s spatially
        averaged noise, cheaper, and validated under white noise; under shot
        noise at low read noise it moved D further from the nominal value.
    noise_level : a known noise level of the series in the profile's units.
        When given, ``noise`` is ignored and ``fft-cnr`` is called only if
        ``centres`` is ``None``, without its noise model; ``frame_noise`` is
        then NaN. A level of 0 gives an infinite series CNR for
        a positive amplitude (above every calibration point) and 0 otherwise.
    n_neighbours, clip : the number of other frames in the variance line (6)
        and the range of the template variance as multiples of their median
        variance ((0.5, 2.0)). Both were fixed once in an external simulation
        study and not tuned.
    min_neighbours : the fewest other frames with a finite variance a template
        needs (3).
    **fft_cnr_kwargs : passed to ``fft_cnr.fft_cnr`` for every frame (for
        example ``window`` or ``rng``). ``fit_model``, ``estimate_noise_model``
        and ``roi`` are set here; window the rows by slicing instead of
        ``roi``, so the amplitude fit and the noise level see the same samples.

    Returns
    -------
    :class:`SeriesCNR`

    Raises
    ------
    ValueError
        On inputs of the wrong shape, fewer than four frames, non-finite or
        unordered ``x``, non-finite delays, too few finite variances for any
        frame to get a template, a ``baseline`` that contradicts the model's
        own fit, or an unknown ``noise``.
    TypeError
        For a model with no fixed template (moment, unbounded, Voigt with a
        fitted ``gamma``).
    ImportError
        When ``fft-cnr`` is needed and is missing or older than 0.4.2.

    A frame on which ``fft-cnr`` raises gets NaN for its noise level, centre
    and single-frame CNR (``refusal`` ``"estimator_failed"``); when it raises
    on every frame, usually an input error such as rows too short for its
    spectral estimate, ``series_cnr`` raises ValueError with the first error.
    """
    profiles, x, delays = _check_series(profiles, x, delays)
    n_frames = profiles.shape[0]
    base_model = _template_model(model)
    baseline = _resolve_baseline(model, baseline, fitting=variances is None)
    if noise not in NOISE_LEVELS:
        raise ValueError(f"noise must be one of {NOISE_LEVELS}, got {noise!r}")
    if not 2 <= min_neighbours <= n_neighbours:
        raise ValueError("need 2 <= min_neighbours <= n_neighbours, got "
                         f"{min_neighbours} and {n_neighbours}")
    lo, hi = (float(c) for c in clip)
    if not 0.0 < lo <= hi:
        raise ValueError(f"clip must satisfy 0 < low <= high, got {clip!r}")
    if noise_level is not None and not (np.isfinite(noise_level) and noise_level >= 0):
        raise ValueError(f"noise_level must be finite and non-negative, got {noise_level!r}")
    reserved = sorted(set(fft_cnr_kwargs) & set(_RESERVED_FFT_CNR_OPTIONS))
    if reserved:
        raise ValueError(f"series_cnr sets fft-cnr's {reserved} itself; slice the rows "
                         "to window them")

    if variances is None:
        variances = np.array([model.fit_variance(x, row).variance for row in profiles])
    variances = _per_frame("variances", variances, n_frames)
    if centres is not None:
        centres = _per_frame("centres", centres, n_frames)
    if np.isfinite(variances).sum() < min_neighbours + 1:
        raise ValueError(f"no frame can get a template: {np.isfinite(variances).sum()} "
                         f"finite variances, and each frame needs {min_neighbours} "
                         "finite variances among the other frames")

    frame_noise = np.full(n_frames, np.nan)
    single = np.full(n_frames, np.nan)
    refusal = ("",) * n_frames
    if noise_level is None or centres is None:
        _require_series_fft_cnr()
        # With a known noise level only the centres are read, and fft-cnr's
        # noise model (about 200 extra decompositions per frame) is skipped.
        read_noise = noise if noise_level is None else None
        readings = [_fft_cnr_reading(row, x, read_noise, fft_cnr_kwargs)
                    for row in profiles]
        if all(r.refusal == "estimator_failed" for r in readings):
            raise ValueError("fft-cnr failed on every frame, so the series has no noise "
                             f"level or centres; first error: {readings[0].error}")
        frame_noise = np.array([r.noise for r in readings])
        single = np.array([r.cnr for r in readings])
        refusal = tuple(r.refusal for r in readings)
        if centres is None:
            centres = np.array([r.centre for r in readings])
    if noise_level is not None:
        pooled = float(noise_level)
    elif np.isfinite(frame_noise).any():
        pooled = float(np.nanmedian(frame_noise))
    else:
        pooled = float("nan")

    tpl_variance = template_variances(delays, variances, n_neighbours=n_neighbours,
                                      clip=(lo, hi), min_neighbours=min_neighbours)
    tpl_centre = template_centres(delays, centres, window=(float(x[0]), float(x[-1])))
    templates = _unit_peak_templates(base_model, x, tpl_variance, tpl_centre)
    amplitude = template_amplitude(profiles, templates, baseline=baseline)
    return SeriesCNR(cnr=_over_noise(amplitude, pooled), amplitude=amplitude,
                     template_variance=tpl_variance, template_centre=tpl_centre,
                     noise_level=pooled, frame_noise=frame_noise,
                     single_frame_cnr=single, refusal=refusal,
                     variance=variances, baseline=baseline)


def template_variances(delays: np.ndarray, variances: np.ndarray, *,
                       n_neighbours: int = 6, clip: tuple[float, float] = (0.5, 2.0),
                       min_neighbours: int = 3) -> np.ndarray:
    """Each frame's template variance from the other frames' fitted variances only.

    For frame i: the ``n_neighbours`` other frames with a finite variance
    nearest in delay (ties to the earlier frame), a Theil-Sen line through
    their variances against delay, evaluated at frame i's delay and clipped to
    ``clip`` times their median. NaN when fewer than ``min_neighbours`` other
    frames have a finite variance, or their delays are all equal.
    """
    delays = np.asarray(delays, float)
    variances = np.asarray(variances, float)
    frames = np.arange(delays.size)
    out = np.full(delays.size, np.nan)
    for i in frames:
        others = frames[(frames != i) & np.isfinite(variances)]
        if others.size < min_neighbours:
            continue
        order = np.lexsort((others, np.abs(delays[others] - delays[i])))
        nb = np.sort(others[order[:n_neighbours]])
        slope, icpt = theil_sen(delays[nb], variances[nb])
        med = float(np.median(variances[nb]))
        out[i] = np.clip(icpt + slope * delays[i], clip[0] * med, clip[1] * med)
    return out


def template_centres(delays: np.ndarray, centres: np.ndarray, *,
                     window: tuple[float, float] = (-np.inf, np.inf)) -> np.ndarray:
    """Each frame's template centre from the other frames' centres only.

    A Theil-Sen line through the other frames' finite centres against delay,
    evaluated at the frame's delay, when there are at least three; their
    median when there are one or two; NaN when there are none. Clipped to
    ``window``.
    """
    delays = np.asarray(delays, float)
    centres = np.asarray(centres, float)
    out = np.full(delays.size, np.nan)
    for i in range(delays.size):
        use = np.isfinite(centres)
        use[i] = False
        idx = np.flatnonzero(use)
        if idx.size >= 3:
            slope, icpt = theil_sen(delays[idx], centres[idx])
            value = icpt + slope * delays[i]
            if np.isnan(value):            # all delays equal: no line
                value = float(np.median(centres[idx]))
            out[i] = np.clip(value, window[0], window[1])
        elif idx.size:
            out[i] = np.clip(np.median(centres[idx]), window[0], window[1])
    return out


def template_amplitude(profiles: np.ndarray, templates: np.ndarray, *,
                       baseline: bool) -> np.ndarray:
    """Least-squares amplitude of each row on its template, with or without a free constant.

    Without the constant, ``sum(G y) / sum(G G)``. With it, the ``a`` of
    ``y = a G + c``, which is the projection of the mean-subtracted row on the
    mean-subtracted template.
    """
    g = np.asarray(templates, float)
    y = np.asarray(profiles, float)
    if baseline:
        g = g - g.mean(axis=-1, keepdims=True)
        y = y - y.mean(axis=-1, keepdims=True)
    return np.sum(g * y, axis=-1) / np.sum(g * g, axis=-1)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _check_series(profiles, x, delays) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    profiles = np.asarray(profiles, float)
    x = np.asarray(x, float)
    delays = np.asarray(delays, float)
    if profiles.ndim != 2:
        raise ValueError(f"profiles must be 2-D (n_frames, n_pixels), got shape {profiles.shape}")
    if x.ndim != 1 or x.size != profiles.shape[1]:
        raise ValueError(f"x must be 1-D with {profiles.shape[1]} samples (one per profile "
                         f"column), got shape {x.shape}")
    if delays.ndim != 1 or delays.size != profiles.shape[0]:
        raise ValueError(f"delays must be 1-D with {profiles.shape[0]} values (one per "
                         f"frame), got shape {delays.shape}")
    if profiles.shape[0] < 4:
        raise ValueError(f"the series CNR needs at least four frames, got {profiles.shape[0]}")
    if not (np.all(np.isfinite(x)) and np.all(np.diff(x) > 0)):
        raise ValueError("x must be finite and strictly increasing")
    if not np.all(np.isfinite(delays)):
        raise ValueError("delays must be finite")
    return profiles, x, delays


def _per_frame(name: str, values, n_frames: int) -> np.ndarray:
    values = np.asarray(values, float)
    if values.shape != (n_frames,):
        raise ValueError(f"{name} must have shape ({n_frames},), got {values.shape}")
    return values


def _template_model(model):
    """The model whose noise-free profile is the template (the base of a constant model)."""
    base = model.base if isinstance(model, ConstantBaselineModel) else model
    if isinstance(base, VoigtModel) and base.fit_gamma:
        raise TypeError("a VoigtModel with a fitted gamma has no fixed template")
    if not isinstance(base, (GaussianModel, VoigtModel, GeneralizedGaussianModel)):
        raise TypeError(f"{type(model).__name__} has no fixed template; use GaussianModel, "
                        "VoigtModel, GeneralizedGaussianModel or a ConstantBaselineModel "
                        "of one of them")
    return base


def _resolve_baseline(model, baseline: bool | None, *, fitting: bool) -> bool:
    model_constant = isinstance(model, ConstantBaselineModel)
    if baseline is None:
        return model_constant
    baseline = bool(baseline)
    if model_constant and not baseline:
        raise ValueError("a ConstantBaselineModel width fit carries a constant, so the "
                         "amplitude fit must carry it too (baseline=True)")
    if fitting and baseline and not model_constant:
        raise ValueError(f"{type(model).__name__}'s width fit carries no constant, so the "
                         "amplitude fit must not either; pass a ConstantBaselineModel, or "
                         "variances from a width fit with a constant")
    return baseline


def _unit_peak_templates(model, x: np.ndarray, variance: np.ndarray,
                         centre: np.ndarray) -> np.ndarray:
    """The model's noise-free profile at unit peak, one row per (variance, centre)."""
    out = np.full((variance.size, x.size), np.nan)
    for i, (v, c) in enumerate(zip(variance, centre)):
        if np.isfinite(v) and np.isfinite(c) and v > 0:
            stand_in = SimpleNamespace(x=x, mean=float(c), amplitude=np.array([1.0]),
                                       true_variance=np.array([float(v)]))
            out[i] = model.noise_free_series(stand_in)[0]
    return out


def _over_noise(amplitude: np.ndarray, level: float) -> np.ndarray:
    if np.isnan(level):
        return np.full(amplitude.shape, np.nan)
    if level > 0:
        return amplitude / level
    with np.errstate(invalid="ignore"):
        return np.where(np.isnan(amplitude), np.nan, np.where(amplitude > 0, np.inf, 0.0))


_SERIES_INSTALL_HINT = f"install it with `pip install \"fft-cnr>={_SERIES_MIN}\"`."
# fft-cnr 0.3.x names a refused fit with this boolean diagnostics key; 0.4.0
# replaced it with gaussian_fit_rejection_reason, which series_cnr reads.
# 0.4.1 added the noise model's baseline_variance, which noise="floor" reads.
# 0.4.2 added a second start to the generalized-Gaussian fit, which moves the
# fitted centres series_cnr smooths, and the external simulation study behind
# the guidance in this module ran on 0.4.2, hence SERIES_FFT_CNR_MIN.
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
    refusal: str
    error: str = ""


def _fft_cnr_reading(row: np.ndarray, x: np.ndarray, noise: str | None,
                     fft_cnr_kwargs: dict) -> _Reading:
    """One frame's noise level, fitted centre (x units) and single-frame CNR from ``fft-cnr``.

    ``noise=None`` reads only the centre and the single-frame CNR (the caller
    supplied the noise level), so the noise model is not estimated. An
    estimator failure on one frame is data, not a crash: every value is NaN,
    the reason is ``"estimator_failed"``, and the error is kept so that
    :func:`series_cnr` can report it when every frame fails.

    ``refusal`` is ``fft-cnr``'s reason for refusing the generalized-Gaussian
    fit, ``"fit_failed"`` when the fit failed without a reason (``fft-cnr``
    then reports the peak-path value as the CNR), and ``"not_refused"`` when
    the fit was kept.
    """
    try:
        est = _fft_cnr(row, fit_model="generalized_gaussian",
                       estimate_noise_model=noise == "floor", **fft_cnr_kwargs)
    except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as err:
        return _Reading(np.nan, np.nan, np.nan, "estimator_failed",
                        f"{type(err).__name__}: {err}")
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
    level = np.nan if noise is None else _noise_level(est, row, noise)
    return _Reading(level, centre, cnr if np.isfinite(cnr) else np.nan, reason)


def _noise_level(est, row: np.ndarray, noise: str) -> float:
    """The per-frame noise level: noise_rms, or the floor-referenced level of the noise model.

    The floor-referenced level is the square root of the variance at the
    baseline that fft-cnr's noise model stores (``NoiseModel.baseline_variance``,
    fft-cnr 0.4.1 and later); see :func:`series_cnr`, ``noise``.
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
