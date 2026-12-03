"""Profile models: how each frame's spatial profile is shaped and fitted.

The noise bias of a fitted mean squared width is not specific to a Gaussian
fit: every fitted width carries it. This module makes the profile model
pluggable so the boundary diagnostic, the Monte Carlo, and the weighting can be
run for each of:

* :class:`GaussianModel` -- the baseline; a pure Gaussian profile.
* :class:`VoigtModel` -- a diffusing Gaussian convolved with a *fixed*
  Lorentzian instrument PSF. This is the model Prins' group uses (Solari et
  al. 2026 fit Voigt profiles). The diffusive width is the Gaussian component
  sigma_G; the Lorentzian HWHM gamma is a fixed instrument parameter.
* :class:`GeneralizedGaussianModel` -- a profile with a tunable shape exponent
  p (p = 2 Gaussian, p < 2 heavy-tailed, p > 2 flat-topped), matching the
  generalized-Gaussian family fitted by the ``fft-cnr`` package. This is the
  handle for non-Gaussian transport (e.g. subdiffusive nanocrystal solids).
* :class:`ConstantBaselineModel` -- any of the three above with a free
  constant baseline in the width fit, for data whose baseline is unknown.

Every model exposes the same two-method interface used by ``montecarlo``:

* ``noise_free_series(exp)`` -- the clean profile stack for an Experiment.
* ``fit_sigma2(x, y)``     -- fit one noisy profile, return its mean squared
  width as a :class:`~width_debias.fit.FrameFit`.

For every model the *mean squared width* (the quantity that grows as
sigma^2(t) = sigma_0^2 + 2 D t and enters MSD(t) = sigma^2(t) - sigma^2(0))
is the same physical quantity; only the profile shape and the estimator differ.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import gamma as _gamma
from scipy.special import voigt_profile as _voigt

from ._deprecation import nominal_sigma2_of
from .fit import (FrameFit, _curve_fit_scaled, _unusable_frame,
                  fit_sigma2 as _fit_gaussian_sigma2)
from .simulate import Experiment, _require_psf_hwhm, gaussian, noise_free_series as _gaussian_series


# --------------------------------------------------------------------------
# Gaussian -- the baseline model (delegates to width_debias.fit)
# --------------------------------------------------------------------------
class GaussianModel:
    """Pure Gaussian profile; the baseline model.

    ``max_sigma2`` is the optional upper bound on the fitted mean squared width,
    forwarded to :func:`width_debias.fit.fit_sigma2`. The default (``None``)
    uses the ``span^2`` bound (the full field of view); pass a physical cap
    ``(G * sigma0) ** 2`` when the output window is far wider than the spot, so
    the low-CNR fit cannot wander out to the window scale. It must match
    between calibration and application (see
    :func:`width_debias.fit.fit_sigma2`).
    """

    name = "gaussian"

    def __init__(self, max_sigma2: float | None = None):
        self.max_sigma2 = max_sigma2

    def noise_free_series(self, exp: Experiment) -> np.ndarray:
        return _gaussian_series(exp)

    def fit_sigma2(self, x: np.ndarray, y: np.ndarray) -> FrameFit:
        return _fit_gaussian_sigma2(x, y, max_sigma2=self.max_sigma2)


# --------------------------------------------------------------------------
# Voigt -- diffusing Gaussian convolved with a fixed Lorentzian PSF
# --------------------------------------------------------------------------
def _voigt_peaknorm(x: np.ndarray, amp: float, mean: float,
                     sigma_g: float, gamma: float) -> np.ndarray:
    """Voigt profile scaled so that ``amp`` is the peak height."""
    prof = _voigt(x - mean, sigma_g, gamma)
    peak = _voigt(np.array([0.0]), sigma_g, gamma)[0]
    return amp * prof / peak


@dataclass
class VoigtModel:
    """Diffusing Gaussian (mean squared width sigma_G^2) convolved with a fixed
    Lorentzian PSF of half-width-at-half-maximum ``gamma``.

    The Voigt fit deconvolves the fixed instrument Lorentzian from the
    diffusing Gaussian, so the recovered width is the Gaussian component
    sigma_G; MSD(t) = sigma_G^2(t) - sigma_G^2(0).
    """

    gamma: float = 0.3          # Lorentzian HWHM, in sigma_0 units (fixed PSF)
    fit_gamma: bool = False     # if True, gamma is a free fit parameter too
    name: str = "voigt"

    def noise_free_series(self, exp: Experiment) -> np.ndarray:
        check_spreading_peak(exp, self)
        x = exp.x
        return np.array([
            _voigt_peaknorm(x, a, exp.mean, np.sqrt(v), self.gamma)
            for a, v in zip(exp.amplitude, nominal_sigma2_of(exp))
        ])

    def fit_sigma2(self, x: np.ndarray, y: np.ndarray) -> FrameFit:
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        if (unusable := _unusable_frame(x, y)) is not None:
            return unusable
        span = float(x[-1] - x[0])
        sg_min = span / x.size           # ~ one pixel
        sg_max = 0.45 * span
        sg0 = max(min(span / 8.0, sg_max), 2 * sg_min)
        amp0 = float(np.max(np.abs(y))) or 1.0
        mean0 = float(x[int(np.argmax(y))])

        if self.fit_gamma:
            def model(xx, amp, mean, sg, gam):
                return _voigt_peaknorm(xx, amp, mean, sg, gam)
            p0 = [amp0, mean0, sg0, self.gamma]
            lo = [0.0, x[0], sg_min, sg_min]
            hi = [2 * amp0, x[-1], sg_max, sg_max]
            roles = ("amplitude", "position", "length", "length")
        else:
            def model(xx, amp, mean, sg):
                return _voigt_peaknorm(xx, amp, mean, sg, self.gamma)
            p0 = [amp0, mean0, sg0]
            lo = [0.0, x[0], sg_min]
            hi = [2 * amp0, x[-1], sg_max]
            roles = ("amplitude", "position", "length")

        try:
            popt = _curve_fit_scaled(model, x, y, p0=p0, bounds=(lo, hi), roles=roles,
                                     maxfev=10000)
            sigma_g = float(popt[2])
            amp = float(popt[0])
            ok = True
        except (RuntimeError, ValueError):
            sigma_g, amp, ok = sg0, amp0, False

        at_wall = sigma_g <= 2 * sg_min
        return FrameFit(sigma2=sigma_g ** 2, amplitude=amp,
                        at_wall=bool(at_wall), ok=ok)


# --------------------------------------------------------------------------
# Generalized Gaussian -- tunable shape exponent (matches fft-cnr's family)
# --------------------------------------------------------------------------
def _genstd_sigma2_factor(p: float) -> float:
    """Mean squared width of exp(-0.5 |z|^p) as a density, in units of the scale s^2.

    For a profile A * exp(-0.5 |(x-c)/s|^p), the second central moment is
    s^2 * 2^(2/p) * Gamma(3/p) / Gamma(1/p).  Equals 1 at p = 2 (Gaussian).
    """
    return float(2.0 ** (2.0 / p) * _gamma(3.0 / p) / _gamma(1.0 / p))


def _gen_gaussian(x: np.ndarray, amp: float, mean: float,
                  scale: float, shape: float) -> np.ndarray:
    """Generalized-Gaussian profile, peak-normalised to ``amp``."""
    z = np.abs((x - mean) / scale)
    return amp * np.exp(-0.5 * z ** shape)


@dataclass
class GeneralizedGaussianModel:
    """Profile ``A exp(-0.5 |(x-c)/s|^p)`` with shape exponent ``p``.

    p = 2 recovers the Gaussian; p < 2 is heavy-tailed (sharp peak, fat
    tails); p > 2 is flat-topped.  This is the profile family fitted by
    ``fft-cnr`` -- the handle for non-Gaussian transport.  The mean squared
    width is s^2 * factor(p); the fit recovers the scale s with p held
    fixed at the known transport shape.
    """

    shape: float = 2.0          # p
    name: str = "generalized_gaussian"

    @property
    def sigma2_factor(self) -> float:
        return _genstd_sigma2_factor(self.shape)

    def _scale_for_sigma2(self, sigma2: np.ndarray) -> np.ndarray:
        return np.sqrt(np.asarray(sigma2, float) / self.sigma2_factor)

    def noise_free_series(self, exp: Experiment) -> np.ndarray:
        check_spreading_peak(exp, self)
        x = exp.x
        scales = self._scale_for_sigma2(nominal_sigma2_of(exp))
        return np.array([
            _gen_gaussian(x, a, exp.mean, s, self.shape)
            for a, s in zip(exp.amplitude, scales)
        ])

    def fit_sigma2(self, x: np.ndarray, y: np.ndarray) -> FrameFit:
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        if (unusable := _unusable_frame(x, y)) is not None:
            return unusable
        span = float(x[-1] - x[0])
        s_min = span / x.size
        s_max = 0.45 * span
        s0 = max(min(span / 8.0, s_max), 2 * s_min)
        amp0 = float(np.max(np.abs(y))) or 1.0
        mean0 = float(x[int(np.argmax(y))])

        def model(xx, amp, mean, scale):
            return _gen_gaussian(xx, amp, mean, scale, self.shape)

        try:
            p0 = [amp0, mean0, s0]
            lower = [0.0, x[0], s_min]
            upper = [2 * amp0, x[-1], s_max]
            popt = _curve_fit_scaled(model, x, y, p0=p0, bounds=(lower, upper),
                                     roles=("amplitude", "position", "length"),
                                     maxfev=10000)
            scale = float(popt[2])
            amp = float(popt[0])
            ok = True
        except (RuntimeError, ValueError):
            scale, amp, ok = s0, amp0, False

        at_wall = scale <= 2 * s_min
        sigma2 = scale ** 2 * self.sigma2_factor
        return FrameFit(sigma2=sigma2, amplitude=amp,
                        at_wall=bool(at_wall), ok=ok)


# --------------------------------------------------------------------------
# Moment estimator -- a width estimator with no fit bound
# --------------------------------------------------------------------------
@dataclass
class MomentModel:
    """Moment-based width estimator, with no fit bound.

    Instead of a bounded curve fit, the mean squared width is the discrete
    second central moment of the (background-subtracted) profile. Nothing
    bounds it below, so it can return a *negative* mean squared width (cf.
    Vestergaard's covariance-based estimator of D, which can also return
    negative values). Its numerator and denominator are linear in the data,
    but the estimate is their ratio, taken about an estimated centroid, so it
    still carries a bias of order 1/CNR^2, the same order as a fitted width's;
    the package applies no correction to it. The larger cost is variance: the
    x^2 weighting amplifies tail noise, and the ratio becomes unstable where
    the total intensity passes through zero at low CNR.

    The centroid is estimated, but the window and its edge baseline are fixed
    and symmetric about x = 0, so the estimator assumes the profile sits near
    the window's centre, which the simulation guarantees; a production
    implementation would centre the window on the profile.
    ``noise_free_series`` reuses the Gaussian profile -- the moment
    estimator is the *estimator* under test, applied to ordinary Gaussian
    data.
    """

    name: str = "moment"
    edge_frac: float = 0.1       # fraction of pixels each side used for baseline

    def noise_free_series(self, exp: Experiment) -> np.ndarray:
        return _gaussian_series(exp)

    def fit_sigma2(self, x: np.ndarray, y: np.ndarray) -> FrameFit:
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        if (unusable := _unusable_frame(x, y)) is not None:
            return unusable
        n = x.size
        edge = max(1, int(self.edge_frac * n))
        baseline = 0.5 * (y[:edge].mean() + y[-edge:].mean())
        ys = y - baseline                       # may be negative (noise)

        total = float(ys.sum())
        amp = float(np.nanmax(y))
        if not np.isfinite(total) or total <= 0.0:
            # Negative/zero total signal: a noise-dominated frame, unusable.
            return FrameFit(sigma2=np.nan, amplitude=amp,
                            at_wall=False, ok=False)

        mean = float(np.sum(ys * x) / total)
        sigma2 = float(np.sum(ys * (x - mean) ** 2) / total)
        # The moment estimator is not bounded below.
        return FrameFit(sigma2=sigma2, amplitude=amp,
                        at_wall=False, ok=True)


# --------------------------------------------------------------------------
# Unbounded Gaussian -- the same shape-matched fit with the wall removed
# --------------------------------------------------------------------------
def _gaussian_precision(x: np.ndarray, mu: float, b: float,
                        amp: float) -> np.ndarray:
    """Gaussian parameterised by its *precision* ``b = 1 / sigma^2``.

    ``b > 0`` is the ordinary peaked Gaussian; ``b = 0`` is a flat line; ``b <
    0`` is convex (largest at the window edges). Unlike a parameterisation by
    the mean squared width -- which has an essential singularity at
    ``sigma^2 = 0`` that the optimiser cannot cross, so "removing the lower
    bound" on the mean squared width is illusory -- the precision passes
    *smoothly* through zero, so the fit genuinely has no wall. The exponent is
    clipped from above so the convex ``b < 0`` branch cannot overflow.
    """
    return amp * np.exp(np.minimum(-0.5 * b * (x - mu) ** 2, 50.0))


class UnboundedGaussianModel:
    """Gaussian width fit with the positivity wall removed (precision-fitted).

    This is the head-to-head comparator for the ``subtract`` correction: the
    *same* shape-matched Gaussian, fitted in the precision parameter
    ``b = 1 / sigma^2`` so the fitted mean squared width ``1 / b`` can take any
    sign. Its sampling distribution is therefore not folded at zero, which is
    the standard premise behind "an unconstrained fit needs no bias
    correction". The question it answers is "is the correction even needed?".

    The precision is bounded symmetrically to ``+/- 1 / sigma2_min`` (sigma2_min ~ one
    pixel squared), with the reported mean squared width ``1 / b`` clipped to
    ``+/- span^2`` near ``b = 0``. Parameterising by the mean squared width is
    deliberately avoided: ``sigma^2 = 0`` is an essential singularity of the
    profile, an implicit wall the optimiser will not cross, so an "unbounded"
    fit of the mean squared width cannot actually reach negative values.

    Finding (``experiments/estimator-comparison/unbounded_fit_comparison.py``):
    from per-frame CNR ~1.5 up this fit is identical to the bounded one, because
    the wall never binds. Both still carry the same upward bias (mean fitted
    mean squared width 1.038, 1.016, 1.010 sigma_0^2 at CNR 1.52, 2.0, 2.6,
    against 1.0), which the correction removes: there the wall question is moot,
    the correction is not. In the bias-prone band (per-frame CNR < ~1.5)
    removing the bound only *partly* debiases the mean (at CNR 0.52 the average
    fitted mean squared width falls from 2.64 to 1.76 sigma_0^2, still well
    above the nominal 1.0), and its spread, though smaller than the bounded
    fit's, stays large (SD 5.97 against 10.06 sigma_0^2 at CNR 0.52), because
    even without a wall a nonlinear shape-matched fit overwhelmingly returns a
    positive width: a localised positive noise bump fits better than a global
    convex trend, so negative mean squared widths stay rare. The unbounded fit
    is therefore not a substitute for the correction. The estimator is
    Gaussian-specific (a signed precision has no clean meaning for the Voigt or
    generalized-Gaussian shape); the shape-general unbounded counterpart is the
    catastrophically noisy :class:`MomentModel` (the ratio of two sums that are
    linear in the data), which is the one estimator that does robustly admit
    negative mean squared widths. """

    name = "unbounded_gaussian"

    def noise_free_series(self, exp: Experiment) -> np.ndarray:
        return _gaussian_series(exp)

    def fit_sigma2(self, x: np.ndarray, y: np.ndarray) -> FrameFit:
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        if (unusable := _unusable_frame(x, y)) is not None:
            return unusable
        span = float(x[-1] - x[0])

        sigma2_max = span ** 2
        sigma2_min = (span / x.size) ** 2
        b_max = 1.0 / sigma2_min               # ~ a one-pixel spike
        b0 = 1.0 / (span / 4.0) ** 2        # precision of the broad guess

        margin = 0.3 * span
        central = (x >= x[0] + margin) & (x <= x[-1] - margin)
        idx = np.where(central)[0]
        if idx.size:
            mu0 = float(x[idx][int(np.argmax(np.abs(y[idx])))])
        else:
            mu0 = float(x[int(np.argmax(np.abs(y)))])
        amp_max = float(np.max(np.abs(y))) or 1.0

        p0 = [mu0, b0, amp_max]
        lower = [x[0] + margin, -b_max, 0.0]
        upper = [x[-1] - margin, b_max, 2.0 * amp_max]
        try:
            popt = _curve_fit_scaled(_gaussian_precision, x, y, p0=p0,
                                     bounds=(lower, upper),
                                     roles=("position", "length^-2", "amplitude"),
                                     maxfev=5000)
            b, amp = float(popt[1]), float(popt[2])
            ok = True
            sigma2 = float(np.clip(1.0 / b, -sigma2_max, sigma2_max)) if b != 0.0 \
                else sigma2_max
        except (RuntimeError, ValueError):
            sigma2, amp, ok = (span / 4.0) ** 2, amp_max, False

        # No wall: the precision passes smoothly through zero, so there is no
        # lower bound to be pinned against.
        return FrameFit(sigma2=sigma2, amplitude=amp, at_wall=False, ok=ok)


# --------------------------------------------------------------------------
# Constant baseline -- a model's width fit plus a free constant
# --------------------------------------------------------------------------
# The models with a fixed profile shape: the bases ConstantBaselineModel takes
# and the models whose noise-free profile can serve as the series CNR's
# template (a VoigtModel only with a fixed gamma).
_FIXED_SHAPE_BASES = (GaussianModel, VoigtModel, GeneralizedGaussianModel)


def _require_fixed_shape(base, role: str) -> None:
    """Raise TypeError unless ``base`` has a fixed profile shape.

    A fitted shape parameter (a Voigt's free gamma) moves with the noise, so
    neither a constant-baseline fit nor a template from the other frames can
    hold it fixed. ``role`` names what the caller needs the shape for.
    """
    if isinstance(base, VoigtModel) and base.fit_gamma:
        raise TypeError(f"{role} needs a VoigtModel with a fixed gamma")
    if not isinstance(base, _FIXED_SHAPE_BASES):
        raise TypeError(f"{role} needs a GaussianModel, VoigtModel or "
                        f"GeneralizedGaussianModel, not {type(base).__name__}")


@dataclass(frozen=True)
class ConstantBaselineModel:
    """A profile model whose width fit also fits a free, unbounded constant baseline.

    A measurement rarely knows its baseline, so the width fit may carry a
    constant: ``y = profile(x; amplitude, centre, sigma2) + c``. The constant
    raises the variance of the fitted width, so the noise bias differs from the
    three-parameter fit's: a calibration for this model must be built with this
    model (``calibrate_d_free(..., model=ConstantBaselineModel(base))``), and
    the lookup of the three-parameter fit does not apply. The package ships no
    calibration tables for it.

    The fit is the base model's fit with its starting values, fallback and
    width and centre bounds, plus the constant, fitted to the profile minus its
    median with the constant started at 0. Like the base fits, it works on the
    profile and its parameters scaled to order one; the constant is in the
    profile's units, so it is scaled like the amplitude, and the fit gives the
    same width whatever the units of the data. The amplitude's upper bound differs:
    it is twice the profile's range (max - min), not the base fits' twice
    max|y|, so that it does not move with the baseline and does not cut off the
    peak on a narrow window (see ``_constant_fit_amplitude_bound``). The bound
    form matters even where neither bound binds, because scipy's bounded
    least-squares solver ('trf') scales each parameter by its distance to its
    bounds, so the bound changes the optimiser's path and where it stops within
    its tolerance: fits made with the base fits' bound form differ slightly
    from these, little at moderate per-frame CNR and more far below it.
    The optimiser then sees the same residuals from the same start whatever
    constant the data carry, so the fitted mean squared width is unchanged, to
    rounding, by a constant added to the profile, and a calibration made at
    zero baseline serves any constant baseline. (Carrying the median in the
    constant instead would move where the optimiser's step-size test stops it
    on the flat objectives of low-CNR frames.)

    Supported bases: :class:`GaussianModel` (with or without ``max_sigma2``),
    :class:`VoigtModel` with a fixed ``gamma``, and
    :class:`GeneralizedGaussianModel`. The noise-free series is the base
    model's, at zero baseline.

    The fitted constant is a nuisance parameter: ``fit_sigma2`` returns a
    :class:`~width_debias.fit.FrameFit` like every other model and discards
    it. A caller who needs it calls :meth:`fit_with_constant`, which returns
    ``(FrameFit, constant)`` from the same fit; the rest of the package uses
    only ``fit_sigma2``.

    When to use it: only where the data carry a background that cannot be
    removed beforehand, on wide records (see below), and then with a higher
    per-frame cutoff than the three-parameter fit needs in any unweighted fit.
    The free constant multiplies the fitted mean squared width's variance by
    1.13 to 1.34, by shape, and near the cutoff it lets more fits run away. In
    a forthcoming study (records as wide as the default
    :class:`~width_debias.simulate.Experiment` window, anomalous transport),
    fits with the constant ran away to several times the nominal mean squared
    width more often than the three-parameter fits on the last, lowest-CNR
    frames, and their calibrated bias there was far larger. In an unweighted
    fit of the anomalous exponent to the averaged trajectory, a sizeable share
    of the fits with the constant stopped at their start value or a bound when
    the per-frame cutoff was at the bottom of the correctable range, none when
    it was moderately higher, and none of the three-parameter fits at any
    cutoff tested (a post hoc result, scored with the nominal per-frame CNR).
    The amplitude bound is not the cause: the base fits' form on the
    median-subtracted profile, twice max|y - median(y)| (the median bound),
    behaved the same.
    Calibrated weights (``msd_and_weights``) make frames near the cutoff nearly
    weightless, so a weighted fit of D does not show the effect: with the
    constant in both fits the correction at the series CNR agreed with the one
    at the nominal CNR within the combined standard error for
    single-exponential decay, with either amplitude bound. The Voigt and
    generalized-Gaussian profiles were scored only with the median bound.

    On narrow records the free constant is not usable. On records about as
    narrow as the window recommended for the single-frame CNR
    (:func:`width_debias.cnr.per_frame_cnr`), with small spots (a few samples
    standard deviation) and mean squared width growing several-fold over the
    series, the same study found the root-mean-square error of one
    measurement's D clearly larger with the constant than without it in every
    cell tested; with the constant, the
    correction at the series CNR read well above the one at the nominal
    per-frame CNR in a sizeable share of cells at large D when the peak fell
    as in a cut through the centre of a spreading spot (but not when it fell by
    the decay alone), and an unweighted fit read several times the nominal D.
    The series CNR with the constant was still uncorrelated with the width
    error to first order under white noise.
    With the three-parameter fit, weights and the subtraction at the series
    CNR held every cell mean of D close to the nominal D from a low initial
    CNR. So on such records, remove the background beforehand and use the
    three-parameter fit. That result covers centred Gaussian spots on a flat
    baseline, its three-parameter results carry evaluation standard errors
    only, and no record width between these narrow records and the default
    ``Experiment`` window was tested, so it sets no threshold between them.

    When the series CNR (:func:`width_debias.cnr.series_cnr`) is used with
    this model, its amplitude fit carries the constant too; the width fit and
    the amplitude fit must both carry the constant, or neither.
    """

    base: GaussianModel | VoigtModel | GeneralizedGaussianModel

    def __post_init__(self):
        _require_fixed_shape(self.base, "ConstantBaselineModel")

    @property
    def name(self) -> str:
        return f"{self.base.name}_constant"

    def noise_free_series(self, exp: Experiment) -> np.ndarray:
        return self.base.noise_free_series(exp)

    def fit_sigma2(self, x: np.ndarray, y: np.ndarray) -> FrameFit:
        return self.fit_with_constant(x, y)[0]

    def fit_with_constant(self, x: np.ndarray, y: np.ndarray) -> tuple[FrameFit, float]:
        """The width fit and the fitted constant, in the profile's units.

        The constant is the fitted constant plus the median subtracted before
        the fit; NaN for an unusable profile, and the median for a failed fit
        (whose fallback width is the base model's broad guess).
        """
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        if (unusable := _unusable_frame(x, y)) is not None:
            return unusable, float("nan")
        median = float(np.median(y))
        residual = y - median
        amp_hi = _constant_fit_amplitude_bound(y)
        if isinstance(self.base, GaussianModel):
            fit, constant = _fit_gaussian_constant(x, residual, self.base.max_sigma2, amp_hi)
        elif isinstance(self.base, VoigtModel):
            fit, constant = _fit_shape_constant(
                x, residual, lambda xx, amp, mean, s: _voigt_peaknorm(
                    xx, amp, mean, s, self.base.gamma), 1.0, amp_hi)
        else:
            fit, constant = _fit_shape_constant(
                x, residual, lambda xx, amp, mean, s: _gen_gaussian(
                    xx, amp, mean, s, self.base.shape), self.base.sigma2_factor, amp_hi)
        return fit, constant + median


def _constant_fit_amplitude_bound(y: np.ndarray) -> float:
    """Upper bound on the amplitude of a fit with a free constant: twice the profile's range.

    Taken on the raw profile ``y``, as the reference fits regenerated from a
    forthcoming study take it; the package's scaled fit reproduces
    those unscaled fits within 5e-5 of the mean squared width from nominal CNR
    2 up.

    The range, max - min, does not change when a constant is added to the
    profile, so neither does the bound, and the fit stays equivariant. It
    bounds the peak above its baseline wherever the window reaches the
    profile's tails. The base fits' bound, twice max|y|, would not serve: taken
    on the median-subtracted profile it falls below the peak on a narrow
    window, where the median sits well above the baseline (on a noise-free
    Gaussian on a window of +/-2 sigma with a constant of 0.3 it pinned the
    amplitude and returned too small a mean squared width), and taken on the raw
    profile it moves with an added constant. The range bound binds only when
    the window edges sit above about half the peak (narrower than about
    +/-1.2 sigma for a Gaussian), where a width fit has no meaning.
    """
    return 2.0 * (float(np.ptp(y)) or 1.0)


# The constant is in the profile's units, so it scales with the amplitude:
# _curve_fit_scaled divides it by the profile's peak like the amplitude.
_GAUSSIAN_CONSTANT_ROLES = ("position", "length^2", "amplitude", "amplitude")
_SHAPE_CONSTANT_ROLES = ("amplitude", "position", "length", "amplitude")


def _fit_gaussian_constant(x: np.ndarray, r: np.ndarray, max_sigma2: float | None,
                           amp_hi: float) -> tuple[FrameFit, float]:
    """:func:`~width_debias.fit.fit_sigma2` plus a constant, on a median-subtracted profile."""
    n = x.size
    span = float(x[-1] - x[0])
    sigma2_min = (span / n) ** 2
    sigma2_max = span ** 2 if max_sigma2 is None else float(max_sigma2)
    sigma2_0 = min(max((span / 4.0) ** 2, 4.0 * sigma2_min), 0.9 * sigma2_max)
    margin = 0.3 * span
    idx = np.where((x >= x[0] + margin) & (x <= x[-1] - margin))[0]
    mu0 = (float(x[idx][int(np.argmax(np.abs(r[idx])))]) if idx.size
           else float(x[int(np.argmax(np.abs(r)))]))
    amp_max = float(np.max(np.abs(r))) or 1.0

    def model(xx, mu, sigma2, amp, base):
        return amp * np.exp(-0.5 * (xx - mu) ** 2 / sigma2) + base

    try:
        popt = _curve_fit_scaled(model, x, r, p0=[mu0, sigma2_0, amp_max, 0.0],
                                 bounds=([x[0] + margin, sigma2_min, 0.0, -np.inf],
                                         [x[-1] - margin, sigma2_max, amp_hi, np.inf]),
                                 roles=_GAUSSIAN_CONSTANT_ROLES, maxfev=5000)
        sigma2, amp, constant, ok = float(popt[1]), float(popt[2]), float(popt[3]), True
    except (RuntimeError, ValueError):
        sigma2, amp, constant, ok = sigma2_0, amp_max, 0.0, False
    return (FrameFit(sigma2=sigma2, amplitude=amp, at_wall=bool(sigma2 <= 2.0 * sigma2_min), ok=ok),
            constant)


def _fit_shape_constant(x: np.ndarray, r: np.ndarray, profile, sigma2_factor: float,
                        amp_hi: float) -> tuple[FrameFit, float]:
    """The Voigt or generalized-Gaussian fit (fixed shape) plus a constant.

    ``profile(x, amp, mean, s)`` is the peak-normalised shape at width
    parameter ``s`` (sigma_G for Voigt, the scale for the generalized
    Gaussian); the mean squared width is ``s**2 * sigma2_factor``.
    """
    span = float(x[-1] - x[0])
    s_min = span / x.size
    s_max = 0.45 * span
    s0 = max(min(span / 8.0, s_max), 2 * s_min)
    amp0 = float(np.max(np.abs(r))) or 1.0
    mean0 = float(x[int(np.argmax(r))])

    def model(xx, amp, mean, s, base):
        return profile(xx, amp, mean, s) + base

    try:
        popt = _curve_fit_scaled(model, x, r, p0=[amp0, mean0, s0, 0.0],
                                 bounds=([0.0, x[0], s_min, -np.inf],
                                         [amp_hi, x[-1], s_max, np.inf]),
                                 roles=_SHAPE_CONSTANT_ROLES, maxfev=10000)
        s, amp, constant, ok = float(popt[2]), float(popt[0]), float(popt[3]), True
    except (RuntimeError, ValueError):
        s, amp, constant, ok = s0, amp0, 0.0, False
    return (FrameFit(sigma2=s ** 2 * sigma2_factor, amplitude=amp,
                     at_wall=bool(s <= 2 * s_min), ok=ok), constant)


# --------------------------------------------------------------------------
# The spreading peak's Lorentzian half-width
# --------------------------------------------------------------------------
def lorentzian_hwhm(model) -> float:
    """Lorentzian half-width of the profile a model draws: a VoigtModel's ``gamma``, else 0.

    The class decides, not an attribute name: another model may use ``gamma``
    for something else, so a model that draws a Voigt profile is checked as one
    only if it subclasses :class:`VoigtModel`. A :class:`ConstantBaselineModel`
    draws its base model's profile, so its half-width is the base model's; a
    ``base`` attribute on any other class is not read. Provisional: expected
    to change when each model supplies its own peak (issue #27).
    """
    if isinstance(model, VoigtModel):
        return float(model.gamma)
    if isinstance(model, ConstantBaselineModel):
        return lorentzian_hwhm(model.base)
    return 0.0


def check_spreading_peak(exp, model) -> None:
    """Refuse a spreading peak computed for a profile other than the one ``model`` draws.

    With ``exp.spread_dims`` set, the peak falls as the unit-area peak of the
    profile, which for the Voigt profile depends on its Lorentzian half-width,
    so ``exp.psf_hwhm`` must equal :func:`lorentzian_hwhm` of the model. The
    models that draw a Voigt or generalized-Gaussian profile call this; the
    Gaussian ones check through :func:`width_debias.simulate.noise_free_series`;
    :func:`~width_debias.montecarlo.run_ensemble` and the Fisher bounds call it
    for any model. Provisional: expected to change when each model supplies its
    own peak (issue #27); callers need not call it themselves.
    """
    _require_psf_hwhm(exp, lorentzian_hwhm(model), getattr(model, "name", type(model).__name__))


# Convenience registry for scripts that select a model by name.
MODELS = {
    "gaussian": GaussianModel,
    "voigt": VoigtModel,
    "generalized_gaussian": GeneralizedGaussianModel,
    "moment": MomentModel,
    "unbounded_gaussian": UnboundedGaussianModel,
}
_CONSTANT_SUFFIX = "+constant"


def model_from_spec(spec: str):
    """Build a profile model from a ``name`` or ``name:shape`` string.

    ``"generalized_gaussian"`` alone gives the default shape p = 2, which is a
    Gaussian profile fitted by scale -- it does not test a non-Gaussian shape.
    A validation of the generalized-Gaussian family must name the exponent,
    e.g. ``"generalized_gaussian:1.5"`` (heavy-tailed) or
    ``"generalized_gaussian:4"`` (flat-topped). Scripts pass the spec string
    (not the model) to worker processes, so it must rebuild the same model.

    A ``+constant`` suffix wraps the model in :class:`ConstantBaselineModel`,
    whose width fit carries a free constant baseline, e.g.
    ``"voigt+constant"`` or ``"generalized_gaussian:1.5+constant"``.
    """
    if spec.endswith(_CONSTANT_SUFFIX):
        return ConstantBaselineModel(model_from_spec(spec[:-len(_CONSTANT_SUFFIX)]))
    name, _, shape = spec.partition(":")
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    if not shape:
        return MODELS[name]()
    if name != "generalized_gaussian":
        raise ValueError(f"only generalized_gaussian takes a shape, got {spec!r}")
    return MODELS[name](shape=float(shape))


def spec_tag(spec: str) -> str:
    """File-name tag for a model spec: ``generalized_gaussian:1.5`` -> ``..._p1.5``.

    A ``+constant`` suffix adds ``_constant``.
    """
    if spec.endswith(_CONSTANT_SUFFIX):
        return spec_tag(spec[:-len(_CONSTANT_SUFFIX)]) + "_constant"
    name, _, shape = spec.partition(":")
    return f"{name}_p{float(shape):g}" if shape else name


# Former names (deprecated); each warns and gives the same result.
from ._deprecation import (bridge_former_names, rename_pickled_attributes,  # noqa: E402
                           renamed_attribute, renamed_kwargs, renamed_method)

for _model in (GaussianModel, VoigtModel, GeneralizedGaussianModel, MomentModel,
               UnboundedGaussianModel, ConstantBaselineModel):
    _model.fit_variance = renamed_method("fit_variance", "fit_sigma2")
del _model
GaussianModel.__init__ = renamed_kwargs({"max_var": "max_sigma2"})(GaussianModel.__init__)
GaussianModel.max_var = renamed_attribute("max_var", "max_sigma2")
GeneralizedGaussianModel.var_factor = renamed_attribute("var_factor", "sigma2_factor")
rename_pickled_attributes(GaussianModel, {"max_var": "max_sigma2"})
for _model in (GaussianModel, VoigtModel, GeneralizedGaussianModel, MomentModel,
               UnboundedGaussianModel, ConstantBaselineModel):
    bridge_former_names(_model, {"fit_variance": "fit_sigma2"})
del _model
bridge_former_names(GeneralizedGaussianModel, {"var_factor": "sigma2_factor"})
