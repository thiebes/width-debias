"""Per-frame width estimation and the MSD -> D linear fit.

This is the fitting hierarchy that the weighting scheme acts on:

1. Each spatial profile is fit with a Gaussian to estimate its mean squared
   width.
2. The MSD curve, MSD(t) = sigma^2(t) - sigma^2(0), is fit linearly; the
   slope is 2 D.

A width fitted to a noisy profile scatters about the true width, so its
square, the fitted mean squared width, exceeds the true one on average by the
width's estimation variance. Carried through the MSD slope, that bias inflates
D. The mean squared width is bounded below (about one pixel squared). Above a
per-frame CNR of about 1.5 the bounded and unbounded fits agree, so the bound
plays no part in the bias. Between about 1 and 1.5 the two fits begin to
differ, although the bound still carries negligible mass (see
:class:`~width_debias.models.UnboundedGaussianModel`); below a per-frame CNR
of about 1, noise can throw a fit to a broad profile and the fitted mean
squared width becomes right-skewed.

The fitting here mirrors the validated DICE engine (Thiebes & Grumstrup, JCP
2024): the mean squared width is fit directly with a wide lower-to-upper
bound, and a fit that fails to converge falls back to a fixed broad guess
rather than being discarded -- discarding the failures would quietly delete
the upper tail that carries the bias.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit


def _gaussian_sigma2(x: np.ndarray, mu: float, sigma2: float, amp: float) -> np.ndarray:
    """Gaussian parameterised by its mean squared width; the fit estimates sigma^2."""
    return amp * np.exp(-0.5 * (x - mu) ** 2 / sigma2)


@dataclass(frozen=True)
class FrameFit:
    sigma2: float       # fitted mean squared width, sigma_hat^2
    amplitude: float      # fitted peak amplitude
    at_wall: bool         # True if sigma_hat^2 was pinned near the lower bound
    ok: bool              # True if the optimiser converged


def _unusable_frame(x: np.ndarray, y: np.ndarray) -> FrameFit | None:
    """NaN for a profile with a non-finite pixel, else ``None``.

    Such a profile is unusable, not a failed fit: the broad fallback guess
    would turn it into a finite mean squared width that every downstream step
    trusts, whereas NaN propagates and :func:`fit_D` drops the frame.
    """
    if np.all(np.isfinite(x)) and np.all(np.isfinite(y)):
        return None
    return FrameFit(sigma2=np.nan, amplitude=np.nan, at_wall=False, ok=False)


class FitStalledWarning(UserWarning):
    """A width fit stopped within one step of its start.

    The solver took its start, or a single step from it, as converged. The fit
    still returns the width where the solver stopped, with ``ok`` True, but that
    width is unlikely to be the least-squares width. None of the profiles
    tried stalls once scaled (:func:`_curve_fit_scaled`): noisy profiles from
    per-frame CNR 0.1 up, pure noise, spikes, steps, and constant, negative or
    edge peaks. A stall therefore means the solver did not move, and its width
    should not be used. To find the frame, fit inside
    ``warnings.catch_warnings(record=True)`` with
    ``warnings.simplefilter("always", FitStalledWarning)`` (the default filter
    records a warning once per code line, so only the first stall in a loop),
    or turn the warning into an error with
    ``warnings.simplefilter("error", FitStalledWarning)``; neither reaches the
    worker processes of :func:`~width_debias.montecarlo.run_ensemble`.

    The warning catches only such gross stalls. Fitted unscaled, a noise-free
    Gaussian of mean squared width 1 at peak 3e-5 stops after two evaluations
    at 5.5, which would warn; at peak 1e-4 it stops after six at 1.0043, which
    would not.
    """


# How each fitted parameter scales with the data: the solver works on the
# parameter divided by this unit (a position also has the window mid-point
# subtracted), so every parameter is of order one whatever the units.
_PARAMETER_UNITS = {
    "amplitude": lambda peak, span: peak,
    "position": lambda peak, span: span,
    "length": lambda peak, span: span,
    "length^2": lambda peak, span: span ** 2,
    "length^-2": lambda peak, span: span ** -2.0,
}


def _curve_fit_scaled(f, x: np.ndarray, y: np.ndarray, *, p0: list[float],
                      bounds: tuple[list[float], list[float]], roles: tuple[str, ...],
                      maxfev: int) -> np.ndarray:
    """``curve_fit`` of ``f`` with the profile and every parameter scaled to
    order one; returns the fitted parameters in the data's units.

    ``curve_fit``'s gradient tolerance is absolute, and its step tolerance
    compares a step with the size of the whole parameter vector. On a profile
    whose values are small in their own units (a differential signal of 1e-4,
    say) the gradient is small and the fit stops before it converges; with
    lengths in metres a width of 1e-12 m^2 is lost next to an amplitude of
    order one. Dividing the profile by its largest absolute value, and each
    parameter by its unit in ``roles`` (one of ``amplitude``, ``position``,
    ``length``, ``length^2`` or ``length^-2`` per parameter, from the profile's
    peak and the window's span; a position also has the window mid-point
    subtracted), gives the solver the same problem whatever the units. ``f`` is
    still evaluated in the data's units, so a model with a fixed length (the
    Lorentzian half-width of a Voigt profile, say) needs no change. The scaling
    assumes ``f`` is proportional to its amplitude parameter and carries no
    fixed offset in the profile's units; a free constant baseline is allowed
    when it takes the role ``amplitude``, since it scales with the profile.

    A fit that stops within one step of its start warns with
    :class:`FitStalledWarning`. Errors from ``curve_fit`` propagate to the
    caller, which falls back to its start.
    """
    if len(roles) != len(p0):
        # A ValueError here would be taken by the callers for a failed fit.
        raise TypeError(f"{len(roles)} roles for {len(p0)} parameters")
    peak = float(np.max(np.abs(y))) or 1.0
    # The span's size only: a descending axis keeps the bounds' order, so its
    # fits fall back as they do unscaled.
    span = abs(float(x[-1] - x[0])) or 1.0
    mid = 0.5 * float(x[0] + x[-1])
    unit = np.array([_PARAMETER_UNITS[role](peak, span) for role in roles])
    offset = np.array([mid if role == "position" else 0.0 for role in roles])
    lower, upper = bounds

    def to_solver(params):
        return (np.asarray(params, float) - offset) / unit

    def scaled_model(_, *solver_params):
        return f(x, *(np.asarray(solver_params) * unit + offset)) / peak

    solver_popt, _, info, _, _ = curve_fit(
        scaled_model, x, y / peak, p0=to_solver(p0),
        bounds=(to_solver(lower), to_solver(upper)), maxfev=maxfev, full_output=True)
    nfev = int(info["nfev"])
    if nfev <= 2:
        warnings.warn(FitStalledWarning(
            f"the width fit stopped within one step of its start ({nfev} "
            f"evaluation{'' if nfev == 1 else 's'}); the width it returns is "
            "unlikely to be the least-squares width"), stacklevel=2)
    return np.asarray(solver_popt) * unit + offset


def fit_sigma2(x: np.ndarray, y: np.ndarray,
                 max_sigma2: float | None = None) -> FrameFit:
    """Fit a single noisy profile with a Gaussian; return its mean squared width.

    The mean squared width is bounded to ``[~1 pixel^2, sigma2_max]``.  A failed
    fit falls back to the broad initial guess (the DICE convention) so that the
    heavy upper tail of the distribution of sigma_hat^2 is preserved, not
    silently pruned.

    ``max_sigma2`` sets the upper bound on the fitted mean squared width. The
    default (``None``) uses ``span^2`` -- the full field of view, so the
    fit may return a width as large as the whole window. That is too loose when
    the output window is sized far wider than the spot: at low CNR the optimiser
    walks out to the bound on noise, the distribution of the fitted mean squared
    width becomes heavy-tailed, and any mean-based bias calibration built on it
    inflates and destabilises. Pass an explicit physical cap -- e.g.
    ``(G * sigma0) ** 2`` for a maximum credible width growth
    ``G = sigma_max / sigma0`` -- to bound the wandering near the real width.
    The bound must be **identical** in the calibration and the application
    fit, or the ``sigma2_bias`` subtraction is mismatched.

    The profile, its axis and the parameters are scaled to order one for the
    fit (:func:`_curve_fit_scaled`), so the width does not depend on the units
    of the signal or of the length axis.

    A profile with a non-finite pixel returns NaN (see :func:`_unusable_frame`).
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if (unusable := _unusable_frame(x, y)) is not None:
        return unusable
    n = x.size
    span = float(x[-1] - x[0])

    sigma2_min = (span / n) ** 2          # ~ one pixel squared
    sigma2_max = span ** 2 if max_sigma2 is None else float(max_sigma2)
    # Broad initial guess / fallback; clamp inside the bounds so an explicit
    # (tighter) max_sigma2 cannot leave p0 outside curve_fit's bounds.
    sigma2_0 = min(max((span / 4.0) ** 2, 4.0 * sigma2_min), 0.9 * sigma2_max)

    # Seed the centre from the peak within the central three fifths of the window.
    margin = 0.3 * span
    central = (x >= x[0] + margin) & (x <= x[-1] - margin)
    idx = np.where(central)[0]
    if idx.size:
        mu0 = float(x[idx][int(np.argmax(np.abs(y[idx])))])
    else:
        mu0 = float(x[int(np.argmax(np.abs(y)))])
    amp_max = float(np.max(np.abs(y))) or 1.0
    amp0 = amp_max

    p0 = [mu0, sigma2_0, amp0]
    lower = [x[0] + margin, sigma2_min, 0.0]
    upper = [x[-1] - margin, sigma2_max, 2.0 * amp_max]
    try:
        popt = _curve_fit_scaled(_gaussian_sigma2, x, y, p0=p0, bounds=(lower, upper),
                                 roles=("position", "length^2", "amplitude"),
                                 maxfev=5000)
        sigma2, amp = float(popt[1]), float(popt[2])
        ok = True
    except (RuntimeError, ValueError):
        sigma2, amp, ok = sigma2_0, amp0, False

    at_wall = sigma2 <= 2.0 * sigma2_min
    return FrameFit(sigma2=sigma2, amplitude=amp, at_wall=bool(at_wall), ok=ok)


def fit_series_sigma2(x: np.ndarray, profiles: np.ndarray) -> list[FrameFit]:
    """Fit every frame in a profile sequence."""
    return [fit_sigma2(x, row) for row in profiles]


@dataclass(frozen=True)
class DFit:
    D: float              # estimated diffusion coefficient (slope / 2)
    intercept: float
    ok: bool
    D_se: float = np.nan  # covariance-based standard error of D (= SE_slope / 2):
    #                       the propagated point variances only (see fit_D)


def fit_D(times: np.ndarray, msd: np.ndarray, weights: np.ndarray) -> DFit:
    """Weighted linear fit of MSD(t); the slope is 2 D.

    ``weights`` are the per-point fit weights (w_i, proportional to 1/variance
    in the standard scheme).  Frames with zero or non-finite weight are
    dropped.  This is the single point where every weighting scheme enters.

    ``D_se`` is the textbook weighted-least-squares standard error of the slope,
    halved (D = slope / 2): ``Var(slope) = Sw / (Sw*Swtt - Swt^2)``. It is exact
    when the weights are the true inverse point-variances *and the points are
    independent*. The MSD points share the fitted ``sigma_hat^2(0)``, but with
    frame 0 weighted (as :func:`~width_debias.weights.msd_and_weights` does
    for the weighted schemes) the slope equals that of the independent widths,
    so the SE applies. With frame 0 at weight 0 the shared offset makes it too
    narrow (the interval ``experiments/coverage-interval/coverage_check.py``
    probes). The D-free calibration's per-frame variances are measured at
    sigma_0^2, so they understate the later frames' variance when D is large;
    combined with the calibration SE the nominal 0.95 interval covered 0.93 to
    0.96 of runs for D <= 0.02 sigma_0^2/tau and 0.89 to 0.95 at D = 0.1
    (``experiments/dfree-calibration/slope_fit_check.py``). For OLS-style unit
    weights it omits the residual-variance scaling and is not a calibrated SE.

    What ``D_se`` includes. It propagates the point variances the weights
    stand for through the fit: with
    :func:`~width_debias.weights.msd_and_weights` these are the lookup's
    calibrated per-frame variances of the fitted mean squared width. The
    calibration's own Monte Carlo error is a separate term,
    :func:`~width_debias.weights.calibration_D_se`, to be combined in
    quadrature. Neither term includes profile-model mismatch, curvature of the
    trajectory (a mean squared width that is not linear in time over the fit
    range), the choice of fit range, correlated or signal-dependent noise that
    the calibration does not model, or the variability between acquisitions.
    Its validity rests on the assumptions behind the calibrated variances and
    their propagation: that the calibration's noise law, geometry and profile
    model match the data, that the frames' errors are independent, and that
    the per-frame variances hold at each frame's own width (the D-free
    calibration measures them at sigma_0^2, so they understate the later
    frames' variance as the width grows). In a forthcoming study, on measured
    profiles it was well below a standard error from a leave-one-batch-out
    jackknife over the acquisition, and in simulations matched to the measured
    design its 95% interval covered the nominal D far less often than 95%,
    while in simulations of the base Gaussian design it covered close to the
    nominal rate. Check it with a simulation matched to the measurement
    (README, "On real data").
    """
    t = np.asarray(times, float)
    m = np.asarray(msd, float)
    w = np.asarray(weights, float)

    good = np.isfinite(t) & np.isfinite(m) & np.isfinite(w) & (w > 0)
    if good.sum() < 2:
        return DFit(D=np.nan, intercept=np.nan, ok=False)

    t, m, w = t[good], m[good], w[good]
    # Weighted least squares for a straight line m = a + b t.
    sw = w.sum()
    swt = (w * t).sum()
    swm = (w * m).sum()
    swtt = (w * t * t).sum()
    swtm = (w * t * m).sum()
    denom = sw * swtt - swt ** 2
    if denom == 0:
        return DFit(D=np.nan, intercept=np.nan, ok=False)
    slope = (sw * swtm - swt * swm) / denom
    intercept = (swm - slope * swt) / sw
    var_slope = sw / denom
    d_se = float(np.sqrt(var_slope) / 2.0) if var_slope > 0 else np.nan
    return DFit(D=float(slope / 2.0), intercept=float(intercept), ok=True,
                D_se=d_se)


# Former names (deprecated); each warns and gives the same result.
from ._deprecation import renamed_function, with_renamed_fields  # noqa: E402

with_renamed_fields(FrameFit, {"variance": "sigma2"})
fit_variance = renamed_function(fit_sigma2, "fit_variance", {"max_var": "max_sigma2"})
fit_series_variance = renamed_function(fit_series_sigma2, "fit_series_variance")
