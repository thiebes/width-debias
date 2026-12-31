"""Tests of the series CNR (width_debias.cnr.series_cnr) and the constant-baseline width fit.

Reference fixture ``data/series_cnr_reference.npz``: a fixture regenerated from
a forthcoming study's cells, two realizations at each of two initial
CNRs for each of the four shapes (Gaussian, Voigt, generalized-Gaussian
p = 1.5 and p = 4); the cell parameters are in the fixture's own arrays. The profiles are regenerated
from the cells' seeds; the fitted mean squared widths, the fft-cnr generalized-Gaussian
centres (fft-cnr 0.4.2) and the pooled noise level come from that study's
saved results; the expected template widths, template centres and series
CNRs are the outputs of that study's own implementation of the series CNR on
those inputs. The test passes the inputs to the package, so it does not depend
on the installed fft-cnr.

The arrays of the fit with a constant (``sigma2_offset``,
``tpl_sigma2_offset``, ``cnr_constant``; the files store the widths under the
former names ``variance``, ``tpl_variance``, ``variance_offset`` and
``tpl_variance_offset``, which the tests map) come instead from refitting the
same profiles with that study's fit with a constant under the amplitude bound
``ConstantBaselineModel`` uses, generated with numpy 2.4.2 and scipy 1.17.1
and fitted unscaled; the package, which scales the fit to order one,
reproduces them within 5e-5 of the variance from nominal CNR 2 up.
"""
from __future__ import annotations

import importlib.metadata
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import spearmanr

from width_debias import (BiasLookup, ConstantBaselineModel, Experiment,
                          GaussianModel, GeneralizedGaussianModel, MomentModel,
                          OppositeContrastWarning, UnusableCNRWarning, VoigtModel,
                          calibrate_cnr_sigma2, calibrate_d_free, model_from_spec,
                          series_cnr, spec_tag)
from width_debias import cnr as cnr_module
from width_debias.cnr import (SERIES_FFT_CNR_MIN, _installed_fft_cnr_version,
                              _template_centres, _template_sigma2, _theil_sen,
                              _unit_peak_templates, _warn_if_opposite_contrast)
from width_debias.fisher import var_of_fitted_sigma2

FIXTURE = Path(__file__).parent / "data" / "series_cnr_reference.npz"
SHAPES = {"gaussian": GaussianModel(), "voigt": VoigtModel(),
          "gengauss_p1.5": GeneralizedGaussianModel(shape=1.5),
          "gengauss_p4": GeneralizedGaussianModel(shape=4.0)}
RANK_BAND = 0.06       # the band the rank correlation with the width error must stay in
MIN_CNR = 2.0          # ... applied from this nominal per-frame CNR up


@pytest.fixture(scope="module")
def reference():
    with np.load(FIXTURE) as f:
        return _current_keys({k: f[k] for k in f.files})


# The fixture files store the mean squared widths under their former key
# names; the tests read them under the current ones, and the files stay as
# they were written.
_FORMER_KEYS = {"variance": "sigma2", "tpl_variance": "tpl_sigma2",
                "variance_offset": "sigma2_offset", "tpl_variance_offset": "tpl_sigma2_offset"}


def _current_keys(arrays: dict) -> dict:
    return {_FORMER_KEYS.get(k, k): v for k, v in arrays.items()}


def _cells(ref):
    for si, name in enumerate(ref["shapes"]):
        for ci in range(ref["cnr0"].size):
            for r in range(ref["profiles"].shape[2]):
                yield SHAPES[str(name)], (si, ci, r)


# --------------------------------------------------------------------------
# equality with the forthcoming study's reference implementation
# --------------------------------------------------------------------------
def test_series_cnr_matches_the_reference_fixture(reference):
    """Template width, centre and series CNR equal the reference values, every shape and cell.

    The reference implementation takes the template centre from a line through
    the other frames' centres, so the comparison uses ``centre_model="line"``.
    """
    ref = reference
    for model, cell in _cells(ref):
        common = dict(centres=ref["centres"][cell], noise_level=float(ref["noise"][cell]),
                      centre_model="line")
        plain = series_cnr(ref["profiles"][cell], ref["x"], ref["times"], model,
                           sigma2=ref["sigma2"][cell], **common)
        np.testing.assert_allclose(plain.template_sigma2, ref["tpl_sigma2"][cell], rtol=1e-12)
        np.testing.assert_allclose(plain.template_centre, ref["tpl_centre"][cell],
                                   rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(plain.cnr, ref["cnr"][cell], rtol=1e-10)
        assert not plain.fit_constant


def test_series_cnr_with_a_constant_matches_the_reference_fixture(reference):
    """Both fits with the constant, and the constant in the amplitude fit only (the diagnostic arm)."""
    ref = reference
    for model, cell in _cells(ref):
        common = dict(centres=ref["centres"][cell], noise_level=float(ref["noise"][cell]),
                      fit_constant=True, centre_model="line")
        both = series_cnr(ref["profiles"][cell], ref["x"], ref["times"], model,
                          sigma2=ref["sigma2_offset"][cell], **common)
        np.testing.assert_allclose(both.template_sigma2, ref["tpl_sigma2_offset"][cell],
                                   rtol=1e-12)
        np.testing.assert_allclose(both.cnr, ref["cnr_constant"][cell], rtol=1e-10)
        amplitude_only = series_cnr(ref["profiles"][cell], ref["x"], ref["times"], model,
                                    sigma2=ref["sigma2"][cell], **common)
        np.testing.assert_allclose(amplitude_only.cnr, ref["cnr_constant_only"][cell], rtol=1e-10)


def test_constant_baseline_fit_reproduces_the_reference_offset_fit(reference):
    """ConstantBaselineModel refits the reference offset-fit mean squared widths.

    Compared from nominal CNR 2 up, where the fit does not depend on platform
    rounding. The reference fits were made unscaled; the package fits the
    profile and its parameters scaled to order one, which moves a converged
    fit within the solver's tolerance (about 2e-5 of the variance at most on
    these frames), hence the tolerance.
    """
    ref = reference
    for model, cell in _cells(ref):
        keep = ref["cnr_exact"][cell] >= MIN_CNR
        fits = np.array([ConstantBaselineModel(model).fit_sigma2(ref["x"], row).sigma2
                         for row in ref["profiles"][cell][keep]])
        np.testing.assert_allclose(fits, ref["sigma2_offset"][cell][keep], rtol=5e-5)


# --------------------------------------------------------------------------
# no correlation with the width error, to first order under white noise
# --------------------------------------------------------------------------
def _mean_rank_correlation(key: np.ndarray, error: np.ndarray, nominal: np.ndarray) -> float:
    """Mean over frames at nominal CNR >= MIN_CNR of the rank correlation over realizations."""
    rho = [spearmanr(key[:, t], error[:, t])[0] for t in np.flatnonzero(nominal >= MIN_CNR)]
    return float(np.mean(rho))


@pytest.fixture(scope="module")
def white_noise_cell():
    """300 white-noise realizations of the Gaussian cell at initial CNR 21, D = 0.02."""
    exp = Experiment(D=0.02)
    model = GaussianModel()
    clean = model.noise_free_series(exp)
    sigma = exp.amplitude0 / 21.0
    rng = np.random.default_rng(20261118)
    noisy = clean + rng.normal(0.0, sigma, size=(300,) + clean.shape)
    sigma2_fit = np.array([[model.fit_sigma2(exp.x, row).sigma2 for row in run]
                         for run in noisy])
    return exp, model, noisy, sigma2_fit, sigma, clean.max(axis=1) / sigma


def _series(exp, model, run, sigma2_fit, sigma, **kwargs):
    return series_cnr(run, exp.x, exp.times, model, sigma2=sigma2_fit,
                      centres=np.full(exp.n_frames, exp.mean), noise_level=sigma,
                      **kwargs).cnr


def test_series_cnr_is_uncorrelated_with_the_width_error_under_white_noise(white_noise_cell):
    """Uncorrelated with the width error to first order under white noise.

    Rank correlation with the fitted-sigma2_fit error within +/-0.06 from nominal CNR 2.
    """
    exp, model, noisy, sigma2_fit, sigma, nominal = white_noise_cell
    key = np.array([_series(exp, model, run, v, sigma) for run, v in zip(noisy, sigma2_fit)])
    rho = _mean_rank_correlation(key, sigma2_fit - exp.nominal_sigma2, nominal)
    assert abs(rho) <= RANK_BAND, rho


def test_constant_in_the_amplitude_fit_only_correlates_with_the_width_error(white_noise_cell):
    """With the constant in the amplitude fit only, the correlation is negative and outside the band."""
    exp, model, noisy, sigma2_fit, sigma, nominal = white_noise_cell
    key = np.array([_series(exp, model, run, v, sigma, fit_constant=True)
                    for run, v in zip(noisy, sigma2_fit)])
    rho = _mean_rank_correlation(key, sigma2_fit - exp.nominal_sigma2, nominal)
    assert rho < -RANK_BAND, rho


def test_series_cnr_with_the_constant_in_both_fits_is_uncorrelated_under_white_noise(
        white_noise_cell):
    """The width fit and the amplitude fit both carry the constant: back within the band.

    Uncorrelated with the width error to first order under white noise.
    """
    exp, base, noisy, _, sigma, nominal = white_noise_cell
    model = ConstantBaselineModel(base)
    runs = noisy[:200]
    sigma2_fit = np.array([[model.fit_sigma2(exp.x, row).sigma2 for row in run]
                         for run in runs])
    key = np.array([series_cnr(run, exp.x, exp.times, model,
                               centres=np.full(exp.n_frames, exp.mean),
                               noise_level=sigma).cnr for run in runs])
    rho = _mean_rank_correlation(key, sigma2_fit - exp.nominal_sigma2, nominal)
    assert abs(rho) <= RANK_BAND, rho


# --------------------------------------------------------------------------
# the template parts
# --------------------------------------------------------------------------
def test_theil_sen_line_ignores_one_wild_point_and_equal_delays():
    t = np.arange(7.0)
    y = 2.0 + 0.5 * t
    y[3] = 100.0
    slope, icpt = _theil_sen(t, y)
    assert slope == pytest.approx(0.5) and icpt == pytest.approx(2.0)
    assert np.isnan(_theil_sen(np.ones(4), np.arange(4.0))).all()


def test_template_sigma2_ranks_neighbours_by_delay_and_skips_unusable_frames():
    """Uneven delays pick neighbours by delay, not index; a NaN frame is replaced, not fatal."""
    delays = np.array([0.0, 0.1, 0.2, 0.3, 5.0, 10.0, 20.0, 40.0])
    widths = 1.0 + 0.01 * delays
    out = _template_sigma2(delays, widths, n_neighbours=3)
    np.testing.assert_allclose(out, widths, rtol=1e-12)     # an exact line is reproduced
    with_nan = widths.copy()
    with_nan[2] = np.nan
    out = _template_sigma2(delays, with_nan, n_neighbours=3)
    assert np.all(np.isfinite(out))                            # frame 2 still gets a template
    np.testing.assert_allclose(out, widths, rtol=1e-12)
    # the clip bounds the line to 0.5 to 2 times the neighbours' median width
    steep = np.array([0.0, 40.0, 30.0, 20.0, 10.0, 4.0, 2.0])
    slope, icpt = _theil_sen(np.arange(1.0, 7.0), steep[1:])
    assert icpt > 2.0 * np.median(steep[1:])                   # the line would overshoot
    assert _template_sigma2(np.arange(7.0), steep)[0] == pytest.approx(2.0 * np.median(steep[1:]))
    lone = np.array([1.0, np.nan, np.nan, np.nan, 1.0, 1.0])
    out = _template_sigma2(np.arange(6.0), lone)
    assert np.isnan(out[0]) and np.isfinite(out[1])            # frame 0 sees two finite others


@pytest.mark.parametrize("centre_model", ["median", "line"])
def test_template_centre_falls_back_to_the_median_of_one_or_two_centres(centre_model):
    delays = np.arange(5.0)
    centres = np.array([0.1, np.nan, np.nan, 0.3, np.nan])
    out, count = _template_centres(delays, centres, centre_model=centre_model,
                                   window=(-1.0, 1.0))
    assert out[0] == pytest.approx(0.3) and out[3] == pytest.approx(0.1)
    assert out[1] == pytest.approx(0.2)                        # median of two
    np.testing.assert_array_equal(count, [1, 2, 2, 1, 2])
    none, count = _template_centres(delays, np.array([0.1, np.nan, np.nan, np.nan, np.nan]),
                                    centre_model=centre_model)
    assert np.isnan(none[0]) and none[1] == pytest.approx(0.1) and count[0] == 0
    far, _ = _template_centres(delays, np.array([5.0, 5.0, 5.0, 5.0, 5.0]),
                               centre_model=centre_model, window=(-1.0, 1.0))
    np.testing.assert_allclose(far, 1.0)                      # clipped to the window


def test_median_template_centre_ignores_one_wayward_late_centre_and_the_line_follows_drift():
    """The median holds a fixed spot against one bad late centre; the line tracks a drift."""
    delays = np.arange(8.0)
    fixed = np.array([0.0, 0.01, -0.01, 0.0, 0.01, -0.01, 0.0, 1.5])   # last frame wayward
    median, count = _template_centres(delays, fixed, centre_model="median")
    np.testing.assert_array_equal(count, np.full(8, 7))
    assert np.all(np.abs(median[:-1]) <= 0.01)
    drift = 0.05 * delays
    line, _ = _template_centres(delays, drift, centre_model="line")
    np.testing.assert_allclose(line, drift, atol=1e-12)
    median, _ = _template_centres(delays, drift, centre_model="median")
    assert median[0] == pytest.approx(0.2) and median[-1] == pytest.approx(0.15)


def test_series_cnr_defaults_to_the_median_centre_and_noise_rms():
    """The defaults are the method's: the median centre and the pooled noise_rms."""
    import inspect
    params = inspect.signature(series_cnr).parameters
    assert params["centre_model"].default == "median"
    assert params["noise"].default == "noise_rms"
    clean, x, t, v = _toy_series()
    with pytest.raises(ValueError, match="centre_model must be one of"):
        series_cnr(clean, x, t, GaussianModel(), sigma2=v, centres=np.zeros(t.size),
                   noise_level=0.1, centre_model="mean")


def test_series_cnr_recovers_the_nominal_cnr_on_noise_free_profiles():
    """On noise-free frames the amplitude is the peak, so the series CNR is peak / noise level."""
    exp = Experiment(D=0.02)
    for model in SHAPES.values():
        clean = model.noise_free_series(exp)
        res = series_cnr(clean, exp.x, exp.times, model, sigma2=exp.nominal_sigma2,
                         centres=np.full(exp.n_frames, exp.mean), noise_level=0.05)
        np.testing.assert_allclose(res.cnr, exp.amplitude / 0.05, rtol=1e-3)
        offset = series_cnr(clean + 0.3, exp.x, exp.times, model, sigma2=exp.nominal_sigma2,
                            centres=np.full(exp.n_frames, exp.mean), noise_level=0.05,
                            fit_constant=True)
        np.testing.assert_allclose(offset.cnr, exp.amplitude / 0.05, rtol=1e-3)


# --------------------------------------------------------------------------
# error handling at the boundary
# --------------------------------------------------------------------------
def _toy_series(n_frames=6):
    exp = Experiment(D=0.02)
    clean = GaussianModel().noise_free_series(exp)[:n_frames]
    return clean, exp.x, exp.times[:n_frames], exp.nominal_sigma2[:n_frames]


def test_series_cnr_rejects_malformed_input():
    clean, x, t, v = _toy_series()
    kw = dict(sigma2=v, centres=np.zeros(t.size), noise_level=0.1)
    model = GaussianModel()
    with pytest.raises(ValueError, match="x must be 1-D"):
        series_cnr(clean, x[:-1], t, model, **kw)
    with pytest.raises(ValueError, match="times must be 1-D"):
        series_cnr(clean, x, t[:-1], model, **kw)
    with pytest.raises(ValueError, match="2-D"):
        series_cnr(clean[0], x, t, model, **kw)
    with pytest.raises(ValueError, match="at least four frames"):
        c3, x3, t3, v3 = _toy_series(3)
        series_cnr(c3, x3, t3, model, sigma2=v3, centres=np.zeros(3), noise_level=0.1)
    with pytest.raises(ValueError, match="sigma2 must have shape"):
        series_cnr(clean, x, t, model, sigma2=v[:-1], centres=np.zeros(t.size),
                   noise_level=0.1)
    with pytest.raises(ValueError, match="strictly increasing"):
        series_cnr(clean, x[::-1], t, model, **kw)
    with pytest.raises(ValueError, match="times must be finite"):
        series_cnr(clean, x, np.where(np.arange(t.size) == 2, np.nan, t), model, **kw)
    with pytest.raises(ValueError, match="noise must be one of"):
        series_cnr(clean, x, t, model, noise="peak", **kw)
    with pytest.raises(ValueError, match="noise_level"):
        series_cnr(clean, x, t, model, sigma2=v, centres=np.zeros(t.size), noise_level=-1.0)
    with pytest.raises(ValueError, match="slice the rows"):
        series_cnr(clean, x, t, model, roi=(0, 10), **kw)
    with pytest.raises(TypeError, match="no fixed template"):
        series_cnr(clean, x, t, MomentModel(), **kw)
    with pytest.raises(ValueError, match="clip must be a pair"):
        series_cnr(clean, x, t, model, clip=(0.5, 1.0, 2.0), **kw)
    with pytest.raises(ValueError, match="clip must satisfy"):
        series_cnr(clean, x, t, model, clip=(2.0, 0.5), **kw)
    with pytest.raises(ValueError, match="min_neighbours <= n_neighbours"):
        series_cnr(clean, x, t, model, min_neighbours=4, n_neighbours=3, **kw)
    with pytest.raises(ValueError, match="min_neighbours <= n_neighbours"):
        series_cnr(clean, x, t, model, min_neighbours=1, **kw)



def test_caller_centres_outside_the_window_count_as_unknown():
    """An out-of-window centre enters no template, as on the fft-cnr path, which reads it as NaN."""
    clean, x, t, v = _toy_series()
    kw = dict(sigma2=v, noise_level=0.1)
    centres = np.full(t.size, 0.05)
    centres[3] = x[-1] + 10.0
    raw = series_cnr(clean, x, t, GaussianModel(), centres=centres, **kw)
    masked = centres.copy()
    masked[3] = np.nan
    same = series_cnr(clean, x, t, GaussianModel(), centres=masked, **kw)
    np.testing.assert_array_equal(raw.template_centre, same.template_centre)
    np.testing.assert_array_equal(raw.centre_frames, same.centre_frames)
    np.testing.assert_allclose(raw.template_centre, 0.05)

def test_series_cnr_reports_how_many_centres_entered_each_template_centre():
    clean, x, t, v = _toy_series()
    centres = np.zeros(t.size)
    centres[2] = np.nan
    res = series_cnr(clean, x, t, GaussianModel(), sigma2=v, centres=centres,
                     noise_level=0.1)
    expected = np.full(t.size, t.size - 2)
    expected[2] = t.size - 1
    np.testing.assert_array_equal(res.centre_frames, expected)


@pytest.mark.parametrize("contrast", [1, -1])
def test_series_cnr_gives_a_frame_with_a_non_finite_pixel_a_nan_cnr(contrast):
    """A frame with an infinite pixel is unusable, as for the width fits: its
    amplitude and CNR are NaN, not infinite, and the other frames keep finite
    values, for a peak and for a dip."""
    clean, x, t, v = _toy_series()
    profiles = contrast * clean
    profiles[2, profiles.shape[1] // 2] = contrast * np.inf
    for model in (GaussianModel(), ConstantBaselineModel(GaussianModel())):
        res = series_cnr(profiles, x, t, model, sigma2=v, centres=np.zeros(t.size),
                         noise_level=0.1, contrast=contrast)
        assert np.isnan(res.cnr[2]) and np.isnan(res.amplitude[2])
        assert np.isfinite(np.delete(res.cnr, 2)).all()


def test_series_cnr_rejects_all_nan_neighbours():
    clean, x, t, v = _toy_series()
    sparse = np.full(t.size, np.nan)
    sparse[:3] = v[:3]
    with pytest.raises(ValueError, match="no frame can get a template"):
        series_cnr(clean, x, t, GaussianModel(), sigma2=sparse, centres=np.zeros(t.size),
                   noise_level=0.1)


def test_series_cnr_enforces_the_constant_in_both_fits_or_neither():
    clean, x, t, v = _toy_series()
    kw = dict(centres=np.zeros(t.size), noise_level=0.1)
    with pytest.raises(ValueError, match="carries no constant"):
        series_cnr(clean, x, t, GaussianModel(), fit_constant=True, **kw)
    with pytest.raises(ValueError, match="must carry it too"):
        series_cnr(clean, x, t, ConstantBaselineModel(GaussianModel()), sigma2=v,
                   fit_constant=False, **kw)
    # caller-supplied widths from a fit with a constant, three-parameter template
    assert series_cnr(clean, x, t, GaussianModel(), sigma2=v, fit_constant=True, **kw).fit_constant


def test_series_cnr_refuses_a_known_noise_level_of_zero():
    """A caller's level of 0 would make every series CNR infinite, as a pooled 0 would."""
    clean, x, t, v = _toy_series()
    with pytest.raises(ValueError, match="noise_level must be finite and positive"):
        series_cnr(clean, x, t, GaussianModel(), sigma2=v, centres=np.zeros(t.size),
                   noise_level=0.0)


def test_theil_sen_matches_scipy_joint_form():
    """The private line is scipy's joint Theil-Sen, with NaN where all times are equal."""
    from scipy.stats import theilslopes
    rng = np.random.default_rng(7)
    for n in (3, 4, 6, 7):
        t = np.sort(rng.choice(20, size=n, replace=False)).astype(float)
        t[1] = t[0] if n > 3 else t[1]                   # a tied time
        y = rng.normal(size=n)
        ref = theilslopes(y, t, method="joint")
        assert _theil_sen(t, y) == (ref.slope, ref.intercept)


def test_series_cnr_refuses_equal_times_and_an_fft_cnr_template():
    clean, x, t, v = _toy_series()
    kw = dict(sigma2=v, centres=np.zeros(t.size), noise_level=0.1)
    with pytest.raises(ValueError, match="times are all equal"):
        series_cnr(clean, x, np.ones(t.size), GaussianModel(), **kw)
    with pytest.raises(ValueError, match=r"\['template'\]"):
        series_cnr(clean, x, t, GaussianModel(), template=np.ones(x.size), **kw)


# --------------------------------------------------------------------------
# the fft-cnr path
# --------------------------------------------------------------------------
def _has_series_fft_cnr() -> bool:
    """Whether the installed fft-cnr is one series_cnr can call (version from cnr's own parser)."""
    version = _installed_fft_cnr_version()
    return version is not None and version >= SERIES_FFT_CNR_MIN


def test_series_cnr_needs_fft_cnr_043_for_noise_or_centres(monkeypatch):
    """The version guard refuses an older fft-cnr, and a missing one, whatever is installed."""
    clean, x, t, v = _toy_series()
    monkeypatch.setattr(cnr_module, "HAVE_FFT_CNR", True)
    monkeypatch.setattr(cnr_module, "_installed_fft_cnr_version", lambda: (0, 4, 2))
    with pytest.raises(ImportError, match=r"0\.4\.3 or later, found 0\.4\.2"):
        series_cnr(clean, x, t, GaussianModel(), sigma2=v)
    monkeypatch.setattr(cnr_module, "HAVE_FFT_CNR", False)
    with pytest.raises(ImportError, match="pass noise_level and centres"):
        series_cnr(clean, x, t, GaussianModel(), sigma2=v)
    # with both given, fft-cnr is not needed at all
    res = series_cnr(clean, x, t, GaussianModel(), sigma2=v, centres=np.zeros(t.size),
                     noise_level=0.1)
    assert np.all(np.isfinite(res.cnr))


CENTRES_043_FIXTURE = Path(__file__).parent / "data" / "series_cnr_centres043_reference.npz"


def test_series_cnr_fft_cnr_path_reads_its_own_noise_level_and_centres(reference):
    """The function's own noise level and fft-cnr centres give the expected series CNR.

    The noise level is the reference fixture's (saved as float32, hence its
    tolerance); fft-cnr 0.4.3 leaves it bit-identical to the release the
    fixture was made with. The fitted centres are those fft-cnr 0.4.3 gives
    on the fixture's profiles (``series_cnr_centres043_reference.npz``, which
    records the fft-cnr, numpy and scipy versions that made it). The test
    compares the function's own path with the function run on those centres,
    so it checks how series_cnr reads fft-cnr; its arithmetic on fixed inputs
    is checked exactly by ``test_series_cnr_matches_the_reference_fixture``.

    Fitted centres agree across platforms only from nominal CNR 2 up, as the
    other comparisons with the fixture assume. Below it a fit on a frame that
    is mostly noise can land elsewhere or fail on another platform: on Linux
    the last frame (single-frame CNR 0.16 to 0.37) of several cells at initial
    CNR 8 gave a centre up to 0.54 sigma_0 from the Windows one, or NaN where
    Windows kept the fit. Those frames take the centre fft-cnr gives on the
    running platform, read separately. From CNR 2 up the stored centres must
    match within 1e-3 sigma_0, and shifting one frame's centre by that much
    moves the series CNR by at most 0.0053 of its value on these cells, hence
    the tolerances below.
    """
    from width_debias.cnr import _fft_cnr_reading
    if not _has_series_fft_cnr():
        pytest.skip("needs fft-cnr 0.4.3 or later")
    ref = reference
    with np.load(CENTRES_043_FIXTURE) as f:
        stored = f["centres"]
    for model, cell in _cells(ref):
        profiles = ref["profiles"][cell]
        here = np.array([_fft_cnr_reading(row, ref["x"], None, {}).centre for row in profiles])
        stable = ref["cnr_exact"][cell] >= MIN_CNR
        np.testing.assert_allclose(here[stable], stored[cell][stable], atol=1e-3)
        centres = np.where(stable, stored[cell], here)
        args = (profiles, ref["x"], ref["times"], model)
        res = series_cnr(*args, sigma2=ref["sigma2"][cell], noise="noise_rms")
        expected = series_cnr(*args, sigma2=ref["sigma2"][cell], centres=centres,
                              noise_level=res.noise_level)
        assert res.noise_level == pytest.approx(float(ref["noise"][cell]), rel=1e-6)
        np.testing.assert_allclose(res.template_centre, expected.template_centre, atol=1e-3)
        np.testing.assert_allclose(res.cnr, expected.cnr, rtol=6e-3)


FLOOR_FIXTURE = Path(__file__).parent / "data" / "series_cnr_floor_reference.npz"


def _floor_reference():
    """Reference cells for the floor-referenced noise level.

    A fixture regenerated from a forthcoming study's cells: Gaussian
    profiles at one initial CNR and D, two realizations each of white noise
    and of shot noise at a low and a high read noise (values in the arrays). Profiles
    regenerated from the cells' seeds; expected per-frame noise_rms from that
    study's saved run, saved as float32. The floor levels are in
    ``series_cnr_floor041_reference.npz``.
    """
    with np.load(FLOOR_FIXTURE) as f:
        return _current_keys({k: f[k] for k in f.files})


def test_noise_rms_level_reproduces_the_reference_fixture():
    """With noise="noise_rms" the per-frame levels are the reference values, under shot noise too."""
    if not _has_series_fft_cnr():
        pytest.skip("needs fft-cnr 0.4.3 or later")
    ref = _floor_reference()
    for li in range(ref["laws"].size):
        for r in range(ref["profiles"].shape[1]):
            rms = series_cnr(ref["profiles"][li, r], ref["x"], ref["times"], GaussianModel(),
                             sigma2=ref["sigma2"][li, r], noise="noise_rms")
            np.testing.assert_allclose(rms.frame_noise, ref["noise_rms"][li, r], rtol=2e-6)


FLOOR041_FIXTURE = Path(__file__).parent / "data" / "series_cnr_floor041_reference.npz"


def test_floor_level_reproduces_the_reference_fixture():
    """The level is sqrt(baseline_variance), 0 where it is not positive.

    Expected values: ``series_cnr_floor041_reference.npz``, the forthcoming
    study's per-frame sqrt(max(baseline_variance, 0)) for the same cells as
    ``series_cnr_floor_reference.npz``. All three
    branches of the rule occur: 7 frames at a read noise of 1 count have a
    non-positive baseline variance (level 0), and 6 frames under white noise
    and at 16 counts have a skipped noise-model fit (NaN in the file), whose
    level is the frame's own noise_rms, checked against fft-cnr directly.
    """
    if not _has_series_fft_cnr():
        pytest.skip("needs fft-cnr 0.4.3 or later")
    from fft_cnr import fft_cnr
    ref = _floor_reference()
    with np.load(FLOOR041_FIXTURE) as f:
        expected_level, baseline_variance = f["sqrt_bv"], f["baseline_variance"]
    zeros = skipped = 0
    for li in range(ref["laws"].size):
        for r in range(ref["profiles"].shape[1]):
            rows = ref["profiles"][li, r]
            res = series_cnr(rows, ref["x"], ref["times"], GaussianModel(),
                             sigma2=ref["sigma2"][li, r], noise="floor")
            fitted = np.isfinite(baseline_variance[li, r])
            np.testing.assert_allclose(res.frame_noise[fitted], expected_level[li, r][fitted],
                                       rtol=1e-12, atol=0.0)
            zeros += int(np.sum(fitted & (baseline_variance[li, r] <= 0)))
            for t in np.flatnonzero(~fitted):
                est = fft_cnr(rows[t], fit_model="generalized_gaussian",
                              estimate_noise_model=True)
                assert res.frame_noise[t] == est.noise_rms
                skipped += 1
    assert zeros == 7 and skipped == 6      # every branch of the rule was exercised


def test_floor_level_rule_for_a_non_positive_or_missing_baseline_variance():
    """Positive -> sqrt; finite and not positive -> 0; not finite -> noise_rms."""
    from types import SimpleNamespace
    from width_debias.cnr import _noise_level

    def est(bv, gain=1.0):
        return SimpleNamespace(noise_rms=0.5, noise_model=SimpleNamespace(
            baseline_variance=bv, gain=gain, read=0.1))
    assert _noise_level(est(0.04), "floor") == pytest.approx(0.2)
    assert _noise_level(est(-0.01), "floor") == 0.0
    assert _noise_level(est(0.0), "floor") == 0.0
    assert _noise_level(est(np.nan), "floor") == 0.5
    assert _noise_level(est(0.04, gain=np.nan), "floor") == 0.5
    assert _noise_level(est(-0.01), "noise_rms") == 0.5
    no_model = SimpleNamespace(noise_rms=0.5, noise_model=None)
    assert _noise_level(no_model, "floor") == 0.5


class _StubEstimate:
    """A stand-in for an fft-cnr result, with the fields series_cnr reads."""

    def __init__(self, diagnostics, cnr=5.0, noise_rms=0.1, noise_model=None):
        self.diagnostics = diagnostics
        self.cnr = cnr
        self.noise_rms = noise_rms
        self.noise_model = noise_model


@pytest.fixture
def stub_fft_cnr(monkeypatch):
    """Replace fft-cnr with a stub; returns the list of calls (kwargs per frame)."""
    import width_debias.cnr as cnr_module
    calls = []
    state = {"diagnostics": lambda i: {"gaussian_fit_params": {"center": 120.0},
                                       "amplitude_method": "generalized_gaussian_fit"},
             "raise_on": lambda i: False,
             "noise_model": lambda i: None,
             "noise_rms": lambda i: 0.1}

    def fake(row, **kwargs):
        i = len(calls)
        calls.append(kwargs)
        if state["raise_on"](i):
            raise ValueError("rows too short for the spectral estimate")
        return _StubEstimate(state["diagnostics"](i), noise_model=state["noise_model"](i),
                             noise_rms=state["noise_rms"](i))

    monkeypatch.setattr(cnr_module, "_fft_cnr", fake)
    monkeypatch.setattr(cnr_module, "HAVE_FFT_CNR", True)
    monkeypatch.setattr(cnr_module, "_installed_fft_cnr_version", lambda: SERIES_FFT_CNR_MIN)
    return calls, state


def test_series_cnr_reports_a_failed_fit_apart_from_a_kept_one(stub_fft_cnr):
    """A fit that failed without a reason is 'fit_failed', not 'not_refused'."""
    _, state = stub_fft_cnr
    state["diagnostics"] = lambda i: (
        {"amplitude_method": "generalized_gaussian_fit_fallback"} if i == 2 else
        {"amplitude_method": "generalized_gaussian_fit_fallback",
         "gaussian_fit_rejection_reason": "sigma_at_upper_bound"} if i == 3 else
        {"gaussian_fit_params": {"center": 120.0},
         "amplitude_method": "generalized_gaussian_fit"})
    clean, x, t, v = _toy_series()
    res = series_cnr(clean, x, t, GaussianModel(), sigma2=v, noise="noise_rms")
    assert res.status[2] == "fit_failed"
    assert res.status[3] == "sigma_at_upper_bound"
    assert res.status[0] == "not_refused"


def test_series_cnr_raises_when_fft_cnr_fails_on_every_frame(stub_fft_cnr):
    _, state = stub_fft_cnr
    clean, x, t, v = _toy_series()
    state["raise_on"] = lambda i: True
    with pytest.raises(ValueError, match="failed on every frame.*too short"):
        series_cnr(clean, x, t, GaussianModel(), sigma2=v, noise="noise_rms")


def test_series_cnr_tolerates_an_isolated_fft_cnr_failure(stub_fft_cnr):
    calls, state = stub_fft_cnr
    clean, x, t, v = _toy_series()
    state["raise_on"] = lambda i: i == 1
    res = series_cnr(clean, x, t, GaussianModel(), sigma2=v, noise="noise_rms")
    assert res.status[1] == "estimator_failed" and np.isnan(res.frame_noise[1])
    assert res.noise_level == pytest.approx(0.1)


def test_series_cnr_skips_the_noise_model_when_the_level_is_given(stub_fft_cnr):
    """With noise_level passed, only the centres are read: no noise model, frame_noise NaN."""
    calls, _ = stub_fft_cnr
    clean, x, t, v = _toy_series()
    res = series_cnr(clean, x, t, GaussianModel(), sigma2=v, noise_level=0.05)
    assert calls and not any(c["estimate_noise_model"] for c in calls)
    assert np.isnan(res.frame_noise).all() and res.noise_level == 0.05


def test_series_cnr_converts_the_fitted_centre_from_pixels_to_x(stub_fft_cnr):
    """fft-cnr reports the centre as a fractional pixel index; series_cnr reads it on x.

    Every frame but one reports index 120, so each template centre is that index
    on the x axis (a line through equal centres is flat), clipped to the window.
    The one frame whose index lies outside [0, n - 1] gets no centre and does not
    move the others' templates.
    """
    from width_debias.cnr import _fft_cnr_reading
    _, state = stub_fft_cnr
    clean, x, t, v = _toy_series()
    x = 1.5 * x + 0.7                    # an axis on which pixel 120 is not at 0
    outside = {2: -3.0, 4: x.size - 0.5}
    state["diagnostics"] = lambda i: {"gaussian_fit_params": {"center": outside.get(i, 120.0)},
                                      "amplitude_method": "generalized_gaussian_fit"}
    res = series_cnr(clean, x, t, GaussianModel(), sigma2=v, noise="noise_rms")
    expected = np.clip(np.interp(120.0, np.arange(x.size), x), x[0], x[-1])
    np.testing.assert_array_equal(res.template_centre, np.full(t.size, expected))
    for index in outside.values():
        state["diagnostics"] = lambda i, index=index: {
            "gaussian_fit_params": {"center": index},
            "amplitude_method": "generalized_gaussian_fit"}
        assert np.isnan(_fft_cnr_reading(clean[0], x, None, {}).centre)


def test_series_cnr_refuses_a_floor_level_that_is_not_resolved(stub_fft_cnr):
    """Half the frames or more with a non-positive baseline variance: the pooled floor is 0 or low.

    That would make every series CNR infinite or too high, so series_cnr raises
    and names the remedies, also at exactly half, where the median would average
    0 with a positive level. With fewer such frames the pooled level is positive.
    """
    from types import SimpleNamespace
    calls, state = stub_fft_cnr
    clean, x, t, v = _toy_series()

    def noise_model(bv):
        return SimpleNamespace(baseline_variance=bv, gain=1.0, read=0.0)

    state["noise_model"] = lambda i: noise_model(-0.01 if i < 4 else 0.04)   # 4 of 6
    with pytest.raises(ValueError, match="floor noise level is not resolved.*noise_rms"):
        series_cnr(clean, x, t, GaussianModel(), sigma2=v, noise="floor")
    calls.clear()                        # the stub numbers frames by call
    state["noise_model"] = lambda i: noise_model(-0.01 if i < 3 else 0.04)   # 3 of 6
    with pytest.raises(ValueError, match="floor noise level is not resolved"):
        series_cnr(clean, x, t, GaussianModel(), sigma2=v, noise="floor")
    calls.clear()
    state["noise_model"] = lambda i: noise_model(-0.01 if i == 0 else 0.04)
    res = series_cnr(clean, x, t, GaussianModel(), sigma2=v, noise="floor")
    assert res.frame_noise[0] == 0.0 and res.noise_level == pytest.approx(0.2)
    assert np.all(np.isfinite(res.cnr))



def test_series_cnr_refuses_a_series_with_no_finite_noise_level(stub_fft_cnr):
    """No finite fft-cnr level on any frame leaves no noise level: refused, not all NaN."""
    _, state = stub_fft_cnr
    state["noise_rms"] = lambda i: float("nan")
    clean, x, t, v = _toy_series()
    with pytest.raises(ValueError, match="no finite noise_rms level on any frame"):
        series_cnr(clean, x, t, GaussianModel(), sigma2=v)

def test_series_cnr_rejects_the_fft_cnr_03_diagnostics_layout(stub_fft_cnr):
    _, state = stub_fft_cnr
    state["diagnostics"] = lambda i: {"gaussian_fit_rejected": False}
    clean, x, t, v = _toy_series()
    with pytest.raises(ImportError, match=r"0\.4\.3"):
        series_cnr(clean, x, t, GaussianModel(), sigma2=v, noise="noise_rms")


def test_floor_level_needs_the_stored_baseline_variance():
    """A noise model without baseline_variance (an older fft-cnr) cannot give the floor level."""
    from types import SimpleNamespace
    from width_debias.cnr import _noise_level
    est = SimpleNamespace(noise_rms=0.5, noise_model=SimpleNamespace(gain=1.0, read=0.1))
    with pytest.raises(ImportError, match=r"0\.4\.3"):
        _noise_level(est, "floor")
    assert _noise_level(est, "noise_rms") == 0.5


@pytest.mark.parametrize("text, expected", [("0.4.0+local", (0, 4, 0)), ("0.4", (0, 4, 0)),
                                            ("0.4.1", (0, 4, 1)), ("0.3.3", (0, 3, 3))])
def test_fft_cnr_version_parses_local_and_short_versions(monkeypatch, text, expected):
    import width_debias.cnr as cnr_module
    monkeypatch.setattr(cnr_module.importlib.metadata, "version", lambda name: text)
    assert cnr_module._installed_fft_cnr_version() == expected


def test_fft_cnr_version_is_none_without_distribution_metadata(monkeypatch):
    import width_debias.cnr as cnr_module

    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)
    monkeypatch.setattr(cnr_module.importlib.metadata, "version", missing)
    assert cnr_module._installed_fft_cnr_version() is None


@pytest.mark.parametrize("noise", ["floor", "noise_rms"])
def test_series_cnr_fft_cnr_path_on_white_noise(noise):
    """With fft-cnr's noise level and centres the series CNR lands near the nominal CNR."""
    if not _has_series_fft_cnr():
        pytest.skip("needs fft-cnr 0.4.3 or later")
    exp = Experiment(D=0.02)
    model = GaussianModel()
    clean = model.noise_free_series(exp)
    sigma = exp.amplitude0 / 34.0
    noisy = clean + np.random.default_rng(7).normal(0.0, sigma, size=clean.shape)
    res = series_cnr(noisy, exp.x, exp.times, model, noise=noise)
    nominal = clean.max(axis=1) / sigma
    assert res.noise_level == pytest.approx(sigma, rel=0.15)
    assert np.all(np.isfinite(res.template_centre))
    np.testing.assert_allclose(res.cnr, nominal, rtol=0.25, atol=0.5)
    assert res.single_frame_cnr.shape == (exp.n_frames,) and len(res.status) == exp.n_frames


# --------------------------------------------------------------------------
# the sign of the contrast
# --------------------------------------------------------------------------
def _peak_and_dip(cnr0=30.0, seed=20261216):
    """One noisy Gaussian delay series as a peak, and the same series as a dip."""
    exp = Experiment(D=0.02)
    model = GaussianModel()
    clean = model.noise_free_series(exp)
    sigma = exp.amplitude0 / cnr0
    peak = clean + np.random.default_rng(seed).normal(0.0, sigma, size=clean.shape)
    sigma2 = np.array([model.fit_sigma2(exp.x, row).sigma2 for row in peak])
    return exp, model, peak, -peak, sigma2, sigma


def _assert_same_fields(a, b, skip=()):
    """Every SeriesCNR field of ``a`` equals that of ``b``, bit for bit: dtype, shape and bytes."""
    import dataclasses
    for field in dataclasses.fields(a):
        if field.name in skip:
            continue
        x, y = getattr(a, field.name), getattr(b, field.name)
        if isinstance(x, (np.ndarray, float)):
            x, y = np.asarray(x), np.asarray(y)
            assert (x.dtype, x.shape, x.tobytes()) == (y.dtype, y.shape, y.tobytes()), field.name
        else:
            assert x == y, field.name


def _analytic_lookup():
    """A 1-D lookup with bias 0.0564 / CNR^2 and Var(sigma_hat^2) 0.1 / CNR^2 per frame."""
    grid = np.geomspace(0.5, 1000.0, 400)
    return BiasLookup(cnr_grid=grid, p_grid=np.zeros_like(grid),
                      relvar_grid=np.ones_like(grid),
                      sigma2_bias_grid=0.0564 / grid ** 2,
                      framevar_grid=0.1 / grid ** 2)


def test_series_cnr_of_a_dip_is_negative_and_fails_every_frame_at_the_cutoff():
    """The default template has a positive peak, so a dip reads the negative of its mirrored peak.

    Every frame then fails the cutoff, and the function warns.
    """
    from width_debias import msd_and_weights
    exp, model, peak, dip, sigma2, sigma = _peak_and_dip()
    kw = dict(sigma2=sigma2, centres=np.full(exp.n_frames, exp.mean), noise_level=sigma)
    up = series_cnr(peak, exp.x, exp.times, model, **kw)
    with pytest.warns(OppositeContrastWarning, match="pass contrast=-1") as record:
        down = series_cnr(dip, exp.x, exp.times, model, **kw)
    assert record.pop(OppositeContrastWarning).filename == __file__   # points at the caller
    np.testing.assert_array_equal(down.cnr, -up.cnr)
    assert np.all(up.cnr >= 1.0) and np.all(down.cnr < 0.0)
    # The cutoff leaves every frame out; the warning counts frame 0, the MSD origin.
    with pytest.warns(UnusableCNRWarning, match=f"1 of {exp.n_frames} frames has.*it is frame 0"):
        _, w = msd_and_weights("subtract", sigma2, down.cnr, _analytic_lookup(), min_cnr=1.0)
    assert not np.any(w)                                   # every frame of the dip is left out


def test_contrast_minus_one_reads_a_dip_as_its_mirrored_peak():
    """With contrast=-1 a dip gives the peak's series CNR, amplitude, and weights exactly."""
    from width_debias import msd_and_weights
    exp, model, peak, dip, sigma2, sigma = _peak_and_dip()
    lookup = _analytic_lookup()
    for fit_model, widths in ((model, sigma2),
                              (ConstantBaselineModel(model), None)):  # the function fits them
        kw = dict(sigma2=widths, centres=np.full(exp.n_frames, exp.mean), noise_level=sigma)
        up = series_cnr(peak, exp.x, exp.times, fit_model, **kw)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            down = series_cnr(dip, exp.x, exp.times, fit_model, contrast=-1, **kw)
        assert up.contrast == 1 and down.contrast == -1
        _assert_same_fields(down, up, skip=("contrast",))
        assert np.all(down.cnr >= 1.0)
        msd_up, w_up = msd_and_weights("subtract", up.sigma2, up.cnr, lookup, min_cnr=1.0)
        msd_down, w_down = msd_and_weights("subtract", down.sigma2, down.cnr, lookup,
                                           min_cnr=1.0)
        np.testing.assert_array_equal(w_down, w_up)
        np.testing.assert_array_equal(msd_down, msd_up)
        assert np.all(w_down > 0.0)


def test_a_frame_of_the_wrong_sign_fails_the_cutoff_under_either_contrast():
    """The sign is kept: a frame whose feature has the other sign reads negative and is left out."""
    from width_debias import msd_and_weights
    exp, model, peak, dip, sigma2, sigma = _peak_and_dip()
    kw = dict(sigma2=sigma2, centres=np.full(exp.n_frames, exp.mean), noise_level=sigma)
    wrong = 3
    for rows, contrast in ((peak, 1), (dip, -1)):
        flipped = rows.copy()
        flipped[wrong] *= -1.0
        res = series_cnr(flipped, exp.x, exp.times, model, contrast=contrast, **kw)
        assert res.cnr[wrong] < -1.0 and np.all(np.delete(res.cnr, wrong) >= 1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UnusableCNRWarning)   # the cutoff leaves it out
            _, w = msd_and_weights("subtract", sigma2, res.cnr, _analytic_lookup(),
                                   min_cnr=1.0)
        assert w[wrong] == 0.0 and np.all(np.delete(w, wrong) > 0.0)


def test_a_frame_of_the_wrong_sign_is_left_out_without_a_cutoff():
    """The series CNR flows into msd_and_weights and fit_D: with no cutoff, the frame
    whose feature has the other sign is still left out, so D matches the fit without
    it. Read at its negative CNR, the lookup would have subtracted its largest bias."""
    from width_debias import fit_D, msd_and_weights
    exp, model, peak, dip, sigma2, sigma = _peak_and_dip()
    kw = dict(sigma2=sigma2, centres=np.full(exp.n_frames, exp.mean), noise_level=sigma)
    wrong = 3
    flipped = peak.copy()
    flipped[wrong] *= -1.0
    res = series_cnr(flipped, exp.x, exp.times, model, **kw)
    assert res.cnr[wrong] < 0.0
    lookup = _analytic_lookup()
    with pytest.warns(UnusableCNRWarning, match="1 of .* frames has"):
        msd, w = msd_and_weights("subtract", sigma2, res.cnr, lookup)
    assert np.isnan(msd[wrong]) and np.all(np.isfinite(np.delete(msd, wrong)))
    keep = np.arange(exp.n_frames) != wrong
    msd_k, w_k = msd_and_weights("subtract", sigma2[keep], res.cnr[keep], lookup)
    np.testing.assert_allclose(fit_D(exp.times, msd, w).D,
                               fit_D(exp.times[keep], msd_k, w_k).D, rtol=1e-12)


def test_contrast_one_is_the_default_and_a_peak_does_not_warn(reference):
    """contrast=1 gives every field of the default call, and no fixture cell warns.

    This compares two calls on the same code. The values themselves are held
    by ``test_series_cnr_matches_the_reference_fixture``, and positive
    contrast against a release by the ``series`` group of
    ``scripts/release_identity_check.py``.
    """
    ref = reference
    for model, cell in _cells(ref):
        kw = dict(sigma2=ref["sigma2"][cell], centres=ref["centres"][cell],
                  noise_level=float(ref["noise"][cell]), centre_model="line")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            default = series_cnr(ref["profiles"][cell], ref["x"], ref["times"], model, **kw)
            explicit = series_cnr(ref["profiles"][cell], ref["x"], ref["times"], model,
                                  contrast=1, **kw)
        _assert_same_fields(explicit, default)
        assert default.contrast == 1


@pytest.mark.parametrize("contrast", [0, 2, -2, 0.5, True, np.True_, np.array(True), "dip",
                                      None, np.nan, [1], (-1,), np.array([1]), 1 + 0j,
                                      np.complex128(-1)])
def test_series_cnr_rejects_a_contrast_other_than_one_or_minus_one(contrast):
    clean, x, t, v = _toy_series()
    with pytest.raises(ValueError, match="contrast must be 1 .a peak. or -1 .a dip."):
        series_cnr(clean, x, t, GaussianModel(), sigma2=v, centres=np.zeros(t.size),
                   noise_level=0.1, contrast=contrast)


def test_series_cnr_accepts_a_numpy_or_float_contrast():
    clean, x, t, v = _toy_series()
    kw = dict(sigma2=v, centres=np.zeros(t.size), noise_level=0.1)
    for contrast in (np.int64(-1), -1.0, np.float64(-1.0)):
        res = series_cnr(-clean, x, t, GaussianModel(), contrast=contrast, **kw)
        assert res.contrast == -1 and type(res.contrast) is int
        np.testing.assert_array_equal(res.cnr, series_cnr(clean, x, t, GaussianModel(), **kw).cnr)


def test_contrast_minus_one_on_a_peak_warns():
    """The warning is symmetric: a peak passed as a dip reads negative more often than positive."""
    exp, model, peak, _, sigma2, sigma = _peak_and_dip()
    with pytest.warns(OppositeContrastWarning, match="if the feature is a peak, pass contrast=1"):
        series_cnr(peak, exp.x, exp.times, model, sigma2=sigma2, contrast=-1,
                   centres=np.full(exp.n_frames, exp.mean), noise_level=sigma)


def test_pure_noise_series_does_not_warn_and_scatters_as_documented():
    """Pure noise does not warn, with given widths or with the function's own width fit.

    With given widths the series CNR's standard deviation is the documented
    1 / sqrt(sum(G**2)), 0.17 on the default grid, and with a free constant
    1 / sqrt(sum((G - mean(G))**2)), 0.20. A width fit on pure noise can
    collapse and narrow the template, which widens that spread; the two-frame
    minimum keeps those series quiet.
    """
    exp = Experiment(D=0.02)
    model = GaussianModel()
    rng = np.random.default_rng(11)
    common = dict(centres=np.full(exp.n_frames, exp.mean), noise_level=1.0)
    given, constant = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("error", OppositeContrastWarning)
        for run in range(100):
            noise = rng.normal(0.0, 1.0, size=(exp.n_frames, exp.x.size))
            result = series_cnr(noise, exp.x, exp.times, model, sigma2=exp.nominal_sigma2,
                                **common)
            given.append(result.cnr)
            constant.append(series_cnr(noise, exp.x, exp.times, model, fit_constant=True,
                                       sigma2=exp.nominal_sigma2, **common).cnr)
            if run < 40:
                series_cnr(noise, exp.x, exp.times, model, **common)   # widths fitted here
    g = _unit_peak_templates(model, exp.x, result.template_sigma2, result.template_centre)
    centred = g - g.mean(axis=1, keepdims=True)
    for sample, norms, documented in ((given, np.sum(g * g, axis=1), 0.17),
                                      (constant, np.sum(centred * centred, axis=1), 0.20)):
        expected = float(np.sqrt(np.mean(1.0 / norms)))      # pooled over the frames
        assert round(expected, 2) == documented
        se = expected / np.sqrt(2 * np.size(sample))           # 1200 frames per sample
        assert abs(np.std(sample) - expected) <= 3 * se, (np.std(sample), expected)


def test_a_dip_whose_late_frames_fade_into_the_noise_still_warns():
    """Frames between -1 and +1 do not count, so a dip with a low-CNR tail warns.

    Initial CNR 5 over five decay times: the late frames sit near zero, so
    fewer than half the frames read -1 or below, yet every frame is left out
    at a cutoff of 1.
    """
    from width_debias import msd_and_weights
    exp = Experiment(D=0.02, t_max=5.0)
    model = GaussianModel()
    clean = model.noise_free_series(exp)
    sigma = exp.amplitude0 / 5.0
    dip = -(clean + np.random.default_rng(3).normal(0.0, sigma, clean.shape))
    with pytest.warns(OppositeContrastWarning):
        res = series_cnr(dip, exp.x, exp.times, model, sigma2=exp.nominal_sigma2,
                         centres=np.full(exp.n_frames, exp.mean), noise_level=sigma)
    assert 2 * np.count_nonzero(res.cnr <= -1.0) <= res.cnr.size     # not a majority
    # The cutoff leaves every frame out; the warning counts frame 0, the MSD origin.
    assert res.cnr[0] < 0.0
    with pytest.warns(UnusableCNRWarning, match=f"1 of {res.cnr.size} frames has.*it is frame 0"):
        _, w = msd_and_weights("subtract", exp.nominal_sigma2, res.cnr, _analytic_lookup(),
                               min_cnr=1.0)
    assert not np.any(w)


@pytest.mark.parametrize("cnr, warns", [
    ([-1.0, -1.0, 2.0], True),                  # a frame at exactly -1 counts
    ([-3.0, 0.5], False),                       # one frame is below the two-frame minimum
    ([-2.0, -2.0, 2.0, 2.0], False),            # a tie does not warn
    ([-1.0, -1.0, 1.0, 1.0], False),            # a frame at exactly +1 counts too
    ([-2.0, -2.0, 2.0, np.nan, np.nan], True),  # NaN frames count on neither side
    ([-2.0, 2.0, 2.0, np.nan, np.nan], False),
    ([-0.99, -0.99, -0.99, 2.0], False),        # just above -1 does not count
    ([-2.0, -2.0, -2.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 1.0], True),  # faded frames do not count
])
def test_opposite_contrast_rule_at_its_edges(cnr, warns):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _warn_if_opposite_contrast(np.array(cnr), 1)
    assert [w.category for w in record] == ([OppositeContrastWarning] if warns else [])


def test_series_cnr_pickled_before_the_contrast_field_loads_as_a_peak():
    """The field's default lets a result pickled before it existed load with contrast 1."""
    import copy
    import pickle
    clean, x, t, v = _toy_series()
    result = series_cnr(clean, x, t, GaussianModel(), sigma2=v, centres=np.zeros(t.size),
                        noise_level=0.1)
    former = copy.copy(result)
    state = dict(vars(result))
    del state["contrast"]
    object.__setattr__(former, "__dict__", state)                   # as 0.7.0 pickled it
    loaded = pickle.loads(pickle.dumps(former))
    assert loaded.contrast == 1
    np.testing.assert_array_equal(loaded.cnr, result.cnr)


def test_opposite_contrast_message_does_not_depend_on_the_counts():
    """One text per contrast, so the default filter shows it once per call site in a loop."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _warn_if_opposite_contrast(np.array([-2.0, -2.0]), 1)
        _warn_if_opposite_contrast(np.array([-2.0, -2.0, -2.0, -2.0, 1.0]), 1)
        _warn_if_opposite_contrast(np.array([-2.0, -2.0]), -1)   # a peak, inverted
    texts = [str(w.message) for w in record]
    assert texts[0] == texts[1] != texts[2]
    assert "pass contrast=-1" in texts[0] and "pass contrast=1" in texts[2]


@pytest.mark.parametrize("noise", ["noise_rms", "floor"])
def test_contrast_minus_one_is_the_same_as_inverting_the_profiles_first(noise):
    """Every output of series_cnr(dip, contrast=-1) equals that of series_cnr(-dip), bit for bit.

    The fft-cnr path included: its noise level, centres, and single-frame CNR
    are read on the inverted rows, and the widths are fitted on them. Only
    ``contrast`` differs.
    """
    if not _has_series_fft_cnr():
        pytest.skip("needs fft-cnr 0.4.3 or later")
    exp, model, _, dip, _, _ = _peak_and_dip()
    inverted = series_cnr(-dip, exp.x, exp.times, model, noise=noise)
    declared = series_cnr(dip, exp.x, exp.times, model, noise=noise, contrast=-1)
    assert (inverted.contrast, declared.contrast) == (1, -1)
    _assert_same_fields(declared, inverted, skip=("contrast",))
    assert np.all(declared.cnr[:4] > 1.0)


def test_single_frame_cnr_is_the_same_for_a_dip_and_its_mirrored_peak():
    """fft-cnr's single-frame CNR is a magnitude, so it cannot tell a dip from a peak.

    At initial CNR 30 fft-cnr keeps its fit on every frame in both
    orientations, and the two agree to the optimiser's rounding (4e-9 of the
    value on fft-cnr 0.4.3), not bit for bit. Near the noise the fit can be
    kept in one orientation and refused in the other, and the two then differ
    by much more (``per_frame_cnr``'s docstring).
    """
    if not _has_series_fft_cnr():
        pytest.skip("needs fft-cnr 0.4.3 or later")
    from width_debias import per_frame_cnr
    _, _, peak, dip, _, _ = _peak_and_dip()
    np.testing.assert_allclose(per_frame_cnr(dip), per_frame_cnr(peak), rtol=1e-6)


# --------------------------------------------------------------------------
# the constant-baseline width fit
# --------------------------------------------------------------------------
@pytest.mark.parametrize("base", list(SHAPES.values()), ids=list(SHAPES))
def test_constant_baseline_fit_recovers_the_width_under_a_known_constant(base):
    """Noise-free profile plus a known constant: width, amplitude and constant are recovered."""
    exp = Experiment(D=0.02)
    clean = base.noise_free_series(exp)
    model = ConstantBaselineModel(base)
    for frame in (0, 6, 11):
        truth = exp.nominal_sigma2[frame]
        for constant in (0.0, 0.3, -0.2):
            fit, fitted_constant = model.fit_with_constant(exp.x, clean[frame] + constant)
            assert fit.ok
            assert fit.sigma2 == pytest.approx(truth, rel=1e-4)
            assert fit.amplitude == pytest.approx(exp.amplitude[frame], rel=1e-4)
            assert fitted_constant == pytest.approx(constant, abs=1e-5 * exp.amplitude0)
            assert model.fit_sigma2(exp.x, clean[frame] + constant) == fit
        # the plain fit is pulled by the constant; this one is not
        biased = base.fit_sigma2(exp.x, clean[frame] + 0.3).sigma2
        assert abs(biased - truth) > 10 * abs(model.fit_sigma2(exp.x, clean[frame] + 0.3).sigma2 - truth)


@pytest.mark.parametrize("base", list(SHAPES.values()), ids=list(SHAPES))
@pytest.mark.parametrize("half_window", [2.0, 2.2, 2.5, 3.0, 4.0, 6.0])
@pytest.mark.parametrize("constant", [0.3, -0.5])
def test_constant_baseline_fit_recovers_the_width_on_a_narrow_window(base, half_window, constant):
    """The amplitude bound must not cut off the peak when the window is narrow.

    A bound of twice max|y - median| falls below the peak on the narrowest of
    these windows; twice the range does not.
    """
    from width_debias.fisher import _profile_stack
    x = np.linspace(-half_window, half_window, 121)
    clean = _profile_stack(base, x, np.array([1.0]), np.array([1.0]))[0]
    fit, fitted_constant = ConstantBaselineModel(base).fit_with_constant(x, clean + constant)
    assert fit.ok
    assert fit.sigma2 == pytest.approx(1.0, rel=1e-4)
    assert fit.amplitude == pytest.approx(1.0, rel=1e-4)
    assert fitted_constant == pytest.approx(constant, abs=1e-4)


@pytest.mark.parametrize("base", list(SHAPES.values()), ids=list(SHAPES))
@pytest.mark.parametrize("cnr", [1.0, 2.0, 5.0])
def test_constant_baseline_fit_sigma2_is_unchanged_by_an_added_constant(base, cnr):
    """Equivariance: adding a constant to a noisy profile moves the width only by rounding."""
    exp = Experiment(D=0.0)
    model = ConstantBaselineModel(base)
    clean = base.noise_free_series(exp)[0]
    rng = np.random.default_rng(int(10 * cnr))
    for _ in range(5):
        row = clean + rng.normal(0.0, exp.amplitude0 / cnr, clean.shape)
        reference = model.fit_sigma2(exp.x, row).sigma2
        for constant in (0.3, -0.7, 10.0):
            assert model.fit_sigma2(exp.x, row + constant).sigma2 == pytest.approx(
                reference, rel=1e-5)


def test_constant_baseline_fit_is_equivariant_on_noisy_profiles():
    exp = Experiment(D=0.02)
    model = ConstantBaselineModel(GaussianModel())
    clean = GaussianModel().noise_free_series(exp)
    noisy = clean + np.random.default_rng(3).normal(0.0, exp.amplitude0 / 21.0, clean.shape)
    for row in noisy[:6]:
        np.testing.assert_allclose(model.fit_sigma2(exp.x, row + 0.1).sigma2,
                                   model.fit_sigma2(exp.x, row).sigma2, rtol=1e-6)


@pytest.mark.parametrize("base", list(SHAPES.values()), ids=list(SHAPES))
def test_constant_baseline_fit_starts_and_bounds_match_the_base_fit(monkeypatch, base):
    """The fit with a constant starts where the base fit starts, within the same bounds.

    Both fits are recorded at the scaled fit's call, in the data's units, with
    the parameter roles that set their scaling. The base fit is run on the
    median-subtracted profile, which is what the fit with a constant fits. The
    width, centre and amplitude starts and the width and centre bounds must
    agree; the amplitude's upper bound is the documented difference (twice the
    range against twice max|y|), and the constant starts at 0, unbounded.
    """
    import width_debias.fit as fit_module
    import width_debias.models as models_module
    real_fit = fit_module._curve_fit_scaled
    calls = []

    def recording_fit(f, x, y, *, p0, bounds, roles, maxfev):
        calls.append((list(p0), list(bounds[0]), list(bounds[1]), tuple(roles)))
        return real_fit(f, x, y, p0=p0, bounds=bounds, roles=roles, maxfev=maxfev)

    monkeypatch.setattr(fit_module, "_curve_fit_scaled", recording_fit)
    monkeypatch.setattr(models_module, "_curve_fit_scaled", recording_fit)
    exp = Experiment(D=0.02)
    clean = base.noise_free_series(exp)[5]
    row = clean + 0.2 + np.random.default_rng(11).normal(0.0, exp.amplitude0 / 8.0, clean.shape)
    base.fit_sigma2(exp.x, row - np.median(row))
    ConstantBaselineModel(base).fit_sigma2(exp.x, row)
    (p_base, lo_base, hi_base, roles_base), (p_const, lo_const, hi_const, roles_const) = calls
    assert roles_const == roles_base + ("amplitude",)     # the constant scales like y
    amp = 2 if isinstance(base, GaussianModel) else 0     # amplitude's place in p0
    assert p_const[:3] == p_base and p_const[3] == 0.0
    assert lo_const[:3] == lo_base and lo_const[3] == -np.inf
    assert [h for k, h in enumerate(hi_const[:3]) if k != amp] == [
        h for k, h in enumerate(hi_base) if k != amp]
    assert hi_const[3] == np.inf
    assert hi_const[amp] == 2.0 * np.ptp(row)


def test_constant_baseline_model_rejects_bases_without_a_fixed_shape():
    with pytest.raises(TypeError):
        ConstantBaselineModel(VoigtModel(fit_gamma=True))
    with pytest.raises(TypeError):
        ConstantBaselineModel(MomentModel())


def test_constant_baseline_model_spec_round_trip():
    model = model_from_spec("generalized_gaussian:1.5+constant")
    assert isinstance(model, ConstantBaselineModel) and model.base.shape == 1.5
    assert model.name == "generalized_gaussian_constant"
    assert spec_tag("generalized_gaussian:1.5+constant") == "generalized_gaussian_p1.5_constant"
    assert isinstance(model_from_spec("voigt+constant").base, VoigtModel)


def test_constant_baseline_draws_the_base_models_lorentzian():
    """The wrapper draws its base's profile, so it has the base's Lorentzian half-width."""
    from width_debias.models import lorentzian_hwhm
    assert lorentzian_hwhm(ConstantBaselineModel(VoigtModel(gamma=0.2))) == 0.2
    assert lorentzian_hwhm(ConstantBaselineModel(GaussianModel())) == 0.0
    assert lorentzian_hwhm(ConstantBaselineModel(GeneralizedGaussianModel(shape=4.0))) == 0.0


def test_spreading_peak_accepts_a_constant_baseline_voigt_with_the_matching_peak():
    """run_ensemble accepts the wrapped Voigt at its own psf_hwhm and refuses another."""
    from width_debias import run_ensemble
    model = ConstantBaselineModel(VoigtModel(gamma=0.2))
    ens = run_ensemble(Experiment(D=0.1, spread_dims=1, psf_hwhm=0.2), 20.0, n_runs=2,
                       seed=1, model=model)
    assert ens.sigma2.shape[0] == 2
    with pytest.raises(ValueError, match="psf_hwhm"):
        run_ensemble(Experiment(D=0.1, spread_dims=1, psf_hwhm=0.3), 20.0, n_runs=1,
                     model=model)
    with pytest.raises(ValueError, match="psf_hwhm"):
        run_ensemble(Experiment(D=0.1, spread_dims=1, psf_hwhm=0.2), 20.0, n_runs=1,
                     model=ConstantBaselineModel(GaussianModel()))


def test_constant_baseline_raises_the_fisher_variance_of_the_width():
    """The constant is one more nuisance parameter, so Var(sigma_hat^2) rises."""
    x = Experiment().x
    plain = var_of_fitted_sigma2(GaussianModel(), x, 1.0, 0.01)
    constant = var_of_fitted_sigma2(ConstantBaselineModel(GaussianModel()), x, 1.0, 0.01)
    assert constant > plain


def test_constant_baseline_model_kwargs_rebuild_the_base(monkeypatch):
    """calibrate_cnr_sigma2's model_kwargs rebuild the base and keep the constant.

    The model the cells are fitted with is read where it reaches the cell
    worker, so the test sees the rebuilt base's own setting, not only the name.
    """
    import width_debias.calibration as calibration_module
    worker = calibration_module._cell_worker
    seen = []

    def recording_worker(args):
        seen.append(args[8])
        return worker(args)

    monkeypatch.setattr(calibration_module, "_cell_worker", recording_worker)
    grid = calibrate_cnr_sigma2(ConstantBaselineModel(GaussianModel()),
                                sigma2_grid=np.array([1.0]), cnr_grid=np.array([20.0]),
                                n_runs=5, seed=1, n_workers=1, model_kwargs={"max_sigma2": 9.0})
    assert grid.model_name == "gaussian_constant"
    assert len(seen) == 1
    assert isinstance(seen[0], ConstantBaselineModel)
    assert isinstance(seen[0].base, GaussianModel) and seen[0].base.max_sigma2 == 9.0


def test_constant_baseline_provenance_names_the_base_settings():
    """The recorded model description is stable and carries the base's max_sigma2."""
    from width_debias.calibration import _describe_model
    model = ConstantBaselineModel(GaussianModel(max_sigma2=9.0))
    assert _describe_model(model) == "ConstantBaselineModel({'base': GaussianModel({'max_sigma2': 9.0})})"
    assert _describe_model(GaussianModel()) == "GaussianModel({'max_sigma2': None})"
    assert _describe_model(VoigtModel()) == (
        "VoigtModel({'gamma': 0.3, 'fit_gamma': False, 'name': 'voigt'})")


def test_calibrations_accept_the_constant_baseline_model():
    """calibrate_cnr_sigma2 and calibrate_d_free build lookups with it, as a user's own run would."""
    model = ConstantBaselineModel(GaussianModel())
    grid = calibrate_cnr_sigma2(model, sigma2_grid=np.array([1.0, 1.5]),
                                cnr_grid=np.array([5.0, 20.0]), n_runs=20, seed=1,
                                n_workers=1)
    assert grid.model_name == "gaussian_constant"
    assert np.all(np.isfinite(grid.sigma2_bias))
    lookup = calibrate_d_free(np.array([10.0, 40.0]), n_runs=10, seed=1, model=model)
    assert isinstance(lookup, BiasLookup)
    assert "ConstantBaselineModel" in lookup.model_spec
    assert np.all(np.isfinite(lookup.sigma2_bias(np.array([3.0, 10.0]))))


# --------------------------------------------------------------------------
# the former names
# --------------------------------------------------------------------------
def test_series_cnr_former_names_warn_and_give_the_same_result():
    """variances= and SeriesCNR's template_variance and variance still work, with a warning."""
    clean, x, t, v = _toy_series()
    kw = dict(centres=np.zeros(t.size), noise_level=0.1)
    current = series_cnr(clean, x, t, GaussianModel(), sigma2=v, **kw)
    with pytest.warns(DeprecationWarning, match="the keyword 'variances' is deprecated; use 'sigma2'"):
        former = series_cnr(clean, x, t, GaussianModel(), variances=v, **kw)
    np.testing.assert_array_equal(former.cnr, current.cnr)
    with pytest.warns(DeprecationWarning, match="the attribute 'template_variance' is deprecated; use 'template_sigma2'"):
        np.testing.assert_array_equal(current.template_variance, current.template_sigma2)
    with pytest.warns(DeprecationWarning, match="the attribute 'variance' is deprecated; use 'sigma2'"):
        np.testing.assert_array_equal(current.variance, current.sigma2)
    with pytest.raises(TypeError, match="got both"):
        series_cnr(clean, x, t, GaussianModel(), sigma2=v, variances=v, **kw)


def test_series_cnr_fits_a_model_written_before_the_rename():
    """A user's model written for 0.6.0 still gives the widths series_cnr fits.

    Its fit_variance returns what a 0.6.0 fit returned: variance, amplitude,
    at_wall and ok, with no sigma2.
    """
    from types import SimpleNamespace
    clean, x, t, _ = _toy_series()
    base = GaussianModel()

    # Overriding the former name warns once, at the class statement.
    with pytest.warns(DeprecationWarning, match="fit_variance on FormerModel"):
        class FormerModel(GaussianModel):
            def fit_variance(self, xx, y):              # overrides the former name only
                fit = base.fit_sigma2(xx, y)
                return SimpleNamespace(variance=fit.sigma2, amplitude=fit.amplitude,
                                       at_wall=fit.at_wall, ok=fit.ok)

    kw = dict(centres=np.zeros(t.size), noise_level=0.1)
    current = series_cnr(clean, x, t, base, **kw)
    # A result with only .variance warns where its width is read.
    with pytest.warns(DeprecationWarning, match="variance and no sigma2"):
        former = series_cnr(clean, x, t, FormerModel(), **kw)
    np.testing.assert_array_equal(former.sigma2, current.sigma2)
    np.testing.assert_array_equal(former.cnr, current.cnr)
