"""Sanity tests for width-debias.

Most are smoke tests that keep the moving parts wired together. The tests under
"Release guarantees" pin what the release notes promise: the subtraction itself,
the saved lookup's weights, worker-count independence, and the failed-fit
fallback. They import the installed package, not ``src/``; CI installs it
non-editable, so it tests what ships.
"""
import dataclasses
import warnings

import numpy as np
import pytest

from width_debias import (AnomalousExperiment, CalibrationRangeWarning,
                            ConstantBaselineModel, Experiment,
                            GaussianModel, GeneralizedGaussianModel, MomentModel,
                            MultiExpExperiment, UnboundedGaussianModel,
                            UnusableCNRWarning, VoigtModel, WhiteNoise,
                            calibrate_d_free,
                            cnr_per_frame, evaluate, frame_stats,
                            model_from_spec, run_ensemble, spec_tag)
from width_debias.fisher import per_frame_crlb, sequence_fisher_information
from width_debias.fit import fit_D, fit_sigma2
from width_debias.models import MODELS
from width_debias.simulate import noise_free_series


def test_noise_free_fit_recovers_variance():
    """A clean profile must fit back to its known variance."""
    exp = Experiment(D=0.0)
    profiles = noise_free_series(exp)
    ff = fit_sigma2(exp.x, profiles[0])
    assert ff.ok
    assert ff.sigma2 == pytest.approx(exp.sigma0 ** 2, rel=1e-3)


def test_noise_free_fit_D_is_exact():
    """With no noise the linear MSD fit returns D exactly."""
    exp = Experiment(D=0.03)
    profiles = noise_free_series(exp)
    sigma2 = np.array([fit_sigma2(exp.x, row).sigma2 for row in profiles])
    msd = sigma2 - sigma2[0]
    d = fit_D(exp.times, msd, np.ones_like(msd))
    assert d.ok
    assert d.D == pytest.approx(exp.D, rel=1e-3)


def test_fit_D_covariance_se():
    """fit_D reports the weighted-LS covariance SE of D: it matches the closed
    form Var(slope)=Sw/(Sw*Swtt-Swt^2) and shrinks as 1/sqrt(precision)."""
    t = np.array([0.0, 1.0, 2.0, 3.0])
    msd = np.array([0.0, 0.04, 0.08, 0.12])   # slope 0.04 -> D = 0.02
    w = np.array([0.0, 1.0, 1.0, 1.0])        # t=0 carries no slope weight
    d = fit_D(t, msd, w)
    assert d.ok and np.isfinite(d.D_se) and d.D_se > 0
    good = w > 0
    sw = w[good].sum(); swt = (w[good] * t[good]).sum()
    swtt = (w[good] * t[good] ** 2).sum()
    assert d.D_se == pytest.approx(np.sqrt(sw / (sw * swtt - swt ** 2)) / 2,
                                   rel=1e-9)
    # 10x more precise data -> SE shrinks by sqrt(10).
    assert fit_D(t, msd, 10.0 * w).D_se == pytest.approx(d.D_se / np.sqrt(10),
                                                         rel=1e-6)


def test_sigma2_bias_is_positive_and_grows_at_low_cnr():
    """The derived prediction: sigma_hat^2 is biased high by its estimation
    variance, more so at low CNR (DERIVATION.md s.2)."""
    exp = Experiment(D=0.02)
    lo = frame_stats(run_ensemble(exp, cnr0=4.0, n_runs=300, seed=0))
    hi = frame_stats(run_ensemble(exp, cnr0=60.0, n_runs=300, seed=0))
    assert np.nanmean(lo.sigma2_bias) > 0.0
    assert np.nanmean(lo.sigma2_bias) > np.nanmean(hi.sigma2_bias)


def test_truncation_fraction_grows_at_low_cnr():
    """More MSD points fall at or below zero at low CNR: p is larger when
    CNR_0 is small."""
    exp = Experiment(D=0.02)
    lo = frame_stats(run_ensemble(exp, cnr0=2.0, n_runs=300, seed=0))
    hi = frame_stats(run_ensemble(exp, cnr0=40.0, n_runs=300, seed=0))
    assert np.nanmean(lo.trunc_fraction) > np.nanmean(hi.trunc_fraction)


def test_low_cnr_inflates_D():
    """The known result: at low CNR the mean fitted D is biased high."""
    exp = Experiment(D=0.02)
    ens = run_ensemble(exp, cnr0=3.0, n_runs=400, seed=0)
    slopes = []
    for r in range(ens.n_runs):
        d = fit_D(exp.times, ens.msd[r], np.ones(exp.n_frames))
        if d.ok:
            slopes.append(d.D)
    assert np.mean(slopes) > exp.D  # positive (high) bias


@pytest.mark.parametrize("model", [
    GaussianModel(),
    VoigtModel(gamma=0.3),
    GeneralizedGaussianModel(shape=1.5),
    GeneralizedGaussianModel(shape=3.0),
    MomentModel(),
])
def test_models_recover_noise_free_variance(model):
    """Every estimator must recover the known variance from clean profiles."""
    exp = Experiment(D=0.02, n_frames=6, t_max=2.0)
    clean = model.noise_free_series(exp)
    for f in range(exp.n_frames):
        ff = model.fit_sigma2(exp.x, clean[f])
        assert ff.ok
        assert ff.sigma2 == pytest.approx(exp.nominal_sigma2[f], rel=5e-3)


# Peak heights from 1e-6 to 1e3, and lengths written in metres, micrometres,
# nanometres and pixels (sigma0 = 1e-6, 1, 1000 and 20 in the axis's own
# units), bracketed by spot widths of 1e-9 and 1e6 axis units.
SCALE_PEAKS = 10.0 ** np.arange(-6, 4)
SCALE_UNITS = [1e-9, 1e-6, 1.0, 1e3, 20.0, 1e6]
SCALE_UNIT_IDS = ["sigma0_1e-9", "metres", "micrometres", "nanometres", "pixels",
                  "sigma0_1e6"]
# Each entry builds the model for a length unit. The Lorentzian half-width is a
# length, so a Voigt model's gamma scales with the unit; the other models have
# no length of their own.
SCALE_MODELS = {
    "gaussian": lambda unit: GaussianModel(),
    "unbounded": lambda unit: UnboundedGaussianModel(),
    "voigt": lambda unit: VoigtModel(gamma=0.3 * unit),
    "voigt_fit_gamma": lambda unit: VoigtModel(gamma=0.3 * unit, fit_gamma=True),
    "gengauss_1.5": lambda unit: GeneralizedGaussianModel(shape=1.5),
    "gengauss_4": lambda unit: GeneralizedGaussianModel(shape=4.0),
    "gaussian_constant": lambda unit: ConstantBaselineModel(GaussianModel()),
    "voigt_constant": lambda unit: ConstantBaselineModel(VoigtModel(gamma=0.3 * unit)),
    "gengauss_1.5_constant": lambda unit: ConstantBaselineModel(
        GeneralizedGaussianModel(shape=1.5)),
    "gengauss_4_constant": lambda unit: ConstantBaselineModel(
        GeneralizedGaussianModel(shape=4.0)),
}


@pytest.mark.filterwarnings("error::width_debias.FitStalledWarning")
@pytest.mark.parametrize("unit", SCALE_UNITS, ids=SCALE_UNIT_IDS)
@pytest.mark.parametrize("make_model", SCALE_MODELS.values(), ids=SCALE_MODELS.keys())
def test_fitted_width_does_not_depend_on_the_data_scale(make_model, unit):
    """A noise-free profile gives its nominal width at any peak height, in any
    length unit, and on an axis that starts at zero (pixel indices) or sits far
    from it (a stage position), as well as on one centred at zero. Fitted
    unscaled, the solver stops before it converges on small values (variance
    1.0043 for a nominal 1 at peak 1e-4, 5.5 at 3e-5) and on small lengths
    (0.926 with lengths in metres)."""
    model = make_model(unit)
    exp = Experiment(D=0.0, n_frames=1, sigma0=unit)
    clean = model.noise_free_series(exp)[0]
    for shift in (0.0, -exp.x[0], 1e4 * unit):
        for peak in SCALE_PEAKS:
            ff = model.fit_sigma2(exp.x + shift, peak * clean / np.max(clean))
            assert ff.ok
            assert ff.sigma2 == pytest.approx(exp.nominal_sigma2[0], rel=1e-6), (shift, peak)
            assert ff.amplitude == pytest.approx(peak, rel=1e-6), (shift, peak)


@pytest.mark.parametrize("make_model", SCALE_MODELS.values(), ids=SCALE_MODELS.keys())
def test_a_descending_axis_falls_back(make_model):
    """An axis that runs downward is not fitted: the fit returns its fallback
    with ``ok`` False, as it did before the scaling, rather than a width from
    reversed bounds."""
    model = make_model(1.0)
    exp = Experiment(D=0.0, n_frames=1)
    clean = model.noise_free_series(exp)[0]
    assert not model.fit_sigma2(exp.x[::-1], clean[::-1]).ok


def test_scaled_fit_refuses_roles_that_do_not_match_the_parameters():
    """A roles tuple of the wrong length raises TypeError, which the fits do not
    catch, rather than a ValueError they would take for a failed fit."""
    from width_debias.fit import _curve_fit_scaled, _gaussian_sigma2
    x = np.linspace(-6.0, 6.0, 241)
    with pytest.raises(TypeError, match="2 roles for 3 parameters"):
        _curve_fit_scaled(_gaussian_sigma2, x, np.exp(-0.5 * x ** 2), p0=[0.0, 1.0, 1.0],
                          bounds=([-2.0, 0.01, 0.0], [2.0, 100.0, 2.0]),
                          roles=("position", "amplitude"), maxfev=100)


@pytest.mark.filterwarnings("error::width_debias.FitStalledWarning")
@pytest.mark.parametrize("make_model", SCALE_MODELS.values(), ids=SCALE_MODELS.keys())
def test_ordinary_noisy_fits_do_not_stall(make_model):
    """Noisy fits from per-frame CNR 0.3 to 20, some of which end at the lower
    bound, never stop within one step of their start."""
    model = make_model(1.0)
    exp = Experiment(D=0.0, n_frames=1)
    clean = model.noise_free_series(exp)[0]
    clean = clean / np.max(clean)
    rng = np.random.default_rng(35)
    for cnr in (0.3, 1.0, 5.0, 20.0):
        for _ in range(25):
            model.fit_sigma2(exp.x, clean + rng.normal(0.0, 1.0 / cnr, clean.size))


def test_a_fit_that_stops_at_its_start_warns():
    """Started on the least-squares answer of a noise-free profile, the solver
    stops after one evaluation, and the fit warns."""
    from width_debias import FitStalledWarning
    from width_debias.fit import _curve_fit_scaled, _gaussian_sigma2
    x = np.linspace(-6.0, 6.0, 241)
    y = 1e-4 * np.exp(-0.5 * x ** 2)
    with pytest.warns(FitStalledWarning, match=r"within one step of its start \(1 evaluation\)"):
        popt = _curve_fit_scaled(_gaussian_sigma2, x, y, p0=[0.0, 1.0, 1e-4],
                                 bounds=([-2.0, 0.01, 0.0], [2.0, 100.0, 2e-4]),
                                 roles=("position", "length^2", "amplitude"), maxfev=100)
    assert popt == pytest.approx([0.0, 1.0, 1e-4])


@pytest.mark.parametrize("nfev, warns", [(1, True), (2, True), (3, False)])
def test_stall_warning_fires_up_to_two_evaluations(monkeypatch, nfev, warns):
    """The warning's threshold: a solver that stops after one or two
    evaluations has taken at most one step; three evaluations do not warn."""
    import warnings
    import width_debias.fit as fit_module

    def stop_at_start(f, x, y, p0, **kwargs):
        return np.asarray(p0, float), None, {"nfev": nfev}, "stopped", 1

    monkeypatch.setattr(fit_module, "curve_fit", stop_at_start)
    x = Experiment().x
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit_module.fit_sigma2(x, np.exp(-0.5 * x ** 2))
    stalls = [w for w in caught if issubclass(w.category, fit_module.FitStalledWarning)]
    assert len(stalls) == (1 if warns else 0)


@pytest.mark.parametrize("model", [
    VoigtModel(gamma=0.3),
    GeneralizedGaussianModel(shape=1.5),
    MomentModel(),
])
def test_models_run_through_montecarlo(model):
    """Voigt, generalized-Gaussian and moment models run through the pipeline."""
    exp = Experiment(D=0.02, n_frames=8, t_max=2.0)
    ens = run_ensemble(exp, cnr0=20.0, n_runs=40, seed=0, model=model)
    assert ens.model_name == model.name
    assert ens.sigma2.shape == (40, exp.n_frames)
    assert np.isfinite(ens.cnr_frame).all()


def test_moment_estimator_can_go_negative():
    """The moment estimator has no fit bound, so it must admit negative
    variances at low CNR."""
    exp = Experiment(D=0.02, n_frames=8, t_max=2.0)
    ens = run_ensemble(exp, cnr0=4.0, n_runs=300, seed=0, model=MomentModel())
    finite = ens.sigma2[np.isfinite(ens.sigma2)]
    assert np.any(finite < 0.0)


def test_unbounded_matches_bounded_at_high_cnr():
    """With the wall removed, the fit must be identical to the bounded one when
    the wall does not bind -- i.e. at healthy CNR. There the zero bound is moot,
    but the bias is not: both fits carry the same width-estimation bias, which
    the correction still removes."""
    exp = Experiment(D=0.0)
    clean = noise_free_series(exp)
    rng = np.random.default_rng(0)
    noisy = clean[0] + rng.normal(0.0, exp.amplitude0 / 30.0, exp.x.size)
    bnd = fit_sigma2(exp.x, noisy)
    unb = UnboundedGaussianModel().fit_sigma2(exp.x, noisy)
    assert unb.sigma2 == pytest.approx(bnd.sigma2, rel=1e-3)
    assert not unb.at_wall   # the unbounded fit has no wall to pin against


def test_unbounded_recovers_noise_free_variance():
    """The unbounded fit must still recover the known variance from clean
    profiles -- removing the wall must not break the high-CNR estimator."""
    exp = Experiment(D=0.02, n_frames=6, t_max=2.0)
    model = UnboundedGaussianModel()
    clean = model.noise_free_series(exp)
    for f in range(exp.n_frames):
        ff = model.fit_sigma2(exp.x, clean[f])
        assert ff.ok
        assert ff.sigma2 == pytest.approx(exp.nominal_sigma2[f], rel=5e-3)


def test_unbounded_admits_negative_variance_in_deep_noise():
    """The precision-fitted unbounded estimator must be *able* to return a
    negative variance on peakless data -- the property a variance-parameterised
    fit cannot have (sigma^2 = 0 is an uncrossable singularity). Negatives are
    rare even here (a nonlinear fit favours a positive noise bump), so this
    needs enough pure-noise trials to be a reliable smoke test, not a one-shot.
    """
    model = UnboundedGaussianModel()
    x = Experiment().x
    rng = np.random.default_rng(3)
    saw_negative = False
    for _ in range(400):
        ff = model.fit_sigma2(x, rng.normal(0.0, 1.0, x.size))
        if np.isfinite(ff.sigma2) and ff.sigma2 < 0.0:
            saw_negative = True
            break
    assert saw_negative


def test_anomalous_reduces_to_fickian_at_alpha_one():
    """alpha = 1 must reproduce the Fickian Experiment exactly -- the
    consistency check the subdiffusive validation leans on."""
    fickian = Experiment(D=0.03)
    anomalous = AnomalousExperiment(D=0.03, alpha=1.0)
    assert np.allclose(anomalous.nominal_sigma2, fickian.nominal_sigma2)
    assert np.allclose(anomalous.nominal_msd, fickian.nominal_msd)


def test_anomalous_curvature_sign_matches_exponent():
    """MSD(t) = 2 D t^alpha is concave for alpha < 1 and convex for alpha > 1.
    That curvature is the disorder signature the correction must preserve."""
    t = AnomalousExperiment(alpha=0.6).times
    sub = AnomalousExperiment(D=0.02, alpha=0.6).nominal_msd
    sup = AnomalousExperiment(D=0.02, alpha=1.4).nominal_msd
    assert np.all(np.diff(sub[1:], 2) < 0)   # concave (drop the t=0 origin)
    assert np.all(np.diff(sup, 2) > 0)       # convex


def test_anomalous_noise_free_fit_recovers_imposed_variance():
    """The bed must actually produce profiles whose fitted width follows the
    imposed sigma^2(t) = sigma0^2 + 2 D t^alpha -- the premise of scoring the
    recovered alpha against truth."""
    exp = AnomalousExperiment(D=0.05, alpha=0.7, n_frames=8, t_max=3.0)
    clean = noise_free_series(exp)
    sigma2 = np.array([fit_sigma2(exp.x, row).sigma2 for row in clean])
    assert np.allclose(sigma2, exp.nominal_sigma2, rtol=5e-3)


def test_multiexp_single_component_reduces_to_single_exponential():
    """One component must reproduce the inherited single-exponential decay."""
    single = Experiment(tau=2.0)
    multi = MultiExpExperiment(tau=2.0, fractions=(1.0,), taus=(2.0,))
    assert np.allclose(multi.amplitude, single.amplitude)


def test_multiexp_normalised_to_initial_amplitude():
    """The summed decay is normalised so amplitude(0) = amplitude0, keeping the
    meaning of CNR_0 fixed across decay laws."""
    multi = MultiExpExperiment(amplitude0=1.0, fractions=(0.5, 0.5),
                               taus=(0.3, 3.0))
    assert multi.amplitude[0] == pytest.approx(1.0)
    assert np.all(np.diff(multi.amplitude) < 0)   # monotone decay


def test_multiexp_rejects_mismatched_components():
    """fractions and taus must pair up; a mismatch is a silent-bug risk."""
    with pytest.raises(ValueError):
        MultiExpExperiment(fractions=(0.5, 0.5), taus=(1.0,))


# --------------------------------------------------------------------------
# Spreading peak (Experiment.spread_dims)
# --------------------------------------------------------------------------
@pytest.mark.parametrize("bed, decay", [
    (Experiment(D=0.1), lambda t: np.exp(-t)),
    (AnomalousExperiment(D=0.1, alpha=0.7), lambda t: np.exp(-t)),
    (MultiExpExperiment(D=0.1, fractions=(0.3, 0.7), taus=(0.3, 2.0)),
     lambda t: (0.3 * np.exp(-t / 0.3) + 0.7 * np.exp(-t / 2.0)) / (0.3 + 0.7)),
], ids=["experiment", "anomalous", "multiexp"])
def test_default_peak_follows_each_bed_decay_alone(bed, decay):
    """Without spread_dims the peak is each bed's own decay law, and the profiles carry it.

    The decay is written out here (tau = 1) rather than read from the bed, so a
    default path that skipped a subclass's decay law, such as the sum of
    exponentials of MultiExpExperiment, fails.
    """
    assert np.array_equal(bed.amplitude, bed.decay_amplitude)
    assert np.array_equal(bed.spread_factor, np.ones(bed.n_frames))
    np.testing.assert_allclose(bed.amplitude, bed.amplitude0 * decay(bed.times), rtol=1e-14)
    assert np.array_equal(noise_free_series(bed).max(axis=1), bed.amplitude)


def test_spreading_fields_leave_the_positional_fields_in_place():
    """The spreading fields are keyword-only, so they never shift the positional fields."""
    from dataclasses import fields

    def positional(cls):
        return [f.name for f in fields(cls) if not f.kw_only]

    base = ["sigma0", "D", "tau", "amplitude0", "mean", "half_window", "n_pixels",
            "n_frames", "t_max"]
    assert positional(Experiment) == base
    assert positional(AnomalousExperiment) == base + ["alpha"]
    assert positional(MultiExpExperiment) == base + ["fractions", "taus"]


def test_spreading_peak_matches_the_gaussian_closed_form():
    """A summed profile loses peak as sigma0 / sigma_x; a centre cut also as sigma0 / sigma_y."""
    sigma0, amplitude0, D, D_y = 0.7, 2.5, 0.05, 0.02
    t = Experiment().times
    decay = amplitude0 * np.exp(-t)
    sigma_x = np.sqrt(sigma0 ** 2 + 2 * D * t)
    sigma_y = np.sqrt(sigma0 ** 2 + 2 * D_y * t)
    common = dict(sigma0=sigma0, amplitude0=amplitude0, D=D)
    np.testing.assert_allclose(Experiment(**common, spread_dims=1).amplitude,
                               decay * sigma0 / sigma_x, rtol=1e-13)
    np.testing.assert_allclose(Experiment(**common, spread_dims=2, D_y=D_y).amplitude,
                               decay * sigma0 / sigma_x * sigma0 / sigma_y, rtol=1e-13)
    np.testing.assert_allclose(Experiment(**common, spread_dims=2).amplitude,
                               decay * (sigma0 / sigma_x) ** 2, rtol=1e-13)


def test_spreading_peak_matches_the_unit_area_voigt_peak():
    """The Voigt peak falls as the unit-area Voigt peak, and the drawn profiles carry it.

    The reference is the closed form of that peak, erfcx(gamma / (sigma sqrt 2))
    / sigma up to a constant, not the voigt_profile call the code makes.
    """
    from scipy.special import erfcx
    exp = Experiment(D=0.1, spread_dims=1, psf_hwhm=0.3)

    def unit_area_peak(sigma):
        return erfcx(0.3 / (sigma * np.sqrt(2.0))) / sigma

    expected = (exp.decay_amplitude * unit_area_peak(np.sqrt(exp.nominal_sigma2))
                / unit_area_peak(exp.sigma0))
    np.testing.assert_allclose(exp.amplitude, expected, rtol=1e-12)
    clean = VoigtModel(gamma=0.3).noise_free_series(exp)
    np.testing.assert_allclose(clean.max(axis=1), exp.amplitude, rtol=1e-12)


def test_summed_voigt_profile_keeps_its_integral_apart_from_the_decay():
    """spread_dims=1 conserves the population of the Voigt profile too.

    The Lorentzian tails fall as 1/x^2, so the window is wider than for the
    Gaussian test below and the tolerance is set by the tails beyond it.
    """
    exp = Experiment(D=0.1, half_window=40.0, n_pixels=4001, spread_dims=1, psf_hwhm=0.3)
    clean = VoigtModel(gamma=0.3).noise_free_series(exp)
    integral_over_decay = clean.sum(axis=1) * (exp.x[1] - exp.x[0]) / exp.decay_amplitude
    np.testing.assert_allclose(integral_over_decay, integral_over_decay[0], rtol=1e-5)


def test_spreading_peak_follows_the_bed_spreading_and_decay_laws():
    """The factor reads each bed's own nominal_sigma2 and multiplies its own decay."""
    anomalous = AnomalousExperiment(D=0.05, alpha=0.7, spread_dims=1)
    t = anomalous.times
    np.testing.assert_allclose(anomalous.amplitude,
                               np.exp(-t) / np.sqrt(1 + 2 * 0.05 * t ** 0.7), rtol=1e-13)
    multi = MultiExpExperiment(D=0.05, fractions=(0.3, 0.7), taus=(0.3, 2.0), spread_dims=2)
    decay = (0.3 * np.exp(-t / 0.3) + 0.7 * np.exp(-t / 2.0)) / (0.3 + 0.7)
    np.testing.assert_allclose(multi.amplitude, decay / (1 + 2 * 0.05 * t), rtol=1e-13)


@pytest.mark.parametrize("model", [GaussianModel(), GeneralizedGaussianModel(shape=4.0)],
                         ids=["gaussian", "p4"])
def test_summed_profile_keeps_its_integral_apart_from_the_decay(model):
    """spread_dims=1 conserves the population: the integral over the decay is constant.

    With the default peak the integral grows as sigma_x(t) / sigma0 instead. The
    window is wide enough that the tails beyond it are negligible.
    """
    def integral_over_decay(exp):
        clean = model.noise_free_series(exp)
        return clean.sum(axis=1) * (exp.x[1] - exp.x[0]) / exp.decay_amplitude

    geometry = dict(D=0.1, half_window=12.0, n_pixels=481)
    spreading = integral_over_decay(Experiment(**geometry, spread_dims=1))
    np.testing.assert_allclose(spreading, spreading[0], rtol=1e-9)
    exp = Experiment(**geometry)
    np.testing.assert_allclose(integral_over_decay(exp) / spreading,
                               np.sqrt(exp.nominal_sigma2) / exp.sigma0, rtol=1e-9)


@pytest.mark.parametrize("spread", [dict(spread_dims=1), dict(spread_dims=2, D_y=0.03),
                                    dict(spread_dims=1, psf_hwhm=0.3)],
                         ids=["summed", "centre_cut", "voigt"])
def test_spreading_peak_keeps_the_initial_peak_and_changes_nothing_at_d_zero(spread):
    """amplitude(0) = amplitude0, so CNR_0 keeps its meaning; at D = 0 the peak is the decay's."""
    common = dict(sigma0=0.3, amplitude0=2.5)
    assert Experiment(D=0.05, **common, **spread).amplitude[0] == 2.5
    assert np.array_equal(Experiment(D=0.0, **common, **spread).amplitude,
                          Experiment(D=0.0, **common).amplitude)


@pytest.mark.parametrize("noise_model", [None, WhiteNoise()], ids=["inline", "white"])
def test_spreading_peak_draws_the_same_noise_from_the_same_seed(noise_model):
    """The noise depends only on the seed and amplitude0 / CNR_0, so the two peaks are paired."""
    class Recording(GaussianModel):
        def __init__(self):
            super().__init__()
            self.frames = []

        def fit_sigma2(self, x, y):
            self.frames.append(y.copy())
            return super().fit_sigma2(x, y)

    noise = {}
    for name, spread in (("decay", {}), ("spreading", dict(spread_dims=1))):
        exp = Experiment(D=0.1, n_frames=6, **spread)
        model = Recording()
        run_ensemble(exp, 8.0, n_runs=2, seed=3, model=model, workers=1, noise_model=noise_model)
        noise[name] = np.array(model.frames).reshape(2, 6, -1) - noise_free_series(exp)
    np.testing.assert_allclose(noise["spreading"], noise["decay"], rtol=0, atol=1e-14)


def test_cnr_per_frame_is_the_simulated_cnr_with_a_summed_spreading_peak():
    """With spread_dims=1, cnr_per_frame is Ensemble.cnr_frame for a Gaussian.

    With the default peak it is still the summed profile's CNR, which the
    default simulation's frames do not have.
    """
    spreading = Experiment(D=0.1, spread_dims=1)
    ens = run_ensemble(spreading, 8.0, n_runs=1, seed=0, workers=1)
    np.testing.assert_allclose(cnr_per_frame(spreading, ens.noise_sigma), ens.cnr_frame,
                               rtol=1e-15)
    default = Experiment(D=0.1)
    np.testing.assert_allclose(cnr_per_frame(default, ens.noise_sigma), ens.cnr_frame,
                               rtol=1e-14)
    held = run_ensemble(default, 8.0, n_runs=1, seed=0, workers=1).cnr_frame
    assert np.all(held[1:] > ens.cnr_frame[1:])


def test_cnr_per_frame_accepts_a_stand_in_without_spread_dims():
    """An object with only the fields the default branch reads works, as it did before
    spread_dims existed, and gives the same CNR as the Experiment it copies."""
    from types import SimpleNamespace
    exp = Experiment(D=0.1)
    stand_in = SimpleNamespace(amplitude=exp.amplitude, sigma0=exp.sigma0,
                               nominal_sigma2=exp.nominal_sigma2)
    assert np.array_equal(cnr_per_frame(stand_in, 0.1), cnr_per_frame(exp, 0.1))


def test_spreading_peak_refuses_a_peak_computed_for_another_profile():
    """A peak computed for another profile's Lorentzian would be silently wrong.

    Every path that draws the profiles or reads their peak refuses it: the
    Monte Carlo, each model's noise-free series, the Gaussian series, and the
    Fisher bounds.
    """
    voigt_peak = Experiment(D=0.1, spread_dims=1, psf_hwhm=0.3)
    gaussian_peak = Experiment(D=0.1, spread_dims=1)
    with pytest.raises(ValueError, match="psf_hwhm"):
        run_ensemble(gaussian_peak, 8.0, n_runs=1, model=VoigtModel(gamma=0.3))
    with pytest.raises(ValueError, match="psf_hwhm"):
        run_ensemble(voigt_peak, 8.0, n_runs=1)
    for model in (GaussianModel(), GeneralizedGaussianModel(shape=4.0), MomentModel(),
                  UnboundedGaussianModel(), VoigtModel(gamma=0.2)):
        with pytest.raises(ValueError, match="psf_hwhm"):
            model.noise_free_series(voigt_peak)
    with pytest.raises(ValueError, match="psf_hwhm"):
        noise_free_series(voigt_peak)
    with pytest.raises(ValueError, match="psf_hwhm"):
        per_frame_crlb(VoigtModel(gamma=0.3), gaussian_peak, 0.1)
    with pytest.raises(ValueError, match="psf_hwhm"):
        sequence_fisher_information(GaussianModel(), voigt_peak, 0.1)
    assert VoigtModel(gamma=0.3).noise_free_series(voigt_peak).shape == (12, 241)


@pytest.mark.parametrize("settings, field", [
    (dict(spread_dims=3), "spread_dims"),
    (dict(spread_dims=True), "spread_dims"),
    (dict(spread_dims=1, psf_hwhm=-0.1), "psf_hwhm"),
    (dict(psf_hwhm=0.3), "psf_hwhm"),
    (dict(spread_dims=1, D_y=0.01), "D_y"),
    (dict(spread_dims=2, D_y=-0.01), "D_y"),
    (dict(spread_dims=2, D_y=float("nan")), "D_y"),
    (dict(spread_dims=2, D_y=float("inf")), "D_y"),
    (dict(spread_dims=1, psf_hwhm=float("nan")), "psf_hwhm"),
    (dict(spread_dims=1, psf_hwhm=float("inf")), "psf_hwhm"),
    (dict(spread_dims=1, psf_hwhm=None), "psf_hwhm"),
], ids=["spread_3", "spread_bool", "negative_psf", "psf_without_spread", "d_y_summed",
        "negative_d_y", "nan_d_y", "inf_d_y", "nan_psf", "inf_psf", "none_psf"])
def test_experiment_refuses_spreading_settings_it_cannot_honour(settings, field):
    """Settings the peak would ignore or misread raise instead of passing silently.

    A NaN would otherwise pass every comparison and make every frame NaN.
    """
    with pytest.raises(ValueError, match=field):
        Experiment(**settings)


def test_subclass_checks_the_spreading_settings_too():
    """MultiExpExperiment runs the base class's checks before its own."""
    with pytest.raises(ValueError, match="D_y"):
        MultiExpExperiment(fractions=(1.0,), taus=(1.0,), spread_dims=1, D_y=0.01)


def test_centre_cut_with_no_spreading_along_y_falls_as_the_summed_profile():
    """An explicit D_y = 0 leaves the y factor at 1, so the centre cut equals spread_dims=1."""
    centre = Experiment(D=0.05, spread_dims=2, D_y=0.0).amplitude
    np.testing.assert_allclose(centre, Experiment(D=0.05, spread_dims=1).amplitude, rtol=1e-15)


def test_voigt_centre_cut_falls_as_the_product_of_unit_area_voigt_peaks():
    """Along both axes the factor is the closed-form unit-area Voigt peak ratio."""
    from scipy.special import erfcx

    def unit_area_peak(sigma):
        return erfcx(0.3 / (sigma * np.sqrt(2.0))) / sigma

    exp = Experiment(D=0.1, spread_dims=2, D_y=0.04, psf_hwhm=0.3)
    t = exp.times
    sigma_x, sigma_y = np.sqrt(1.0 + 0.2 * t), np.sqrt(1.0 + 0.08 * t)
    expected = (np.exp(-t) * unit_area_peak(sigma_x) / unit_area_peak(1.0)
                * unit_area_peak(sigma_y) / unit_area_peak(1.0))
    np.testing.assert_allclose(exp.amplitude, expected, rtol=1e-12)


def test_anomalous_centre_cut_spreads_along_y_by_the_bed_law():
    """The y width follows the bed's own t^alpha law, scaled by D_y / D."""
    exp = AnomalousExperiment(D=0.05, alpha=0.7, spread_dims=2, D_y=0.02)
    t = exp.times
    expected = np.exp(-t) / np.sqrt(1 + 2 * 0.05 * t ** 0.7) / np.sqrt(1 + 2 * 0.02 * t ** 0.7)
    np.testing.assert_allclose(exp.amplitude, expected, rtol=1e-13)


def test_run_ensemble_checks_the_spreading_peak_for_any_model():
    """A user model whose noise-free series does not check is still checked."""
    class Unchecked:
        name = "unchecked"

        def noise_free_series(self, exp):
            return np.array([a * np.exp(-0.5 * (exp.x - exp.mean) ** 2 / v)
                             for a, v in zip(exp.amplitude, exp.nominal_sigma2)])

        def fit_sigma2(self, x, y):
            return fit_sigma2(x, y)

    with pytest.raises(ValueError, match="psf_hwhm"):
        run_ensemble(Experiment(D=0.1, spread_dims=1, psf_hwhm=0.3), 8.0, n_runs=1,
                     model=Unchecked())


def test_lorentzian_half_width_goes_by_class_not_attribute():
    """Only a VoigtModel or a subclass has a Lorentzian; a gamma elsewhere is not one."""
    from width_debias.models import lorentzian_hwhm

    class SharperVoigt(VoigtModel):
        pass

    class OtherGamma:
        gamma = 0.3

    assert lorentzian_hwhm(SharperVoigt(gamma=0.2)) == 0.2
    assert lorentzian_hwhm(OtherGamma()) == 0.0
    assert lorentzian_hwhm(GaussianModel()) == 0.0


def test_generalized_gaussian_variance_factor():
    """The p=2 generalized Gaussian must reduce to the plain Gaussian."""
    g2 = GeneralizedGaussianModel(shape=2.0)
    assert g2.sigma2_factor == pytest.approx(1.0, rel=1e-6)


def test_model_from_spec_sets_shape():
    """A shape in the spec must reach the model; the bare name is p = 2.

    The bare ``generalized_gaussian`` is a Gaussian profile, so a validation
    that means to test a non-Gaussian shape must carry the exponent through
    the spec string that worker processes rebuild the model from.
    """
    assert model_from_spec("generalized_gaussian").shape == 2.0
    heavy = model_from_spec("generalized_gaussian:1.5")
    assert isinstance(heavy, GeneralizedGaussianModel)
    assert heavy.shape == 1.5
    assert isinstance(model_from_spec("voigt"), VoigtModel)
    assert spec_tag("generalized_gaussian:4") == "generalized_gaussian_p4"
    assert spec_tag("gaussian") == "gaussian"
    with pytest.raises(ValueError):
        model_from_spec("voigt:1.5")
    with pytest.raises(ValueError):
        model_from_spec("lorentzian")


def test_evaluate_runs_and_returns_all_schemes():
    """The end-to-end harness produces a bias curve for every scheme."""
    exp = Experiment(D=0.02)
    grid = np.array([3.0, 10.0, 30.0])
    model = calibrate_d_free(grid, n_runs=150, seed=1)
    results = evaluate(exp, grid, model, n_runs=150, seed=5000)
    assert set(results) == {"ols", "inverse_variance", "subtract", "mas"}
    for r in results.values():
        assert r.mean_bias.shape == grid.shape
        assert np.all(np.isfinite(r.mean_bias))


def test_subtract_beats_inverse_variance_at_low_cnr():
    """The derived scheme should leave less D-bias than inverse-variance in
    the low-CNR regime where the noise bias is large, with the recommended
    D-free calibration (built at D = 0, applied at D = 0.02)."""
    exp = Experiment(D=0.02)
    grid = np.array([6.0, 10.0, 18.0, 32.0])
    model = calibrate_d_free(grid, n_runs=300, seed=1)
    results = evaluate(exp, grid, model, n_runs=300, seed=5000)
    iv = np.nanmean(np.abs(results["inverse_variance"].mean_bias - 1.0))
    fn = np.nanmean(np.abs(results["subtract"].mean_bias - 1.0))
    assert fn < iv


def test_interp_se_matches_hand_calculation():
    """The 1-D lookup SE uses the same interpolation weights as the lookup."""
    from width_debias.bias_lookup import _interp_se
    xp = np.array([1.0, 2.0, 4.0])
    sp = np.array([0.3, 0.4, 0.1])
    # x = 1.5 sits halfway between points 0 and 1.
    assert _interp_se(1.5, xp, sp) == pytest.approx(np.sqrt(0.25 * 0.09 + 0.25 * 0.16))
    # Outside the grid the edge point's SE applies (np.interp clamps).
    assert _interp_se(10.0, xp, sp) == pytest.approx(0.1)


def test_calibration_se_fields_populated_and_absent():
    """frame_stats -> from_stats carries sigma2_bias SE; a bare model returns NaN."""
    from width_debias import BiasLookup, calibrate_d_free
    trunc = calibrate_d_free(np.array([5.0, 20.0]), n_runs=60, seed=3)
    assert trunc.sigma2_bias_se_grid is not None
    assert trunc.sigma2_bias_se_grid.shape == trunc.sigma2_bias_grid.shape
    assert np.all(trunc.sigma2_bias_se_grid[np.isfinite(trunc.sigma2_bias_se_grid)] >= 0)
    bare = BiasLookup(cnr_grid=trunc.cnr_grid, p_grid=trunc.p_grid,
                           relvar_grid=trunc.relvar_grid,
                           sigma2_bias_grid=trunc.sigma2_bias_grid)
    assert np.isnan(bare.sigma2_bias_se(3.0))


def test_frame_variance_weights_do_not_spike_at_calibration_cnr0():
    """The 1-D weights use per-frame Var(sigma_hat^2), not the MSD-point lookup.

    The MSD-point lookup has a 0 at every calibration CNR_0 (MSD(0) = 0 by
    construction), so a frame next to one drew a huge weight. The per-frame
    grid has no zeros, and the weights it gives grow smoothly with CNR.
    """
    from dataclasses import replace
    from width_debias import calibrate_d_free, msd_and_weights
    trunc = calibrate_d_free(np.array([5.0, 20.0]), n_runs=60, seed=3)
    assert trunc.framevar_grid is not None
    assert trunc.framevar_grid.shape == trunc.cnr_grid.shape
    assert np.all(trunc.framevar_grid > 0)
    assert np.any(trunc.relvar_grid == 0)
    # Frames of a CNR_0 = 20 measurement; one sits next to the CNR_0 = 5 point.
    cnr = 20.0 * np.exp(-Experiment().times)
    k = np.argmin(np.abs(cnr - 5.0))
    cnr[k] = 5.0 * 1.001
    sigma2_row = np.ones_like(cnr)
    _, w_new = msd_and_weights("subtract", sigma2_row, cnr, trunc)
    _, w_old = msd_and_weights("subtract", sigma2_row, cnr,
                               replace(trunc, framevar_grid=None))
    neighbours = w_new[[k - 1, k + 1]]
    assert neighbours.min() < w_new[k] < neighbours.max()
    assert w_old[k] > 3 * w_old[[k - 1, k + 1]].max()


def test_model_without_frame_variance_keeps_msd_point_weights():
    """A model saved before framevar_grid existed weights by rel_variance."""
    from width_debias import BiasLookup, calibrate_d_free, msd_and_weights
    trunc = calibrate_d_free(np.array([5.0, 20.0]), n_runs=60, seed=3)
    bare = BiasLookup(cnr_grid=trunc.cnr_grid, p_grid=trunc.p_grid,
                           relvar_grid=trunc.relvar_grid,
                           sigma2_bias_grid=trunc.sigma2_bias_grid)
    assert bare.frame_variance(3.0) is None
    cnr = 12.0 * np.exp(-Experiment().times)
    _, w = msd_and_weights("inverse_variance", np.ones_like(cnr), cnr, bare)
    expected = 1.0 / bare.rel_variance(cnr)
    assert w[0] == 0.0
    assert np.allclose(w[1:], expected[1:])


def test_weighted_msd_fit_equals_width_fit():
    """With frame 0 weighted, the MSD slope is the slope of the corrected widths.

    A constant shift (sigma_hat^2(0)) does not change a free-intercept slope,
    so fit_D on the MSD returns the same D and covariance SE as a weighted fit
    of the independent corrected widths against time.
    """
    from width_debias import calibrate_d_free, corrected_sigma2, msd_and_weights
    trunc = calibrate_d_free(np.array([5.0, 20.0]), n_runs=60, seed=3)
    exp = Experiment(D=0.02)
    ens = run_ensemble(exp, 12.0, n_runs=5, seed=11)
    for row in ens.sigma2:
        msd, w = msd_and_weights("subtract", row, ens.cnr_frame, trunc)
        assert w[0] > 0
        assert np.allclose(w, 1.0 / trunc.frame_variance(ens.cnr_frame))
        widths = corrected_sigma2("subtract", row, ens.cnr_frame, trunc)
        a, b = fit_D(exp.times, msd, w), fit_D(exp.times, widths, w)
        assert a.D == pytest.approx(b.D, rel=1e-10)
        assert a.D_se == pytest.approx(b.D_se, rel=1e-12)


def test_calibration_D_se_predicts_draw_to_draw_scatter():
    """The propagated calibration SE matches the scatter of corrected D across
    independent calibration draws applied to one fixed evaluation set.

    The calibration error is common to every run evaluated with that
    calibration, so averaging runs does not remove it; the spread of the
    run-averaged D across draws isolates it.
    """
    from width_debias import calibrate_d_free, calibration_D_se, msd_and_weights
    exp = Experiment(D=0.02)
    ens = run_ensemble(exp, 13.0, n_runs=60, seed=777)
    means, predicted = [], []
    for k in range(8):
        # sweep_stats seeds CNR_0 cell i with seed + i, so draws spaced by 1000
        # share no ensemble; adjacent seeds (100 + k) would share two of three
        # cells and make the draws correlated, shrinking the observed scatter.
        trunc = calibrate_d_free(np.array([6.0, 13.0, 30.0]), n_runs=80,
                                 seed=1000 * (k + 1))
        ds, ses = [], []
        for r in range(ens.n_runs):
            msd, w = msd_and_weights("subtract", ens.sigma2[r],
                                     ens.cnr_frame, trunc)
            d = fit_D(exp.times, msd, w)
            if d.ok:
                ds.append(d.D)
                ses.append(calibration_D_se(exp.times, msd, w, ens.cnr_frame, trunc))
        means.append(np.mean(ds))
        predicted.append(np.nanmean(ses))
    observed = np.std(means, ddof=1)
    ratio = observed / np.mean(predicted)
    assert 0.5 < ratio < 2.0, (observed, np.mean(predicted))


# --------------------------------------------------------------------------
# Fisher-anchored calibration
# --------------------------------------------------------------------------
def _synthetic_width_scaled_model(bias_coef=0.05):
    """A model whose calibrated bias is exactly bias_coef / CNR^2, with a sqrt(v) width table."""
    from width_debias import BiasLookup
    grid = np.geomspace(0.5, 1000.0, 400)
    sigma2_grid = np.geomspace(0.25, 16.0, 41)
    return BiasLookup(cnr_grid=grid, p_grid=np.zeros_like(grid),
                           relvar_grid=np.ones_like(grid),
                           sigma2_bias_grid=bias_coef / grid ** 2,
                           width_sigma2_grid=sigma2_grid,
                           width_scale_grid=np.sqrt(sigma2_grid),
                           calibration_sigma2=1.0)


def test_fisher_leading_bias_matches_closed_form():
    """1-D Gaussian, peak CNR, white noise: Var(sigma_hat) = (2/sqrt(pi)) sigma dx / CNR^2."""
    from width_debias import leading_order_terms
    x = Experiment().x
    terms = leading_order_terms(GaussianModel(), x, 1.0)
    assert terms.bias_coef == pytest.approx(2.0 / np.sqrt(np.pi) * (x[1] - x[0]), rel=1e-3)
    assert terms.framevar_coef == pytest.approx(4.0 * terms.bias_coef, rel=1e-12)


def test_fisher_numerical_jacobian_matches_analytic_gaussian():
    from width_debias.fisher import var_of_fitted_sigma2
    x = Experiment().x
    g = np.exp(-0.5 * x ** 2)
    jac = np.stack([x ** 2 / 2.0 * g, g, x * g])      # d/dv, d/dA, d/dc at v = 1
    analytic = np.linalg.inv(jac @ jac.T)[0, 0]
    numerical = var_of_fitted_sigma2(GaussianModel(), x, 1.0, 1.0, estimator="ml")
    assert numerical == pytest.approx(analytic, rel=1e-5)


def test_least_squares_sandwich_equals_crlb_only_for_white_noise():
    from width_debias.fisher import var_of_fitted_sigma2
    x = Experiment().x
    model = GaussianModel()
    ls = var_of_fitted_sigma2(model, x, 1.0, 2.0, estimator="ls")
    ml = var_of_fitted_sigma2(model, x, 1.0, 2.0, estimator="ml")
    assert ls == pytest.approx(ml, rel=1e-10)
    shot = 1.0 + 5.0 * np.exp(-0.5 * x ** 2)            # noise concentrated on the peak
    assert var_of_fitted_sigma2(model, x, 1.0, shot, estimator="ls") > \
        1.001 * var_of_fitted_sigma2(model, x, 1.0, shot, estimator="ml")


def test_width_scale_grows_as_sigma_and_faster_once_the_window_truncates():
    from width_debias import leading_order_terms
    sigma2_grid = np.array([0.25, 0.5, 1.0, 1.5, 2.25, 9.0])
    terms = leading_order_terms(GaussianModel(), Experiment().x, 1.0, sigma2_grid)
    inside = sigma2_grid <= 2.25
    assert np.allclose(terms.bias_scale[inside], np.sqrt(sigma2_grid[inside]), rtol=1e-3)
    assert terms.bias_scale[-1] > 1.01 * np.sqrt(9.0)


def test_pspline_recovers_curve_and_is_flat_above_knee():
    from width_debias.smoothing import pspline_fit
    rng = np.random.default_rng(0)
    knee = 1.8
    u = np.linspace(-1.0, 3.5, 80)
    truth = np.where(u < knee, 0.3 * (knee - u) ** 2, 0.0)
    se = np.full(u.size, 0.02)
    fit = pspline_fit(u, truth + rng.normal(0.0, 0.02, u.size), se,
                      knee=knee, intercept=False)
    assert np.max(np.abs(fit.evaluate(u) - truth)) < 0.04
    assert np.all(fit.evaluate(np.array([knee, 2.5, 3.5])) == 0.0)
    assert np.linalg.eigvalsh(fit.coef_cov).min() > -1e-12


def test_width_scaled_lookup_inverts_the_bias_at_the_true_width():
    model = _synthetic_width_scaled_model(bias_coef=0.05)
    cnr, v_true = 3.0, 4.0
    bias = np.sqrt(v_true) * 0.05 / cnr ** 2
    assert model.sigma2_bias(cnr, v_true + bias) == pytest.approx(bias, rel=1e-3)
    assert model.sigma2_bias(cnr) == pytest.approx(0.05 / cnr ** 2, rel=1e-3)


def test_correlated_calibration_se_reduces_to_independent_for_diagonal_factor():
    from dataclasses import replace
    from width_debias import BiasLookup, calibration_D_se
    grid = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
    se = np.array([0.03, 0.02, 0.01, 0.005, 0.002])
    independent = BiasLookup(cnr_grid=grid, p_grid=np.zeros(5),
                                  relvar_grid=np.ones(5), sigma2_bias_grid=0.05 / grid ** 2,
                                  sigma2_bias_se_grid=se)
    correlated = replace(independent, sigma2_bias_cov_factor=np.diag(se))
    assert np.allclose(correlated.sigma2_bias_se(grid), se)
    times = np.linspace(0.0, 2.0, 5)
    cnr = grid[::-1]
    msd, w = np.zeros(5), np.ones(5)
    assert calibration_D_se(times, msd, w, cnr, correlated) == pytest.approx(
        calibration_D_se(times, msd, w, cnr, independent), rel=1e-12)


def test_fisher_calibration_cuts_calibration_se_at_equal_budget():
    """The same number of Monte Carlo fits gives a smaller calibration SE of D."""
    from width_debias import calibrate_d_free, calibrate_fisher, calibration_D_se, msd_and_weights
    raw = calibrate_d_free(np.array([5.0, 20.0]), n_runs=60, seed=3)     # 2 x 60 x 12 fits
    smoothed = calibrate_fisher(np.geomspace(0.5, 30.0, 24), n_runs=60, seed=4)  # 24 x 60
    exp = Experiment(D=0.02)
    ens = run_ensemble(exp, 13.0, n_runs=20, seed=777)

    def mean_calibration_se(model):
        ses = []
        for r in range(ens.n_runs):
            msd, w = msd_and_weights("subtract", ens.sigma2[r], ens.cnr_frame, model)
            ses.append(calibration_D_se(exp.times, msd, w, ens.cnr_frame, model, ens.sigma2[r]))
        return np.nanmean(ses)

    assert mean_calibration_se(smoothed) < 0.8 * mean_calibration_se(raw)
    assert smoothed.sigma2_bias(20.0) == pytest.approx(smoothed.sigma2_bias(20.0, 1.3))  # no width table


def test_new_fields_leave_old_lookups_unchanged():
    from dataclasses import replace
    from width_debias import calibrate_d_free
    trunc = calibrate_d_free(np.array([5.0, 20.0]), n_runs=60, seed=3)
    cnr = np.array([0.7, 2.0, 9.0])
    plain = np.interp(cnr, trunc.cnr_grid, trunc.sigma2_bias_grid)
    assert np.array_equal(trunc.sigma2_bias(cnr, np.array([1.2, 0.8, 3.0])), plain)
    scaled = _synthetic_width_scaled_model()
    stripped = replace(scaled, width_scale_grid=None, width_sigma2_grid=None,
                       calibration_sigma2=None)
    assert np.array_equal(stripped.sigma2_bias(cnr, np.array([4.0, 4.0, 4.0])),
                          stripped.sigma2_bias(cnr))
    assert np.array_equal(trunc.frame_variance(cnr),
                          np.interp(cnr, trunc.cnr_grid, trunc.framevar_grid))


def test_bias_lookup_save_load_round_trip(tmp_path):
    from width_debias import BiasLookup, calibrate_d_free
    scaled = _synthetic_width_scaled_model()
    scaled.save(tmp_path / "scaled.npz")
    with pytest.warns(UserWarning, match="framevar_grid"):
        loaded = BiasLookup.load(tmp_path / "scaled.npz")
    assert loaded.calibration_sigma2 == 1.0
    assert loaded.sigma2_bias(3.0, 4.0) == pytest.approx(scaled.sigma2_bias(3.0, 4.0), rel=1e-15)
    trunc = calibrate_d_free(np.array([5.0, 20.0]), n_runs=60, seed=3)
    trunc.save(tmp_path / "plain.npz")
    with np.load(tmp_path / "plain.npz") as archive:      # arrays passed straight in
        legacy = BiasLookup(**{k: archive[k] for k in archive.files})
    assert not legacy.is_2d and not legacy.is_width_scaled
    assert np.array_equal(legacy.sigma2_bias(np.array([1.0, 4.0])),
                          trunc.sigma2_bias(np.array([1.0, 4.0])))


def test_load_accepts_the_path_given_to_save_and_releases_the_file(tmp_path, dfree_lookup):
    """save("cal") writes cal.npz; load("cal") must find it, and must close the
    archive so the file can be replaced or removed (Windows locks open files)."""
    from width_debias import BiasLookup
    from width_debias.bias_lookup import LOOKUP_FORMAT_VERSION
    stem = tmp_path / "cal"
    stem.mkdir()     # a directory of the same name must not shadow cal.npz
    dfree_lookup.save(stem)
    loaded = BiasLookup.load(stem)
    assert loaded.format_version == LOOKUP_FORMAT_VERSION
    assert np.array_equal(loaded.sigma2_bias_grid, dfree_lookup.sigma2_bias_grid)
    (tmp_path / "cal.npz").unlink()


def test_every_calibration_loader_closes_its_archive(tmp_path, monkeypatch, dfree_lookup):
    """Each loader closes the archive it opens. An open archive keeps the file
    locked on Windows, and the garbage collector closing it would hide a leak,
    so the test holds every archive and checks it directly."""
    from width_debias import BiasLookup, CalibrationGrid
    from width_debias.calibration import CalibrationCells
    dfree_lookup.save(tmp_path / "lookup.npz")
    _synthetic_joint_grid().save(tmp_path / "grid.npz")
    CalibrationCells(cnr=np.array([1.0, 2.0]), mean_bias=np.array([0.1, 0.02]),
                     bias_sd=np.array([1.0, 0.5]), n_finite=np.array([10, 10]),
                     n_runs=np.array([10, 10]), sigma2_cal=1.0,
                     pixel_x=Experiment().x,
                     model_spec="GaussianModel({})").save(tmp_path / "cells.npz")
    opened = []
    real_load = np.load

    def recording_load(*args, **kwargs):
        archive = real_load(*args, **kwargs)
        opened.append(archive)
        return archive

    monkeypatch.setattr(np, "load", recording_load)
    BiasLookup.load(tmp_path / "lookup.npz")
    CalibrationGrid.load(tmp_path / "grid.npz")
    CalibrationCells.load(tmp_path / "cells.npz")
    assert len(opened) == 3
    assert all(archive.zip is None for archive in opened)


def test_load_reads_the_former_name_of_lowest_calibrated_cnr(tmp_path, dfree_lookup):
    """Archives written by 0.4.0 store lowest_calibrated_cnr as cnr_floor."""
    from width_debias import BiasLookup
    arrays = {k: v for k, v in vars(dfree_lookup).items()
              if v is not None and k != "lowest_calibrated_cnr"}
    arrays["cnr_floor"] = dfree_lookup.lowest_calibrated_cnr
    np.savez(tmp_path / "former.npz", **arrays)
    loaded = BiasLookup.load(tmp_path / "former.npz")
    assert loaded.lowest_calibrated_cnr == dfree_lookup.lowest_calibrated_cnr


def test_load_refuses_a_newer_archive_format(tmp_path, dfree_lookup):
    from dataclasses import replace
    from width_debias import BiasLookup
    from width_debias.bias_lookup import LOOKUP_FORMAT_VERSION
    path = tmp_path / "future.npz"
    arrays = {k: v for k, v in vars(replace(dfree_lookup)).items() if v is not None}
    arrays["format_version"] = LOOKUP_FORMAT_VERSION + 1
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="archive format"):
        BiasLookup.load(path)


# --------------------------------------------------------------------------
# Release guarantees
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def dfree_lookup():
    """A small D-free calibration shared by the guarantee tests."""
    return calibrate_d_free(np.array([5.0, 20.0]), n_runs=60, seed=3)


def test_subtract_removes_exactly_the_looked_up_bias(dfree_lookup):
    """``subtract`` is sigma_hat^2 - sigma2_bias(CNR), with no rescaling, and the
    MSD is the corrected widths less the corrected t = 0 width."""
    from width_debias import corrected_sigma2, msd_and_weights
    cnr = 15.0 * np.exp(-Experiment().times)
    sigma2_row = 1.0 + 0.03 * Experiment().times
    expected = sigma2_row - np.interp(cnr, dfree_lookup.cnr_grid,
                                        dfree_lookup.sigma2_bias_grid)
    corrected = corrected_sigma2("subtract", sigma2_row, cnr, dfree_lookup)
    assert np.array_equal(corrected, expected)
    msd, _ = msd_and_weights("subtract", sigma2_row, cnr, dfree_lookup)
    assert np.array_equal(msd, expected - expected[0])
    for scheme in ("ols", "inverse_variance"):
        assert np.array_equal(
            corrected_sigma2(scheme, sigma2_row, cnr, dfree_lookup), sigma2_row)


def test_calibrated_bias_is_the_ensemble_mean_less_the_truth():
    """The lookup stores E[sigma_hat^2] - sigma^2_true per calibration frame,
    over every finite fit, with no rescaling.

    A statistical check of the subtraction cannot resolve a wrong scale at a
    unit-test budget (at CNR_0 5 the combined SE is about the size of the bias),
    so the calibration side is pinned exactly here and the application side in
    test_subtract_removes_exactly_the_looked_up_bias.
    """
    from width_debias import BiasLookup
    exp = Experiment(D=0.0)
    ens = run_ensemble(exp, 5.0, n_runs=30, seed=21)
    expected = _finite_column_means(ens.sigma2) - exp.nominal_sigma2
    stats = frame_stats(ens)
    assert np.allclose(stats.sigma2_bias, expected, rtol=1e-12, atol=0)
    lookup = BiasLookup.from_stats([stats])
    assert np.allclose(lookup.sigma2_bias(ens.cnr_frame), expected, rtol=1e-12, atol=0)


def _finite_column_means(values):
    """Mean of each column's finite entries, summed per column as frame_stats
    sums them (a strided nanmean sums in another order, a last-place difference
    that varies by platform)."""
    return np.array([np.mean(col[np.isfinite(col)]) for col in values.T])


# Width-debias 0.4.0 (tag v0.4.0) on a small D-free calibration and one
# application ensemble, both with t_max = 1 so every frame keeps a per-frame
# CNR above 1.8. Results computed with 0.4.0 rest on this path. Below the
# correction floor single fits wander, and a last-place rounding difference
# between platforms can move the calibrated bias there by a few parts in 10^6.
# The fit works on the profile and its axis scaled to order one, where 0.4.0
# fitted them unscaled; converged fits then stop at slightly different points
# within the solver's tolerance, and these values differ from 0.4.0 by at most
# 4.4e-6 relative.
GOLDEN_040 = {
    "probe_cnr": [2.0, 4.0, 8.0, 15.0],
    "sigma2_bias": [0.0857953662143389, 0.012031243718120956,
                 0.001854718546597711, 0.0006070758340755203],
    "frame_variance": [0.1928613253385929, 0.014238632832977499,
                       0.003289025057264567, 0.0010517255098902144],
    "D": [-0.018980218201462788, 0.03918597251513158, 0.0661525920116847],
    "D_se": 0.03788275301037722,
    "calibration_D_se": 0.003601554935048315,
}


def test_recommended_path_matches_release_0_4_0():
    """calibrate_d_free, msd_and_weights("subtract"), fit_D, and
    calibration_D_se give the 0.4.0 values. The tolerance absorbs where the
    scaled and unscaled solvers stop within their tolerance, and floating-point
    differences between platforms; a change of logic moves these values by far
    more."""
    from width_debias import calibration_D_se, msd_and_weights
    golden = GOLDEN_040
    lookup = calibrate_d_free(np.array([5.0, 20.0]), t_max=1.0, n_runs=60, seed=3)
    probe = np.array(golden["probe_cnr"])
    actual = [*lookup.sigma2_bias(probe), *lookup.frame_variance(probe)]
    desired = [*golden["sigma2_bias"], *golden["frame_variance"]]
    exp = Experiment(D=0.02, t_max=1.0)
    ens = run_ensemble(exp, 10.0, n_runs=3, seed=11)
    for r in range(ens.n_runs):
        msd, w = msd_and_weights("subtract", ens.sigma2[r], ens.cnr_frame, lookup)
        d = fit_D(exp.times, msd, w)
        actual += [d.D, d.D_se, calibration_D_se(exp.times, msd, w, ens.cnr_frame, lookup)]
        desired += [golden["D"][r], golden["D_se"], golden["calibration_D_se"]]
    np.testing.assert_allclose(actual, desired, rtol=1e-5)


def test_dfree_calibration_is_the_d_zero_sweep(dfree_lookup):
    """calibrate_d_free is from_stats over D = 0 ensembles seeded seed,
    seed + 1, ...: nothing rescales or filters the lookup on the way."""
    from width_debias import BiasLookup
    cal_exp = Experiment(D=0.0)
    stats = [frame_stats(run_ensemble(cal_exp, cnr0, n_runs=60, seed=3 + i))
             for i, cnr0 in enumerate((5.0, 20.0))]
    hand_built = BiasLookup.from_stats(stats)
    for name in ("cnr_grid", "sigma2_bias_grid", "framevar_grid", "relvar_grid",
                 "sigma2_bias_se_grid"):
        assert np.array_equal(getattr(dfree_lookup, name), getattr(hand_built, name))


def test_saved_lookup_keeps_frame_variance_and_weights(tmp_path, dfree_lookup):
    """A save/load round trip keeps framevar_grid, so the weights do not fall
    back to the MSD-point variance."""
    from width_debias import BiasLookup, msd_and_weights
    dfree_lookup.save(tmp_path / "cal.npz")
    loaded = BiasLookup.load(tmp_path / "cal.npz")
    assert loaded.framevar_grid is not None
    assert np.array_equal(loaded.framevar_grid, dfree_lookup.framevar_grid)
    cnr = 12.0 * np.exp(-Experiment().times)
    row = np.linspace(1.0, 1.1, cnr.size)
    for scheme in ("subtract", "inverse_variance", "mas"):
        msd_a, w_a = msd_and_weights(scheme, row, cnr, dfree_lookup)
        msd_b, w_b = msd_and_weights(scheme, row, cnr, loaded)
        assert np.array_equal(msd_a, msd_b)
        assert np.array_equal(w_a, w_b)
        assert w_b[0] > 0


def test_results_do_not_depend_on_worker_count():
    """Each realisation is seeded on its own, so serial and parallel agree."""
    exp = Experiment(D=0.02, n_frames=6)
    serial = run_ensemble(exp, 10.0, n_runs=6, seed=5, workers=1)
    parallel = run_ensemble(exp, 10.0, n_runs=6, seed=5, workers=2)
    assert np.array_equal(serial.sigma2, parallel.sigma2)
    assert np.array_equal(serial.cnr_frame, parallel.cnr_frame)


def test_failed_fit_returns_the_broad_guess(monkeypatch):
    """A fit that fails returns the broad initial guess, flagged not ok."""
    import width_debias.fit as fit_module

    def fail(*args, **kwargs):
        raise RuntimeError("no convergence")

    monkeypatch.setattr(fit_module, "curve_fit", fail)
    x = Experiment().x
    ff = fit_module.fit_sigma2(x, np.exp(-0.5 * x ** 2))
    span = x[-1] - x[0]
    assert not ff.ok
    assert ff.sigma2 == pytest.approx((span / 4.0) ** 2)


def test_failed_fits_stay_in_the_ensemble_and_the_calibrated_bias(monkeypatch):
    """Failed fits keep their fallback width through run_ensemble and
    frame_stats, so the calibrated bias includes them as the application does
    (dropping failures would delete the tail that carries the bias)."""
    import itertools
    import width_debias.fit as fit_module
    real_curve_fit = fit_module.curve_fit
    calls = itertools.count(1)

    def fail_every_seventh(*args, **kwargs):
        if next(calls) % 7 == 0:
            raise RuntimeError("no convergence")
        return real_curve_fit(*args, **kwargs)

    monkeypatch.setattr(fit_module, "curve_fit", fail_every_seventh)
    exp = Experiment(D=0.0)
    ens = run_ensemble(exp, 10.0, n_runs=6, seed=4, workers=1)
    failed = ~ens.ok
    assert failed.any()
    assert np.all(ens.sigma2[failed] == ((exp.x[-1] - exp.x[0]) / 4.0) ** 2)
    expected = _finite_column_means(ens.sigma2) - exp.nominal_sigma2
    assert np.allclose(frame_stats(ens).sigma2_bias, expected, rtol=1e-12, atol=0)


def test_fit_D_drops_nan_frames():
    """NaN marks an unusable frame; fit_D leaves it out instead of failing."""
    t = np.array([0.0, 1.0, 2.0, 3.0])
    msd = np.array([0.0, 0.04, np.nan, 0.12])
    d = fit_D(t, msd, np.ones(4))
    assert d.ok
    assert d.D == pytest.approx(0.02, rel=1e-9)


def test_one_d_lookup_ignores_the_width_key(dfree_lookup):
    """A 1-D lookup with no width table gives the same correction and weights
    with or without a width key."""
    from width_debias import msd_and_weights
    cnr = 12.0 * np.exp(-Experiment().times)
    row = np.linspace(1.0, 1.1, cnr.size)
    key = np.full(cnr.size, 2.5)
    msd_a, w_a = msd_and_weights("subtract", row, cnr, dfree_lookup)
    msd_b, w_b = msd_and_weights("subtract", row, cnr, dfree_lookup, key_sigma2=key)
    assert np.array_equal(msd_a, msd_b)
    assert np.array_equal(w_a, w_b)


def test_per_frame_cnr_estimates_one_cnr_per_frame():
    """fft-cnr returns a finite CNR per profile, close to the true peak CNR."""
    pytest.importorskip("fft_cnr")
    from width_debias.cnr import per_frame_cnr
    x = Experiment().x
    rng = np.random.default_rng(0)
    window = np.abs(x) <= 4.0
    profiles = np.array([np.exp(-0.5 * x[window] ** 2) + rng.normal(0, 1 / 20.0, window.sum())
                         for _ in range(4)])
    cnr = per_frame_cnr(profiles)
    assert cnr.shape == (4,)
    assert np.all(np.isfinite(cnr))
    assert 0.7 * 20.0 < np.median(cnr) < 1.4 * 20.0


# --------------------------------------------------------------------------
# Experimental calibrations
# --------------------------------------------------------------------------
def test_joint_calibration_fits_with_the_model_passed():
    """Each cell fits with the instance passed, so the shape exponent is kept."""
    from width_debias import calibrate_cnr_sigma2
    kwargs = dict(cnr_grid=np.array([3.0]), sigma2_grid=np.array([1.0]),
                  n_runs=40, seed=2, n_workers=1)
    flat = calibrate_cnr_sigma2(GeneralizedGaussianModel(shape=4.0), **kwargs)
    heavy = calibrate_cnr_sigma2(GeneralizedGaussianModel(shape=1.5), **kwargs)
    assert flat.sigma2_bias[0, 0] != heavy.sigma2_bias[0, 0]


def test_joint_calibration_keeps_every_fit_by_default():
    """The default bias is the mean over every finite fit, as calibrate_cells
    computes it; only an explicit threshold drops the high fits."""
    from width_debias import calibrate_cnr_sigma2
    from width_debias.calibration import _cell_fits
    x = Experiment().x
    model = GaussianModel()
    fits = _cell_fits(model, x, 0.8, 1.0, 1.0, 60, np.random.SeedSequence(9).spawn(1)[0],
                      "gaussian", 0.0, 0.0, 1.0)
    grid = calibrate_cnr_sigma2(model, pixel_x=x, cnr_grid=np.array([0.8]),
                                sigma2_grid=np.array([1.0]), n_runs=60, seed=9,
                                n_workers=1)
    assert grid.sigma2_bias[0, 0] == pytest.approx(np.mean(fits[np.isfinite(fits)]) - 1.0,
                                                rel=1e-12)
    capped = calibrate_cnr_sigma2(model, pixel_x=x, cnr_grid=np.array([0.8]),
                                  sigma2_grid=np.array([1.0]), n_runs=60, seed=9,
                                  n_workers=1, filter_threshold=5.0)
    assert capped.sigma2_bias[0, 0] <= grid.sigma2_bias[0, 0]


@pytest.mark.parametrize("noise_model", ["shot", "white", None])
def test_joint_calibration_refuses_unknown_noise_laws(noise_model):
    from width_debias import calibrate_cnr_sigma2
    from width_debias.noise import ShotNoise
    with pytest.raises((ValueError, TypeError)):
        calibrate_cnr_sigma2(cnr_grid=np.array([3.0]), sigma2_grid=np.array([1.0]),
                             n_runs=2, n_workers=1, noise_model=noise_model)
    with pytest.raises(TypeError):
        calibrate_cnr_sigma2(cnr_grid=np.array([3.0]), sigma2_grid=np.array([1.0]),
                             n_runs=2, n_workers=1, noise_model=ShotNoise())


def test_calibration_profile_and_fisher_terms_do_not_assume_a_centred_grid():
    """A pixel grid from 0 to 12 holds the profile at its midpoint: the clean
    profile fits back to its true variance, and the Fisher terms match the
    centred grid's (they are translation invariant)."""
    from width_debias import leading_order_terms
    from width_debias.calibration import _single_frame_profile
    centred = Experiment().x
    shifted = centred - centred[0]
    clean = _single_frame_profile(GaussianModel(), shifted, 1.0, 1.0)
    assert fit_sigma2(shifted, clean).sigma2 == pytest.approx(1.0, rel=1e-3)
    a = leading_order_terms(GaussianModel(), centred, 1.0)
    b = leading_order_terms(GaussianModel(), shifted, 1.0)
    assert b.bias_coef == pytest.approx(a.bias_coef, rel=1e-6)


# --------------------------------------------------------------------------
# Invalid input
# --------------------------------------------------------------------------
@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("model_cls", list(MODELS.values()), ids=list(MODELS))
def test_profile_with_a_nan_pixel_is_unusable(model_cls, axis):
    """A non-finite pixel or grid point gives a NaN variance, not the fallback
    guess, so the frame drops out downstream instead of entering the fit as a
    finite width. Every registered model is checked."""
    x = Experiment().x.copy()
    y = np.exp(-0.5 * x ** 2)
    (x if axis == "x" else y)[17] = np.nan
    ff = model_cls().fit_sigma2(x, y)
    assert np.isnan(ff.sigma2)
    assert not ff.ok


def test_nan_frame_reaches_fit_D_as_nan_under_every_scheme(dfree_lookup):
    from width_debias import msd_and_weights
    exp = Experiment(D=0.02)
    clean = noise_free_series(exp)
    clean[5, 40] = np.nan
    row = np.array([fit_sigma2(exp.x, p).sigma2 for p in clean])
    cnr = 20.0 * np.exp(-exp.times)
    for scheme in ("ols", "inverse_variance", "subtract", "mas"):
        msd, w = msd_and_weights(scheme, row, cnr, dfree_lookup)
        assert np.isnan(msd[5]) and np.all(np.isfinite(np.delete(msd, 5)))
        assert fit_D(exp.times, msd, w).ok


def test_msd_and_weights_refuses_a_batch(dfree_lookup):
    """A 2-D batch would be differenced against its first row."""
    from width_debias import msd_and_weights
    rows = np.ones((3, 12))
    with pytest.raises(ValueError, match="one realisation"):
        msd_and_weights("subtract", rows, np.full((3, 12), 10.0), dfree_lookup)
    with pytest.raises(ValueError):
        msd_and_weights("subtract", np.ones(12), np.full(11, 10.0), dfree_lookup)
    with pytest.raises(ValueError, match="key_sigma2"):
        msd_and_weights("subtract", np.ones(12), np.full(12, 10.0), dfree_lookup,
                        key_sigma2=np.ones((3, 12)))


# --------------------------------------------------------------------------
# Real-data guards
# --------------------------------------------------------------------------
def test_dfree_lookup_records_its_geometry(tmp_path, dfree_lookup):
    from width_debias import BiasLookup
    assert np.array_equal(dfree_lookup.pixel_x, Experiment().x)
    assert dfree_lookup.model_spec.startswith("GaussianModel")
    assert dfree_lookup.lowest_calibrated_cnr == dfree_lookup.cnr_grid[0]
    dfree_lookup.save(tmp_path / "cal.npz")
    loaded = BiasLookup.load(tmp_path / "cal.npz")
    assert np.array_equal(loaded.pixel_x, dfree_lookup.pixel_x)
    assert loaded.model_spec == dfree_lookup.model_spec


def test_min_cnr_drops_only_the_frames_below_it(dfree_lookup):
    from width_debias import msd_and_weights
    cnr = 12.0 * np.exp(-Experiment().times)
    row = np.linspace(1.0, 1.1, cnr.size)
    msd, w_all = msd_and_weights("subtract", row, cnr, dfree_lookup)
    msd_cut, w_cut = msd_and_weights("subtract", row, cnr, dfree_lookup, min_cnr=1.0)
    assert np.array_equal(msd, msd_cut)
    assert np.all(w_cut[cnr < 1.0] == 0.0)
    assert np.array_equal(w_cut[cnr >= 1.0], w_all[cnr >= 1.0])


def test_cnr_outside_the_calibration_warns(dfree_lookup):
    import warnings
    from width_debias import CalibrationRangeWarning, msd_and_weights
    row = np.linspace(1.0, 1.1, 12)
    inside = np.geomspace(15.0, 0.5, 12)
    with warnings.catch_warnings():
        warnings.simplefilter("error", CalibrationRangeWarning)
        msd_and_weights("subtract", row, inside, dfree_lookup)
        msd_and_weights("ols", row, np.geomspace(80.0, 0.01, 12), dfree_lookup)
    with pytest.warns(CalibrationRangeWarning, match="calibrated range") as caught:
        msd_and_weights("subtract", row, np.geomspace(80.0, 0.5, 12), dfree_lookup)
    assert caught[0].filename == __file__
    with pytest.warns(CalibrationRangeWarning, match="calibrated range"):
        msd_and_weights("subtract", row, np.geomspace(15.0, 0.01, 12), dfree_lookup)
    with warnings.catch_warnings():
        warnings.simplefilter("error", CalibrationRangeWarning)
        low = np.geomspace(15.0, 0.01, 12)
        msd_and_weights("subtract", row, low, dfree_lookup, min_cnr=0.5)


def _range_lookup(which):
    """A lookup of each kind the range tests read, on grids that vary.

    "1d" has no width axis; "table" is a width table with per-frame
    variances and "table_no_framevar" one without (whose weights are then
    read at the CNR alone); "joint" is a joint (CNR, sigma^2) lookup. Every
    grid the tests read varies with CNR and width, so a small change of a
    read that is not clamped changes its value.
    """
    table = _synthetic_width_scaled_model()          # CNR 0.5 to 1000, widths 0.25 to 16
    grid = table.cnr_grid
    if which == "1d":
        return dataclasses.replace(table, width_sigma2_grid=None, width_scale_grid=None,
                                   calibration_sigma2=None, framevar_grid=0.1 / grid ** 2)
    if which == "table":
        return dataclasses.replace(table, framevar_grid=0.1 / grid ** 2)
    if which == "table_no_framevar":
        return dataclasses.replace(table, relvar_grid=1.0 / grid ** 2)
    return _synthetic_joint_lookup()                  # CNR 0.3 to 200, widths 0.3 to 6


def _range_messages(record):
    """Which CalibrationRangeWarning messages a call raised: (CNR, equivalent CNR, width)."""
    texts = [str(w.message) for w in record if issubclass(w.category, CalibrationRangeWarning)]
    found = (any(t.startswith("per-frame CNR") for t in texts),
             any(t.startswith("width-equivalent CNR") for t in texts),
             any(t.startswith("noise-free mean squared width") for t in texts))
    assert len(texts) == sum(found), texts                     # once per quantity
    return found


def test_outside_calibration_flags_each_bias_read_at_an_edge(dfree_lookup):
    """True where sigma2_bias reads an edge value, on the CNR axis or a width axis."""
    lo, hi = dfree_lookup.cnr_grid[0], dfree_lookup.cnr_grid[-1]
    cnr = np.array([lo, hi, 0.5 * lo, 2.0 * hi, np.nan, np.inf, 0.5 * (lo + hi)])
    expected = np.array([False, False, True, True, False, True, False])
    np.testing.assert_array_equal(dfree_lookup.outside_calibration(cnr), expected)
    # a 1-D lookup without a width axis ignores a width, NaN included
    np.testing.assert_array_equal(
        dfree_lookup.outside_calibration(cnr, np.r_[np.full(6, 1e6), np.nan]), expected)
    assert dfree_lookup.outside_calibration(0.5 * lo).shape == ()      # an array for a scalar

    # a width table (widths 0.25 to 16, CNR 0.5 to 1000) reads the curve at the
    # width-equivalent CNR, CNR * sqrt(width / sqrt(width)) for its sqrt(width) table
    table = _range_lookup("table")
    flag = table.outside_calibration(np.array([10.0, 10.0, 10.0, 600.0, 0.45, 0.1, 10.0]),
                                     np.array([1.0, 0.1, 40.0, 16.0, 16.0, 1.0, np.nan]))
    np.testing.assert_array_equal(flag, [False, True, True, True, False, True, False])
    cnr_out, width_out = table._outside_calibration_by_axis(np.array([600.0, 0.45]),
                                                            np.array([16.0, 16.0]))
    np.testing.assert_array_equal(cnr_out, [True, False])        # read near 1200, and near 0.9
    np.testing.assert_array_equal(width_out, [False, False])

    # a joint lookup (CNR 0.3 to 200, widths 0.3 to 6) reads the width axis at the
    # noise-free width, so a fitted width inside the grid can be read outside it
    joint = _range_lookup("joint")
    flag = joint.outside_calibration(np.array([50.0, 50.0, 50.0, 0.1, 0.1]),
                                     np.array([1.0, 0.2, 9.0, 1.0, np.nan]))
    np.testing.assert_array_equal(flag, [False, True, True, True, False])
    observed = np.array([0.301])
    assert observed[0] > joint.sigma2_grid[0]
    assert joint.implied_sigma2(np.array([1.0]), observed)[0] < joint.sigma2_grid[0]
    assert joint.outside_calibration(np.array([1.0]), observed)[0]

    # a NaN CNR reads False for any number of fixed-point steps, even where the
    # width alone would read outside
    for model in (table, joint):
        for n_iter in (1, 4):
            assert not model.outside_calibration(np.array([np.nan]), np.array([100.0]),
                                                 n_iter=n_iter)[0]


@pytest.mark.parametrize("which", ["1d", "table", "joint"])
def test_outside_calibration_is_true_exactly_where_the_bias_read_is_clamped(which):
    """An independent check at the default four fixed-point steps.

    The test repeats the iteration to find where its last read lands, then
    changes the lookup's own interpolation there by 1e-6: the read value
    stays the same exactly when the CNR axis is clamped, and under a change
    of the width exactly when the width axis is. The value is taken from the
    interpolation, because sigma2_bias returns it as obs - (obs - bias),
    whose rounding would hide a clamp.
    """
    model = _range_lookup(which)
    rng = np.random.default_rng(17)
    cnr = np.exp(rng.uniform(np.log(0.05), np.log(5000.0), 2000))
    width = np.exp(rng.uniform(np.log(0.05), np.log(40.0), 2000))
    cnr_out, width_out = model._outside_calibration_by_axis(cnr, width)
    step = 1e-6
    if not model.is_width_aware:
        np.testing.assert_array_equal(
            cnr_out, model.sigma2_bias(cnr * (1 + step)) == model.sigma2_bias(cnr * (1 - step)))
        assert not width_out.any()
        return
    lo, hi = model._width_grid[0], model._width_grid[-1]
    free = read = width
    for _ in range(4):
        read = free
        free = width - model._bias_at_width(cnr)(np.clip(read, lo, hi))

    def value(c, v):
        return model._bias_at_width(c)(v)

    np.testing.assert_array_equal(
        cnr_out, value(cnr * (1 + step), read) == value(cnr * (1 - step), read))
    np.testing.assert_array_equal(
        width_out, value(cnr, read * (1 + step)) == value(cnr, read * (1 - step)))
    # some reads land on the other side of a width edge from the width given,
    # so the test does reach the point where the iteration settles
    assert np.any((read < lo) != (width < lo)) or np.any((read > hi) != (width > hi))


@pytest.mark.parametrize("scheme", ["subtract", "mas", "inverse_variance"])
@pytest.mark.parametrize("keyed", [False, True])
@pytest.mark.parametrize("which", ["1d", "table", "table_no_framevar", "joint"])
def test_range_warning_matches_the_reads_each_call_makes(scheme, keyed, which, monkeypatch):
    """Each quantity warns exactly when a read the call made is clamped, for the frames that count.

    msd_and_weights reads the bias (subtract, mas) where outside_calibration
    tests it, and the weights wherever it calls frame_variance or
    rel_variance; the test records those calls and checks each recorded read
    against a 1e-6 change of its value. The frames that count are those
    fit_D fits, and for corrected_sigma2, which reads only the bias, those
    with a finite corrected width.
    """
    from width_debias import corrected_sigma2, msd_and_weights
    model = _range_lookup(which)
    table = model.is_width_scaled and not model.is_2d
    reads = []
    for name in ("frame_variance", "rel_variance"):
        def spy(cnr, sigma2=None, _read=getattr(model, name)):
            reads.append((_read, np.array(cnr, float),
                          None if sigma2 is None else np.array(sigma2, float)))
            return _read(cnr, sigma2)
        monkeypatch.setattr(model, name, spy)
    rng = np.random.default_rng(5)
    step = 1e-6
    outcomes = set()
    for _ in range(40):
        cnr = np.exp(rng.uniform(np.log(0.2), np.log(2000.0), 6))
        width = np.exp(rng.uniform(np.log(0.1), np.log(30.0), 6))
        key = np.full(6, float(np.median(width))) if keyed else None
        no = np.zeros(6, bool)
        bias_cnr, bias_width = (model._outside_calibration_by_axis(
            cnr, width if key is None else key) if scheme in ("subtract", "mas") else (no, no))
        bias_flags = ((no, bias_cnr) if table else (bias_cnr, no)) + (bias_width,)

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            corrected = corrected_sigma2(scheme, width, cnr, model, key)
        usable = np.isfinite(corrected)
        assert _range_messages(record) == tuple(bool((f & usable).any()) for f in bias_flags)

        reads.clear()
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            msd, w = msd_and_weights(scheme, width, cnr, model, key_sigma2=key, min_cnr=1.0)
        (read, read_cnr, read_width), = reads                   # one weights read
        weight_cnr, weight_width = model._outside_at(read_cnr, read_width)
        np.testing.assert_array_equal(
            weight_cnr, read(read_cnr * (1 + step), read_width)
            == read(read_cnr * (1 - step), read_width))
        if read_width is None:
            assert not weight_width.any()
        else:
            np.testing.assert_array_equal(
                weight_width, read(read_cnr, read_width * (1 + step))
                == read(read_cnr, read_width * (1 - step)))
        weight_flags = (((no, weight_cnr) if table and read_width is not None
                         else (weight_cnr, no)) + (weight_width,))
        fitted = np.isfinite(msd) & np.isfinite(w) & (w > 0)
        expected = tuple(bool(((b | g) & fitted).any())
                         for b, g in zip(bias_flags, weight_flags))
        assert _range_messages(record) == expected
        outcomes.add(expected)
    assert len(outcomes) > 1                                   # the draws reach both sides


def test_corrected_sigma2_warns_at_the_caller_and_ols_reads_no_lookup(dfree_lookup):
    from width_debias import corrected_sigma2
    row = np.linspace(1.0, 1.1, 12)
    cnr = np.geomspace(80.0, 0.5, 12)
    with pytest.warns(CalibrationRangeWarning, match="per-frame CNR") as caught:
        out = corrected_sigma2("subtract", row, cnr, dfree_lookup)
    assert caught.pop(CalibrationRangeWarning).filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error", CalibrationRangeWarning)
        np.testing.assert_array_equal(corrected_sigma2("ols", row, cnr, dfree_lookup), row)
        np.testing.assert_array_equal(
            corrected_sigma2("inverse_variance", row, cnr, dfree_lookup), row)
        # a frame whose corrected width is NaN is unusable, not out of range
        with_nan = row.copy()
        with_nan[cnr > dfree_lookup.cnr_grid[-1]] = np.nan
        corrected_sigma2("subtract", with_nan, cnr, dfree_lookup)
    # the values are those of the subtraction without the warning
    np.testing.assert_array_equal(out, row - dfree_lookup.sigma2_bias(cnr))


def test_range_warning_counts_only_the_frames_fit_d_fits(dfree_lookup):
    """A clamped read on a frame the slope fit does not use cannot change D, so it does not warn."""
    from width_debias import corrected_sigma2, msd_and_weights
    lo = dfree_lookup.cnr_grid[0]
    row = np.linspace(1.0, 1.1, 12)
    cnr = np.full(12, 10.0)
    cnr[5] = 0.5 * lo
    with warnings.catch_warnings():
        warnings.simplefilter("error", CalibrationRangeWarning)
        msd_and_weights("subtract", row, cnr, dfree_lookup, min_cnr=lo)       # below the cutoff
        unusable = row.copy()
        unusable[5] = np.nan
        msd_and_weights("subtract", unusable, cnr, dfree_lookup)              # NaN MSD
        # frame 0 at weight 0 (MSD-point weights) only shifts every MSD point,
        # which the slope fit's intercept absorbs
        origin = np.full(12, 10.0)
        origin[0] = 0.5 * lo
        stripped = dataclasses.replace(dfree_lookup, framevar_grid=None)
        msd, w = msd_and_weights("subtract", row, origin, stripped)
        assert w[0] == 0.0
    with pytest.warns(CalibrationRangeWarning, match="per-frame CNR"):
        msd_and_weights("subtract", row, origin, dfree_lookup)               # frame 0 weighted

    # a keyed joint lookup: frame 3's reading width is far outside the grid, but
    # its fitted width is NaN, so neither entry point counts it
    joint = _range_lookup("joint")
    keyed_row = np.linspace(1.0, 1.5, 12)
    keyed_row[3] = np.nan
    key = np.linspace(1.0, 1.5, 12)
    key[3] = 20.0
    assert joint.outside_calibration(np.full(12, 10.0), key)[3]
    with warnings.catch_warnings():
        warnings.simplefilter("error", CalibrationRangeWarning)
        corrected_sigma2("subtract", keyed_row, np.full(12, 10.0), joint, key)
        msd_and_weights("subtract", keyed_row, np.full(12, 10.0), joint, key_sigma2=key)


def test_a_lookup_that_is_not_a_bias_lookup_is_tested_on_its_cnr_grid():
    """A stand-in with a bias and a CNR grid warns on CNR; one with no grid is not tested."""
    import types
    from width_debias import corrected_sigma2
    grid = np.geomspace(0.5, 100.0, 20)
    stand_in = types.SimpleNamespace(cnr_grid=grid,
                                     sigma2_bias=lambda cnr, sigma2=None: 0.05 / cnr ** 2)
    with pytest.warns(CalibrationRangeWarning, match="per-frame CNR"):
        corrected_sigma2("subtract", np.ones(3), np.array([10.0, 0.1, 5.0]), stand_in)
    with warnings.catch_warnings():
        warnings.simplefilter("error", CalibrationRangeWarning)
        corrected_sigma2("subtract", np.ones(3), np.array([10.0, 1.0, 5.0]), stand_in)
        bare = types.SimpleNamespace(sigma2_bias=lambda cnr, sigma2=None: 0.05 / cnr ** 2)
        cnr = np.array([10.0, 0.1, 5.0])
        np.testing.assert_allclose(corrected_sigma2("subtract", np.ones(3), cnr, bare),
                                   1.0 - 0.05 / cnr ** 2)


# Per-frame CNRs that are not finite or not positive, which the correction
# treats as an unusable frame, and the lookup kinds the range tests read.
UNUSABLE_CNR = [np.inf, -np.inf, 0.0, -0.0, -3.0]
LOOKUP_KINDS = ["1d", "table", "table_no_framevar", "joint"]


def _with_se(lookup):
    """The lookup with a calibration SE grid of 0.001 / CNR^2, for calibration_D_se."""
    return dataclasses.replace(lookup, sigma2_bias_se_grid=0.001 / lookup.cnr_grid ** 2)


def _recording_unusable(func, *args, **kwargs):
    """Call func; return its result and the UnusableCNRWarning texts. Any other warning fails."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = func(*args, **kwargs)
    others = [str(w.message) for w in record if w.category is not UnusableCNRWarning]
    assert not others, others
    assert all(w.filename == __file__ for w in record)       # points at the caller
    return result, [str(w.message) for w in record]


def _fitted(msd, w):
    return np.isfinite(msd) & np.isfinite(w) & (w > 0)


@pytest.mark.parametrize("keyed", [False, True])
@pytest.mark.parametrize("bad", UNUSABLE_CNR)
@pytest.mark.parametrize("scheme", ["inverse_variance", "subtract", "mas"])
@pytest.mark.parametrize("which", LOOKUP_KINDS)
def test_a_cnr_not_finite_or_not_positive_is_an_unusable_frame(which, scheme, bad, keyed):
    """A CNR that is not finite or not positive gives the frame exactly what a NaN
    CNR gives it, on every lookup kind, with or without a key or a cutoff.

    One UnusableCNRWarning counts the frame, except where the cutoff would leave
    it out anyway (a CNR of 0 or below; +inf passes a cutoff); the NaN CNR does
    not warn. Read as it stands, the lookup takes its edge value there: on the
    1-D lookup, at +inf the grid's largest weight (1e7, against 4e3 at CNR 20),
    at or below zero its largest bias, so one such frame entered the slope fit
    and could dominate it."""
    from width_debias import msd_and_weights
    lookup = _range_lookup(which)
    sigma2_row = 1.0 + 0.02 * np.arange(8.0)
    key = sigma2_row.copy() if keyed else None
    cnr = np.full(8, 20.0)
    for min_cnr in (None, 1.0):
        call = dict(key_sigma2=key, min_cnr=min_cnr)
        (msd_good, w_good), _ = _recording_unusable(msd_and_weights, scheme, sigma2_row,
                                                    cnr, lookup, **call)
        nan_cnr = cnr.copy()
        nan_cnr[3] = np.nan
        expected, nan_messages = _recording_unusable(msd_and_weights, scheme, sigma2_row,
                                                     nan_cnr, lookup, **call)
        assert nan_messages == []
        bad_cnr = cnr.copy()
        bad_cnr[3] = bad
        got, messages = _recording_unusable(msd_and_weights, scheme, sigma2_row, bad_cnr,
                                            lookup, **call)
        for g, e in zip(got, expected):
            np.testing.assert_array_equal(g, e)
        fitted = _fitted(*got)
        assert not fitted[3]
        np.testing.assert_array_equal(np.delete(fitted, 3),
                                      np.delete(_fitted(msd_good, w_good), 3))
        if min_cnr is None or bad == np.inf:
            assert len(messages) == 1
            assert ("1 of 8 frames has a per-frame CNR that is not finite or not positive, "
                    "and is left out of the slope fit") in messages[0]
        else:
            assert messages == []                    # the cutoff leaves it out anyway


@pytest.mark.parametrize("bad", UNUSABLE_CNR)
@pytest.mark.parametrize("which", ["1d", "table", "table_no_framevar"])
def test_fit_d_and_its_calibration_se_leave_an_unusable_frame_out(which, bad):
    """The data flow from msd_and_weights through fit_D and calibration_D_se: a frame
    whose CNR is not finite or not positive changes neither D, nor D_se, nor the
    calibration SE, against the same series with that frame removed."""
    from width_debias import calibration_D_se, msd_and_weights
    lookup = _with_se(_range_lookup(which))
    times = np.arange(8.0)
    sigma2_row = 1.0 + 0.02 * times + 0.003 * np.cos(times)
    cnr = 30.0 * np.exp(-0.2 * times)
    cnr_bad = cnr.copy()
    cnr_bad[3] = bad
    (msd, w), messages = _recording_unusable(msd_and_weights, "subtract", sigma2_row,
                                             cnr_bad, lookup)
    assert len(messages) == 1 and "1 of 8 frames has" in messages[0]
    with_bad = fit_D(times, msd, w)
    cal_with_bad = calibration_D_se(times, msd, w, cnr_bad, lookup, sigma2_row)

    keep = np.arange(8) != 3
    msd_k, w_k = msd_and_weights("subtract", sigma2_row[keep], cnr[keep], lookup)
    without = fit_D(times[keep], msd_k, w_k)
    np.testing.assert_allclose([with_bad.D, with_bad.D_se], [without.D, without.D_se],
                               rtol=1e-12)
    np.testing.assert_allclose(
        cal_with_bad,
        calibration_D_se(times[keep], msd_k, w_k, cnr[keep], lookup, sigma2_row[keep]),
        rtol=1e-12)
    assert np.isfinite(with_bad.D) and np.isfinite(cal_with_bad)


@pytest.mark.parametrize("bad", UNUSABLE_CNR)
def test_corrected_sigma2_marks_an_unusable_frame_nan(bad):
    """corrected_sigma2 gives NaN where a scheme would read the lookup at such a CNR,
    and warns with the count on the corrected widths' shape, a broadcast CNR
    included; the schemes that correct no point return the widths unchanged and
    do not warn."""
    from width_debias import corrected_sigma2
    lookup = _range_lookup("1d")
    sigma2_row = np.linspace(1.0, 1.1, 6)
    cnr = np.full(6, 20.0)
    cnr[2] = bad
    for scheme in ("subtract", "mas"):
        got, messages = _recording_unusable(corrected_sigma2, scheme, sigma2_row, cnr, lookup)
        assert len(messages) == 1
        assert ("1 of 6 frames has a per-frame CNR that is not finite or not positive, "
                "and is given a NaN corrected width.") in messages[0]
        assert np.isnan(got[2]) and np.all(np.isfinite(np.delete(got, 2)))
        _, messages = _recording_unusable(corrected_sigma2, scheme, sigma2_row, bad, lookup)
        assert "6 of 6 frames have" in messages[0]                 # a scalar CNR
        _, messages = _recording_unusable(corrected_sigma2, scheme, np.tile(sigma2_row, (3, 1)),
                                          cnr, lookup)
        assert "3 of 18 frames have" in messages[0]                # a batch of three rows
    for scheme in ("ols", "inverse_variance"):
        got, messages = _recording_unusable(corrected_sigma2, scheme, sigma2_row, cnr, lookup)
        np.testing.assert_array_equal(got, sigma2_row)
        assert messages == []


def test_ols_keeps_an_unusable_cnr_frame_unless_a_cutoff_is_set():
    """ols reads no lookup, so the CNR matters to it only through the cutoff, which
    no CNR that is not finite or not positive passes. It warns only for +inf, the
    one such CNR a cutoff would keep, and never for frame 0, which ols always
    weights 0."""
    from width_debias import msd_and_weights
    lookup = _range_lookup("1d")
    sigma2_row = np.linspace(1.0, 1.1, 6)
    _, w_good = msd_and_weights("ols", sigma2_row, np.full(6, 20.0), lookup)
    for bad in UNUSABLE_CNR:
        cnr = np.full(6, 20.0)
        cnr[0] = cnr[2] = bad
        (msd, w), messages = _recording_unusable(msd_and_weights, "ols", sigma2_row, cnr, lookup)
        np.testing.assert_array_equal(msd, sigma2_row - sigma2_row[0])
        np.testing.assert_array_equal(w, w_good)              # frame 0 at weight 0
        assert messages == []
        (_, w_cut), messages = _recording_unusable(msd_and_weights, "ols", sigma2_row, cnr,
                                                   lookup, min_cnr=1.0)
        np.testing.assert_array_equal(w_cut, np.where(np.arange(6) == 2, 0.0, w_good))
        if bad == np.inf:
            assert len(messages) == 1 and "1 of 6 frames has" in messages[0]
            assert "frame 0" not in messages[0]
        else:
            assert messages == []


@pytest.mark.parametrize("scheme", ["subtract", "mas"])
@pytest.mark.parametrize("which", LOOKUP_KINDS)
def test_an_unusable_cnr_at_frame_0_leaves_no_frame_fitted_and_says_so(which, scheme):
    """Every MSD point is measured from frame 0's corrected width, so an unusable
    frame 0 leaves no MSD point, as a NaN CNR at frame 0 does, on every lookup
    kind: a lookup whose weights put frame 0 at weight 0 included, and with a
    cutoff that would leave frame 0 out anyway. The warning names frame 0 and
    the remedy; a NaN at frame 0 with another frame unusable does not."""
    from width_debias import msd_and_weights
    lookup = _range_lookup(which)
    sigma2_row = np.linspace(1.0, 1.1, 6)
    for frame0, min_cnr in ((np.inf, None), (-3.0, 1.0)):
        cnr = np.full(6, 20.0)
        cnr[0] = frame0
        (msd, _), messages = _recording_unusable(msd_and_weights, scheme, sigma2_row, cnr,
                                                 lookup, min_cnr=min_cnr)
        assert np.all(np.isnan(msd))
        assert len(messages) == 1 and "1 of 6 frames has" in messages[0]
        assert "it is frame 0, and every MSD point is measured from its corrected width" in messages[0]
        assert "drop frame 0 and fit from the first usable frame" in messages[0]
    cnr = np.full(6, 20.0)
    cnr[0], cnr[3] = np.nan, -2.0
    _, messages = _recording_unusable(msd_and_weights, scheme, sigma2_row, cnr, lookup)
    assert len(messages) == 1 and "1 of 6 frames has" in messages[0]
    assert "frame 0" not in messages[0]


@pytest.mark.parametrize("which", ["1d", "table_no_framevar"])
def test_an_unusable_cnr_at_frame_0_under_inverse_variance_drops_only_frame_0(which):
    """inverse_variance corrects no point, so frame 0 is not the origin of anything
    it reads. With per-frame weights frame 0 is left out and counted; where the
    weights put frame 0 at weight 0, its CNR changes nothing and is not counted."""
    from width_debias import msd_and_weights
    lookup = _range_lookup(which)
    times = np.arange(6.0)
    sigma2_row = 1.0 + 0.02 * times + 0.003 * np.cos(times)
    cnr = np.full(6, 20.0)
    good = fit_D(times, *msd_and_weights("inverse_variance", sigma2_row, cnr, lookup))
    cnr[0] = np.inf
    (msd, w), messages = _recording_unusable(msd_and_weights, "inverse_variance", sigma2_row,
                                             cnr, lookup)
    got = fit_D(times, msd, w)
    if which == "1d":
        assert len(messages) == 1 and "1 of 6 frames has" in messages[0]
        assert "frame 0" not in messages[0]
        msd_k, w_k = msd_and_weights("inverse_variance", sigma2_row[1:], cnr[1:], lookup)
        np.testing.assert_allclose(got.D, fit_D(times[1:], msd_k, w_k).D, rtol=1e-12)
    else:
        assert messages == []
        np.testing.assert_allclose(got.D, good.D, rtol=1e-12)


def test_the_cutoff_leaves_faded_frames_out_without_a_warning():
    """A series CNR just below zero is usually noise on a faded frame. The cutoff
    leaves it out anyway, so the warning does not count it; with no cutoff the
    unusable-CNR rule leaves it out, and the warning counts it."""
    from width_debias import msd_and_weights
    lookup = _range_lookup("1d")
    sigma2_row = np.linspace(1.0, 1.1, 6)
    cnr = np.array([20.0, 10.0, 5.0, 2.0, -0.2, -0.1])
    (_, w_cut), messages = _recording_unusable(msd_and_weights, "subtract", sigma2_row, cnr,
                                               lookup, min_cnr=1.0)
    assert messages == [] and np.all(w_cut[4:] == 0.0)
    (msd, _), messages = _recording_unusable(msd_and_weights, "subtract", sigma2_row, cnr,
                                             lookup)
    assert np.all(np.isnan(msd[4:]))
    assert len(messages) == 1 and "2 of 6 frames have" in messages[0]
    assert "noise on a faded frame, which a per-frame cutoff (min_cnr) leaves out" in messages[0]
    assert "infinite CNR" not in messages[0] and "-1 or below" not in messages[0]


@pytest.mark.parametrize("scheme", ["ols", "inverse_variance", "subtract", "mas"])
def test_a_series_with_no_usable_cnr_fits_no_frame(scheme):
    """Every frame unusable, as for a dip passed without contrast=-1: no frame is
    fitted, and nothing but UnusableCNRWarning warns, the all-NaN scale of the
    weights included. With a cutoff only a lost frame 0, the origin of every MSD
    point under subtract and mas, is counted; without one every frame a scheme
    reads at its CNR is."""
    from width_debias import msd_and_weights
    lookup = _range_lookup("1d")
    sigma2_row = np.linspace(1.0, 1.1, 6)
    cnr = -np.geomspace(20.0, 2.0, 6)
    subtracting = scheme in ("subtract", "mas")
    (msd, w), messages = _recording_unusable(msd_and_weights, scheme, sigma2_row, cnr, lookup,
                                             min_cnr=1.0)
    assert not np.any(_fitted(msd, w))
    if subtracting:
        assert len(messages) == 1 and "1 of 6 frames has" in messages[0]
        assert "it is frame 0" in messages[0] and "too few other frames" in messages[0]
    else:
        assert messages == []
    (msd, w), messages = _recording_unusable(msd_and_weights, scheme, sigma2_row, cnr, lookup)
    if scheme == "ols":
        assert messages == []                        # ols reads no CNR without a cutoff
    else:
        assert not np.any(_fitted(msd, w))
        assert len(messages) == 1 and "6 of 6 frames have" in messages[0]
        assert ("one is frame 0" in messages[0]) == subtracting


def test_the_unusable_cnr_warning_names_the_calling_line():
    """warn_outside attributes the warning to the caller's own line, for both entry
    points, so a helper in the same file cannot hide a frame skipped or added."""
    import inspect
    from width_debias import corrected_sigma2, msd_and_weights
    lookup = _range_lookup("1d")
    sigma2_row = np.linspace(1.0, 1.1, 6)
    cnr = np.full(6, 20.0)
    cnr[2] = np.inf
    for func in (msd_and_weights, corrected_sigma2):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            line = inspect.currentframe().f_lineno + 1
            func("subtract", sigma2_row, cnr, lookup)
        assert [(w.category, w.filename, w.lineno) for w in record] == [
            (UnusableCNRWarning, __file__, line)]


def test_the_count_leaves_out_frames_left_out_for_another_reason():
    """A frame whose fitted width is NaN is left out whatever its CNR, so it is not
    counted; nor is a frame ols keeps. A cutoff given as an int counts as a float."""
    from width_debias import msd_and_weights
    lookup = _range_lookup("1d")
    sigma2_row = np.linspace(1.0, 1.1, 6)
    sigma2_row[3] = np.nan
    cnr = np.full(6, 20.0)
    cnr[3] = np.inf
    for scheme in ("ols", "inverse_variance", "subtract", "mas"):
        _, messages = _recording_unusable(msd_and_weights, scheme, sigma2_row, cnr, lookup)
        assert messages == []
    cnr[4] = np.inf
    for min_cnr in (1, np.int64(1), 1.0):
        _, messages = _recording_unusable(msd_and_weights, "ols", sigma2_row, cnr, lookup,
                                          min_cnr=min_cnr)
        assert len(messages) == 1 and "1 of 6 frames has" in messages[0]


def test_corrected_sigma2_counts_only_frames_it_returns_as_nan():
    """A model whose bias ignores the CNR returns a finite width at an unusable CNR,
    so nothing warns; a CNR with more rows than the widths broadcasts both ways."""
    import types
    from width_debias import corrected_sigma2
    stand_in = types.SimpleNamespace(sigma2_bias=lambda cnr, sigma2=None:
                                     np.full(np.shape(cnr), 0.01),
                                     cnr_grid=np.geomspace(0.5, 1000.0, 400))
    sigma2_row = np.linspace(1.0, 1.1, 5)
    cnr = np.array([20.0, np.inf, 20.0, 20.0, 20.0])
    got, messages = _recording_unusable(corrected_sigma2, "subtract", sigma2_row, cnr, stand_in)
    assert messages == [] and np.all(np.isfinite(got))
    got, messages = _recording_unusable(corrected_sigma2, "subtract", sigma2_row,
                                        np.tile(cnr, (3, 1)), _range_lookup("1d"))
    assert got.shape == (3, 5) and np.all(np.isnan(got[:, 1]))
    assert len(messages) == 1 and "3 of 15 frames have" in messages[0]


def test_the_warning_advises_only_on_the_kinds_of_cnr_it_counts():
    """An infinite CNR gets the noise-level advice alone, and a CNR of -1 or below
    the contrast advice alone."""
    from width_debias import msd_and_weights
    lookup = _range_lookup("1d")
    sigma2_row = np.linspace(1.0, 1.1, 6)
    for bad, present, absent in ((np.inf, "check the noise level", "contrast argument"),
                                 (-3.0, "check series_cnr's contrast argument", "infinite CNR")):
        cnr = np.full(6, 20.0)
        cnr[2] = bad
        _, messages = _recording_unusable(msd_and_weights, "subtract", sigma2_row, cnr, lookup)
        assert present in messages[0] and absent not in messages[0]
        assert "faded frame" not in messages[0] and messages[0].endswith(".")


def test_the_lookup_flags_an_infinite_cnr_as_read_at_its_edge(dfree_lookup):
    """outside_calibration describes the lookup's own read, which takes the edge
    value at +inf; msd_and_weights leaves such a frame out without reading it."""
    cnr = np.full(12, 5.0)
    cnr[3] = np.inf
    assert dfree_lookup.outside_calibration(cnr)[3]


def test_per_frame_cnr_passes_options_to_fft_cnr():
    pytest.importorskip("fft_cnr")
    from width_debias.cnr import per_frame_cnr
    x = Experiment().x[np.abs(Experiment().x) <= 4.0]
    rng = np.random.default_rng(1)
    profiles = np.exp(-0.5 * x ** 2) + rng.normal(0, 0.05, (2, x.size))
    default = per_frame_cnr(profiles)
    assert np.array_equal(per_frame_cnr(profiles, tukey_alpha=0.25), default)
    with pytest.raises(TypeError):
        per_frame_cnr(profiles, not_an_fft_cnr_option=1)


# --------------------------------------------------------------------------
# Width keys
# --------------------------------------------------------------------------
def _synthetic_joint_grid():
    """A 2-D grid with bias 0.06 sqrt(v)/CNR^2 and Var(sigma_hat^2) 0.24 v^1.5/CNR^2."""
    from width_debias import CalibrationGrid
    cnr_g = np.geomspace(0.3, 200, 60)
    var_g = np.linspace(0.3, 6.0, 40)
    c, v = np.meshgrid(cnr_g, var_g, indexing="ij")
    return CalibrationGrid(cnr_grid=cnr_g, sigma2_grid=var_g,
                           sigma2_bias=0.06 * np.sqrt(v) / c ** 2,
                           rel_variance=0.24 * v ** 1.5 / c ** 2,
                           n_runs=300, model_name="gaussian")


def _synthetic_joint_lookup():
    from width_debias import BiasLookup
    return BiasLookup.from_calibration(_synthetic_joint_grid())


def test_joint_lookup_weights_do_not_follow_a_frames_own_width():
    """Without a key the 2-D weights are width-averaged, so a frame that
    scatters high keeps its weight (a weight tied to its own error biases the
    slope at the order being corrected)."""
    from width_debias import msd_and_weights
    model = _synthetic_joint_lookup()
    cnr = 12.0 * np.exp(-Experiment().times)
    row = np.ones(12)
    scattered = row.copy()
    scattered[5] = 3.0
    _, w = msd_and_weights("subtract", row, cnr, model)
    _, w_scattered = msd_and_weights("subtract", scattered, cnr, model)
    assert np.array_equal(w, w_scattered)
    assert np.allclose(w, 1.0 / model.rel_variance(cnr))
    assert w[0] > 0


def test_joint_lookup_weights_read_at_the_keys_true_width():
    from width_debias import msd_and_weights
    model = _synthetic_joint_lookup()
    cnr = 12.0 * np.exp(-Experiment().times)
    key = np.linspace(1.0, 2.5, 12)
    width = key - model.sigma2_bias(cnr, key)
    _, w = msd_and_weights("subtract", np.ones(12), cnr, model, key_sigma2=key)
    assert np.allclose(w, 1.0 / model.rel_variance(cnr, width))


def test_width_scaled_weights_read_at_the_keys_true_width():
    """sigma2_bias and frame_variance read the key at the same (nominal) width."""
    from dataclasses import replace
    from width_debias import msd_and_weights
    base = _synthetic_width_scaled_model()
    model = replace(base, framevar_grid=4 * 0.05 / base.cnr_grid ** 2)
    cnr = 12.0 * np.exp(-Experiment().times)
    key = np.linspace(1.2, 3.0, 12)
    width = key - model.sigma2_bias(cnr, key)
    _, w = msd_and_weights("subtract", np.ones(12), cnr, model, key_sigma2=key)
    assert np.allclose(w, 1.0 / model.frame_variance(cnr, width))


def test_calibration_D_se_needs_the_width_for_a_width_aware_lookup():
    from width_debias import calibration_D_se, msd_and_weights
    model = _synthetic_joint_lookup()
    times = Experiment().times
    cnr = 12.0 * np.exp(-times)
    row = np.linspace(1.0, 1.2, 12)
    msd, w = msd_and_weights("subtract", row, cnr, model)
    with pytest.raises(ValueError, match="width-aware"):
        calibration_D_se(times, msd, w, cnr, model)
    assert np.isfinite(calibration_D_se(times, msd, w, cnr, model, row))


def test_public_api_exports_the_recommended_path():
    """The README's real-data path imports from the package root."""
    import width_debias
    for name in ("calibrate_d_free", "msd_and_weights", "fit_D", "DFit",
                 "calibration_D_se", "per_frame_cnr", "WhiteNoise", "ShotNoise",
                 "CalibrationRangeWarning", "FitStalledWarning", "UnusableCNRWarning",
                 "BiasLookup"):
        assert name in width_debias.__all__
    assert all(hasattr(width_debias, name) for name in width_debias.__all__)


# --------------------------------------------------------------------------
# Former names, from before the rename to the mean squared width (sigma2)
# --------------------------------------------------------------------------
def _former_and_current(dfree_lookup):
    """Pairs of (former-name call, current-name call) that must agree."""
    from width_debias import corrected_sigma2, corrected_variance, msd_and_weights
    from width_debias.fisher import var_of_fitted_sigma2, var_of_fitted_variance
    from width_debias.fit import (fit_series_sigma2, fit_series_variance, fit_sigma2,
                                  fit_variance)
    from width_debias.validate import corrected_variance as validate_corrected_variance
    exp = Experiment(D=0.02)
    clean = GaussianModel().noise_free_series(exp)
    x, frame = exp.x, clean[3]
    cnr = np.array([2.0, 5.0, 9.0])
    row = np.array([1.1, 1.2, 1.3])
    ens = run_ensemble(Experiment(D=0.0, n_frames=4), 8.0, n_runs=4, seed=1, workers=1)
    return [
        (lambda: fit_variance(x, frame, max_var=100.0).sigma2,
         lambda: fit_sigma2(x, frame, max_sigma2=100.0).sigma2),
        (lambda: fit_sigma2(x, frame).variance, lambda: fit_sigma2(x, frame).sigma2),
        (lambda: [f.sigma2 for f in fit_series_variance(x, clean[:3])],
         lambda: [f.sigma2 for f in fit_series_sigma2(x, clean[:3])]),
        (lambda: GaussianModel(max_var=100.0).fit_variance(x, frame).sigma2,
         lambda: GaussianModel(max_sigma2=100.0).fit_sigma2(x, frame).sigma2),
        (lambda: GaussianModel(max_sigma2=100.0).max_var, lambda: 100.0),
        (lambda: GeneralizedGaussianModel(shape=1.5).var_factor,
         lambda: GeneralizedGaussianModel(shape=1.5).sigma2_factor),
        (lambda: exp.true_variance, lambda: exp.nominal_sigma2),
        (lambda: ens.variance, lambda: ens.sigma2),
        (lambda: frame_stats(ens).var_bias, lambda: frame_stats(ens).sigma2_bias),
        (lambda: dfree_lookup.var_bias(cnr), lambda: dfree_lookup.sigma2_bias(cnr)),
        (lambda: dfree_lookup.var_bias_se(cnr), lambda: dfree_lookup.sigma2_bias_se(cnr)),
        (lambda: dfree_lookup.varbias_grid, lambda: dfree_lookup.sigma2_bias_grid),
        (lambda: dfree_lookup.frame_variance(cnr, variance=None),
         lambda: dfree_lookup.frame_variance(cnr, sigma2=None)),
        (lambda: corrected_variance("subtract", row, cnr, dfree_lookup),
         lambda: corrected_sigma2("subtract", row, cnr, dfree_lookup)),
        (lambda: msd_and_weights("subtract", variance_row=row, cnr_frame=cnr,
                                 model=dfree_lookup)[0],
         lambda: msd_and_weights("subtract", row, cnr, dfree_lookup)[0]),
        (lambda: var_of_fitted_variance(GaussianModel(), x, 1.0, 1e-4),
         lambda: var_of_fitted_sigma2(GaussianModel(), x, 1.0, 1e-4)),
        (lambda: exp.true_msd, lambda: exp.nominal_msd),
        (lambda: AnomalousExperiment(D=0.02, alpha=0.6).true_msd,
         lambda: AnomalousExperiment(D=0.02, alpha=0.6).nominal_msd),
        (lambda: frame_stats(ens).true_msd, lambda: frame_stats(ens).nominal_msd),
        (lambda: run_ensemble(exp, 8.0, n_runs=1, seed=1, workers=1).true_D,
         lambda: run_ensemble(exp, 8.0, n_runs=1, seed=1, workers=1).nominal_D),
        (lambda: validate_corrected_variance("subtract", row, cnr, dfree_lookup),
         lambda: corrected_sigma2("subtract", row, cnr, dfree_lookup)),
    ]


def test_former_names_warn_and_give_the_same_results(dfree_lookup):
    """Each former name of the mean squared width still works: it warns with
    DeprecationWarning and gives exactly what its replacement gives."""
    for former, current in _former_and_current(dfree_lookup):
        with pytest.warns(DeprecationWarning, match="is deprecated; use"):
            old = former()
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            new = current()
        np.testing.assert_array_equal(np.asarray(old, float), np.asarray(new, float))


def test_the_other_former_names_warn_and_give_the_same_results(tmp_path, dfree_lookup):
    """The rest of the changelog's table: the lookup methods on a 1-D and a 2-D
    lookup, the width keys, the calibration and Fisher keywords and fields, and
    a CalibrationGrid archive saved under the former keys."""
    from width_debias import CalibrationGrid, msd_and_weights, per_frame_diagnostic
    from width_debias.calibration import calibrate_cells, calibrate_cnr_sigma2
    from width_debias.fisher import leading_order_terms, profile_jacobian
    from width_debias.weights import calibration_D_se

    import dataclasses
    joint = _synthetic_joint_lookup()
    with_cov = dataclasses.replace(        # a covariance factor, as from_cells gives
        dfree_lookup, sigma2_bias_cov_factor=np.eye(dfree_lookup.cnr_grid.size))
    cnr, sigma2 = np.array([5.0, 20.0]), np.array([1.0, 2.0])
    x = Experiment().x
    row = 1.0 + 0.02 * np.arange(8)
    cnr_row, key = np.linspace(60.0, 5.0, 8), row + 0.01
    times = np.linspace(0.0, 3.0, 8)
    tiny = dict(pixel_x=x, cnr_grid=np.array([5.0, 20.0]), n_runs=4, seed=1)
    pairs = [
        (lambda: with_cov.var_bias_cov(cnr, variance=sigma2),
         lambda: with_cov.sigma2_bias_cov(cnr, sigma2=sigma2)),
        (lambda: with_cov.var_bias_factor(cnr, variance=sigma2),
         lambda: with_cov.sigma2_bias_factor(cnr, sigma2=sigma2)),
        (lambda: joint.implied_true_variance(cnr, sigma2),
         lambda: joint.implied_sigma2(cnr, sigma2)),
        (lambda: joint.var_bias(cnr, variance=sigma2),
         lambda: joint.sigma2_bias(cnr, sigma2=sigma2)),
        (lambda: dfree_lookup.implied_true_variance(cnr, sigma2),
         lambda: dfree_lookup.implied_sigma2(cnr, sigma2)),
        (lambda: msd_and_weights("subtract", row, cnr_row, joint, key_variance=key),
         lambda: msd_and_weights("subtract", row, cnr_row, joint, key_sigma2=key)),
        (lambda: calibration_D_se(times, row - row[0], np.ones(8), cnr_row, joint,
                                  variance_row=row, key_variance=key),
         lambda: calibration_D_se(times, row - row[0], np.ones(8), cnr_row, joint,
                                  sigma2_row=row, key_sigma2=key)),
        (lambda: profile_jacobian(GaussianModel(), x, variance=1.3),
         lambda: profile_jacobian(GaussianModel(), x, 1.3)),
        (lambda: leading_order_terms(GaussianModel(), x, variance_cal=1.0,
                                     variance_grid=np.array([1.0, 2.0])).bias_scale,
         lambda: leading_order_terms(GaussianModel(), x, 1.0,
                                     sigma2_grid=np.array([1.0, 2.0])).bias_scale),
        (lambda: leading_order_terms(GaussianModel(), x, 1.0,
                                     sigma2_grid=np.array([1.0, 2.0])).variance_grid,
         lambda: np.array([1.0, 2.0])),
        (lambda: calibrate_cells(np.array([5.0]), pixel_x=x, variance_cal=1.2,
                                 n_runs=4, seed=1).mean_bias,
         lambda: calibrate_cells(np.array([5.0]), pixel_x=x, sigma2_cal=1.2,
                                 n_runs=4, seed=1).mean_bias),
        (lambda: calibrate_cnr_sigma2(variance_grid=np.array([1.0, 1.5]), **tiny).sigma2_bias,
         lambda: calibrate_cnr_sigma2(sigma2_grid=np.array([1.0, 1.5]), **tiny).sigma2_bias),
        (lambda: _synthetic_joint_grid().var_bias, lambda: _synthetic_joint_grid().sigma2_bias),
        (lambda: _synthetic_joint_grid().variance_grid,
         lambda: _synthetic_joint_grid().sigma2_grid),
        (lambda: per_frame_diagnostic(Experiment(n_frames=4), 20.0, dfree_lookup,
                                      n_runs=3, seed=1).true_variance,
         lambda: per_frame_diagnostic(Experiment(n_frames=4), 20.0, dfree_lookup,
                                      n_runs=3, seed=1).nominal_sigma2),
    ]
    for former, current in pairs:
        with pytest.warns(DeprecationWarning, match="is deprecated; use"):
            old = former()
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            new = current()
        np.testing.assert_array_equal(np.asarray(old, float), np.asarray(new, float))

    grid = _synthetic_joint_grid()
    grid.save(tmp_path / "grid.npz")
    renamed = {"sigma2_grid": "variance_grid", "sigma2_bias": "var_bias"}
    with np.load(tmp_path / "grid.npz") as archive:
        np.savez(tmp_path / "former.npz", **{renamed.get(k, k): archive[k] for k in archive.files})
    loaded = CalibrationGrid.load(tmp_path / "former.npz")
    np.testing.assert_array_equal(loaded.sigma2_bias, grid.sigma2_bias)
    np.testing.assert_array_equal(loaded.sigma2_grid, grid.sigma2_grid)


def test_former_and_current_keyword_together_is_an_error(dfree_lookup):
    from width_debias import msd_and_weights
    row, cnr = np.array([1.1, 1.2, 1.3]), np.array([2.0, 5.0, 9.0])
    with pytest.raises(TypeError, match="got both 'variance_row' and 'sigma2_row'"):
        msd_and_weights("subtract", variance_row=row, sigma2_row=row, cnr_frame=cnr,
                        model=dfree_lookup)


def test_objects_written_before_the_rename_still_work():
    """A model subclass that overrides fit_variance, a stand-in experiment with
    true_variance, and dataclasses.replace with a former field name keep working,
    each with a DeprecationWarning."""
    from dataclasses import replace
    from types import SimpleNamespace

    with pytest.warns(DeprecationWarning, match="fit_variance on Recording") as caught:
        class Recording(GaussianModel):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def fit_variance(self, x, y):
                self.calls += 1
                return super().fit_sigma2(x, y)
    assert caught[0].filename == __file__

    model = Recording()
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        run_ensemble(Experiment(D=0.0, n_frames=3), 8.0, n_runs=2, seed=1, model=model,
                     workers=1)
    assert model.calls == 6

    exp = Experiment(D=0.1)
    stand_in = SimpleNamespace(amplitude=exp.amplitude, sigma0=exp.sigma0,
                               true_variance=exp.nominal_sigma2)
    with pytest.warns(DeprecationWarning, match="true_variance on SimpleNamespace") as caught:
        assert np.array_equal(cnr_per_frame(stand_in, 0.1), cnr_per_frame(exp, 0.1))
    assert caught[0].filename == __file__

    from width_debias.fit import FrameFit
    fit = FrameFit(sigma2=1.0, amplitude=1.0, at_wall=False, ok=True)
    with pytest.warns(DeprecationWarning, match="'variance'") as caught:
        changed = replace(fit, variance=2.0)
    assert changed.sigma2 == 2.0
    assert caught[0].filename == __file__

    # A model written before the rename whose fit returns its own result with
    # only .variance, as 0.6.0's FrameFit had.
    class FormerResult:
        name = "gaussian"

        def fit_variance(self, x, y):
            ff = GaussianModel().fit_sigma2(x, y)
            return SimpleNamespace(variance=ff.sigma2, amplitude=ff.amplitude,
                                   at_wall=ff.at_wall, ok=ff.ok)

        def noise_free_series(self, exp):
            return GaussianModel().noise_free_series(exp)
    bed = Experiment(D=0.0, n_frames=3)
    with pytest.warns(DeprecationWarning) as caught:
        former = run_ensemble(bed, 8.0, n_runs=2, seed=1, model=FormerResult(), workers=1)
    messages = {str(w.message) for w in caught}
    assert any("fit_variance on FormerResult" in m for m in messages)
    assert any("variance and no sigma2" in m for m in messages)
    current = run_ensemble(bed, 8.0, n_runs=2, seed=1, workers=1)
    np.testing.assert_array_equal(former.sigma2, current.sigma2)


def test_subclasses_overriding_a_former_name_are_used_by_the_package(dfree_lookup):
    """A subclass written before the rename that overrides a former name gives
    what a subclass overriding the current name gives, in the package's own
    calls too (the spreading peak, the lookup's fixed point, the profile)."""
    import copy
    from width_debias import BiasLookup, msd_and_weights

    with pytest.warns(DeprecationWarning, match="true_variance on FormerLaw"):
        class FormerLaw(Experiment):
            @property
            def true_variance(self):
                return self.sigma0 ** 2 + 3.0 * self.D * self.times

    class CurrentLaw(Experiment):
        @property
        def nominal_sigma2(self):
            return self.sigma0 ** 2 + 3.0 * self.D * self.times

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        former, current = FormerLaw(D=0.1, spread_dims=1), CurrentLaw(D=0.1, spread_dims=1)
        np.testing.assert_array_equal(former.amplitude, current.amplitude)
        assert not np.array_equal(former.amplitude, Experiment(D=0.1, spread_dims=1).amplitude)
        ens_former = run_ensemble(former, 8.0, n_runs=2, seed=3, workers=1)
        ens_current = run_ensemble(current, 8.0, n_runs=2, seed=3, workers=1)
    np.testing.assert_array_equal(ens_former.cnr_frame, ens_current.cnr_frame)
    np.testing.assert_array_equal(ens_former.sigma2, ens_current.sigma2)

    with pytest.warns(DeprecationWarning, match="var_bias on FormerLookup"):
        class FormerLookup(BiasLookup):
            def var_bias(self, cnr, variance=None, n_iter=4):
                return 2.0 * BiasLookup.sigma2_bias(self, cnr, variance, n_iter)

    class CurrentLookup(BiasLookup):
        def sigma2_bias(self, cnr, sigma2=None, n_iter=4):
            return 2.0 * BiasLookup.sigma2_bias(self, cnr, sigma2, n_iter)

    def as_class(klass):
        lookup = copy.copy(dfree_lookup)
        lookup.__class__ = klass
        return lookup
    cnr, sigma2 = np.array([2.0, 4.0, 8.0]), np.array([1.2, 1.1, 1.05])
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        implied_former = as_class(FormerLookup).implied_sigma2(cnr, sigma2)
        implied_current = as_class(CurrentLookup).implied_sigma2(cnr, sigma2)
        msd_former = msd_and_weights("subtract", sigma2, cnr, as_class(FormerLookup))[0]
        msd_current = msd_and_weights("subtract", sigma2, cnr, as_class(CurrentLookup))[0]
    np.testing.assert_array_equal(implied_former, implied_current)
    assert not np.array_equal(implied_former, dfree_lookup.implied_sigma2(cnr, sigma2))
    np.testing.assert_array_equal(msd_former, msd_current)

    with pytest.warns(DeprecationWarning, match="var_factor on FormerFactor"):
        class FormerFactor(GeneralizedGaussianModel):
            @property
            def var_factor(self):
                return 1.25

    class CurrentFactor(GeneralizedGaussianModel):
        @property
        def sigma2_factor(self):
            return 1.25

    exp = Experiment(D=0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        series = FormerFactor(shape=1.5).noise_free_series(exp)
        np.testing.assert_array_equal(series, CurrentFactor(shape=1.5).noise_free_series(exp))
        assert not np.array_equal(series, GeneralizedGaussianModel(shape=1.5).noise_free_series(exp))
        assert (FormerFactor(shape=1.5).fit_sigma2(exp.x, series[2]).sigma2
                == CurrentFactor(shape=1.5).fit_sigma2(exp.x, series[2]).sigma2)


def test_subclasses_mixing_former_and_current_names_do_not_recurse(dfree_lookup):
    """Code part-way through the rename, which uses both names, gives what the
    package's implementation gives (the shapes a user writes while following
    the deprecation warning)."""
    import copy
    import dataclasses
    from dataclasses import dataclass
    from width_debias import BiasLookup

    exp = Experiment(D=0.02)
    x, y = exp.x, GaussianModel().noise_free_series(exp)[2]
    expected = GaussianModel().fit_sigma2(x, y).sigma2

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)

        class CallsCurrent(GaussianModel):          # former override calls the current name
            def fit_variance(self, x, y):
                return self.fit_sigma2(x, y)

        class Delegates(GaussianModel):             # current name delegates to the former
            def fit_sigma2(self, x, y):
                return self.fit_variance(x, y)

            def fit_variance(self, x, y):
                return super().fit_variance(x, y)

        class Assigned(GaussianModel):              # current name assigned to the override
            def fit_variance(self, x, y):
                return super().fit_variance(x, y)
            fit_sigma2 = fit_variance

        class Former(GaussianModel):
            def fit_variance(self, x, y):
                return super().fit_variance(x, y)

        class Current(Former):                      # current override over a former one
            def fit_sigma2(self, x, y):
                return super().fit_sigma2(x, y)

        @dataclass(frozen=True)
        class Law(Experiment):                      # the property version
            @property
            def true_variance(self):
                return super().true_variance
            nominal_sigma2 = true_variance

        class LookupCallsCurrent(BiasLookup):
            def var_bias(self, cnr, variance=None, n_iter=4):
                return self.sigma2_bias(cnr, variance, n_iter)

        class Shifts(GaussianModel):                # transforms the parent's result
            def fit_variance(self, x, y):
                fit = self.fit_sigma2(x, y)
                return dataclasses.replace(fit, sigma2=fit.sigma2 + 1.0)

        class Adds(GaussianModel):
            def fit_variance(self, x, y):
                fit = super().fit_variance(x, y)
                return dataclasses.replace(fit, sigma2=fit.sigma2 + 100.0)

        class OnAdds(Adds):                         # two levels of former overrides
            def fit_variance(self, x, y):
                return self.fit_sigma2(x, y)

        class Raises(GaussianModel):
            def fit_variance(self, x, y):
                if getattr(self, "fail", False):
                    raise RuntimeError
                return self.fit_sigma2(x, y)

        for klass in (CallsCurrent, Delegates, Assigned, Former, Current):
            assert klass().fit_sigma2(x, y).sigma2 == expected, klass.__name__
            assert klass().fit_variance(x, y).sigma2 == expected, klass.__name__
        # The override's result is the same whichever name the caller uses,
        # and a parent's former override stays in the chain.
        assert Shifts().fit_sigma2(x, y).sigma2 == Shifts().fit_variance(x, y).sigma2 == expected + 1.0
        assert OnAdds().fit_sigma2(x, y).sigma2 == expected + 100.0
        failing = Raises()
        failing.fail = True
        with pytest.raises(RuntimeError):
            failing.fit_sigma2(x, y)
        failing.fail = False                        # the guard was released
        assert failing.fit_sigma2(x, y).sigma2 == expected

        with pytest.warns(UserWarning, match="fit_variance on Static .* not used"):
            class Static(GaussianModel):            # left as it is, as in 0.6.0
                @staticmethod
                def fit_variance(x, y):
                    return "static"
        with pytest.warns(UserWarning, match="var_factor on PlainFactor .* not used"):
            class PlainFactor(GeneralizedGaussianModel):
                var_factor = 2.0

        class Factor(GeneralizedGaussianModel):     # setter and deleter kept
            _factor = 1.25

            @property
            def var_factor(self):
                return self._factor

            @var_factor.setter
            def var_factor(self, value):
                self._factor = value

            @var_factor.deleter
            def var_factor(self):
                self._factor = 1.0

        @dataclass(slots=True)
        class SlottedFactor(GeneralizedGaussianModel):
            @property
            def var_factor(self):
                return 1.0 + self.sigma2_factor

        assert Static().fit_variance(x, y) == "static"
        factor = Factor(shape=1.5)
        factor.var_factor = 2.0
        assert factor.sigma2_factor == 2.0
        del factor.var_factor
        assert factor.sigma2_factor == 1.0
        slotted = SlottedFactor()
        assert slotted.var_factor == slotted.sigma2_factor == 2.0
        run_ensemble(Experiment(D=0.0, n_frames=3), 8.0, n_runs=1, seed=1,
                     model=CallsCurrent(), workers=1)
        np.testing.assert_array_equal(Law(D=0.05).nominal_sigma2,
                                      Experiment(D=0.05).nominal_sigma2)
        lookup = copy.copy(dfree_lookup)
        lookup.__class__ = LookupCallsCurrent
        cnr = np.array([2.0, 4.0, 8.0])
        np.testing.assert_array_equal(lookup.sigma2_bias(cnr), dfree_lookup.sigma2_bias(cnr))


def test_deprecation_warnings_point_at_code_run_from_a_string_or_a_sibling_package(tmp_path):
    """A former name used under ``python -c`` warns at that line under the
    default filters, and one used from a package whose name starts like this
    one's is attributed to that package (where, as for any library module, the
    default filters hide it, so this case turns warnings on)."""
    import os
    import subprocess
    import sys

    sibling = tmp_path / "width_debias_tools"
    sibling.mkdir()
    (sibling / "__init__.py").write_text(
        "import width_debias as wd\n"
        "def nominal():\n"
        "    return wd.Experiment(D=0.02).true_variance\n")
    for flags, code, where in (
            ([], "import width_debias as wd\nwd.Experiment(D=0.02).true_variance\n", "<string>:2"),
            (["-W", "always::DeprecationWarning"],
             "import width_debias_tools\nwidth_debias_tools.nominal()\n",
             os.path.join("width_debias_tools", "__init__.py") + ":3")):
        done = subprocess.run([sys.executable, *flags, "-c", code], cwd=tmp_path, capture_output=True,
                              text=True, check=True,
                              env={**os.environ, "PYTHONPATH": os.pathsep.join(
                                  [str(tmp_path), *sys.path])})
        assert "DeprecationWarning" in done.stderr and where in done.stderr, (code, done.stderr)


def test_a_model_reading_true_variance_works_in_the_fisher_paths():
    """A model written before the rename whose noise_free_series reads
    exp.true_variance works where the package builds its own stand-in
    experiment (the Fisher information and the cell calibrations)."""
    from types import SimpleNamespace
    from width_debias.fisher import var_of_fitted_sigma2

    class ReadsTrueVariance(GaussianModel):
        def noise_free_series(self, exp):
            current = SimpleNamespace(x=exp.x, mean=exp.mean, amplitude=exp.amplitude,
                                      nominal_sigma2=exp.true_variance)
            return super().noise_free_series(current)

    x = Experiment(D=0.02).x
    with pytest.warns(DeprecationWarning, match="'true_variance'"):
        former = var_of_fitted_sigma2(ReadsTrueVariance(), x, 1.0, 1e-4)
    assert former == var_of_fitted_sigma2(GaussianModel(), x, 1.0, 1e-4)


def test_former_attributes_can_be_set_and_former_pickles_load(dfree_lookup):
    """Setting a former attribute sets the current one, and an object pickled
    under the former attribute names (as 0.6.0 pickled it) loads into the
    current ones."""
    import copy
    import pickle

    model = GaussianModel()
    with pytest.warns(DeprecationWarning, match="'max_var'"):
        model.max_var = 4.0
    assert model.max_sigma2 == 4.0

    lookup = copy.copy(dfree_lookup)
    zeros = np.zeros_like(lookup.sigma2_bias_grid)
    with pytest.warns(DeprecationWarning, match="'varbias_grid'"):
        lookup.varbias_grid = zeros
    assert lookup.sigma2_bias_grid is zeros

    former_model = GaussianModel(max_sigma2=9.0)
    former_model.__dict__ = {"max_var": 9.0}
    loaded = pickle.loads(pickle.dumps(former_model))
    assert loaded.max_sigma2 == 9.0 and "max_var" not in vars(loaded)

    former_lookup = copy.copy(dfree_lookup)
    former_lookup.__dict__ = {("varbias_grid" if k == "sigma2_bias_grid" else k): v
                              for k, v in vars(dfree_lookup).items()}
    loaded = pickle.loads(pickle.dumps(former_lookup))
    np.testing.assert_array_equal(loaded.sigma2_bias_grid, dfree_lookup.sigma2_bias_grid)

    slotted = _SlottedModel(max_sigma2=9.0)
    slotted.extra = 3
    loaded = pickle.loads(pickle.dumps(slotted))
    assert (loaded.max_sigma2, loaded.extra) == (9.0, 3)


class _SlottedModel(GaussianModel):
    """A subclass that adds __slots__, so it pickles (instance dict, slots)."""
    __slots__ = ("extra",)


def test_a_lookup_saved_with_former_field_names_loads(tmp_path, dfree_lookup):
    """A lookup archive of format 1 (the variance field names) loads into the
    current fields; a new archive is format 2 with the sigma2 names."""
    from width_debias import BiasLookup
    from width_debias.bias_lookup import LOOKUP_FORMAT_VERSION
    # BiasLookup's fields in width-debias 0.6.0, which saved format 1.
    fields_060 = {"cnr_grid", "p_grid", "relvar_grid", "varbias_grid", "variance_grid",
                  "varbias_2d", "relvar_2d", "varbias_se_grid", "varbias_se_2d",
                  "framevar_grid", "varbias_cov_factor", "width_variance_grid",
                  "width_scale_grid", "calibration_variance", "lowest_calibrated_cnr",
                  "pixel_x", "model_spec", "format_version"}
    current_to_060 = {"sigma2_bias_grid": "varbias_grid", "sigma2_grid": "variance_grid",
                      "sigma2_bias_2d": "varbias_2d", "sigma2_bias_se_grid": "varbias_se_grid",
                      "sigma2_bias_se_2d": "varbias_se_2d",
                      "sigma2_bias_cov_factor": "varbias_cov_factor",
                      "width_sigma2_grid": "width_variance_grid",
                      "calibration_sigma2": "calibration_variance"}
    cnr, sigma2 = np.array([2.0, 5.0, 20.0]), np.array([1.0, 1.5, 3.0])
    for lookup in (dfree_lookup, _synthetic_joint_lookup()):     # 1-D, and 2-D fields
        lookup.save(tmp_path / "current.npz")
        with np.load(tmp_path / "current.npz") as archive:
            assert int(archive["format_version"]) == LOOKUP_FORMAT_VERSION == 2
            assert "sigma2_bias_grid" in archive.files and "varbias_grid" not in archive.files
            former = {current_to_060.get(k, k): archive[k] for k in archive.files}
        assert set(former) <= fields_060
        former["format_version"] = np.asarray(1)
        np.savez(tmp_path / "former.npz", **former)
        loaded = BiasLookup.load(tmp_path / "former.npz")
        np.testing.assert_array_equal(loaded.sigma2_bias_grid, lookup.sigma2_bias_grid)
        np.testing.assert_array_equal(loaded.sigma2_bias(cnr, sigma2),
                                      lookup.sigma2_bias(cnr, sigma2))
        np.testing.assert_array_equal(loaded.frame_variance(cnr, sigma2),
                                      lookup.frame_variance(cnr, sigma2))


def test_calibration_cells_saved_with_the_former_field_name_load(tmp_path):
    from width_debias.calibration import CalibrationCells
    cells = CalibrationCells(cnr=np.array([1.0, 2.0]), mean_bias=np.array([0.1, 0.02]),
                             bias_sd=np.array([0.5, 0.1]), n_finite=np.array([10, 10]),
                             n_runs=np.array([10, 10]), sigma2_cal=1.0,
                             pixel_x=np.linspace(-6, 6, 241), model_spec="gaussian")
    cells.save(tmp_path / "cells.npz")
    with np.load(tmp_path / "cells.npz") as archive:
        former = {("variance_cal" if k == "sigma2_cal" else k): archive[k] for k in archive.files}
    np.savez(tmp_path / "former.npz", **former)
    assert CalibrationCells.load(tmp_path / "former.npz").sigma2_cal == 1.0
