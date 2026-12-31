"""width-debias: correcting the noise bias in fitted profile widths.

A width fitted to a noisy profile scatters about the true width, so the fitted
mean squared width exceeds the true one on average by the width's estimation
variance, which grows as the per-frame CNR falls. In a diffusion measurement
the CNR falls frame by frame, so the bias rises over time, leaks through the
MSD fit, and inflates the extracted diffusion coefficient D. Standard
inverse-variance weighting corrects the unequal noise across frames but cannot
remove a mean bias from a slope fit.

The package subtracts a calibrated bias ``sigma2_bias(CNR)`` from each frame's
fitted mean squared width, then weights each frame by the inverse of the
variance of its fitted mean squared width; the MSD and D corrections follow
from the corrected widths. ``docs/DERIVATION.md`` derives
the additive form from the scatter of the fitted width (its estimation
variance). The per-frame CNR is the input. Where the lowest per-frame CNR in
the fit is below about 8 (the boundary in a forthcoming study), subtract at the
series CNR (:func:`series_cnr`); above it, calibrated weights at the
single-frame CNR (:func:`per_frame_cnr`, from the ``fft-cnr`` package) are
enough.

Typical use::

    import numpy as np
    from width_debias import (Experiment, GaussianModel, calibrate_d_free,
                              evaluate, fit_D, msd_and_weights, series_cnr)

    cnr0 = np.array([5, 8, 13, 21, 34, 55, 90])
    lookup = calibrate_d_free(cnr0)          # D-free lookup sigma2_bias(CNR)

    # Monte Carlo bias curves <D_est>/D_ref for ols, inverse_variance,
    # subtract, and mas
    results = evaluate(Experiment(D=0.02), cnr0, lookup)

    # A measurement: profiles on an axis in units of sigma_0, their fitted
    # mean squared widths (sigma2) in units of sigma_0^2, and the series CNR
    cnr = series_cnr(profiles, x, times, GaussianModel(), sigma2=sigma2).cnr
    msd, w = msd_and_weights("subtract", sigma2, cnr, lookup,
                             min_cnr=1.3)    # drop frames below the cutoff
    D = fit_D(times, msd, w).D

``subtract`` is the recommended scheme and :func:`calibrate_d_free` the
recommended calibration. The README states the conditions for real data: a
calibration that matches the data's geometry and units, and the per-frame
cutoff.
"""
from .simulate import (AnomalousExperiment, Experiment, MultiExpExperiment,
                       cnr_per_frame, noisy_series)
from .noise import ShotNoise, WhiteNoise
from .models import (ConstantBaselineModel, GaussianModel,
                     GeneralizedGaussianModel, MODELS, MomentModel,
                     UnboundedGaussianModel, VoigtModel, model_from_spec,
                     spec_tag)
from .fit import DFit, FitStalledWarning, fit_D
from .montecarlo import Ensemble, run_ensemble
from .bias_lookup import FrameStats, BiasLookup, frame_stats
from .weights import (SCHEMES, CalibrationRangeWarning, UnusableCNRWarning,
                      calibration_D_se, corrected_sigma2, corrected_variance,
                      msd_and_weights)
from .validate import (FrameDiagnostic, SchemeResult, calibrate,
                       calibrate_d_free, calibrate_fisher, evaluate,
                       per_frame_diagnostic, sweep_stats)
from .calibration import (CalibrationCells, CalibrationGrid, calibrate_cells,
                          calibrate_cnr_sigma2)
from .fisher import LeadingOrderTerms, leading_order_terms
from .cnr import OppositeContrastWarning, SeriesCNR, per_frame_cnr, series_cnr

__version__ = "0.9.1"

__all__ = [
    "Experiment", "AnomalousExperiment", "MultiExpExperiment",
    "cnr_per_frame", "noisy_series", "WhiteNoise", "ShotNoise",
    "GaussianModel", "VoigtModel", "GeneralizedGaussianModel", "MomentModel",
    "UnboundedGaussianModel", "ConstantBaselineModel", "MODELS",
    "model_from_spec", "spec_tag",
    "Ensemble", "run_ensemble", "fit_D", "DFit", "per_frame_cnr",
    "series_cnr", "SeriesCNR",
    "FrameStats", "BiasLookup", "frame_stats",
    "SCHEMES", "msd_and_weights", "corrected_sigma2",
    "corrected_variance", "calibration_D_se",
    "CalibrationRangeWarning", "FitStalledWarning", "OppositeContrastWarning",
    "UnusableCNRWarning",
    "SchemeResult", "calibrate", "calibrate_d_free", "calibrate_fisher",
    "evaluate", "sweep_stats",
    "FrameDiagnostic", "per_frame_diagnostic",
    "CalibrationGrid", "calibrate_cnr_sigma2",
    "CalibrationCells", "calibrate_cells",
    "LeadingOrderTerms", "leading_order_terms",
]
