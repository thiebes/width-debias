"""Checks on the repository's tracked text that do not depend on any results table.

Two kinds: no tracked text file names a location on a group drive, and the few
numbers the documentation states that the package itself determines (a keyword
default, arithmetic on it, a Fisher-information ratio) still match the code.
"""
from __future__ import annotations

import inspect
import math
import re
import subprocess
from pathlib import Path

import pytest

from width_debias import (ConstantBaselineModel, Experiment, GaussianModel,
                          GeneralizedGaussianModel, VoigtModel, calibrate_d_free)
from width_debias.fisher import var_of_fitted_sigma2

ROOT = Path(__file__).resolve().parents[1]
# The README's recommended calibration runs, as a multiple of the number of
# measurements averaged ("at 4N").
FACTOR = 4
# A drive letter, a colon and a slash or backslash, not preceded by a letter, so
# URLs ("http" + "://") do not match. Drive C is the local disk.
DRIVE_PATH = re.compile(r"(?<![A-Za-z])[A-BD-Z]:[\\/](?=[A-Za-z0-9_ ~.-])")


def _flat(text: str) -> str:
    """Whitespace runs collapsed, so line breaks and indentation do not matter."""
    return " ".join(text.split())


def _document(path: str) -> str:
    return _flat((ROOT / path).read_text(encoding="utf-8"))


def _default_runs() -> int:
    return inspect.signature(calibrate_d_free).parameters["n_runs"].default


def test_no_tracked_text_file_names_a_drive_path():
    try:
        listing = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True,
                                 check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("needs a git checkout to list the tracked files")
    hits = []
    for name in filter(None, listing.decode("utf-8").split("\0")):
        try:
            text = (ROOT / name).read_text(encoding="utf-8")
        except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
            continue        # binary, or removed from the work tree
        hits += [f"{name}:{number}: {line.strip()}"
                 for number, line in enumerate(text.splitlines(), 1)
                 if DRIVE_PATH.search(line)]
    assert not hits, "drive paths in tracked files:\n" + "\n".join(hits)


def test_readme_states_the_default_calibration_runs():
    assert f"({_default_runs()} by default)" in _document("README.md")


def test_readme_states_how_many_measurements_the_default_runs_serve():
    """At FACTOR times N calibration runs, the default runs serve means of up to
    the default number of runs divided by FACTOR."""
    phrase = (f"default suits means of up to about {_default_runs() // FACTOR} "
              "measurements")
    assert phrase in _document("README.md")


def test_readme_states_the_combined_se_at_the_recommended_runs():
    """With n_runs = FACTOR N the calibration variance is 1/FACTOR of the
    statistical one, so the combined SE of the mean is sqrt(1 + 1/FACTOR) times
    the statistical."""
    phrase = (f"at {FACTOR}N the combined SE of the mean is at most about "
              f"{math.sqrt(1 + 1 / FACTOR):.2f} times its statistical error")
    assert phrase in _document("README.md")


def test_constant_baseline_docstring_states_the_fisher_variance_ratio():
    """Leading-order Var(sigma_hat^2) with a free constant over that without, at
    sigma^2 = sigma_0^2 on the default grid, over the four validation shapes."""
    x = Experiment().x
    bases = (GaussianModel(), VoigtModel(), GeneralizedGaussianModel(shape=1.5),
             GeneralizedGaussianModel(shape=4.0))
    ratios = [var_of_fitted_sigma2(ConstantBaselineModel(base), x, 1.0, 1e-4)
              / var_of_fitted_sigma2(base, x, 1.0, 1e-4) for base in bases]
    phrase = f"variance by {min(ratios):.2f} to {max(ratios):.2f}, by shape"
    assert phrase in _document("src/width_debias/models.py")
