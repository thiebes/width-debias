"""Numbers quoted in the documentation match the committed tables they come from.

The validation numbers are restated by hand in the README, docs/DERIVATION.md,
docs/REPO_MAP.md, set READMEs, captions and library docstrings, and a rerun
that changes a table leaves the copies behind. Each claim below recomputes a
quoted value from the committed ``.txt`` table that produced it and checks the
copies it lists. Only listed copies are checked: a copy that no claim lists is
not found. When a rerun changes a table, a claim fails until each listed copy,
and its snippet here, are updated; when a copy is reworded, its snippet fails
until it is updated. ``RETIRED`` lists superseded values that must not
reappear in a tracked document other than the changelog.

A copy matches when its snippet occurs in the document, not inside a longer
number ("4 of 140" does not match "14 of 140"), and the claim's numbers appear
in the snippet in order and side by side. Before matching, both texts collapse
whitespace runs (so line breaks and docstring indentation do not matter), read
"±" as "+/-" and the Unicode minus as a hyphen. Numbers are compared as
printed, with a leading plus sign dropped, so "+0.004 ± 0.008" and
"0.004 +/- 0.008" both carry ("0.004", "0.008").
"""
from __future__ import annotations

import ast
import re
import subprocess
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_HALF_UP, Decimal
from functools import cache
from pathlib import Path
from typing import Callable

import pytest

ROOT = Path(__file__).resolve().parents[1]
# The source distribution carries the package and its tests, but not the
# repository's tables and documents that this module checks; skip it there.
if not (ROOT / "experiments").is_dir():
    pytest.skip("needs a full checkout of the repository (experiments/ is absent)",
                allow_module_level=True)
DFREE = "experiments/dfree-calibration"
FLOOR = "experiments/correction-floor"
ESTIMATOR = "experiments/estimator-comparison"
COVERAGE = "experiments/coverage-interval"
HALIDE = "experiments/halide-mixing-highn"
DFREE_SHAPES = ("gaussian", "voigt", "genGauss_p1.5", "genGauss_p4")
POC_SHAPES = ("gaussian", "voigt", "generalized_gaussian_p1.5", "generalized_gaussian_p4")
# The D-free tables with a peak that also falls as the summed profile spreads,
# calibrated with 5000 runs; their names carry the script's spec tags.
DFREE_FALLING = "_spread1_cal5000"
DFREE_FALLING_SHAPES = POC_SHAPES
ANALYTICAL_SHAPES = ("gaussian", "voigt", "generalized_gaussian_p1.5",
                     "generalized_gaussian_p4")
EFFICIENCY_SPECS = ("gaussian", "voigt", "generalized_gaussian:1.5", "generalized_gaussian:4")
HISTORY_DOCUMENTS = frozenset({"CHANGELOG.md"})

# A number not glued to a preceding word or digit: in "0.6-1.0" the hyphen is a
# range dash, not a sign, and "sigma_0" carries no number.
NUMBER = re.compile(r"(?<![\w.])[-+−]?\d+(?:\.\d+)?")
NOT_AFTER_NUMBER = r"(?<![\w.])"
NOT_BEFORE_NUMBER = r"(?!\.?\d)"


@dataclass(frozen=True)
class Claim:
    """One quoted value and its copies.

    ``compute`` returns the value as the copies print it: strings, in the order
    the copies give them, with no plus sign. Table values are read as Decimal
    so they keep the table's digits until a reader rounds them.
    """

    name: str
    compute: Callable[[], tuple[str, ...]]
    path_to_snippets: dict[str, tuple[str, ...]]


# --------------------------------------------------------------------------
# Reading documents and tables
# --------------------------------------------------------------------------
@cache
def _read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8").replace("\r\n", "\n")


def _flat(text: str) -> str:
    """Whitespace runs collapsed, "±" read as "+/-", the Unicode minus as a hyphen."""
    return " ".join(text.replace("±", "+/-").replace("−", "-").split())


def _contains(document: str, snippet: str) -> bool:
    """Whether the snippet occurs in the document, not inside a longer number."""
    flat = _flat(snippet)
    pattern = re.escape(flat)
    if re.match(r"[-+.\d]", flat):
        pattern = NOT_AFTER_NUMBER + pattern
    if flat[-1].isdigit():
        pattern += NOT_BEFORE_NUMBER
    return re.search(pattern, _flat(document)) is not None


def _numbers(text: str) -> tuple[str, ...]:
    return tuple(m.replace("−", "-").lstrip("+") for m in NUMBER.findall(text))


def _rounded(value: Decimal, places: int) -> str:
    return str(value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def _bound(value: Decimal, places: int) -> str:
    """The smallest number at ``places`` decimals not below ``value``, as a
    "within X" statement quotes it."""
    return str(value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_CEILING))


def _section(text: str, start: str, next_start: str, source: str) -> str:
    """From the line beginning ``start`` to the next line beginning ``next_start``."""
    begin = text.find(start)
    if begin < 0:
        raise AssertionError(f"{source}: no section starting {start!r}")
    end = text.find("\n" + next_start, begin + len(start))
    return text[begin:] if end < 0 else text[begin:end]


def _search(pattern: str, text: str, source: str) -> re.Match:
    match = re.search(pattern, text, flags=re.M)
    if match is None:
        raise AssertionError(f"{source}: pattern {pattern!r} not found")
    return match


def _first(pattern: str, text: str, source: str) -> Decimal:
    return Decimal(_search(pattern, text, source).group(1))


# --------------------------------------------------------------------------
# Table readers, one per kind of claim
# --------------------------------------------------------------------------
def _dfree_arm(shape: str, window: str, arm: str, variant: str = "") -> tuple[str, str]:
    """One arm's section of a D-free validation table, and the table's path.

    ``variant`` is the tag between the window and the shape: empty for the
    decay-only tables, ``DFREE_FALLING`` for the falling-peak ones.
    """
    stem = "validate_d_zero" if window == "standard" else "validate_d_zero_short"
    path = f"{DFREE}/{stem}{variant}_{shape}.txt"
    return _section(_read(path), f"--- {arm}\n", "--- ", path), path


def _dfree_matrix(arm: str, title: str, source: str) -> dict[tuple[str, str], Decimal]:
    """Every cell of one matrix in a D-free arm, keyed by (D_true, CNR0 column): a
    title line, a header of CNR0 columns, then one row per D. A next_start of
    "\\n" ends the section at the blank line after the last row."""
    lines = _section(arm, title, "\n", source).splitlines()
    columns = lines[1].split()[1:]
    cells = {}
    for line in lines[2:]:
        d_true, *values = line.split()
        assert len(values) == len(columns), f"{source}: row {line!r} under {title!r} is short"
        assert all((d_true, column) not in cells for column in columns), (
            f"{source}: D_true {d_true} repeats under {title!r}")
        cells.update({(d_true, column): Decimal(value) for column, value in zip(columns, values)})
    return cells


def _dfree_shapes(variant: str) -> tuple[str, ...]:
    return DFREE_FALLING_SHAPES if variant else DFREE_SHAPES


def _cells_beyond_by_shape(window: str, arm: str, variant: str = "") -> list[tuple[str, str]]:
    """Each shape's cells beyond two combined SE, as (N, M) of "N of M"."""
    return [_search(r"cells beyond 2 combined SE: (\d+) of (\d+)",
                    *_dfree_arm(shape, window, arm, variant)).groups()
            for shape in _dfree_shapes(variant)]


def _cells_beyond(window: str, arm: str, variant: str = "") -> tuple[str, ...]:
    """Cells beyond two combined SE, summed over the four shapes, as N and M of "N of M"."""
    counts = _cells_beyond_by_shape(window, arm, variant)
    return str(sum(int(n) for n, _ in counts)), str(sum(int(m) for _, m in counts))


def _falling_row(arm: str) -> tuple[str, ...]:
    """One arm's row of the falling-peak table in the set README: per window, the
    four shapes' counts, then "N of M" summed over them."""
    row = []
    for window in ("standard", "short"):
        row += [n for n, _ in _cells_beyond_by_shape(window, arm, DFREE_FALLING)]
        row += _cells_beyond(window, arm, DFREE_FALLING)
    return tuple(row)


def _dfree_pooled_bound(windows: tuple[str, ...] = ("standard",),
                        variant: str = "") -> tuple[str, ...]:
    """Largest |pooled z| of the corrected arm (CNR >= 1) over the four shapes."""
    z = max(abs(_first(r"all cells: .*; ([-+]?[\d.]+) combined SE",
                       *_dfree_arm(shape, window, "corrected, CNR >= 1", variant)))
            for window in windows for shape in _dfree_shapes(variant))
    return (_bound(z, 1),)


def _dfree_per_d_bound(windows: tuple[str, ...], variant: str) -> tuple[str, ...]:
    """Largest |pooled z| per D of the corrected arm (CNR >= 1) over the four shapes."""
    z_values = []
    for window in windows:
        for shape in _dfree_shapes(variant):
            section, path = _dfree_arm(shape, window, "corrected, CNR >= 1", variant)
            found = re.findall(r"^  D [\d.]+: .*; ([-+]?[\d.]+) combined SE$", section, re.M)
            assert found, f"{path}: no pooled line per D under 'corrected, CNR >= 1'"
            z_values += [abs(Decimal(z)) for z in found]
    return (_bound(max(z_values), 1),)


def _dense_pooled_bound() -> tuple[str, ...]:
    """Largest |pooled z| of ``subtract`` over all test points of the four shapes.

    Each shape's pooled line is read inside that shape's ``subtract`` block, so
    a renamed or missing line fails here instead of reading the MAS block.
    """
    path = f"{DFREE}/dense_calibration_and_test_four_shapes.txt"
    shape_blocks = re.split(r"^=== ", _read(path), flags=re.M)[1:]
    assert len(shape_blocks) == 4, f"{path}: expected 4 shape blocks, found {len(shape_blocks)}"
    z = max(abs(_first(r"all points .*; ([-+]?[\d.]+) SE",
                       _section(block, "  subtract: pooled", "  mas: pooled", path), path))
            for block in shape_blocks)
    return (_bound(z, 1),)


def _matrix_values(block: str, title: str, min_column: Decimal, source: str) -> list[Decimal]:
    """Values in the columns at or above ``min_column`` of the matrix titled
    ``title``; cells print as "value+SE", and every row has one per column."""
    lines = _section(block, title, "[", source).splitlines()[1:]
    columns = [Decimal(c) for c in lines[0].split()]
    values = []
    for line in lines[1:]:
        if not line.strip() or line.startswith("==="):
            break
        cells = line.split()[1:]
        assert len(cells) == len(columns), f"{source}: row {line!r} under {title!r} is short"
        values += [Decimal(cell.split("+")[0]) for column, cell in zip(columns, cells)
                   if column >= min_column]
    return values


def _crlb_efficiency() -> tuple[str, ...]:
    """Range of the corrected D's spread over sqrt(CRLB) from CNR_0 21, four shapes."""
    path = "experiments/crlb-precision/efficiency_check.txt"
    values = [v for spec in EFFICIENCY_SPECS
              for v in _matrix_values(_section(_read(path), f"=== {spec}:", "=== ", path),
                                      "[all frames] library SD", Decimal(21), path)]
    return _rounded(min(values), 2), _rounded(max(values), 2)


def _per_profile_floors() -> tuple[str, ...]:
    """Per-profile floor at the 0.036 sigma_0^2 tolerance: Gaussian, Voigt, p = 1.5, p = 4."""
    floors = []
    for shape in DFREE_SHAPES:
        path = f"{FLOOR}/per_profile_floor_{shape}.txt"
        floors.append(_rounded(_first(r"tolerance\s+0\.0360 .*CNR ~ ([\d.]+)", _read(path), path),
                               2))
    return tuple(floors)


def _floor_range() -> tuple[str, ...]:
    floors = [Decimal(floor) for floor in _per_profile_floors()]
    return str(min(floors)), str(max(floors))


def _analytical(shape: str) -> tuple[str, ...]:
    """Fisher A, the Fisher / Monte Carlo ratio, and the departure CNR of one shape."""
    path = f"{FLOOR}/analytical_floor.txt"
    block = _section(_read(path), f"=== {shape} ===", "=== ", path)
    return (str(_first(r"A from the Fisher information \(leading_order_terms\): ([\d.]+)",
                       block, path)),
            str(_first(r"ratio Fisher / MC ([\d.]+)", block, path)),
            str(_first(r"differs from 1 by > [\d.]+ SE at CNR ~ ([\d.]+)", block, path)))


def _fisher_ratio_range() -> tuple[str, ...]:
    ratios = [Decimal(_analytical(shape)[1]) for shape in ANALYTICAL_SHAPES]
    return str(min(ratios)), str(max(ratios))


def _fisher_check_ratios() -> tuple[str, ...]:
    """Fisher A over Monte Carlo A per shape (Gaussian, Voigt, p = 1.5, p = 4)."""
    path = "experiments/fisher-calibration/fisher_check.txt"
    return tuple(_search(rf"^\s+{re.escape(spec)}\s+[\d.]+\s+[\d.]+\s+([\d.]+)$",
                         _read(path), path).group(1) for spec in EFFICIENCY_SPECS)


def _fisher_check_range() -> tuple[str, ...]:
    ratios = [Decimal(r) for r in _fisher_check_ratios()]
    return str(min(ratios)), str(max(ratios))


def _subdiffusive_rows() -> list[tuple[str, ...]]:
    """Pooled signed-exponent rows: alpha, then value, SE, z and cell count for
    the naive (1-4), naive + cut (5-8) and corrected (9-12) arms."""
    path = "experiments/subdiffusive-alpha/subdiffusive_alpha.txt"
    text = _section(_read(path), "Signed exponent error", "Mean |exponent", path)
    rows = [(alpha, *_numbers(rest))
            for alpha, rest in re.findall(r"^\s+(\d\.\d\d)\s+\|(.*)$", text, flags=re.M)]
    assert rows and all(len(row) == 13 for row in rows), f"{path}: unexpected exponent rows"
    return rows


def _subdiffusive_row(alpha: str) -> tuple[str, ...]:
    return next(row for row in _subdiffusive_rows() if row[0] == alpha)


def _subdiffusive_corrected() -> tuple[str, ...]:
    return tuple(n for row in _subdiffusive_rows() for n in row[9:11])


def _subdiffusive_naive_range() -> tuple[str, ...]:
    values = [Decimal(row[1]) for row in _subdiffusive_rows()]
    zs = [Decimal(row[3]) for row in _subdiffusive_rows()]
    return str(min(values)), str(max(values)), str(min(zs)), str(max(zs))


def _subdiffusive_corrected_z_bound(alphas: tuple[str, ...]) -> tuple[str, ...]:
    """Largest |z| of the corrected exponent error over the given alphas."""
    return (_bound(max(abs(Decimal(_subdiffusive_row(a)[11])) for a in alphas), 1),)


def _subdiffusive_readme_row(alpha: str) -> tuple[str, ...]:
    """One alpha's naive and corrected value, SE, z and cell count, as the set
    README's table prints them (alpha to one decimal)."""
    row = _subdiffusive_row(alpha)
    return (_rounded(Decimal(alpha), 1), *row[1:5], *row[9:13])


def _multiexp_range() -> tuple[str, ...]:
    path = "experiments/multiexp-decay/multiexp_decay.txt"
    text = _section(_read(path), "(2) Corrected", "(3)", path)
    values = [Decimal(v) for line in re.findall(r"^\s+\d+ \|(.*)$", text, flags=re.M)
              for v in _numbers(line)]
    return _rounded(min(values), 2), _rounded(max(values), 2)


def _joint_weights(column: int) -> tuple[str, ...]:
    """Range of corrected D/D_true with own-width (0) or width-averaged (1) weights."""
    path = f"{DFREE}/joint_weights_check.txt"
    rows = re.findall(r"^\s+[\d.]+\s+\d+\s+([\d.]+) \+/-\s+[\d.]+\s+([\d.]+) \+/-",
                      _read(path), flags=re.M)
    assert rows, f"{path}: no weight rows"
    values = [Decimal(row[column]) for row in rows]
    return _rounded(min(values), 2), _rounded(max(values), 2)


def _calibration_se_ratio() -> tuple[str, ...]:
    """Observed over predicted calibration variance of the cell mean, 16 draws,
    frame 0 weighted (the "current" row's mean)."""
    path = f"{DFREE}/slope_fit_check.txt"
    return (_numbers(_search(r"^\s+current\s+(.*)$", _read(path), path).group(1))[-1],)


def _calibration_weight_terms() -> list[Decimal]:
    """The weight term's share of the predicted variance per CNR_0, mean over D."""
    path = f"{DFREE}/calibration_se_check.txt"
    text = _section(_read(path), " Mean over D, per CNR_0", " Three-draw", path)
    return [Decimal(v) for v in _numbers(_search(r"^\s+weights\s+(.*)$", text, path).group(1))]


def _weight_term_from_cnr0_5() -> tuple[str, ...]:
    """Largest weight term from CNR_0 5 up (the columns are CNR_0 2, 3, 5, ...)."""
    return (str(max(_calibration_weight_terms()[2:])),)


def _weight_term_at_cnr0_3() -> tuple[str, ...]:
    return (str(_calibration_weight_terms()[1]),)


def _pooled_calibration_se_over_spread(shape: str, window: str,
                                       pick_d: Callable[..., str] | None = None,
                                       variant: str = "") -> Decimal:
    """Calibration SE x sqrt(calibration runs per CNR_0 point) / single-measurement
    spread of D/D_ref, each summed over the cells of the corrected arm (CNR >= 1),
    or over the row at the D that ``pick_d`` (min or max) picks. Summed, the large
    cells, which the table prints with the most digits, set the ratio. Cells the
    table prints as nan (no fit) are left out, as the table's own counts leave
    them out. ``variant`` picks the table as in ``_dfree_arm``."""
    arm, path = _dfree_arm(shape, window, "corrected, CNR >= 1", variant)
    runs = _first(r"calibrate_d_free, CNR0 [\d., ]+?, (\d+) runs", _read(path), path)
    calibration_se = _dfree_matrix(arm, "calibration SE (propagated", path)
    spread = _dfree_matrix(arm, "spread of D/D_ref over", path)
    assert calibration_se.keys() == spread.keys(), (
        f"{path}: the calibration SE and spread matrices have different cells")
    cells = list(calibration_se)
    if pick_d is not None:
        d_true = pick_d({cell[0] for cell in cells}, key=Decimal)
        cells = [cell for cell in cells if cell[0] == d_true]
    cells = [cell for cell in cells
             if calibration_se[cell].is_finite() and spread[cell].is_finite()]
    assert cells, f"{path}: no cell with a finite calibration SE and spread"
    return (runs.sqrt() * sum(calibration_se[cell] for cell in cells)
            / sum(spread[cell] for cell in cells))


def _calibration_se_over_spread() -> tuple[str, ...]:
    """The lowest and highest pooled ratio over the shapes and windows."""
    ratios = [_pooled_calibration_se_over_spread(shape, window)
              for window in ("standard", "short") for shape in DFREE_SHAPES]
    return _rounded(min(ratios), 2), _rounded(max(ratios), 2)


def _calibration_se_over_spread_by_d() -> tuple[str, ...]:
    """The pooled ratio over the row at the smallest and at the largest D: its range
    over the shapes in the standard window, then in the short window, first at the
    smallest D and then at the largest."""
    ranges = []
    for pick_d in (min, max):
        for window in ("standard", "short"):
            ratios = [_pooled_calibration_se_over_spread(shape, window, pick_d)
                      for shape in DFREE_SHAPES]
            ranges += [_rounded(min(ratios), 2), _rounded(max(ratios), 2)]
    return tuple(ranges)


def _falling_calibration_se_over_spread_ratios(window: str) -> list[Decimal]:
    return [_pooled_calibration_se_over_spread(shape, window, variant=DFREE_FALLING)
            for shape in DFREE_FALLING_SHAPES]


def _falling_calibration_se_over_spread() -> tuple[str, ...]:
    """The pooled ratio under the falling peak: its range over the shapes in the
    standard window, then in the short window."""
    ranges = []
    for window in ("standard", "short"):
        ratios = _falling_calibration_se_over_spread_ratios(window)
        ranges += [_rounded(min(ratios), 2), _rounded(max(ratios), 2)]
    return tuple(ranges)


def _falling_calibration_se_over_spread_overall() -> tuple[str, ...]:
    """The pooled ratio under the falling peak: its range over both windows."""
    ratios = [ratio for window in ("standard", "short")
              for ratio in _falling_calibration_se_over_spread_ratios(window)]
    return _rounded(min(ratios), 2), _rounded(max(ratios), 2)


def _calibrate_d_free_default(parameter: str) -> int:
    """A keyword default of ``calibrate_d_free``, read from its source."""
    path = "src/width_debias/validate.py"
    function = next(node for node in ast.walk(ast.parse(_read(path)))
                    if isinstance(node, ast.FunctionDef) and node.name == "calibrate_d_free")
    for argument, default in zip(function.args.kwonlyargs, function.args.kw_defaults):
        if argument.arg == parameter:
            return ast.literal_eval(default)
    raise AssertionError(f"{path}: calibrate_d_free has no keyword {parameter!r}")


def _default_calibration_runs() -> tuple[str, ...]:
    return (str(_calibrate_d_free_default("n_runs")),)


def _measurements_for_default_runs() -> tuple[str, ...]:
    """The most measurements a mean can average with the default runs at four times
    their number."""
    return (str(_calibrate_d_free_default("n_runs") // 4),)


def _unbounded_d_row(cnr0: int) -> list[Decimal]:
    """<D_est>/D_true at one CNR_0: bounded OLS, subtract, unbounded OLS, moment."""
    path = f"{ESTIMATOR}/unbounded_fit_comparison.txt"
    text = _section(_read(path), "  <D_est>/D_true", "  SD(D_est", path)
    return [Decimal(v) for v in _numbers(_search(rf"^\s+{cnr0}\s+(.*)$", text, path).group(1))]


def _unbounded_subtract_range() -> tuple[str, ...]:
    values = [_unbounded_d_row(cnr0)[1] for cnr0 in (21, 34, 55, 90)]
    return str(min(values)), str(max(values))


def _unbounded_identical_means() -> tuple[str, ...]:
    """Bounded mean fitted sigma^2 where the two fits coincide, at CNR 1.52, 2.00, 2.62."""
    path = f"{ESTIMATOR}/unbounded_fit_comparison.txt"
    return tuple(_rounded(_first(rf"^\s+{re.escape(cnr)}\s+([\d.]+)", _read(path), path), 3)
                 for cnr in ("1.52", "2.00", "2.62"))


def _unbounded_row_at_cnr_0_52() -> list[Decimal]:
    """Mean and SD of the fitted sigma^2 at per-frame CNR 0.52: bounded, then unbounded."""
    path = f"{ESTIMATOR}/unbounded_fit_comparison.txt"
    bnd_mean, bnd_sd, unb_mean, unb_sd = (Decimal(v) for v in _numbers(
        _search(r"^\s+0\.52\s+(.*)$", _read(path), path).group(1))[:4])
    return [bnd_mean, bnd_sd, unb_mean, unb_sd]


def _slope_fit_coverage(d_values: tuple[str, ...]) -> tuple[str, ...]:
    """Smallest and largest [current] fit_D interval coverage at the given D rows,
    over the four shapes of slope_fit_check.txt."""
    path = f"{DFREE}/slope_fit_check.txt"
    lines = _read(path).splitlines()
    starts = [i for i, line in enumerate(lines)
              if line.startswith("[current] fit_D") and "coverage" in line]
    assert len(starts) == 4, f"{path}: {len(starts)} [current] coverage blocks, not 4"
    values = []
    for i in starts:
        for row in lines[i + 2:i + 5]:
            d_true, *cells = row.split()
            if d_true in d_values:
                values += [Decimal(cell) for cell in cells]
    assert values, f"{path}: no [current] coverage rows at D {d_values}"
    return str(min(values)), str(max(values))


def _poc_gaussian_cnr0_5() -> tuple[str, ...]:
    """The Gaussian ``subtract`` mean and combined SE at CNR_0 5."""
    path = "experiments/poc-bias-correction/poc_demo_gaussian.txt"
    text = _section(_read(path), "  <D_est> / D_true", "  mean |bias-1|", path)
    _ols, _inverse_variance, subtract, se = _numbers(_search(r"^\s+5\s+(.*)$", text, path)
                                                     .group(1))
    return _rounded(Decimal(subtract), 2), _rounded(Decimal(se), 2)


def _poc_inverse_variance_cells() -> tuple[str, ...]:
    """Inverse-variance cells beyond 2 SE per shape, then the cells per shape."""
    counts = []
    for shape in POC_SHAPES:
        path = f"experiments/poc-bias-correction/poc_demo_{shape}.txt"
        counts.append(_search(r"inverse-variance cells beyond 2 evaluation SE: (\d+) of (\d+)",
                              _read(path), path).groups())
    assert len({total for _, total in counts}) == 1
    return (*(n for n, _ in counts), counts[0][1])


def _closed_form_chi2_range() -> tuple[str, ...]:
    """chi^2/dof against the exact Fisher value for s >= 10, over the four sigma_0."""
    path = "experiments/closed-form-scaling/linearity_test.txt"
    values = [Decimal(v) for v in re.findall(r"s >= 10: \d+ cells, chi\^2/dof against exact "
                                             r"Fisher ([\d.]+)", _read(path))]
    assert len(values) == 4, f"{path}: expected 4 s >= 10 lines, found {len(values)}"
    return str(min(values)), str(max(values))


def _crlb_oracle() -> tuple[str, ...]:
    """Range of the oracle arm's spread over sqrt(CRLB) from CNR_0 34, four shapes,
    all frames and frames with CNR >= 1: MSD-point weights with exact variances."""
    path = "experiments/crlb-precision/efficiency_check.txt"
    values = [v for spec in EFFICIENCY_SPECS
              for title in ("[all frames] oracle-weight SD",
                            "[frames with CNR >= 1] oracle-weight SD")
              for v in _matrix_values(_section(_read(path), f"=== {spec}:", "=== ", path),
                                      title, Decimal(34), path)]
    return _rounded(min(values), 2), _rounded(max(values), 2)


def _plain(value: Decimal) -> str:
    """A table value as prose prints it: "1.0" as "1", "1.5" as "1.5"."""
    return str(int(value)) if value == value.to_integral_value() else str(value.normalize())


def _boundary_grid() -> tuple[str, ...]:
    """Lowest and highest per-frame CNR of the boundary diagnostic, from both tables."""
    ends = set()
    for shape in ("genGauss_p1.5", "genGauss_p4"):
        path = f"experiments/boundary-diagnostic/diagnose_boundary_{shape}.txt"
        cnr = [Decimal(c) for c in re.findall(r"^\s+([\d.]+)\s+[\d.]+\s+[\d.]+\s+-?[\d.]+"
                                              r"\s+[\d.]+\s+\d+%", _read(path), re.M)]
        assert cnr, f"{path}: no CNR rows"
        ends.add((min(cnr), max(cnr)))
    assert len(ends) == 1, f"the boundary tables cover different grids: {ends}"
    low, high = ends.pop()
    return _plain(low), _plain(high)


def _nc_poster() -> tuple[Decimal, list[tuple[str, Decimal]]]:
    """The de-noised poster run: its nominal exponent and (CNR_0, corrected) rows."""
    path = "experiments/nc-solid/nc_solid_poster_figure.txt"
    text = _read(path)
    rows = re.findall(r"^\s+(\d+) \| [\d.]+ \+/- [\d.]+ \| ([\d.]+) \+/- [\d.]+ \|", text,
                      re.M)
    assert rows, f"{path}: no CNR_0 rows"
    return (_first(r"true alpha=([\d.]+)", text, path),
            [(cnr0, Decimal(corrected)) for cnr0, corrected in rows])


def _nc_poster_bound() -> tuple[str, ...]:
    """Largest |corrected - nominal| exponent over the de-noised poster run."""
    nominal, rows = _nc_poster()
    return (_bound(max(abs(corrected - nominal) for _, corrected in rows), 3),)


def _nc_poster_reference_range() -> tuple[str, ...]:
    """The nominal exponent, then the lowest and highest CNR_0 of the poster run."""
    nominal, rows = _nc_poster()
    return str(nominal), rows[0][0], rows[-1][0]


def _nc_raw_rows() -> dict[tuple[str, str], tuple[Decimal, ...]]:
    """Raw-map validation, keyed by (map, CNR_0): naive alpha, its SE, corrected
    alpha, its SE."""
    path = "experiments/nc-solid/nc_solid_validation.txt"
    rows = {}
    for block in re.split(r"^=== ", _read(path), flags=re.M)[1:]:
        name = block.split()[0]
        for cnr0, *values in re.findall(
                r"^\s+(\d+) \|\s+[\d.]+ \|\s*\d+/\d+ \| \S+ \| ([\d.]+) \(([\d.]+)\) / "
                r"([\d.]+) \(([\d.]+)\) \|", block, re.M):
            rows[name, cnr0] = tuple(Decimal(v) for v in values)
    assert {name for name, _ in rows} == {"small", "medium", "large"}, (
        f"{path}: expected the small, medium, and large maps")
    return rows


def _nc_raw_shift() -> tuple[str, ...]:
    """Largest |naive - corrected| exponent where neither sits at the fit bound of 2."""
    shifts = [abs(naive - corrected) for naive, _, corrected, _ in _nc_raw_rows().values()
              if naive < 2 and corrected < 2]
    return (_bound(max(shifts), 3),)


def _nc_raw_naive_cnr0_3() -> tuple[str, ...]:
    """Naive exponent and SE at CNR_0 3 on the medium and large maps."""
    rows = _nc_raw_rows()
    return tuple(str(v) for name in ("medium", "large") for v in rows[name, "3"][:2])


def _mn_noise_distances() -> list[tuple[Decimal, Decimal]]:
    """(raw, corrected) distance from the noiseless fit, in um^2, for every
    estimator and map where every frame has per-frame CNR >= 1.8."""
    path = "experiments/mn-trapping/marc_diffmap_validation.txt"
    rows = re.findall(r"^\s+\d+ \|\s+([\d.]+) \|\s+\d+/\d+ \|\s+([\d.e-]+) / +([\d.e-]+) \|",
                      _read(path), re.M)
    pairs = [(Decimal(raw), Decimal(cor)) for cnr, raw, cor in rows
             if Decimal(cnr) >= Decimal("1.8")]
    assert pairs, f"{path}: no cells with every frame at CNR >= 1.8"
    return pairs


def _mn_distance_range() -> tuple[str, ...]:
    values = [v for pair in _mn_noise_distances() for v in pair]
    return _rounded(min(values), 4), _rounded(max(values), 4)


def _mn_distance_bound() -> tuple[str, ...]:
    return (_bound(max(v for pair in _mn_noise_distances() for v in pair), 4),)


def _mn_correction_change() -> tuple[str, ...]:
    return (_bound(max(abs(raw - cor) for raw, cor in _mn_noise_distances()), 5),)


def _halide_keys() -> dict[tuple[str, int], dict[str, Decimal]]:
    """D/D_ref per key for each (x, CNR_0) block of the key-sensitivity table."""
    path = f"{HALIDE}/key_sensitivity.txt"
    blocks = {}
    for block in re.split(r"^--- ", _read(path), flags=re.M)[1:]:
        head = re.match(r"x = ([\d.]+), CNR0 = (\d+):", block)
        if head:
            rows = re.findall(r"^\s+(perframe|exact|smoothed|iterated)\s+[-+\d]+\s+[-+\d]+\s+\d+"
                              r"\s+([\d.]+)", block, flags=re.M)
            blocks[(head.group(1), int(head.group(2)))] = {k: Decimal(v) for k, v in rows}
    assert blocks, f"{path}: no key blocks"
    return blocks


def _halide_key_gap(key: str) -> tuple[str, ...]:
    """Largest |D(key) - D(exact)| from CNR_0 15 up, as a "within" bound."""
    gaps = [abs(d[key] - d["exact"]) for (_, cnr0), d in _halide_keys().items() if cnr0 >= 15]
    return (_bound(max(gaps), 3),)


def _halide_key_range(key: str, maps: tuple[str, ...]) -> tuple[str, ...]:
    """One key's D/D_ref at CNR_0 15 and 20 on the given maps (Br fractions)."""
    values = [d[key] for (x, cnr0), d in _halide_keys().items()
              if x in maps and cnr0 in (15, 20)]
    assert len(values) == 2 * len(maps), f"{HALIDE}/key_sensitivity.txt: missing {key} rows"
    return _rounded(min(values), 2), _rounded(max(values), 2)


HALIDE_VALIDATION_FIELDS = {
    "growth": r"grows ([\d.]+)-fold over them",
    "resid_naive_lo": r"floor to 3: naive ([-+\d]+) \(\d+\),",
    "resid_naive_lo_se": r"floor to 3: naive [-+\d]+ \((\d+)\),",
    "resid_cor_lo": r"floor to 3: naive [-+\d]+ \(\d+\), corrected ([-+\d]+) \(",
    "resid_cor_lo_se": r"floor to 3: naive [-+\d]+ \(\d+\), corrected [-+\d]+ \((\d+);",
    "resid_cor_lo_cal": (r"floor to 3: naive [-+\d]+ \(\d+\), corrected [-+\d]+ "
                         r"\(\d+; calibration (\d+)\)$"),
    "alpha_nf": r"^    alpha: noise-free fit ([\d.]+),",
    "alpha_cor": r"^    alpha: noise-free fit \S+, naive \S+, corrected ([\d.]+);",
    "strict": r"naive, CNR >= 3 \(\d+ frames\) ([\d.]+) ",
    "strict_se": r"naive, CNR >= 3 \(\d+ frames\) [\d.]+ \(([\d.]+)\)",
    "strict_frames": r"naive, CNR >= 3 \((\d+) frames\)",
    "cor_strict": r"corrected, CNR >= 3 ([\d.]+) \(",
    "cor_strict_se": r"corrected, CNR >= 3 [\d.]+ \(([\d.]+);",
    "cor_strict_cal": r"corrected, CNR >= 3 [\d.]+ \([\d.]+; calibration ([\d.]+)\)",
}
HALIDE_LOOKUP_CNR = ("1.3", "2", "3")


def _halide_validation_texts() -> dict[tuple[str, int], str]:
    """The text of each (Br fraction, CNR_0) cell of the 1-D lookup's validation
    table."""
    path = f"{HALIDE}/br_halide_highn_validation.txt"
    texts = {}
    for block in re.split(r"^Br x=", _read(path), flags=re.M)[1:]:
        x = block.split(":", 1)[0]
        for cell in re.split(r"^  CNR0 ", block, flags=re.M)[1:]:
            texts[(x, int(cell.split(":", 1)[0]))] = cell
    assert texts, f"{path}: no cells"
    return texts


def _halide_validation() -> dict[tuple[str, int], dict[str, Decimal]]:
    """The fields of each cell of the 1-D lookup's validation table; a field the
    table prints as n/a is absent."""
    cells = {}
    for key, cell in _halide_validation_texts().items():
        values = {}
        for field, pattern in HALIDE_VALIDATION_FIELDS.items():
            match = re.search(pattern, cell, flags=re.M)
            if match:
                values[field] = Decimal(match.group(1).lstrip("+"))
        cells[key] = values
    return cells


def _halide_validation_cells(field: str, cnr0s: tuple[int, ...],
                             expected: int | None = None) -> list[dict[str, Decimal]]:
    """The cells at the given CNR_0 that carry the field; by default all three maps."""
    cells = [cell for (_, cnr0), cell in _halide_validation().items()
             if cnr0 in cnr0s and field in cell]
    expected = 3 * len(cnr0s) if expected is None else expected
    assert len(cells) == expected, (
        f"{HALIDE}/br_halide_highn_validation.txt: {len(cells)} {field} cells at CNR_0 "
        f"{cnr0s}, expected {expected}")
    return cells


def _halide_validation_range(field: str, cnr0s: tuple[int, ...], places: int,
                             expected: int | None = None) -> tuple[str, ...]:
    """One field's range over the maps at the given CNR_0, rounded as quoted."""
    values = [cell[field] for cell in _halide_validation_cells(field, cnr0s, expected)]
    return _rounded(min(values), places), _rounded(max(values), places)


def _halide_resid_lo_seed_se() -> tuple[str, ...]:
    """Seed SE of the residual from the floor to per-frame CNR 3, CNR_0 15 and 20.
    The correction shifts each frame by a fixed amount, so both arms carry the
    same seed SE; the README quotes one range for both."""
    cells = _halide_validation_cells("resid_cor_lo_se", (15, 20))
    assert all(c["resid_naive_lo_se"] == c["resid_cor_lo_se"] for c in cells)
    return _halide_validation_range("resid_cor_lo_se", (15, 20), 0)


def _halide_lookup_ratio_range(cnrs: tuple[str, ...]) -> tuple[str, ...]:
    """The lookup's ratio to its leading term over the given per-frame CNR, rounded
    to whole numbers, smallest first."""
    ratios = [Decimal(r) for r in _halide_lookup(4, cnrs)]
    return _rounded(min(ratios), 0), _rounded(max(ratios), 0)


def _halide_corrected_strict_max_z() -> tuple[str, ...]:
    """Largest |D/D_nf - 1| over its combined SE (seeds and calibration), corrected
    arm on the frames at or above per-frame CNR 3, CNR_0 15 and 20, as a bound."""
    z = [abs(c["cor_strict"] - 1) / (c["cor_strict_se"] ** 2 + c["cor_strict_cal"] ** 2).sqrt()
         for c in _halide_validation_cells("cor_strict", (15, 20))]
    return (_bound(max(z), 0),)


def _halide_corrected_at_bound() -> tuple[str, ...]:
    """Cells at CNR_0 15 and 20 whose full-floor corrected arm the table prints as
    "at bound", and the number of cells. The README places them at the 0.2 bound,
    so each marked cell's printed exponent must lie within 0.01 of 0.2."""
    texts, cells = _halide_validation_texts(), _halide_validation()
    keys = [key for key in cells if key[1] in (15, 20)]
    assert len(keys) == 6, f"expected 6 cells at CNR_0 15 and 20, found {len(keys)}"
    marked = [key for key in keys if "; corrected at bound;" in texts[key]]
    assert all(abs(cells[key]["alpha_cor"] - Decimal("0.2")) <= Decimal("0.01")
               for key in marked), "a cell marked at bound is not at the 0.2 bound"
    return str(len(marked)), str(len(keys))


def _halide_naive_strict_beyond() -> tuple[str, ...]:
    """Cells of the naive arm at or above per-frame CNR 3 lying beyond 2 SE of the
    noise-free fit, CNR_0 15 and 20, and the number of cells."""
    cells = _halide_validation_cells("strict", (15, 20))
    beyond = sum(abs(c["strict"] - 1) > 2 * c["strict_se"] for c in cells)
    return str(beyond), str(len(cells))


def _halide_lookup(column: int, cnrs: tuple[str, ...] = HALIDE_LOOKUP_CNR) -> tuple[str, ...]:
    """The lookup at sigma_0 (column 1), its SE (2), its leading term (3) or their
    ratio (4), at the given per-frame CNR, from the validation table's header."""
    path = f"{HALIDE}/br_halide_highn_validation.txt"
    rows = {m.group(1): m.groups() for m in re.finditer(
        r"per-frame CNR ([\d.]+): lookup (\d+) nm\^2 \(SE (\d+)\), leading term "
        r"([\d.]+) nm\^2, ratio ([\d.]+)", _read(path))}
    assert set(cnrs) <= rows.keys(), f"{path}: missing lookup rows"
    return tuple(rows[cnr][column] for cnr in cnrs)


AXIS_CHECK = f"{HALIDE}/axis_check.txt"


def _axis_check_extremes() -> list[tuple[Decimal, ...]]:
    """Per Br fraction, the all-frame extremes of the axis check: |M_x/M_y - 1|
    (0), the walker-sampling scale (1), |(M_x+M_y)/V - 1| (2), |M_x/(V/2) - 1|
    (3) and |M_y/(V/2) - 1| (4)."""
    text = _read(AXIS_CHECK)
    first = re.findall(
        r"all \d+ frames: \|M_x/M_y - 1\| <= ([\d.]+) at [\d.]+ ns \(walker sampling alone "
        r"about ([\d.]+), a lower bound\); \|\(M_x\+M_y\)/V - 1\| <= ([\d.]+) at", text)
    second = re.findall(
        r"all \d+ frames: \|M_x/\(V/2\) - 1\| <= ([\d.]+) at [\d.]+ ns; "
        r"\|M_y/\(V/2\) - 1\| <= ([\d.]+) at", text)
    assert len(first) == len(second) == 3, (
        f"{AXIS_CHECK}: {len(first)} and {len(second)} summary lines, not 3 and 3")
    return [tuple(Decimal(v) for v in a + b) for a, b in zip(first, second)]


def _axis_check_largest(*columns: int) -> tuple[str, ...]:
    """The largest of the given extremes over the Br fractions, as the table prints it."""
    return (str(max(row[c] for row in _axis_check_extremes() for c in columns)),)


def _axis_check_band_d() -> list[tuple[Decimal, ...]]:
    """Per Br fraction, D / D_ref over the usable band: the noise-free fit of prof_x
    (0) and prof_y (1), and the binned moment of prof_x (2) and prof_y (3)."""
    rows = [tuple(Decimal(v) for v in m.groups()) for m in re.finditer(
        r"noise-free Gaussian fit prof_x ([\d.]+), prof_y ([\d.]+); binned moment "
        r"prof_x ([\d.]+), prof_y ([\d.]+);", _read(AXIS_CHECK))]
    assert len(rows) == 3, f"{AXIS_CHECK}: {len(rows)} usable-band lines, not 3"
    return rows



def _axis_check_centroid_drift() -> tuple[str, ...]:
    """At 3 ns, the larger centroid of each Br fraction over its walker-only SE,
    sqrt(M / N): the smallest and largest of the three, to the nearest whole number."""
    text = _read(AXIS_CHECK)
    walkers = [Decimal(n) for n in re.findall(r"^x = [\d.]+ \((\d+) walkers\)", text, re.M)]
    rows = [_numbers(line) for line in text.splitlines() if line.startswith("   3.00 ")]
    assert len(walkers) == len(rows) == 3, f"{AXIS_CHECK}: {len(walkers)} fractions, {len(rows)} rows at 3 ns"
    drifts = []
    for n, row in zip(walkers, rows):
        cen_x, cen_y, m_x, m_y = (Decimal(v) for v in row[1:5])
        drifts.append(max(abs(cen_x) / (m_x / n).sqrt(), abs(cen_y) / (m_y / n).sqrt()))
    return _rounded(min(drifts), 0), _rounded(max(drifts), 0)


def _axis_check_grid() -> dict[str, str]:
    """The bin width and the files' axis factor, as the table header prints them."""
    text = _read(AXIS_CHECK)
    widths = re.findall(r"bin width ([\d.]+) nm", text)
    factors = re.findall(r"larger by \((\d+)/(\d+)\)\^2 = (\d+\.\d+)", text)
    assert len(widths) == 1 and len(factors) == 1, (
        f"{AXIS_CHECK}: {len(widths)} bin widths and {len(factors)} axis factors, not one each")
    n_bins, n_minus_1, factor = factors[0]
    return {"width": widths[0], "n_bins": n_bins, "n_minus_1": n_minus_1, "factor": factor}

def _axis_check_frame0_range() -> tuple[str, ...]:
    """The smallest and largest frame-0 binned second moment, over both axes."""
    moments = [Decimal(v) for line in _read(AXIS_CHECK).splitlines()
               if line.startswith("   0.00 ") for v in _numbers(line)[3:5]]
    assert len(moments) == 6, f"{AXIS_CHECK}: {len(moments)} frame-0 moments, not 6"
    return str(min(moments)), str(max(moments))


def _coverage_rows() -> list[dict[str, Decimal]]:
    """The per-cell rows of coverage_check.txt."""
    rows = []
    for line in _read(f"{COVERAGE}/coverage_check.txt").splitlines():
        if re.match(r"^\s+\d+\.\d \|", line):
            (cnr0, min_cnr, _median_sub, median_iv, sd, narrow, _narrow_se, _skew,
             cover_cov, cover_boot, cover_iv, _cover_se) = (Decimal(v) for v in _numbers(line))
            rows.append(dict(cnr0=cnr0, min_cnr=min_cnr, median_iv=median_iv, sd=sd,
                             narrow=narrow, cover_cov=cover_cov, cover_boot=cover_boot,
                             cover_iv=cover_iv))
    assert len(rows) == 13, f"{COVERAGE}/coverage_check.txt: expected 13 cells, found {len(rows)}"
    return rows


def _coverage_range(key: str, rows: list[dict[str, Decimal]] | None = None) -> tuple[str, ...]:
    values = [row[key] for row in (rows if rows is not None else _coverage_rows())]
    return str(min(values)), str(max(values))


def _coverage_pooled(label: str) -> tuple[Decimal, ...]:
    """Numbers of one pooled line of coverage_check.txt, found by its label."""
    path = f"{COVERAGE}/coverage_check.txt"
    line = _search(rf"^.*{re.escape(label)}.*$", _read(path), path).group(0)
    return tuple(Decimal(v) for v in _numbers(line.split(label, 1)[1]))


def _coverage_cells_to_cnr0_21() -> list[dict[str, Decimal]]:
    """Cells the README quotes as "CNR_0 5 to 21" (initial CNR 21.2 and below)."""
    return [row for row in _coverage_rows() if round(row["cnr0"]) <= 21]


def _attribution() -> str:
    return _read(f"{COVERAGE}/narrowness_attribution.txt")


def _attribution_exponent() -> tuple[Decimal, ...]:
    """k, its robust SE and its equal-scatter SE."""
    match = _search(r"k = ([\d.]+) \+/- ([\d.]+) \(robust SE; ([\d.]+) assuming",
                    _attribution(), f"{COVERAGE}/narrowness_attribution.txt")
    return tuple(Decimal(v) for v in match.groups())


def _attribution_sigma3_range() -> tuple[str, ...]:
    values = [Decimal(v) for v in re.findall(r"sigma\^3 scaling of the lookup ([\d.]+)",
                                             _attribution())]
    return str(min(values)), str(max(values))


def _attribution_max_correlation() -> tuple[str, ...]:
    values = re.findall(r"largest \|correlation\| between frames\s+([\d.]+)", _attribution())
    return (str(max(Decimal(v) for v in values)),)


def _attribution_last_width() -> tuple[str, ...]:
    """sigma^2 at the last frame (t = 3 tau), in sigma_0^2."""
    return (_rounded(_first(r"^\s+3\.00\s+([\d.]+)", _attribution(),
                            f"{COVERAGE}/narrowness_attribution.txt"), 2),)


def _constant_fisher_ratio_range() -> tuple[str, ...]:
    """Leading-order Var(sigma_hat^2) with a free constant over that without,
    at sigma^2 = sigma_0^2 on the standard grid, over the four shapes. Computed
    from the library's Fisher information, so it needs no table."""
    from width_debias import (ConstantBaselineModel, Experiment, GaussianModel,
                              GeneralizedGaussianModel, VoigtModel)
    from width_debias.fisher import var_of_fitted_sigma2

    x = Experiment().x
    bases = (GaussianModel(), VoigtModel(), GeneralizedGaussianModel(shape=1.5),
             GeneralizedGaussianModel(shape=4.0))
    ratios = [Decimal(repr(var_of_fitted_sigma2(ConstantBaselineModel(base), x, 1.0, 1e-4)
                           / var_of_fitted_sigma2(base, x, 1.0, 1e-4))) for base in bases]
    return _rounded(min(ratios), 2), _rounded(max(ratios), 2)


# --------------------------------------------------------------------------
# The claims
# --------------------------------------------------------------------------
ANALYTICAL_ROWS = {
    "gaussian": "| Gaussian | 0.0564 | 0.986 | CNR ≈ 1.18 |",
    "voigt": "| Voigt | 0.0812 | 0.998 | CNR ≈ 0.85 |",
    "generalized_gaussian_p1.5": (
        "| generalized-Gaussian p = 1.5 | 0.1007 | 1.006 | CNR ≈ 1.18 |"),
    "generalized_gaussian_p4": "| generalized-Gaussian p = 4 | 0.0191 | 1.001 | CNR ≈ 1.18 |",
}
FISHER_A_PHRASES = {
    "gaussian": "0.0564 (Gaussian)",
    "voigt": "0.0812 (Voigt)",
    "generalized_gaussian_p1.5": "0.1007 (p = 1.5)",
    "generalized_gaussian_p4": "0.0191 (p = 4)",
}
SUBDIFFUSIVE_README_ROWS = {
    "0.60": "| 0.6 | +0.032 ± 0.009 | +3.8 | 4 | +0.004 ± 0.008 | +0.5 | 4 |",
    "0.80": "| 0.8 | +0.024 ± 0.011 | +2.2 | 4 | −0.011 ± 0.010 | −1.0 | 4 |",
    "1.00": "| 1.0 | +0.065 ± 0.014 | +4.7 | 4 | +0.019 ± 0.014 | +1.4 | 4 |",
    "1.20": "| 1.2 | +0.081 ± 0.016 | +4.9 | 3 | +0.049 ± 0.016 | +3.0 | 4 |",
}
FLOOR_PHRASES = {   # REPO_MAP gives the four floors on one line, so one claim per shape
    0: "CNR 1.16 (Gaussian, Voigt)",
    1: "CNR 1.16 (Gaussian, Voigt)",
    2: "1.51 (p = 1.5)",
    3: "0.89 (p = 4)",
}

CLAIMS = [
    Claim("dfree corrected cells beyond 2 SE",
          lambda: _cells_beyond("standard", "corrected, CNR >= 1"), {
              "README.md": ("4 of 140 cells lie",),
              "docs/DERIVATION.md": ("4 of 140 cells (four shapes",),
              "docs/REPO_MAP.md": ("corrected D: 4 of 140 cells beyond 2 combined SE",),
              "src/width_debias/validate.py": (
                  "4 of 140 cells lie beyond two combined standard errors",)}),
    Claim("dfree corrected cells, every frame",
          lambda: _cells_beyond("standard", "corrected, all frames"), {
              "src/width_debias/validate.py": ("5 of 140 with every frame",)}),
    Claim("dfree naive cells", lambda: _cells_beyond("standard", "naive, all frames"), {
        "README.md": ("has 46 of 140",),
        "docs/DERIVATION.md": ("46 of 140 cells beyond 2 SE",),
        "docs/REPO_MAP.md": ("naive all frames 46 of 140",)}),
    Claim("dfree short-window corrected cells",
          lambda: _cells_beyond("short", "corrected, CNR >= 1"), {
              "docs/DERIVATION.md": ("5 of 96 corrected",),
              "docs/REPO_MAP.md": ("5 of 96 (short window)",),
              f"{DFREE}/README.md": ("p = 4; 5 of 96)",)}),
    Claim("dfree short-window naive cells", lambda: _cells_beyond("short", "naive, all frames"), {
        "docs/DERIVATION.md": ("41 of 96 uncorrected",),
        "docs/REPO_MAP.md": ("46 of 140 and 41 of 96",),
        f"{DFREE}/README.md": ("(41 of 96)",)}),
    Claim("dfree pooled corrected bias bound, short window",
          lambda: _dfree_pooled_bound(("short",)), {
              "docs/REPO_MAP.md": ("(0.8 in the short window)",)}),
    Claim("dfree pooled corrected bias bound", _dfree_pooled_bound, {
        "README.md": ("within 0.4 combined standard errors",),
        "docs/DERIVATION.md": ("within 0.4 combined SE of zero",),
        "docs/REPO_MAP.md": ("pooled bias within 0.4 combined SE",)}),
    *[Claim(f"dfree falling-peak cells beyond 2 SE, {arm}", lambda arm=arm: _falling_row(arm), {
        f"{DFREE}/README.md": (row,)}) for arm, row in (
            ("corrected, all frames",
             "| corrected, all frames | 2, 2, 0, 2 (6 of 140) | 1, 0, 4, 2 (7 of 96) |"),
            ("corrected, CNR >= 1",
             "| corrected, CNR ≥ 1 | 2, 2, 0, 2 (6 of 140) | 1, 0, 4, 2 (7 of 96) |"),
            ("naive, CNR >= 3",
             "| naive, CNR ≥ 3 | 1, 3, 5, 3 (12 of 140) | 1, 3, 4, 2 (10 of 64) |"),
            ("naive, CNR >= 2",
             "| naive, CNR ≥ 2 | 4, 4, 6, 3 (17 of 140) | 5, 5, 8, 4 (22 of 80) |"),
            ("naive, all frames",
             "| naive, all frames | 9, 15, 17, 4 (45 of 140) | 10, 12, 13, 8 (43 of 96) |"))],
    Claim("dfree falling-peak corrected cells, both windows",
          lambda: (_cells_beyond("standard", "corrected, CNR >= 1", DFREE_FALLING)
                   + _cells_beyond("short", "corrected, CNR >= 1", DFREE_FALLING)), {
              "docs/REPO_MAP.md": ("corrected D 6 of 140 and 7 of 96",)}),
    Claim("dfree falling-peak corrected and naive cells, standard window",
          lambda: (_cells_beyond("standard", "corrected, CNR >= 1", DFREE_FALLING)
                   + _cells_beyond("standard", "naive, all frames", DFREE_FALLING)), {
              "README.md": ("6 of 140 cells lie beyond two combined standard errors and the "
                            "uncorrected fit has 45 of 140",)}),
    Claim("dfree falling-peak corrected and naive cells, both windows",
          lambda: (_cells_beyond("standard", "corrected, CNR >= 1", DFREE_FALLING)
                   + _cells_beyond("short", "corrected, CNR >= 1", DFREE_FALLING)
                   + _cells_beyond("standard", "naive, all frames", DFREE_FALLING)
                   + _cells_beyond("short", "naive, all frames", DFREE_FALLING)), {
              "docs/DERIVATION.md": ("the corrected counts are 6 of 140 and 7 of 96 and the "
                                     "uncorrected ones 45 of 140 and 43 of 96",)}),
    Claim("dfree falling-peak naive cells, both windows",
          lambda: (_cells_beyond("standard", "naive, all frames", DFREE_FALLING)
                   + _cells_beyond("short", "naive, all frames", DFREE_FALLING)), {
              "docs/REPO_MAP.md": ("naive all frames 45 of 140 and 43 of 96",)}),
    Claim("dfree falling-peak pooled corrected bias bound",
          lambda: _dfree_pooled_bound(("standard", "short"), DFREE_FALLING), {
              "docs/REPO_MAP.md": (
                  "pooled bias within 0.8 combined SE on every shape, naive all frames 45",),
              f"{DFREE}/README.md": ("in the short window, each within 0.8",)}),
    Claim("dfree falling-peak pooled corrected bias bound per D",
          lambda: _dfree_per_d_bound(("standard", "short"), DFREE_FALLING), {
              f"{DFREE}/README.md": ("Pooled per D it is within 1.6 combined SE",)}),
    Claim("dense subtract pooled bias bound", _dense_pooled_bound, {
        "docs/DERIVATION.md": ("within 0.6 combined SE of zero on every shape",),
        "docs/REPO_MAP.md": ("dense sweep pooled bias within 0.6 combined SE",)}),
    Claim("calibration SE, observed over predicted variance", _calibration_se_ratio, {
        "docs/DERIVATION.md": ("variance of the cell mean 0.89 with the per-frame slope weights",),
        "docs/REPO_MAP.md": ("observed/predicted 0.89 over 16 draws",),
        "src/width_debias/weights.py": ("of the cell mean 0.89 over the 16 draws",)}),
    Claim("calibration SE, weight term from CNR_0 5", _weight_term_from_cnr0_5, {
        f"{DFREE}/README.md": ("term is at most 0.04 of the prediction",),
        "src/width_debias/weights.py": ("the weight term is at most 0.04 of it",)}),
    Claim("calibration SE, weight term at CNR_0 3", _weight_term_at_cnr0_3, {
        f"{DFREE}/README.md": ("and 0.22 at CNR₀ 2 and 3)",),
        "src/width_debias/weights.py": ("and 0.22 of it",)}),
    Claim("calibration SE, times sqrt(calibration runs) over single-measurement spread, "
          "summed over the cells: per shape and window", _calibration_se_over_spread, {
              "README.md": ("their ratio is 0.92 to 0.98 per shape and window",),
              f"{DFREE}/README.md": ("is 0.92 to 0.98 per shape and window",)}),
    Claim("calibration SE, times sqrt(calibration runs) over single-measurement spread, "
          "summed over the row at the smallest and largest D", _calibration_se_over_spread_by_d, {
              f"{DFREE}/README.md": (
                  "it is 0.96 to 0.99 in the standard window and 0.93 to 0.99 in the short, "
                  "and at the largest D 0.82 to 0.89 and 0.88 to 0.95",)}),
    Claim("calibration SE, times sqrt(calibration runs) over single-measurement spread, "
          "under the falling peak, per window", _falling_calibration_se_over_spread, {
              f"{DFREE}/README.md": (
                  "is 0.89 to 0.91 per shape in the standard window and 0.80 to 0.85 in "
                  "the short window",)}),
    Claim("calibration SE, times sqrt(calibration runs) over single-measurement spread, "
          "under the falling peak, over both windows", _falling_calibration_se_over_spread_overall, {
              "README.md": ("and 0.80 to 0.91 where the frames fall between calibrated",)}),
    Claim("calibrate_d_free default runs per CNR_0 point", _default_calibration_runs, {
        "README.md": ("(400 by default)",)}),
    Claim("measurements the default calibration runs serve at 4N",
          _measurements_for_default_runs, {
              "README.md": ("default suits means of up to about 100 measurements",)}),
    Claim("CRLB efficiency from CNR_0 21", _crlb_efficiency, {
        "docs/DERIVATION.md": ("0.95 to 1.10 × √CRLB",),
        "docs/REPO_MAP.md": ("reaches 0.95-1.10 x sqrt(CRLB) from CNR0 21",),
        "experiments/crlb-precision/README.md": ("0.95 to 1.10 x sqrt(CRLB)",),
        "experiments/crlb-precision/precision_limit.md": ("0.95 to 1.10 × √CRLB",),
        "src/width_debias/weights.py": ("0.95 to 1.10 x sqrt(CRLB)",)}),
    Claim("per-profile floors at 0.036 sigma_0^2", _per_profile_floors, {
        "docs/DERIVATION.md": (
            "| 0.036 | 0.3 × 2 D t_max, D = 0.02 | 1.16 | 1.16 | 1.51 | 0.89 |",)}),
    *[Claim(f"per-profile floor, {DFREE_SHAPES[i]}", lambda i=i: (_per_profile_floors()[i],), {
        "docs/REPO_MAP.md": (phrase,)}) for i, phrase in FLOOR_PHRASES.items()],
    Claim("per-profile floor range", _floor_range, {
        "README.md": ("floor is 0.89 to 1.51 depending on shape)",
                      "floor, 0.89 to 1.51 depending on shape:")}),
    *[Claim(f"analytical floor, {shape}", lambda shape=shape: _analytical(shape), {
        "docs/DERIVATION.md": (ANALYTICAL_ROWS[shape],)}) for shape in ANALYTICAL_SHAPES],
    *[Claim(f"Fisher A, {shape}", lambda shape=shape: _analytical(shape)[:1], {
        f"{FLOOR}/README.md": (FISHER_A_PHRASES[shape],)}) for shape in ANALYTICAL_SHAPES],
    Claim("Fisher / Monte Carlo ratio range", _fisher_ratio_range, {
        "docs/DERIVATION.md": ("reproduces the Fisher `A` to 0.986 to 1.006",),
        "docs/REPO_MAP.md": ("Fisher A matches Monte Carlo to 0.986-1.006",),
        f"{FLOOR}/README.md": ("of 0.986 to 1.006",)}),
    Claim("leading-order departure, Gaussian and Voigt",
          lambda: (_analytical("gaussian")[2], _analytical("voigt")[2]), {
              "docs/REPO_MAP.md": ("departs at CNR about 1.18 (0.85 for Voigt)",)}),
    Claim("Fisher check, ratio per shape", _fisher_check_ratios, {
        "experiments/fisher-calibration/README.md": ("ratio 0.999, 1.003, 0.998, 0.998",)}),
    Claim("Fisher check, ratio range", _fisher_check_range, {
        "docs/REPO_MAP.md": ("Fisher A matches Monte Carlo to 0.998-1.003",)}),
    Claim("closed-form scaling, chi^2/dof from s = 10", _closed_form_chi2_range, {
        "docs/REPO_MAP.md": ("(chi^2/dof 0.88-0.97 at four sigma0)",)}),
    Claim("subdiffusive corrected exponent errors", _subdiffusive_corrected, {
        "docs/DERIVATION.md": (
            "+0.004 ± 0.008, −0.011 ± 0.010, +0.019 ± 0.014, and +0.049 ± 0.016",)}),
    Claim("subdiffusive naive exponent errors", _subdiffusive_naive_range, {
        "docs/DERIVATION.md": ("+0.024 to +0.081 naive (z 2.2 to 4.9)",),
        "docs/REPO_MAP.md": ("naive +0.024 to +0.081 (z 2.2-4.9)",)}),
    Claim("subdiffusive alpha 1.2 corrected", lambda: _subdiffusive_row("1.20")[9:11], {
        "docs/REPO_MAP.md": ("+0.049 ± 0.016 for 1.2",)}),
    Claim("subdiffusive corrected z, alpha 0.6 to 1.0",
          lambda: _subdiffusive_corrected_z_bound(("0.60", "0.80", "1.00")), {
              "docs/REPO_MAP.md": ("within 1.4 SE for alpha 0.6-1.0",)}),
    *[Claim(f"subdiffusive table row, alpha {alpha}",
            lambda alpha=alpha: _subdiffusive_readme_row(alpha), {
                "experiments/subdiffusive-alpha/README.md": (row,)})
      for alpha, row in SUBDIFFUSIVE_README_ROWS.items()],
    Claim("multi-exponential corrected D range", _multiexp_range, {
        "docs/DERIVATION.md": ("within 0.93 to 1.06 of D_ref",),
        "docs/REPO_MAP.md": ("(corrected D 0.93-1.06 of D_ref",),
        "experiments/multiexp-decay/README.md": ("0.93 to 1.06 over CNR₀ 8 to 90",)}),
    Claim("joint lookup, own-width weights", lambda: _joint_weights(0), {
        "docs/REPO_MAP.md": ("against 0.39 to 0.96 read at each frame's own fitted width",),
        f"{DFREE}/README.md": ("the corrected D/D_true is 0.39 to 0.96",),
        "src/width_debias/weights.py": ("D/D_nom at 0.39 to 0.96",)}),
    Claim("joint lookup, width-averaged weights", lambda: _joint_weights(1), {
        "docs/REPO_MAP.md": ("corrected D/D_true 0.88 to 1.09",),
        f"{DFREE}/README.md": ("width-averaged weights it is 0.88 to 1.09",),
        "src/width_debias/weights.py": ("against 0.88 to 1.09 for the",)}),
    Claim("high-N halide, smoothed key against the exact key from CNR_0 15",
          lambda: _halide_key_gap("smoothed"), {
              f"{HALIDE}/README.md": ("the smoothed key gives the same D as the exact key to "
                                      "within 0.004",),
              "docs/DERIVATION.md": ("matches the exact key to within 0.004 from CNR₀ 15",),
              "src/width_debias/bias_lookup.py": (
                  "matched reading at the nominal width to within 0.004 from CNR_0 15",)}),
    Claim("high-N halide, iterated key against the exact key from CNR_0 15",
          lambda: _halide_key_gap("iterated"), {
              f"{HALIDE}/README.md": ("and the iterated key to within 0.002",)}),
    Claim("high-N halide, per-frame key at CNR_0 15 and 20",
          lambda: _halide_key_range("perframe", ("0.5", "0.75")), {
              "docs/DERIVATION.md": ("leaves D at 0.89 to 0.96 of the reference",),
              "src/width_debias/bias_lookup.py": ("left D at 0.89 to 0.96 of the reference",),
              f"{HALIDE}/br_halide_highn_perframe_caption.md": (
                  "this key leaves D at 0.89 to 0.96 of D_ref",)}),
    Claim("high-N halide, exact key at CNR_0 15 and 20",
          lambda: _halide_key_range("exact", ("0.5", "0.75")), {
              f"{HALIDE}/br_halide_highn_perframe_caption.md": (
                  "against 0.97 to 0.99 with the exact key",)}),
    Claim("high-N halide, per-frame key on the fastest-spreading map",
          lambda: _halide_key_range("perframe", ("0.25",)), {
              "docs/DERIVATION.md": ("(0.99 to 1.00 on the third)",),
              "src/width_debias/bias_lookup.py": (
                  "(0.99 to 1.00 on the fastest-spreading one)",)}),
    Claim("high-N halide, width growth over the fitted frames at CNR_0 15 and 20",
          lambda: _halide_validation_range("growth", (15, 20), 0), {
              "docs/DERIVATION.md": (
                  "growing 11- to 24-fold over the fitted frames at CNR₀ 15 and 20",),
              "src/width_debias/bias_lookup.py": (
                  "growing 11- to 24-fold over the fitted frames at CNR_0 15 and 20",),
              f"{HALIDE}/key_sensitivity.py": (
                  "grows 11- to 24-fold over the usable band at CNR0 15 and 20, so",),
              f"{HALIDE}/br_halide_highn_perframe.py": (
                  "grows 11- to 24-fold over the usable band at CNR0 15 and 20, and",
                  "grows 11- to 24-fold over the usable band at CNR0 15 and 20, is")}),
    Claim("high-N halide, width growth over the fitted frames at CNR_0 20",
          lambda: _halide_validation_range("growth", (20,), 0), {
              f"{HALIDE}/README.md": (
                  "grows 13- to 24-fold over the usable band at CNR0 = 20",),
              f"{HALIDE}/br_halide_highn_perframe.py": (
                  "grows 13- to 24-fold over the usable band at CNR0 20",)}),
    Claim("high-N halide 1-D lookup, corrected residual from the floor to CNR 3",
          lambda: _halide_validation_range("resid_cor_lo", (15, 20), 0), {
              f"{HALIDE}/README.md": ("-4066 to -3548 nm^2 at CNR0 15 and 20",),
              "docs/REPO_MAP.md": ("residual -4066 to -3548 nm^2 between per-frame CNR 1.3 "
                                   "and 3 at CNR0 15 and 20",)}),
    Claim("high-N halide 1-D lookup, naive residual from the floor to CNR 3",
          lambda: _halide_validation_range("resid_naive_lo", (15, 20), 0), {
              f"{HALIDE}/README.md": ("against naive +206 to +418 nm^2",)}),
    Claim("high-N halide 1-D lookup, seed SE of the residual from the floor to CNR 3",
          _halide_resid_lo_seed_se, {
              f"{HALIDE}/README.md": ("The seed SE is 57 to 84 nm^2 on both arms",)}),
    Claim("high-N halide 1-D lookup, calibration SE of the corrected residual from "
          "the floor to CNR 3",
          lambda: _halide_validation_range("resid_cor_lo_cal", (15, 20), 0), {
              f"{HALIDE}/README.md": ("the corrected arm's calibration SE is 102 to 117 nm^2",)}),
    Claim("high-N halide 1-D lookup, corrected exponent to the floor at CNR_0 15 and 20",
          lambda: _halide_validation_range("alpha_cor", (15, 20), 2), {
              f"{HALIDE}/README.md": ("The corrected exponent falls to 0.20 to 0.48",)}),
    Claim("high-N halide 1-D lookup, noise-free exponent to the floor at CNR_0 15 and 20",
          lambda: _halide_validation_range("alpha_nf", (15, 20), 2), {
              f"{HALIDE}/README.md": ("against 0.99 to 1.02 for the noise-free fit",)}),
    Claim("high-N halide 1-D lookup, corrected exponent at a bound at CNR_0 15 and 20",
          _halide_corrected_at_bound, {
              f"{HALIDE}/README.md": ("on 4 of the 6 cells it sits at the 0.2 bound",),
              "docs/REPO_MAP.md": ("exponent at the fit's bound on 4 of 6 cells",)}),
    Claim("high-N halide 1-D lookup at sigma_0, per-frame CNR 1.3, 2 and 3",
          lambda: _halide_lookup(1), {
              f"{HALIDE}/README.md": ("the lookup is 11017, 3901 and 218 nm^2",)}),
    Claim("high-N halide 1-D lookup at sigma_0, its SE", lambda: _halide_lookup(2), {
        f"{HALIDE}/README.md": ("(SE 471, 370 and 78 nm^2)",)}),
    Claim("high-N halide 1-D lookup at sigma_0, the leading term", lambda: _halide_lookup(3), {
        f"{HALIDE}/README.md": ("of 83.6, 35.3 and 15.7 nm^2",)}),
    Claim("high-N halide 1-D lookup at sigma_0, ratio to the leading term at CNR 3",
          lambda: (_rounded(Decimal(_halide_lookup(4, ("3",))[0]), 0),), {
              f"{HALIDE}/README.md": ("is still 14 times its leading term at CNR 3",),
              f"{HALIDE}/br_halide_highn_validation.py": (
                  "the lookup is 14 times its leading term at CNR 3",)}),
    Claim("high-N halide 1-D lookup at sigma_0, ratio to the leading term at CNR 1.3 and 2",
          lambda: _halide_lookup_ratio_range(("1.3", "2")), {
              f"{HALIDE}/br_halide_highn_validation.py": (
                  "against 110 to 132 times at CNR 1.3 to 2",)}),
    Claim("high-N halide 1-D lookup above CNR 3, corrected D at CNR_0 15 and 20",
          lambda: _halide_validation_range("cor_strict", (15, 20), 2), {
              f"{HALIDE}/README.md": ("the lookup recovers D: 0.96 to 1.02",),
              "docs/REPO_MAP.md": ("recovers D to 0.96-1.02",)}),
    Claim("high-N halide 1-D lookup above CNR 3, largest z at CNR_0 15 and 20",
          _halide_corrected_strict_max_z, {
              f"{HALIDE}/README.md": ("each within 2 combined SE of 1",)}),
    Claim("high-N halide 1-D lookup, naive fit above CNR 3 at CNR_0 15 and 20",
          lambda: _halide_validation_range("strict", (15, 20), 2), {
              f"{HALIDE}/README.md": ("the naive fit on the same frames gives 0.99 to 1.04",)}),
    Claim("high-N halide 1-D lookup, naive fit above CNR 3, cells beyond 2 SE",
          _halide_naive_strict_beyond, {
              f"{HALIDE}/README.md": ("with 4 of the 6 cells beyond 2 SE",)}),
    # x = 0.25 at CNR_0 5 has 2 frames at or above per-frame CNR 3, too few for the
    # power-law fit, so its CNR >= 3 arms print n/a and 5 of the 6 cells remain.
    Claim("high-N halide 1-D lookup above CNR 3, frames at CNR_0 5 and 8",
          lambda: tuple(str(f(c["strict_frames"] for c in _halide_validation_cells(
              "cor_strict", (5, 8), expected=5))) for f in (min, max)), {
              f"{HALIDE}/README.md": ("with 4 to 8 such frames",)}),
    Claim("high-N halide 1-D lookup above CNR 3, corrected D at CNR_0 5 and 8",
          lambda: _halide_validation_range("cor_strict", (5, 8), 2, expected=5), {
              f"{HALIDE}/README.md": ("the corrected D is 0.40 to 1.02",)}),
    Claim("high-N halide 1-D lookup above CNR 3, calibration SE at CNR_0 5 and 8",
          lambda: (_bound(max(c["cor_strict_cal"] for c in _halide_validation_cells(
              "cor_strict_cal", (5, 8), expected=5)), 2),), {
              f"{HALIDE}/README.md": ("(calibration SE up to 0.16)",)}),
    Claim("high-N axis check, largest |M_x/M_y - 1|", lambda: _axis_check_largest(0), {
        f"{HALIDE}/br_highn_data.py": ("is within 0.0143 of 1",),
        f"{HALIDE}/README.md": ("and M_x/M_y is within 0.0143 of 1",),
        "docs/REPO_MAP.md": ("binned-moment ratio is within 0.0143 of 1",)}),
    Claim("high-N axis check, walker-sampling scale of M_x/M_y",
          lambda: (_rounded(max(row[1] for row in _axis_check_extremes()), 3),), {
              f"{HALIDE}/br_highn_data.py": ("Walker sampling alone gives about 0.003",),
              f"{HALIDE}/README.md": ("Walker sampling alone gives about 0.003",),
              "docs/REPO_MAP.md": ("(walker sampling about 0.003, a lower bound)",)}),
    Claim("high-N axis check, centroid drift at 3 ns over its walker-only error",
          _axis_check_centroid_drift, {
              f"{HALIDE}/README.md": ("centroid of each fraction lies 7 to 28 times",),
              f"{HALIDE}/axis_check.py": ("centroid of each fraction lies 7 to 28 times",)}),
    Claim("high-N axis check, largest |M/(V/2) - 1| over both axes",
          lambda: _axis_check_largest(3, 4), {
              f"{HALIDE}/br_highn_data.py": ("M/(V/2) is within 0.0123 of 1 on each axis",),
              f"{HALIDE}/README.md": ("M/(V/2) is within 0.0123 of 1 on each axis",)}),
    Claim("high-N axis check, largest |(M_x+M_y)/V - 1|", lambda: _axis_check_largest(2), {
        f"{HALIDE}/br_highn_data.py": ("departs from 1 by up to 0.0108",),
        f"{HALIDE}/README.md": ("departs from 1 by up to 0.0108",)}),
    Claim("high-N axis check, noise-free fit D / D_ref of prof_y",
          lambda: tuple(str(row[1]) for row in _axis_check_band_d()), {
              f"{HALIDE}/README.md": ("gives D/D_ref 1.009, 0.992 and 0.984",)}),
    Claim("high-N axis check, noise-free fit D / D_ref of prof_x",
          lambda: tuple(str(row[0]) for row in _axis_check_band_d()), {
              f"{HALIDE}/README.md": ("against 0.992, 0.958 and 0.960 for `prof_x`",)}),
    Claim("high-N axis check, prof_y's noise-free D above prof_x's, in D_ref",
          lambda: tuple(str(f(row[1] - row[0] for row in _axis_check_band_d()))
                        for f in (min, max)), {
              f"{HALIDE}/README.md": ("shape gaps differ by 0.017 to 0.034 of D_ref",),
              "docs/REPO_MAP.md": ("differs between them by 0.017-0.034",)}),
    Claim("high-N axis check, prof_y's noise-free D above prof_x's per fraction, in D_ref",
          lambda: tuple(str(row[1] - row[0]) for row in _axis_check_band_d()), {
              f"{HALIDE}/br_highn_data.py": ("by 0.017, 0.034 and 0.024 of D_ref",)}),
    Claim("high-N axis check, binned-moment D / D_ref on both axes",
          lambda: (_bound(max(abs(row[c] - 1) for row in _axis_check_band_d()
                              for c in (2, 3)), 3),), {
              f"{HALIDE}/README.md": ("is within 0.006 of D_ref on both projections",)}),
    Claim("high-N axis check, prof_y's binned-moment D above prof_x's, in D_ref",
          lambda: tuple(str(row[3] - row[2]) for row in _axis_check_band_d()), {
              f"{HALIDE}/br_highn_data.py": ("account for 0.004, -0.001 and 0.012",),
              f"{HALIDE}/README.md": ("accounts for 0.004, -0.001 and 0.012 of the fit difference",)}),
    Claim("high-N axis check, frame-0 binned second moments", _axis_check_frame0_range, {
        f"{HALIDE}/br_highn_data.py": ("622.1 to 625.4 nm^2 on the bin centres",)}),
    Claim("high-N axis check, bins per side and their spacing in bin widths",
          lambda: (_axis_check_grid()["n_bins"], _axis_check_grid()["n_minus_1"]), {
              f"{HALIDE}/br_highn_data.py": ("spaces the bins by 600/599",)}),
    Claim("high-N axis check, bin width", lambda: (_axis_check_grid()["width"],), {
        f"{HALIDE}/br_highn_data.py": ("of their 5 nm width",)}),
    Claim("high-N axis check, second moments on the files' x axis",
          lambda: (_axis_check_grid()["factor"],), {
              f"{HALIDE}/br_highn_data.py": ("larger by a factor 1.0033",),
              f"{HALIDE}/axis_check.py": ("(n/(n - 1))^2 = 1.0033",)}),
    Claim("high-N axis check, bins per side", lambda: (_axis_check_grid()["n_bins"],), {
        f"{HALIDE}/axis_check.py": ("for n = 600",)}),
    Claim("unbounded fit, mean fitted variance at per-frame CNR 0.52",
          lambda: tuple(_rounded(_unbounded_row_at_cnr_0_52()[i], 2) for i in (0, 2)), {
              "src/width_debias/models.py": ("falls from 2.64 to 1.76 sigma_0^2",)}),
    Claim("unbounded fit, SD of the fitted variance at per-frame CNR 0.52",
          lambda: tuple(_rounded(_unbounded_row_at_cnr_0_52()[i], 2) for i in (3, 1)), {
              "src/width_debias/models.py": ("(SD 5.97 against 10.06 sigma_0^2 at CNR 0.52)",)}),
    Claim("fit_D interval coverage, D <= 0.02",
          lambda: _slope_fit_coverage(("0.005", "0.020")), {
              "src/width_debias/fit.py": ("covered 0.93 to 0.96 of runs",)}),
    Claim("fit_D interval coverage, D = 0.1", lambda: _slope_fit_coverage(("0.100",)), {
        "src/width_debias/fit.py": ("and 0.89 to 0.95 at D = 0.1",)}),
    Claim("unbounded comparison, OLS at CNR_0 34",
          lambda: (_rounded(_unbounded_d_row(34)[0], 2),), {
              "README.md": ("an unweighted fit returns 1.20 times the reference D",)}),
    Claim("unbounded comparison, subtract at CNR_0 34",
          lambda: (_rounded(_unbounded_d_row(34)[1], 2),), {
              "README.md": ("the corrected fit returns 1.01 times the reference",)}),
    Claim("unbounded comparison, subtract from CNR_0 21", _unbounded_subtract_range, {
        f"{ESTIMATOR}/README.md": ("reads 1.003 to 1.028",),
        f"{ESTIMATOR}/unbounded_fit_comparison_caption.md": ("reads 1.003 to 1.028",)}),
    Claim("bounded and unbounded fits coincide", _unbounded_identical_means, {
        f"{ESTIMATOR}/README.md": ("fitted variance 1.038, 1.016, 1.010 sigma_0^2",),
        f"{ESTIMATOR}/unbounded_fit_comparison_caption.md": ("(1.038, 1.016, and 1.010 σ₀²",),
        "src/width_debias/models.py": ("mean squared width 1.038, 1.016, 1.010 sigma_0^2 at CNR 1.52",)}),
    Claim("leading-order departure in the README, Gaussian and Voigt",
          lambda: (_rounded(Decimal(_analytical("gaussian")[2]), 1), _analytical("voigt")[2]), {
              "README.md": ("(per-frame CNR about 1.2, about 0.85 for Voigt)",)}),
    Claim("constant-baseline Fisher variance ratio", _constant_fisher_ratio_range, {
        "src/width_debias/models.py": ("variance by 1.13 to 1.34, by shape",)}),
    Claim("proof of concept, Gaussian CNR_0 5", _poc_gaussian_cnr0_5, {
        "experiments/poc-bias-correction/README.md": ("2.67 ± 0.86",),
        "experiments/poc-bias-correction/poc_demo_caption.md": ("2.67 ± 0.86 at CNR₀ 5",)}),
    Claim("proof of concept, inverse-variance cells beyond 2 SE", _poc_inverse_variance_cells, {
        "docs/REPO_MAP.md": ("inverse-variance leaves 1, 2, 4, and 0 of 7 cells beyond 2 SE",)}),
    Claim("coverage, covariance interval per cell", lambda: _coverage_range("cover_cov"), {
        f"{COVERAGE}/README.md": ("covers D_ref 0.939 to 0.952 of the",)}),
    Claim("coverage, covariance interval pooled", lambda: tuple(
        str(v) for v in _coverage_pooled("over 13 cells, covariance, subtract:")), {
        f"{COVERAGE}/README.md": ("0.9438 ± 0.0007 pooled over the 13 cells",)}),
    Claim("coverage, covariance interval pooled, rounded", lambda: (
        _rounded(_coverage_pooled("over 13 cells, covariance, subtract:")[0], 3),), {
        f"{COVERAGE}/coverage_check_caption.md": ("covariance interval covers 0.944 and",),
        "docs/REPO_MAP.md": ("covariance interval covers 0.944 pooled over 13 CNR0",)}),
    Claim("coverage, narrowness where every frame has CNR >= 1", lambda: tuple(
        _rounded(v, 3) for v in _coverage_pooled("narrowness, plain mean:")), {
        f"{COVERAGE}/README.md": ("D_se is 0.967 ± 0.003 of the realised",),
        f"{COVERAGE}/coverage_check_caption.md": (
            "it is 0.967, with a cell-to-cell SE of 0.003",)}),
    Claim("coverage, narrowness where every frame has CNR >= 1, value", lambda: (
        _rounded(_coverage_pooled("narrowness, plain mean:")[0], 3),), {
        "docs/REPO_MAP.md": ("its SE is 0.967 of the realised spread",)}),
    Claim("coverage, narrowness per cell", lambda: _coverage_range("narrow"), {
        f"{COVERAGE}/README.md": ("(0.944 to 1.003 per cell over the whole sweep)",)}),
    Claim("coverage, implied and measured where every frame has CNR >= 1", lambda: (
        _rounded(_coverage_pooled("implied by the narrowness for a normal D_hat:")[0], 3),
        *(_rounded(v, 3) for v in _coverage_pooled("covariance coverage, subtract:")[:2])), {
        f"{COVERAGE}/README.md": ("implies a coverage of 0.942, and the covariance interval "
                                  "covers 0.942 ± 0.001",)}),
    Claim("coverage, bootstrap per cell and pooled", lambda: (
        *_coverage_range("cover_boot"),
        *(str(v) for v in _coverage_pooled("over 13 cells, bootstrap, subtract:"))), {
        f"{COVERAGE}/README.md": ("covers 0.945 to 0.955, 0.9505 ± 0.0007 pooled",)}),
    Claim("coverage, bootstrap pooled, rounded", lambda: (
        _rounded(_coverage_pooled("over 13 cells, bootstrap, subtract:")[0], 3),), {
        f"{COVERAGE}/coverage_check_caption.md": ("the bootstrap 0.951",),
        "docs/REPO_MAP.md": ("per-frame variances covers 0.951",)}),
    Claim("coverage, inverse-variance contrast per cell", lambda: _coverage_range("cover_iv"), {
        f"{COVERAGE}/README.md": ("inverse-variance contrast covers 0.936 to 0.953",)}),
    Claim("coverage, inverse-variance median to CNR_0 21",
          lambda: _coverage_range("median_iv", _coverage_cells_to_cnr0_21()), {
              f"{COVERAGE}/README.md": ("(median 1.05 to 1.57 of D_ref",)}),
    Claim("coverage, single-measurement SD to CNR_0 21",
          lambda: _coverage_range("sd", _coverage_cells_to_cnr0_21()), {
              f"{COVERAGE}/README.md": ("(SD 0.82 to 4.61 of D_ref)",)}),
    Claim("attribution, exponent k and its robust SE",
          lambda: tuple(str(v) for v in _attribution_exponent()[:2]), {
              f"{COVERAGE}/README.md": ("k = 1.36 ± 0.18",)}),
    Claim("attribution, equal-scatter SE of k", lambda: (str(_attribution_exponent()[2]),), {
        f"{COVERAGE}/README.md": ("0.13 assuming equal scatter",)}),
    Claim("attribution, sigma^3 prediction", _attribution_sigma3_range, {
        f"{COVERAGE}/README.md": ("D_se / SD(D̂) of 0.964 to 0.971",)}),
    Claim("attribution, largest correlation between frames", _attribution_max_correlation, {
        f"{COVERAGE}/README.md": ("correlation between frames is at most 0.052",)}),
    Claim("attribution, width at the last frame", _attribution_last_width, {
        f"{COVERAGE}/README.md": ("the width grows to σ² = 1.12 σ₀²",),
        f"{COVERAGE}/coverage_check_caption.md": (
            "width grows to 1.12 σ₀² by the last frame",)}),
    Claim("CRLB efficiency of MSD-point weights with exact variances, from CNR_0 34",
          _crlb_oracle, {
              "experiments/crlb-precision/README.md": (
                  "they reach only 1.31 to 1.44 x sqrt(CRLB)",),
              "src/width_debias/weights.py": ("they reach only 1.31 to 1.44 x sqrt(CRLB)",)}),
    Claim("boundary diagnostic grid, lowest and highest CNR", _boundary_grid, {
        "docs/REPO_MAP.md": ("from per-frame CNR 1 to 30 the width fit reflects",),
        "experiments/boundary-diagnostic/README.md": (
            "Over the tested range, per-frame CNR 1 to 30",)}),
    Claim("boundary diagnostic grid, highest then lowest CNR",
          lambda: tuple(reversed(_boundary_grid())), {
              "docs/DERIVATION.md": (
                  "From a per-frame CNR of 30 down to 1, the lowest it tests",)}),
    Claim("boundary diagnostic grid, lowest CNR", lambda: _boundary_grid()[:1], {
        "README.md": ("Down to a per-frame CNR of 1, the lowest the diagnostic tests",)}),
    Claim("nc-solid de-noised corrected exponent bound", _nc_poster_bound, {
        "README.md": ("the corrected exponent stays within 0.009 of the reference",),
        "docs/REPO_MAP.md": ("stays within 0.009 of the reference 0.883",)}),
    Claim("nc-solid de-noised reference and CNR_0 range", _nc_poster_reference_range, {
        "docs/REPO_MAP.md": ("the reference 0.883 from CNR0 30 to 250",)}),
    Claim("nc-solid de-noised CNR_0 range", lambda: _nc_poster_reference_range()[1:], {
        "experiments/nc-solid/README.md": ("(`denoise=True`) at CNR0 30 to 250",)}),
    Claim("nc-solid raw-map exponent shift off the bound", _nc_raw_shift, {
        "docs/REPO_MAP.md": ("it moves the exponent by at most 0.045",),
        "experiments/nc-solid/README.md": ("the correction moves alpha by at most 0.045",)}),
    Claim("nc-solid raw-map naive exponent at CNR_0 3", _nc_raw_naive_cnr0_3, {
        "experiments/nc-solid/README.md": (
            "reads 1.654 +/- 0.183 (medium) and 1.136 +/- 0.150 (large)",)}),
    Claim("Mn noise distance from the noiseless fit, range", _mn_distance_range, {
        "experiments/mn-trapping/README.md": (
            "lie 0.0001 to 0.0053 μm² from the noiseless fit",)}),
    Claim("Mn noise distance from the noiseless fit, bound", _mn_distance_bound, {
        "docs/REPO_MAP.md": ("lie within 0.0054 μm² of the noiseless fit",)}),
    Claim("Mn change the correction makes to that distance", _mn_correction_change, {
        "experiments/mn-trapping/README.md": ("by at most 0.00052 μm²",)}),
]

# Superseded values, allowed only in the documents that keep history.
RETIRED = {
    "0.98 to 1.08": HISTORY_DOCUMENTS,
    "136 of 140": HISTORY_DOCUMENTS,
    "4 of 96": HISTORY_DOCUMENTS,
    "1.44 to 14)": HISTORY_DOCUMENTS,
    "0.089 vs": HISTORY_DOCUMENTS,
    "1.00 times the reference": HISTORY_DOCUMENTS,
    "0.98 over 18 draws": HISTORY_DOCUMENTS,
    "26 to 61": HISTORY_DOCUMENTS,
    "64-fold": HISTORY_DOCUMENTS,
    "~64x": HISTORY_DOCUMENTS,
    "0.7 to 1.5": HISTORY_DOCUMENTS,
    "0.94-0.95 at every CNR0": HISTORY_DOCUMENTS,
    "0.05 to 0.06": HISTORY_DOCUMENTS,
    "1.30 to 1.43": HISTORY_DOCUMENTS,
}


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------
def _copies() -> list:
    return [pytest.param(claim, path, snippet, id=f"{claim.name} | {path}")
            for claim in CLAIMS
            for path, snippets in claim.path_to_snippets.items() for snippet in snippets]


def _carries(snippet_numbers: tuple[str, ...], value: tuple[str, ...]) -> bool:
    width = len(value)
    return any(snippet_numbers[i:i + width] == value
               for i in range(len(snippet_numbers) - width + 1))


@pytest.mark.parametrize("claim, path, snippet", _copies())
def test_quoted_number_matches_its_table(claim: Claim, path: str, snippet: str) -> None:
    """The copy is in its document and carries the value its table gives now."""
    value = claim.compute()
    assert value, f"{claim.name}: the table gave no value"
    assert _contains(_read(path), snippet), (
        f"{path} no longer contains {snippet!r} for {claim.name!r}: update the document "
        "and this snippet together")
    assert _carries(_numbers(snippet), value), (
        f"{path} quotes {snippet!r}, but the table now gives {', '.join(value)} for "
        f"{claim.name!r}: update the copy in {path} and this snippet")


def _tracked_documents() -> list[str]:
    """Tracked Markdown documents and library modules (what CI checks out)."""
    try:
        listing = subprocess.run(["git", "ls-files", "--", "*.md", "src/*.py"], cwd=ROOT,
                                 capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("needs a git checkout to list the tracked documents")
    return sorted(path for path in listing.splitlines() if path)


def _range_dashes_as_to(text: str) -> str:
    """Read a range between two numbers as "to", so "0.98-1.08", "0.98- to 1.08"
    (as in "26- to 61-fold") and "0.98 to 1.08" agree."""
    text = re.sub(r"(?<=\d)-\s+to\s+(?=\d)", " to ", text)
    return re.sub(r"(?<=\d)\s*[-–—]\s*(?=\d)", " to ", text)


@pytest.mark.parametrize("retired", sorted(RETIRED))
def test_retired_value_does_not_reappear(retired: str) -> None:
    """A superseded number stays only in the documents that keep history."""
    value = _range_dashes_as_to(retired)
    pattern = re.compile(NOT_AFTER_NUMBER + re.escape(value)
                         + (NOT_BEFORE_NUMBER if value[-1].isdigit() else ""))
    found = [path for path in _tracked_documents() if path not in RETIRED[retired]
             and pattern.search(_range_dashes_as_to(_flat(_read(path))))]
    assert not found, f"superseded {retired!r} still quoted in {found}"
