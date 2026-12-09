# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""The bare-term router, the keys of ``e()``, the pairwise cap, the colon detection and ``| g``."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import tam as ta
from tam.estimators.formula_compiler import (
    compile_tam_formula,
    route_bare_column,
    split_group_routing,
    synthesize_tam_formula,
)

N = 400


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=N, freq="D"),
            "x": rng.normal(size=N),
            "x1": rng.normal(size=N),
            "x2": rng.normal(size=N),
            "x3": rng.normal(size=N),
            "flag": rng.integers(0, 2, N),
            "flagb": rng.integers(0, 2, N).astype(bool),
            "flagf": rng.integers(0, 2, N).astype(float),
            "year": 2018 + np.arange(N) // 100,
            "dow": np.arange(N) % 7,
            "many": rng.integers(0, 13, N),
            "month_str": np.array(["a", "b", "c", "d"])[np.arange(N) % 4],
            "g5": rng.integers(0, 5, N),
        }
    )
    frame["ordc"] = pd.Categorical(np.array(["lo", "mid", "hi"])[np.arange(N) % 3], categories=["lo", "mid", "hi"], ordered=True)
    frame["unordc"] = pd.Categorical(np.array(["u", "v", "w"])[np.arange(N) % 3])
    frame["y"] = frame["x"] + rng.normal(size=N)
    return frame


def _one(formula, df, basis="s", **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return compile_tam_formula(formula, df, basis, **kw)[0]


# ---- router: one test per rule --------------------------------------------------------------------------------------

@pytest.mark.parametrize("col", ["flag", "flagb", "flagf"])
def test_rule_1_a_binary_column_is_linear(df, col):
    assert route_bare_column(df[col]) == ("l", 1)
    assert _one(f"y ~ {col}", df) == f"y ~ l({col})"


def test_rule_2_a_monotonic_integer_is_linear_only_with_a_date_column(df):
    assert route_bare_column(df["year"], df["date"]) == ("l", 2)
    assert _one("y ~ year", df, date_col="date") == "y ~ l(year)"
    # No date column: the integer has 4 values and repeats, so it is categorical (rule 4).
    assert route_bare_column(df["year"]) == ("c_nominal", 4)
    assert _one("y ~ year", df) == "y ~ c(year, topo='nominal', unseen='mean')"


def test_rule_3_an_ordered_categorical_is_ordinal(df):
    assert route_bare_column(df["ordc"]) == ("c_ordinal", 3)
    assert _one("y ~ ordc", df) == "y ~ c(ordc, topo='ordinal', unseen='mean')"


def test_rule_4_strings_unordered_categoricals_and_non_monotonic_integers_are_nominal(df):
    for col in ("month_str", "unordc", "dow", "g5"):
        assert route_bare_column(df[col], df["date"]) == ("c_nominal", 4), col
        assert _one(f"y ~ {col}", df, date_col="date") == f"y ~ c({col}, topo='nominal', unseen='mean')"


def test_rule_5_anything_else_numeric_is_linear_or_smooth_when_promoted(df):
    assert route_bare_column(df["many"], df["date"]) == ("l", 5)  # 13 values
    assert route_bare_column(df["x"]) == ("l", 5)
    assert route_bare_column(df["x"], promote=True) == ("e", 5)
    assert _one("y ~ x + many", df) == "y ~ l(x) + l(many)"


def test_an_explicit_c_term_passes_through_unchanged(df):
    assert _one("y ~ c(dow) + c(g5, n_cat=5, topo='nominal')", df) == "y ~ c(dow) + c(g5, n_cat=5, topo='nominal')"


def test_the_colon_factor_uses_the_same_router(df):
    out = _one("y ~ e(x):dow + e(x1):flag", df)
    assert "te(s(x, k=7, extrapolate='constant', placement='quantile'), c(dow, topo='nominal', unseen='mean'))" in out
    assert "te(s(x1, k=7, extrapolate='constant', placement='quantile'), l(flag))" in out


def test_the_router_report_lists_each_inferred_term_and_rule(df):
    report = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compile_tam_formula("y ~ flag + dow + x", df, "s", report=report)
    rules = {entry["column"]: entry["rule"] for entry in report["inferred_terms"]}
    assert rules == {"flag": 1, "dow": 4, "x": 5}
    assert report["inferred_terms"][1]["compiled"] == "c(dow, topo='nominal', unseen='mean')"


def test_synthesize_uses_the_router(df):
    formula = synthesize_tam_formula(df[["y", "x", "flag", "dow", "ordc"]], "y")
    assert formula == "y ~ e(x) + l(flag) + c(dow, topo='nominal', unseen='mean') + c(ordc, topo='ordinal', unseen='mean')"


# ---- the five keys ---------------------------------------------------------------------------------------------------

def test_d_translates_to_the_size_of_every_basis(df):
    assert "s(x, k=5, " in _one("y ~ e(x, d=8)", df, "s")
    assert "f(x, m=4, " in _one("y ~ e(x, d=8)", df, "f")
    assert "p(x, deg=8, " in _one("y ~ e(x, d=8)", df, "p")
    assert "w(x, n_scales=2, n_locations=8, " in _one("y ~ e(x, d=8)", df, "w")


def test_d_on_a_categorical_is_ignored_without_a_warning(df):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = compile_tam_formula("y ~ e(month_str, d=5)", df, "s")[0]
    assert out == "y ~ c(month_str, topo='nominal', unseen='mean')"


def test_d_is_clamped_by_n_unique_and_by_n_train(df):
    report = {}
    small = df.iloc[:40].copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = compile_tam_formula("y ~ e(x, d=20)", small, "s", report=report)[0]
    # 40 rows: max(4, 40 // 8) = 5; 40 distinct values: 39.
    assert "s(x, k=3, " in out
    assert report["clamped_d"] == [{"term": "e(x, d=20)", "given": "20", "used": 5}]

    few = df.copy()
    few["x"] = np.tile([0.1, 0.2, 0.3, 0.4], N // 4)  # 4 distinct values: d <= 3
    report = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compile_tam_formula("y ~ e(x, d=12)", few, "s", report=report)
    assert report["clamped_d"][0]["used"] == 3


def test_d_auto_is_the_clamp_of_the_default(df):
    small = df.iloc[:60].copy()
    report = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compile_tam_formula("y ~ e(x, d='auto')", small, "s", report=report)
    assert report["clamped_d"] == [{"term": "e(x, d='auto')", "given": "'auto'", "used": 7}]
    report = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compile_tam_formula("y ~ e(x1, d='auto')", df, "s", report=report)
    assert report["clamped_d"] == [{"term": "e(x1, d='auto')", "given": "'auto'", "used": 10}]


@pytest.mark.parametrize("basis, expected", [("s", "p=3"), ("f", "s=3"), ("p", "s=3")])
def test_smoothness_maps_to_the_penalty_order_or_the_sobolev_order(df, basis, expected):
    assert expected in _one("y ~ e(x, smoothness=3)", df, basis)


def test_smoothness_is_dropped_with_one_warning_for_the_wavelet_basis(df):
    with pytest.warns(UserWarning, match="smoothness") as caught:
        out = compile_tam_formula("y ~ e(x, smoothness=3) + e(x1, smoothness=2)", df, "w")[0]
    assert "smoothness" not in out and len(caught) == 1


def test_smoothness_on_a_circular_category_is_the_sobolev_order(df):
    out = _one("y ~ e(month_str, topo='fourier', smoothness=3)", df)
    assert out == "y ~ c(month_str, topo='fourier', s=3, unseen='mean')"


def test_extrapolate_is_forwarded_and_becomes_unseen_on_a_category(df):
    for basis in "sfpw":
        assert "extrapolate='linear'" in _one("y ~ e(x, extrapolate='linear')", df, basis)
    assert _one("y ~ e(month_str, extrapolate='zero')", df) == "y ~ c(month_str, topo='nominal', unseen='zero')"
    with pytest.warns(UserWarning, match="extrapolate"):
        out = compile_tam_formula("y ~ e(month_str, extrapolate='linear')", df, "s")[0]
    assert "extrapolate" not in out and "unseen='mean'" in out


@pytest.mark.parametrize("basis", ["s", "f", "p", "w"])
def test_cyclic_gets_period_auto_unless_a_period_is_given(df, basis):
    assert "cyclic=True, period='auto'" in _one("y ~ e(x, cyclic=True)", df, basis)
    assert "period=7" in _one("y ~ e(x, cyclic=True, period=7)", df, basis)
    assert "period" not in _one("y ~ e(x)", df, basis)


def test_adaptive_on_a_spline_sets_m_pen_to_four_or_the_number_of_differences(df):
    out = _one("y ~ e(x, d=13, adaptive=True)", df, "s")
    assert "k=10" in out and "m_pen=4" in out
    out = _one("y ~ e(x, d=9, adaptive=True)", df, "s")  # k=6, p=2: four differences
    assert "m_pen=4" in out
    out = _one("y ~ e(x, d=6, adaptive=True)", df, "s")  # k=3, p=2: one difference
    assert "m_pen" not in out


def test_adaptive_is_dropped_with_one_warning_when_there_is_one_difference(df):
    with pytest.warns(UserWarning, match="adaptive") as caught:
        out = compile_tam_formula("y ~ e(x, x1, x2, adaptive=True)", df, "s", high_dim_strategy="pairwise")[0]
    assert "m_pen" not in out and "adaptive" not in out and len(caught) == 1


@pytest.mark.parametrize("basis", ["f", "p"])
def test_adaptive_is_dropped_with_a_warning_on_fourier_and_chebyshev(df, basis):
    with pytest.warns(UserWarning, match="adaptive"):
        out = compile_tam_formula("y ~ e(x, adaptive=True)", df, basis)[0]
    assert "adaptive" not in out


def test_adaptive_adds_one_scale_to_a_wavelet_term(df):
    plain = _one("y ~ e(x, d=8)", df, "w")
    adaptive = _one("y ~ e(x, d=8, adaptive=True)", df, "w")
    assert "n_scales=2" in plain and "n_scales=3" in adaptive


def test_adaptive_is_dropped_with_a_warning_on_a_category(df):
    with pytest.warns(UserWarning, match="adaptive"):
        out = compile_tam_formula("y ~ e(month_str, adaptive=True)", df, "s")[0]
    assert "adaptive" not in out


def test_the_circular_category_keeps_its_s_through_the_compiler(df):
    assert _one("y ~ e(month_str, topo='fourier', s=2)", df) == "y ~ c(month_str, topo='fourier', s=2, unseen='mean')"


# ---- e() inside a colon interaction, coords, the pairwise cap --------------------------------------------------------

def test_a_colon_interaction_counts_as_a_generic_e_term(df):
    out = _one("y ~ e(x1):flag + s(x2, k=7)", df, "f")
    assert "s(x2, k=7)" in out  # explicit terms are left alone next to an e() formula


def test_a_graph_category_is_written_with_c(df):
    out = _one("y ~ c(g5, topo='graph', coords='lat:lon')", df)
    assert out == "y ~ c(g5, topo='graph', coords='lat:lon')"


def test_e_has_no_graph_shortcut(df):
    with pytest.warns(UserWarning, match="coords"):
        out = compile_tam_formula("y ~ e(g5, coords='lat:lon')", df, "s")[0]
    assert "graph" not in out and "coords" not in out


@pytest.mark.parametrize("basis", ["s", "f", "p", "w"])
def test_a_pairwise_margin_has_at_most_six_coefficients(df, basis):
    from tam.model.spectrum import TensorProductEffect

    out = compile_tam_formula("y ~ e(x, x1, x2, d=20)", df, basis, high_dim_strategy="pairwise")[0]
    assert out.count("te(") == 3
    model = ta.StaticTAM(out).fit(df)
    margins = [e for e in model.effects_list_ if isinstance(e, TensorProductEffect)]
    assert len(margins) == 3
    for te in margins:
        assert all(m.get_n_coeffs() <= 6 for m in te.effects), [m.get_n_coeffs() for m in te.effects]


# ---- | g --------------------------------------------------------------------------------------------------------------

def test_split_group_routing_reads_only_a_top_level_bar():
    assert split_group_routing("y ~ x + e(z) | g") == ("y ~ x + e(z)", "g")
    assert split_group_routing("y ~ x") == ("y ~ x", None)
    f = "y ~ e(a, others='b|c') + c(r, topo='graph', coords='lat|lon')"
    assert split_group_routing(f) == (f, None)
    assert split_group_routing(f + " | g") == (f, "g")
    assert split_group_routing("~ x | g") == ("~ x", "g")


def test_split_group_routing_refuses_two_bars_or_an_empty_name():
    with pytest.raises(ValueError):
        split_group_routing("y ~ x | g | h")
    with pytest.raises(ValueError):
        split_group_routing("y ~ x |")


# ---- regression guard: formulas written with explicit terms compile as before -----------------------------------------

@pytest.mark.parametrize(
    "formula",
    [
        "y ~ s(x, k=10, ap=-3) + f(x1, m=5, cyclic=True) + l(x2) + c(g5, n_cat=5, topo='nominal') + te(s(x, k=5), s(x1, k=5))",
        "y ~ p(x, deg=8, s=1) + w(x1, n_scales=2, n_locations=5) + offset(x3)",
    ],
)
def test_explicit_terms_compile_unchanged_for_the_spline_basis(df, formula):
    assert compile_tam_formula(formula, df, "s")[0] == formula


@pytest.mark.parametrize("basis", ["s", "f", "p", "w"])
def test_cyclic_with_bounds_takes_no_automatic_period(df, basis):
    out = _one("y ~ e(x, cyclic=True, bounds=(-4.0, 4.0))", df, basis)
    assert "cyclic=True" in out and "bounds=(-4.0, 4.0)" in out and "period" not in out


def test_a_cyclic_e_term_with_bounds_fits_with_that_period(df):
    model = ta.TAMv1("y ~ e(x2, cyclic=True, bounds=(-4.0, 4.0))", date_col="date")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(df)
    rows = df.iloc[:20].assign(x2=np.linspace(-3.0, -1.0, 20))
    np.testing.assert_allclose(model.predict_mean(rows), model.predict_mean(rows.assign(x2=rows["x2"] + 8.0)), rtol=0, atol=1e-9)


@pytest.mark.parametrize("basis", ["s", "f", "p", "w", "l"])
def test_a_written_term_of_a_colon_interaction_is_left_alone_next_to_e(df, basis):
    out = _one("y ~ s(x1, k=7):flag + e(x2)", df, basis)
    assert "s(x1, k=7)" in out and f"{basis}(x2" in out


def test_a_colon_interaction_without_e_is_rewritten_to_the_basis(df):
    assert "f(x1" in _one("y ~ s(x1):flag + x2", df, "f")
