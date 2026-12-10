# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Bare numeric columns entering as categories (``auto_categorical``) and interactions written with ``:``."""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

import tam as ta
from tam.estimators.formula_compiler import compile_tam_formula, route_bare_column

N = 720


def _load(n: int = N, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    date = pd.date_range("2021-01-01", periods=n, freq="D")
    toy = (date.dayofyear.to_numpy() - 1) / 365.0
    temperature = 12.0 - 9.0 * np.cos(2 * np.pi * toy) + rng.normal(0, 2.5, n)
    dow = date.dayofweek.to_numpy()
    holiday = (rng.uniform(size=n) < 0.15).astype(int)
    jf = (rng.uniform(size=n) < 0.2).astype(int)
    trend = np.arange(n)
    load = (
        50.0 - 0.6 * np.minimum(temperature, 15.0) + 2.0 * np.sin(2 * np.pi * toy) - 3.0 * (dow >= 5)
        - 2.0 * holiday * jf + 0.002 * trend + rng.normal(0, 0.5, n)
    )
    frame = pd.DataFrame(
        {
            "date": date, "Load": load, "temperature": temperature, "toy": toy, "trend": trend,
            "day_type_week": dow, "month": date.month.to_numpy(), "period_holiday": holiday, "day_type_jf": jf,
        }
    )
    frame["Load_d7"] = frame["Load"].shift(7).bfill()
    return frame


BARE_LOAD = (
    "Load ~ e(temperature, d=10) + e(toy, d=12, cyclic=True) + Load_d7 + trend + day_type_week + month"
    " + period_holiday:day_type_jf"
)


def _kind(series, date_values=None, cap=50):
    return route_bare_column(series, date_values, max_cat_cardinality=cap)[0]


# ---------------------------------------------------------------------------------------------------------------- router
@pytest.mark.parametrize(
    "column, kind",
    [
        ("day_type_week", "c_nominal"), ("month", "c_nominal"), ("period_holiday", "c_nominal"),
        ("Load_d7", "l"), ("trend", "l"),
    ],
)
def test_the_columns_of_a_load_formula(column, kind):
    frame = _load()
    assert _kind(frame[column], frame["date"]) == kind


def test_a_float_flag_and_a_bool_are_categories():
    assert _kind(pd.Series([0.0, 1.0] * 50)) == "c_nominal"
    assert _kind(pd.Series([True, False] * 50)) == "c_nominal"


def test_a_binary_column_that_is_not_whole_stays_linear():
    assert _kind(pd.Series([0.3, 0.7] * 50)) == "l"  # categories are whole-number codes


def test_an_integer_with_one_row_per_value_is_linear():
    assert _kind(pd.Series(np.arange(1, 19))) == "l"


def test_the_ratio_of_three_rows_per_level():
    assert _kind(pd.Series(np.tile(np.arange(10), 3))) == "c_nominal"
    assert _kind(pd.Series(np.tile(np.arange(10), 2))) == "l"


def test_an_integer_ordered_in_time_stays_linear():
    year = pd.Series(2018 + np.arange(400) // 100)
    assert route_bare_column(year, np.arange(400), max_cat_cardinality=50) == ("l", 2)


def test_a_rounded_temperature_of_about_forty_values_is_a_category():
    rng = np.random.default_rng(1)
    rounded = pd.Series(rng.integers(-8, 33, 2000))
    assert _kind(rounded) == "c_nominal"
    assert _kind(rounded, cap=12) == "l"
    assert route_bare_column(rounded) == ("l", 5)  # the compiler on its own is unchanged


def test_the_compiler_alone_routes_as_before():
    frame = _load()
    compiled, _ = compile_tam_formula("Load ~ period_holiday + month", frame, "s", date_col="date")
    assert compiled == "Load ~ l(period_holiday) + c(month, topo='nominal', unseen='mean')"


# ------------------------------------------------------------------------------------------------------------- estimator
def _fit(formula, frame, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ta.TAMv1(formula, date_col="date", **kwargs).fit(frame)


def _compiled(model) -> str:
    return next(iter(model.compiled_formulas_.values()))


def test_the_bare_load_formula_end_to_end():
    frame = _load()
    train, test = frame.iloc[:600], frame.iloc[600:].copy()
    model = ta.TAMv1(BARE_LOAD, date_col="date").fit(train.iloc[:500], val_data=train.iloc[500:])
    compiled = _compiled(model)
    for column in ("day_type_week", "month", "period_holiday", "day_type_jf"):
        assert f"c({column}," in compiled
    assert "l(Load_d7)" in compiled and "l(trend)" in compiled
    assert model.inferred_categoricals_ == ("day_type_week", "month", "period_holiday", "day_type_jf")
    test.loc[test.index[:3], "day_type_week"] = 9  # a level training never held
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mean = model.predict_mean(test)
        quantiles = model.predict_quantiles(test, taus=[0.1, 0.9])
        crps = model.crps(test)
    assert np.isfinite(mean).all() and np.isfinite(quantiles.to_numpy()).all() and np.isfinite(crps).all()
    assert np.sqrt(np.mean((mean[3:] - test["Load"].to_numpy()[3:]) ** 2)) < 2.0
    assert model.edf() > 0
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(model)).predict_mean(test), mean)


def test_expectiles_read_the_same_schema():
    frame = _load()
    model = _fit("Load ~ e(temperature) + month", frame, expectiles=[0.2, 0.8])
    assert model.inferred_categoricals_ == ("month",)
    assert np.isfinite(model.predict_expectiles(frame.iloc[:30]).to_numpy()).all()


def test_the_schema_is_frozen_when_predict_holds_fewer_levels():
    frame = _load()
    model = _fit("Load ~ e(temperature) + month + day_type_week", frame)
    one = frame.iloc[[40]]  # a single level of each: it would be routed differently on its own
    np.testing.assert_allclose(model.predict_mean(one), model.predict_mean(frame)[[40]], rtol=1e-10)


@pytest.mark.parametrize("strategy", ["cv", "holdout", "holdout_refit", "select"])
def test_the_schema_comes_from_all_the_training_rows(strategy):
    """``late`` takes 2 values on the first rows and more later: every fold and candidate routes it the same way."""
    frame = _load()
    frame["late"] = np.where(np.arange(N) < 600, np.arange(N) % 2, np.arange(N) % 6)
    model = _fit("Load ~ e(temperature) + late", frame, strategy=strategy)
    assert model.inferred_categoricals_ == ("late",)
    assert all("c(late," in compiled for compiled in model.compiled_formulas_.values())


def test_val_data_levels_do_not_change_the_schema():
    frame = _load()
    frame["site"] = np.where(np.arange(N) < 500, np.arange(N) % 4, 100 + np.arange(N))
    model = _fit("Load ~ e(temperature) + site", frame.iloc[:500])
    other = ta.TAMv1("Load ~ e(temperature) + site", date_col="date")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        other.fit(frame.iloc[:500], val_data=frame.iloc[500:])
    assert model.inferred_categoricals_ == other.inferred_categoricals_ == ("site",)


def test_written_terms_win():
    frame = _load()
    frame["station"] = np.arange(N) % 80
    model = _fit("Load ~ e(temperature) + l(month) + c(station)", frame)
    assert "l(month)" in _compiled(model) and "c(station)" in _compiled(model)
    assert model.inferred_categoricals_ == ()
    assert "l(station)" in _compiled(_fit("Load ~ e(temperature) + station", frame))  # 80 levels: above the cap
    raised = _fit("Load ~ e(temperature) + station", frame, max_cat_cardinality=100)
    assert raised.inferred_categoricals_ == ("station",)


def test_a_smooth_term_of_an_integer_stays_smooth():
    frame = _load()
    assert "c(month" not in _compiled(_fit("Load ~ e(month, d=6)", frame))


def test_the_dot_formula_and_promote_follow_the_schema():
    frame = _load()[["date", "Load", "temperature", "period_holiday", "month"]]
    dot = _fit("Load ~ .", frame)
    assert "c(period_holiday," in _compiled(dot) and "c(month," in _compiled(dot)
    promoted = _fit("Load ~ temperature + month", frame, promote="continuous")
    assert promoted.promoted_terms_ == ["temperature"] and "c(month," in _compiled(promoted)


def test_switched_off_gives_the_routing_of_the_compiler():
    frame = _load()
    frame["station"] = np.arange(N) % 30
    formula = "Load ~ e(temperature) + period_holiday + month + station"
    model = _fit(formula, frame, auto_categorical=False)
    assert model.inferred_categoricals_ == ()
    for basis, compiled in model.compiled_formulas_.items():
        assert compiled == compile_tam_formula(formula, frame, basis, date_col="date")[0]
    assert "l(period_holiday)" in _compiled(model) and "l(station)" in _compiled(model)


def test_max_cat_cardinality_is_checked():
    with pytest.raises(ValueError, match="max_cat_cardinality"):
        ta.TAMv1("y ~ x", max_cat_cardinality=1)


# ---------------------------------------------------------------------------------------------------------- interactions
@pytest.mark.parametrize(
    "formula, written",
    [
        ("Load ~ period_holiday:day_type_jf", ["te(c(period_holiday,", "c(day_type_jf,"]),
        ("Load ~ e(temperature, d=6):day_type_week", ["te(s(temperature,", "c(day_type_week,"]),
        ("Load ~ temperature:day_type_week", ["te(l(temperature),", "c(day_type_week,"]),
    ],
)
def test_an_interaction_written_with_a_colon(formula, written):
    frame = _load()
    model = _fit(formula, frame, basis="s")
    for piece in written:
        assert piece in _compiled(model)
    mean = model.predict_mean(frame)
    assert np.isfinite(mean).all() and model.edf() > 1.0
    assert list(model.decompose(frame).columns) == ["intercept", f"effect_{formula.split('~ ')[1]}"]


def test_the_category_by_category_interaction_finds_the_joint_effect():
    frame = _load()
    with_term = _fit("Load ~ e(temperature) + e(toy, cyclic=True) + day_type_week + trend + period_holiday:day_type_jf", frame)
    without = _fit("Load ~ e(temperature) + e(toy, cyclic=True) + day_type_week + trend", frame)
    y = frame["Load"].to_numpy()
    assert np.mean((with_term.predict_mean(frame) - y) ** 2) < 0.7 * np.mean((without.predict_mean(frame) - y) ** 2)


def _grouped_curves(n=800, values=11, seed=0):
    rng = np.random.default_rng(seed)
    x, g = rng.integers(0, values, n), rng.integers(0, 6, n)
    frame = pd.DataFrame({"x": x, "g": g, "year": 1970 + 10 * rng.integers(0, 4, n)})
    frame["y"] = np.sin(0.6 * x + g) * (1 + 0.3 * g) + 0.2 * rng.standard_normal(n)
    return frame


@pytest.mark.parametrize("values", [3, 4, 11, 12])
@pytest.mark.parametrize("formula", ["y ~ te(e(x), c(g))", "y ~ e(x):g", "y ~ e(x):c(g)"])
def test_an_e_factor_over_a_few_valued_integer_is_a_smooth(values, formula):
    frame = _grouped_curves(values=values)
    compiled = compile_tam_formula(formula, frame, "s")[0]
    k = 3 if values <= 4 else 7  # the default size follows the distinct values
    assert compiled.startswith(f"y ~ te(s(x, k={k}, extrapolate='constant', placement='quantile'), c(g")
    assert compile_tam_formula("y ~ e(x)", frame, "s")[0] == f"y ~ s(x, k={k}, extrapolate='constant', placement='quantile')"  # as on its own
    model = ta.TAMv1(formula, basis="s").fit(frame)
    written = ta.TAMv1(f"y ~ te(s(x, k={k}, placement='quantile'), c(g))", basis="s").fit(frame)
    assert model.edf() == pytest.approx(written.edf(), rel=0.1)
    assert not model.summary()["degradations"]


@pytest.mark.parametrize("formula", ["y ~ te(e(x, d=8), c(g))", "y ~ e(x, d=8):c(g)", "y ~ te(e(x), c(g), d=8)"])
def test_the_size_of_an_e_factor_is_kept(formula):
    assert compile_tam_formula(formula, _grouped_curves(), "s")[0] == "y ~ te(s(x, k=5, extrapolate='constant', placement='quantile'), c(g))"


def test_whole_year_codes_do_not_make_a_huge_tensor():
    for formula in ("y ~ te(e(x), e(year))", "y ~ te(e(x, d=6), e(year, d=4))"):
        compiled = compile_tam_formula(formula, _grouped_curves(), "s")[0]
        assert "c(" not in compiled and compiled.startswith("y ~ te(s(x,") and "s(year," in compiled


def test_a_binary_or_text_e_factor_stays_a_category():
    frame = _grouped_curves().assign(flag=lambda d: d["g"] % 2, name=lambda d: d["g"].map("g{}".format))
    assert "c(flag, topo='nominal'" in compile_tam_formula("y ~ te(e(x), e(flag))", frame, "s")[0]
    assert "c(name, topo='nominal'" in compile_tam_formula("y ~ e(x):e(name)", frame, "s")[0]


def test_negative_codes():
    rng = np.random.default_rng(2)
    n = 600
    level = rng.integers(-3, 4, n)
    frame = pd.DataFrame({"level": level, "x": rng.normal(size=n)})
    frame["y"] = (level**2).astype(float) + 0.1 * rng.normal(size=n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ta.TAMv1("y ~ x + level").fit(frame)
    assert np.sqrt(np.mean((model.predict_mean(frame) - frame["y"]) ** 2)) < 0.3
