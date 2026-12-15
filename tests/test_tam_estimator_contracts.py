# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Contracts of the estimators: what their reports and side options return."""

import warnings

import numpy as np
import pandas as pd
import pytest

from tam import sTAM

warnings.filterwarnings("ignore")


def _frame(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x, z = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
    g = rng.choice(list("abc"), n)
    y = np.sin(4 * x) + 0.5 * x + z + (g == "b") * x + 0.1 * rng.standard_normal(n)
    return pd.DataFrame({"x": x, "z": z, "g": g, "o": rng.uniform(0, 1, n), "y": y})


@pytest.mark.parametrize("basis", ["s", "classic", "l"])
@pytest.mark.parametrize(
    "formula",
    ["y ~ x + e(x)", "y ~ l(x) + s(x)", "y ~ x + l(x) + e(z)", "y ~ e(x) + e(x):g + c(g)", "y ~ e(x) + te(x, z) + offset(o)"],
)
def test_decompose_adds_up_to_the_mean_when_terms_share_a_feature(formula, basis):
    if basis == "l" and "te(" in formula:
        pytest.skip("te() of bare columns keeps its own factors under the linear basis")
    df = _frame()
    model = sTAM(formula, basis=basis).fit(df)
    parts = model.decompose(df)
    effects = parts[[c for c in parts.columns if c.startswith("effect_")]]
    total = effects.sum(axis=1) + parts["intercept"]
    np.testing.assert_allclose(total, model.predict_mean(df), atol=1e-6)
    assert float(effects.std().sum()) > 0.1


def test_decompose_gives_each_term_on_one_feature_its_own_column():
    df = _frame()
    parts = sTAM("y ~ l(x) + s(x) + e(z)", basis="s").fit(df).decompose(df)
    assert parts["effect_l(x)"].std() > 0 and parts["effect_s(x)"].std() > 0


def test_scale_decomposition_with_terms_on_one_feature_is_not_empty():
    df = _frame(600)
    df["y"] += df["x"] * np.random.default_rng(1).standard_normal(len(df))
    model = sTAM({"mu": "y ~ e(x)", "sigma": "~ l(x) + s(x)"}, basis="s").fit(df)
    if model.scale_mode_ != "heteroscedastic":
        pytest.skip("no scale head")
    parts = model.decompose(df, head="sigma")
    assert float(parts[["effect_l(x)", "effect_s(x)"]].std().sum()) > 0


def test_grid_criterion_fits_the_model_it_returns():
    df = _frame(300)
    model = sTAM(
        "y ~ s(x, k='grid_k') + e(z)", basis="s", criterion="grid", engine_kwargs={"grid_search_config": {"grid_k": [5, 8]}}
    ).fit(df.iloc[:180], val_data=df.iloc[180:220])
    assert model.degradations_ == []
    assert np.isfinite(model.predict_mean(df.iloc[220:])).all()
    assert "grid_k" not in " ".join(model.compiled_formulas_.values())
    assert np.abs(df["y"].iloc[220:] - model.predict_mean(df.iloc[220:])).mean() < 0.35


@pytest.mark.parametrize(("rows", "distributional"), [(80, True), (80, False), (300, False)])
@pytest.mark.filterwarnings("ignore:Direct fitting with `distributional=False`:UserWarning")
def test_gamma_with_a_constant_scale_is_a_gamma_law(rows, distributional):
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 1, 600)
    mean = np.exp(1.0 + x)
    df = pd.DataFrame({"x": x, "y": rng.gamma(4.0, mean / 4.0)})
    model = sTAM("y ~ s(x, k=6)", basis="s", family="gamma", distributional=distributional).fit(df.iloc[:rows])
    test = df.iloc[400:]
    mu = model.predict_mean(test)
    np.testing.assert_allclose(model.cdf(test, y=0.0), 0.0, atol=1e-12)
    assert 0.52 < model.cdf(test, y=mu).mean() < 0.62  # a gamma law has more than half its mass below its mean
    if not distributional:  # quantiles then come from the expectile fits, not from the law
        return
    q = model.predict_quantiles(test, taus=[0.001, 0.05, 0.5, 0.95]).to_numpy()
    assert (q > 0).all()
    assert np.mean(q[:, 2] < mu) == 1.0  # and its median lies below the mean
    assert 0.75 < np.mean((test["y"] > q[:, 1]) & (test["y"] <= q[:, 3])) < 0.99
    np.testing.assert_allclose(model.cdf(test, y=q[:, 1]), 0.05, atol=1e-6)
    relative = model.predict(test)["sigma"].to_numpy() / mu
    assert 0.3 < relative.mean() < 0.8  # the law has a coefficient of variation of 0.5


def test_crps_of_one_basis_with_a_transform_in_the_scale_head_is_in_the_units_of_the_target():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 600)
    df = pd.DataFrame({"x": x, "y": np.exp(5 + x + 0.3 * rng.standard_normal(600))})
    model = sTAM(
        "y ~ s(x)", basis="s", distributional=True, engine_kwargs={"dist_kwargs": {"target_transform": "log"}}
    ).fit(df.iloc[:450])
    test = df.iloc[450:]
    error = np.abs(test["y"] - model.predict_mean(test)).mean()
    assert 0.3 * error < model.crps(test).mean() < 1.5 * error


@pytest.mark.parametrize("strategy", ["auto", "select"])
def test_an_empty_validation_frame_is_refused_with_its_name(strategy):
    df = _frame(200)
    with pytest.raises(ValueError, match="val_data has no row"):
        sTAM("y ~ e(x)", strategy=strategy).fit(df, val_data=df.iloc[:0])


def _dated(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(5)
    x = rng.uniform(0, 1, n)
    level = np.where(np.arange(n) < int(0.8 * n), 1.0, 30.0)  # the last fifth, the validation rows, is much larger
    return pd.DataFrame({"day": pd.date_range("2000-01-01", periods=n), "x": x, "y": level * np.exp(x + 0.2 * rng.standard_normal(n))})


def test_the_internal_holdout_fits_the_target_transform_on_the_training_rows():
    df = _dated()
    kwargs = {"date_col": "day", "target_transform": "boxcox"}
    held = sTAM("y ~ e(x)", strategy="holdout", **kwargs).fit(df)
    alone = sTAM("y ~ e(x)", basis="s", **kwargs).fit(df.iloc[:320])
    assert held.transform_params_ == alone.transform_params_
    refitted = sTAM("y ~ e(x)", strategy="holdout_refit", **kwargs).fit(df)
    assert refitted.transform_params_ == sTAM("y ~ e(x)", basis="s", **kwargs).fit(df).transform_params_


def test_a_disjoint_validation_frame_leaves_refit_on_full_false():
    df = _frame(300)
    model = sTAM("y ~ e(x)", strategy="holdout").fit(df.iloc[:200], val_data=df.iloc[200:], refit_on_full=True)
    assert model.summary()["refit_on_full"] is False


@pytest.mark.parametrize("placement", ["uniform", "quantile"])
def test_the_summary_says_where_the_knots_were_placed(placement):
    assert sTAM("y ~ e(x)", basis="s", placement=placement).fit(_frame(100)).summary()["placement"] == placement


def test_a_frame_with_nothing_left_to_encode_is_not_copied():
    df = _frame(100)
    model = sTAM("y ~ e(x) + c(g)", basis="s").fit(df)
    encoded = model.codec_.encode(df)
    assert encoded is not df and model.codec_.encode(encoded) is encoded


def test_an_ordered_holdout_of_an_unsorted_frame_is_cut_by_date():
    from tam.estimators._splitting import split_train_val

    df = _frame(100).assign(day=pd.date_range("2000-01-01", periods=100))
    shuffled = df.sample(frac=1.0, random_state=0)
    train, val, _ = split_train_val(shuffled, "y", "l2", 2, 0.2, None, "day", 0, None)
    assert len(val) == 20 and train["day"].max() < val["day"].min()


@pytest.mark.parametrize(
    "term",
    [
        "p(x, deg=8, cyclic=True, cyclic_order=2)",
        "p(x, deg=5, cyclic=True, cyclic_order=2)",
        "p(x, deg=6, cyclic=True)",
        "s(x, k=12, deg=5, cyclic=True)",
        "s(x, k=9, p=5, cyclic=True)",
    ],
)
def test_halving_the_dimensions_of_a_cyclic_term_keeps_it_buildable(term):
    from tam.estimators.formula_compiler import degrade_formula
    from tam.model.additive import StaticTAM

    df = _frame(200)
    halved = degrade_formula(f"y ~ {term}", "halve_dimensions")
    StaticTAM(halved).fit(df)


@pytest.mark.parametrize(("basis", "keys"), [("p", "cyclic_order=2"), ("s", "p=5")])
def test_a_small_cyclic_e_term_is_raised_to_what_the_basis_needs(basis, keys):
    from tam.estimators.formula_compiler import compile_tam_formula
    from tam.model.additive import StaticTAM

    df = _frame(200)
    compiled, _ = compile_tam_formula(f"y ~ e(x, d=2, cyclic=True, {keys})", df, basis)
    StaticTAM(compiled).fit(df)


@pytest.mark.parametrize("distributional", [True, False])
def test_negative_binomial_deviances_use_the_fitted_dispersion(distributional, monkeypatch):
    from tam.estimators import otam, stam

    seen = []

    def spy(module):
        original = module.unit_deviance

        def record(y, mu, *args, **kwargs):
            if kwargs.get("family") == "negative_binomial":
                seen.append(kwargs.get("dispersion"))
            return original(y, mu, *args, **kwargs)

        monkeypatch.setattr(module, "unit_deviance", record)

    spy(otam)
    spy(stam)
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 600)
    mean = np.exp(1.0 + x)
    df = pd.DataFrame({"x": x, "y": rng.negative_binomial(2.0, 2.0 / (2.0 + mean)).astype(float)})
    strategy = "auto" if distributional else "select"
    model = sTAM(
        "y ~ e(x)", family="negative_binomial", strategy=strategy, distributional=distributional, quantiles=distributional
    ).fit(df)
    fitted = np.median([m._reweighting_strategy_.dispersion for m in model.location_models_.values()])
    assert seen and all(value is not None for value in seen)
    np.testing.assert_allclose(seen, fitted, rtol=0.2)  # the dispersion of the data is 0.5, not the 1.0 or 0.1 of a default
    assert len(set(seen[-2:])) == 1  # one dispersion for all the bases or candidates that are compared
