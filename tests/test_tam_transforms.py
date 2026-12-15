# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from tam import TAM
from tam.estimators._transforms import (
    TARGET_TRANSFORMS,
    check_domain,
    mean_to_response,
    scale_to_response,
    to_model_scale,
    to_response_scale,
)

pytestmark = pytest.mark.filterwarnings("ignore::tam.common.exceptions.TAMExtrapolationWarning")


def _model(formula="y ~ e(x)", **kwargs) -> TAM:
    settings = dict(method="static", basis="s", formula=formula, criterion="reml")
    settings.update(kwargs)
    return TAM(**settings)


# --- the maps -----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", TARGET_TRANSFORMS)
def test_forward_and_inverse_maps_round_trip(kind):
    rng = np.random.default_rng(0)
    y = rng.uniform(0.5, 50.0, size=40)
    ref = rng.uniform(1.0, 20.0, size=40)
    z = to_model_scale(y, ref, kind)
    np.testing.assert_allclose(to_response_scale(z, ref, kind), y, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("kind", TARGET_TRANSFORMS)
def test_inverse_map_is_increasing_in_the_modelled_target(kind):
    ref = np.full(50, 7.0)
    z = np.linspace(-1.5, 1.5, 50)
    assert np.all(np.diff(to_response_scale(z, ref, kind)) > 0.0)


def test_moments_of_the_log_normal_and_of_the_affine_maps():
    mu, sigma = np.array([0.3, 1.0]), np.array([0.4, 0.8])
    ref = np.array([5.0, 9.0])
    np.testing.assert_allclose(mean_to_response(mu, sigma, None, "log"), np.exp(mu + sigma**2 / 2.0))
    np.testing.assert_allclose(mean_to_response(mu, sigma, None, "log1p"), np.exp(mu + sigma**2 / 2.0) - 1.0)
    np.testing.assert_allclose(scale_to_response(mu, sigma, None, "log"), np.sqrt(np.expm1(sigma**2)) * np.exp(mu + sigma**2 / 2.0))
    np.testing.assert_allclose(mean_to_response(mu, sigma, ref, "growth"), ref * (1.0 + mu))
    np.testing.assert_allclose(scale_to_response(mu, sigma, ref, "growth"), ref * sigma)
    np.testing.assert_allclose(mean_to_response(mu, sigma, ref, "level"), ref + mu)
    np.testing.assert_allclose(scale_to_response(mu, sigma, ref, "level"), sigma)


def test_domain_errors_count_the_rows_that_fail():
    with pytest.raises(ValueError, match="2 training row"):
        check_domain(np.array([1.0, 0.0, -2.0]), None, "log", "training")
    with pytest.raises(ValueError, match="1 predict row"):
        check_domain(np.array([1.0, 2.0]), np.array([1.0, 0.0]), "growth", "predict")


# --- defaults are unchanged -----------------------------------------------------------------------------------------------


def _hetero_frame(n=300, seed=3):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, size=n)
    return pd.DataFrame({"x": x, "y": 2.0 + np.sin(4.0 * x) + (0.1 + 0.3 * x) * rng.normal(size=n)})


def test_explicit_defaults_are_identical_to_omitting_the_new_arguments():
    train = _hetero_frame()
    test = _hetero_frame(n=60, seed=4)
    omitted = _model().fit(train).predict(test)
    explicit = _model(target_transform="none", transform_ref=None, scale_by_group=False).fit(train).predict(test)
    np.testing.assert_array_equal(omitted.to_numpy(float), explicit.to_numpy(float))


# --- log on log-normal data -------------------------------------------------------------------------------------------------


def test_log_transform_recovers_the_mean_and_the_quantiles_of_log_normal_data():
    rng = np.random.default_rng(5)

    def draw(n):
        x = rng.uniform(0.0, 1.0, size=n)
        return pd.DataFrame({"x": x, "y": np.exp(1.0 + 1.2 * x + 0.5 * rng.normal(size=n))})

    train, test = draw(3000), draw(20000)
    model = _model(target_transform="log", transform_kwargs={"mean_correction": True}).fit(train)
    pred = model.predict(test)
    assert abs(pred["y_pred"].mean() / test["y"].mean() - 1.0) < 0.02
    for tau, col in ((0.1, "q_10"), (0.9, "q_90")):
        assert abs(float((test["y"] < pred[col]).mean()) - tau) < 0.03
    assert np.all(pred["y_pred"] > 0.0) and np.all(pred["sigma"] > 0.0) and np.all(pred["q_05"] > 0.0)


def test_log_transform_cdf_is_the_cdf_of_the_log_and_zero_below_the_support():
    train = _hetero_frame()
    train["y"] = np.exp(train["y"])
    model = _model(target_transform="log").fit(train)
    frame = train.iloc[:5]
    median = model.predict_quantiles(frame, taus=[0.5]).to_numpy(float)[:, 0]
    cdf = model.cdf(frame, median)
    assert np.all(np.abs(cdf - 0.5) < 0.1)
    assert np.all(model.cdf(frame, np.zeros(5)) == 0.0)


def _log_frame():
    train = _hetero_frame()
    return train.assign(y=np.exp(train["y"] / 4.0))


@pytest.mark.parametrize("kind", ["log", "log1p"])
def test_the_point_of_a_log_target_is_the_back_transformed_model_scale_mean_by_default(kind):
    train = _log_frame()
    model = _model(target_transform=kind).fit(train)
    inner = model.estimator_
    mu = inner._z_predict_mean(train)
    back = np.exp(mu) if kind == "log" else np.expm1(mu)
    np.testing.assert_allclose(model.predict_mean(train), back, rtol=1e-12)
    corrected = _model(target_transform=kind, transform_kwargs={"mean_correction": True}).fit(train)
    assert np.all(corrected.predict_mean(train) > model.predict_mean(train))
    np.testing.assert_array_equal(corrected.predict_quantiles(train).to_numpy(), model.predict_quantiles(train).to_numpy())


def test_the_log_normal_mean_correction_is_capped_by_the_training_residual_variance(monkeypatch):
    train = _log_frame()
    model = _model(target_transform="log", transform_kwargs={"mean_correction": True}).fit(train)
    inner = model.estimator_
    monkeypatch.setattr(inner, "_predict_scale", lambda frame: np.full(len(frame), 100.0))
    residual_variance = float(inner.homoscedastic_scale_["s"]) ** 2
    ceiling = np.exp(inner._z_predict_mean(train) + 0.5 * 10.0 * residual_variance)
    np.testing.assert_allclose(model.predict_mean(train), ceiling, rtol=1e-10)


# --- growth and level -----------------------------------------------------------------------------------------------------------


def _exponential_series():
    rng = np.random.default_rng(6)
    t = np.arange(240, dtype=float)
    y = 100.0 * 1.02**t * (1.0 + 0.002 * rng.normal(size=t.size))
    df = pd.DataFrame({"t": t, "y": y})
    df["ref"] = df["y"].shift(4)
    df = df.iloc[4:].reset_index(drop=True)
    return df.iloc[:196].reset_index(drop=True), df.iloc[196:].reset_index(drop=True)


def test_growth_transform_forecasts_an_exponential_series_where_a_linear_trend_cannot():
    train, test = _exponential_series()
    growth = _model("y ~ t", target_transform="growth", transform_ref="ref").fit(train)
    plain = _model("y ~ t").fit(train)
    mape_growth = float(np.mean(np.abs(growth.predict_mean(test) / test["y"] - 1.0)))
    mape_plain = float(np.mean(np.abs(plain.predict_mean(test) / test["y"] - 1.0)))
    assert mape_growth < 0.01 < mape_plain


def test_level_transform_forecasts_a_random_walk_from_its_reference():
    rng = np.random.default_rng(7)
    y = np.cumsum(rng.normal(size=600))
    df = pd.DataFrame({"t": np.arange(600, dtype=float), "y": y})
    df["ref"] = df["y"].shift(1)
    df = df.iloc[1:].reset_index(drop=True)
    train, test = df.iloc[:400].reset_index(drop=True), df.iloc[400:].reset_index(drop=True)
    model = _model("y ~ t", target_transform="level", transform_ref="ref").fit(train)
    pred = model.predict(test)
    assert abs(float(np.mean(pred["y_pred"] - test["ref"]))) < 0.2
    assert abs(float(pred["sigma"].mean()) - 1.0) < 0.15
    coverage = float(((test["y"] > pred["q_05"]) & (test["y"] < pred["q_95"])).mean())
    assert abs(coverage - 0.9) < 0.06


@pytest.mark.parametrize("kind", ["log", "log1p", "growth", "level"])
def test_back_transformed_quantiles_do_not_cross(kind):
    rng = np.random.default_rng(8)
    n = 300
    x = rng.uniform(0.0, 1.0, size=n)
    df = pd.DataFrame({"x": x, "ref": rng.uniform(5.0, 10.0, size=n)})
    df["y"] = df["ref"] * np.exp(0.2 * x + 0.1 * rng.normal(size=n))
    extra = {"transform_ref": "ref"} if kind in ("growth", "level") else {}
    model = _model(target_transform=kind, **extra).fit(df.iloc[:240].reset_index(drop=True))
    q = model.predict_quantiles(df.iloc[240:], taus=[0.05, 0.25, 0.5, 0.75, 0.95]).to_numpy(float)
    assert np.all(np.diff(q, axis=1) >= 0.0)


# --- errors --------------------------------------------------------------------------------------------------------------------------------


def test_invalid_arguments_raise():
    with pytest.raises(ValueError, match="target_transform"):
        _model(target_transform="sqrt")
    with pytest.raises(ValueError, match="transform_ref"):
        _model(target_transform="growth")
    with pytest.raises(ValueError, match="group_col"):
        _model(scale_by_group=True)
    train = _hetero_frame()
    with pytest.raises(ValueError, match="strictly positive"):
        _model(target_transform="log").fit(train.assign(y=train["y"] - 10.0))
    with pytest.raises(ValueError, match="transform_ref"):
        _model(target_transform="level", transform_ref="missing").fit(train)
    bad_ref = train.assign(ref=-1.0)
    with pytest.raises(ValueError, match="transform_ref > 0"):
        _model(target_transform="growth", transform_ref="ref").fit(bad_ref)


def test_the_reference_must_be_present_when_predicting():
    train = _hetero_frame().assign(ref=5.0)
    model = _model(target_transform="level", transform_ref="ref").fit(train)
    with pytest.raises(ValueError, match="transform_ref"):
        model.predict(train.drop(columns="ref"))


# --- panel scaling --------------------------------------------------------------------------------------------------------------------


def _panel(n_per=150, seed=9):
    rng = np.random.default_rng(seed)
    frames = []
    for name, scale in (("small", 1.0), ("large", 1000.0)):
        x = rng.uniform(0.0, 1.0, size=n_per)
        y = scale * (3.0 + np.sin(4.0 * x) + 0.05 * rng.normal(size=n_per))
        frames.append(pd.DataFrame({"g": name, "x": x, "y": y}))
    return pd.concat(frames, ignore_index=True)


def test_panel_scaling_puts_every_group_on_the_same_scale_and_maps_the_outputs_back():
    df = _panel()
    test = df.sample(frac=0.3, random_state=1).reset_index(drop=True)
    train = df.drop(df.sample(frac=0.3, random_state=1).index).reset_index(drop=True)
    model = _model("y ~ e(x)", group_col="g", scale_by_group=True).fit(train)
    estimator = model.estimator_

    # Fit side: each group's modelled target has a mean absolute value of 1, and the factor is that group's own.
    modelled = estimator._to_model_frame(train, "y", "training")
    for g in ("small", "large"):
        mask = (train["g"] == g).to_numpy()
        assert abs(float(np.abs(modelled["y"][mask]).mean()) - 1.0) < 1e-9
        assert abs(estimator.group_scale_[g] / float(np.abs(train["y"][mask]).mean()) - 1.0) < 1e-9
    assert estimator.group_scale_["large"] > 500.0 * estimator.group_scale_["small"]

    # Output side: everything comes back on the response scale of its own group.
    pred = model.predict(test)
    for g in ("small", "large"):
        mask = (test["g"] == g).to_numpy()
        rel = float(np.sqrt(np.mean((pred["y_pred"][mask] - test["y"][mask]) ** 2)) / test["y"][mask].mean())
        assert rel < 0.08
    big, small = (test["g"] == "large").to_numpy(), (test["g"] == "small").to_numpy()
    assert float(pred["sigma"][big].mean()) > 100.0 * float(pred["sigma"][small].mean())
    assert np.all(pred["q_05"] < pred["q_50"]) and np.all(pred["q_50"] < pred["q_95"])


def test_panel_scaling_does_not_change_a_model_that_is_already_scale_equivariant():
    """A grouped StaticTAM fits each group on its own, so rescaling a group changes nothing but the units."""
    df = _panel()
    scaled = _model("y ~ e(x)", group_col="g", scale_by_group=True).fit(df)
    plain = _model("y ~ e(x)", group_col="g").fit(df)
    np.testing.assert_allclose(scaled.predict_mean(df), plain.predict_mean(df), rtol=1e-9, atol=1e-7)


def test_an_unseen_group_level_is_refused_by_the_engine_and_has_a_global_factor_otherwise():
    df = _panel()
    model = _model("y ~ e(x)", group_col="g", scale_by_group=True).fit(df)
    new = df.iloc[:10].assign(g="new")
    # The engine refuses a group level it never saw, so the error comes from there.
    with pytest.warns(UserWarning, match="unseen group"), pytest.raises(ValueError, match="not seen in training"):
        model.predict_mean(new)
    # The scaling layer itself falls back to the global factor and says so.
    estimator = model.estimator_
    with pytest.warns(UserWarning, match="unseen group"):
        factor = estimator._group_factor(new, warn=True)
    np.testing.assert_allclose(factor, estimator.global_scale_)
    known = estimator._group_factor(df.iloc[:10], warn=True)
    assert np.all(known != estimator.global_scale_)


def test_summary_reports_the_transform_settings():
    train = _hetero_frame().assign(ref=5.0)
    info = _model(target_transform="level", transform_ref="ref").fit(train).summary()
    assert info["target_transform"] == "level" and info["transform_ref"] == "ref" and info["scale_by_group"] is False
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert _model().fit(train).summary()["target_transform"] == "none"


# --- asinh, logit and boxcox: one path with the engine -------------------------------------------------------------------------------

from tam.estimators._transforms import ALL_TARGET_TRANSFORMS, PARAMETRIC_TRANSFORMS  # noqa: E402
from tam.model.statistics.estimation import _target_transform as _engine  # noqa: E402


def test_the_eight_transforms_are_the_five_closed_forms_and_the_three_of_the_engine():
    assert set(ALL_TARGET_TRANSFORMS) == {"none", "log", "log1p", "growth", "level", "asinh", "logit", "boxcox"}
    assert PARAMETRIC_TRANSFORMS == ("asinh", "logit", "boxcox")


@pytest.mark.parametrize("kind", ["none", "log", "log1p", "asinh", "logit", "boxcox"])
def test_engine_transforms_round_trip_and_increase(kind):
    rng = np.random.default_rng(10)
    y = rng.uniform(0.2, 9.0, size=60)
    params = _engine.estimate_params(kind, y)
    z = to_model_scale(y, None, kind, params)
    np.testing.assert_allclose(to_response_scale(z, None, kind, params), y, rtol=1e-10, atol=1e-10)
    grid = np.linspace(float(z.min()), float(z.max()), 80)
    assert np.all(np.diff(to_response_scale(grid, None, kind, params)) > 0.0)


@pytest.mark.parametrize("kind", ["log", "log1p", "asinh", "logit", "boxcox"])
def test_the_first_derivative_of_the_inverse_matches_a_finite_difference(kind):
    y = np.random.default_rng(11).uniform(0.5, 6.0, size=50)
    params = _engine.estimate_params(kind, y)
    z = _engine.forward(kind, params, y)
    h = 1e-6
    numeric = (_engine.inverse(kind, params, z + h) - _engine.inverse(kind, params, z - h)) / (2.0 * h)
    np.testing.assert_allclose(_engine.first_derivative(kind, params, z), numeric, rtol=1e-5)


def test_the_delta_method_scale_of_asinh_logit_and_boxcox():
    mu, sigma = np.array([0.2, -0.4, 0.9]), np.array([0.05, 0.1, 0.02])
    for kind, params in (
        ("asinh", {"centre": 1.0, "scale": 2.0}),
        ("logit", {"bounds": (0.0, 10.0)}),
        ("boxcox", {"shift": 0.0, "lam": 0.5}),
    ):
        expected = np.abs(_engine.first_derivative(kind, params, mu)) * sigma
        np.testing.assert_allclose(scale_to_response(mu, sigma, None, kind, params), expected)
    low, high = 0.0, 10.0
    s = 1.0 / (1.0 + np.exp(-mu))
    np.testing.assert_allclose(
        scale_to_response(mu, sigma, None, "logit", {"bounds": (low, high)}), (high - low) * s * (1.0 - s) * sigma
    )


def test_transform_kwargs_are_stored_and_checked():
    train = _hetero_frame()
    model = _model(target_transform="boxcox", transform_kwargs={"lam": 0.5}).fit(train)
    assert model.transform_params_ == {"shift": 0.0, "lam": 0.5}
    assert model.summary()["transform_params"] == {"shift": 0.0, "lam": 0.5}
    logit = _model(target_transform="logit", transform_kwargs={"bounds": (0.0, 10.0)}).fit(train)
    assert logit.transform_params_["bounds"] == (0.0, 10.0)
    with pytest.raises(ValueError, match="do not apply"):
        _model(target_transform="log", transform_kwargs={"lam": 0.5})
    with pytest.raises(ValueError, match="transform_kwargs"):
        _model(target_transform="growth", transform_ref="ref", transform_kwargs={"shift": 1.0})
    with pytest.raises(ValueError, match="outside the bounds"):
        _model(target_transform="logit", transform_kwargs={"bounds": (0.0, 1.0)}).fit(train)


@pytest.mark.parametrize("kind", ["asinh", "logit", "boxcox"])
def test_the_new_transforms_give_non_crossing_quantiles_and_a_finite_mean_and_scale(kind):
    rng = np.random.default_rng(12)
    n = 400
    x = rng.uniform(0.0, 1.0, size=n)
    train = pd.DataFrame({"x": x, "y": np.exp(0.5 + x + 0.3 * rng.normal(size=n))})
    model = _model(target_transform=kind).fit(train.iloc[:300].reset_index(drop=True))
    test = train.iloc[300:]
    q = model.predict_quantiles(test, taus=[0.05, 0.25, 0.5, 0.75, 0.95]).to_numpy(float)
    assert np.all(np.diff(q, axis=1) >= 0.0)
    out = model.predict(test)
    assert np.all(np.isfinite(out["y_pred"])) and np.all(out["sigma"] > 0.0)


@pytest.mark.parametrize("kind", ["asinh", "boxcox"])
def test_the_quantiles_of_asinh_and_boxcox_are_calibrated_on_data_from_that_transform(kind):
    rng = np.random.default_rng(13)

    def draw(n):
        x = rng.uniform(0.0, 1.0, size=n)
        z = 1.0 + 0.8 * x + 0.3 * rng.normal(size=n)
        y = np.sinh(z) if kind == "asinh" else (1.0 + 0.5 * z) ** 2
        return pd.DataFrame({"x": x, "y": y})

    train, test = draw(3000), draw(10000)
    model = _model(target_transform=kind).fit(train)
    pred = model.predict(test)
    for tau, col in ((0.1, "q_10"), (0.9, "q_90")):
        assert abs(float((test["y"] < pred[col]).mean()) - tau) < 0.04


def test_the_cdf_is_zero_or_one_at_and_beyond_the_domain_bounds_of_logit_and_boxcox():
    train = _hetero_frame()
    logit = _model(target_transform="logit", transform_kwargs={"bounds": (-5.0, 10.0)}).fit(train)
    frame = train.iloc[:6]
    below, above = np.full(6, -5.0), np.full(6, 10.0)
    assert np.all(logit.cdf(frame, below) == 0.0) and np.all(logit.cdf(frame, below - 3.0) == 0.0)
    assert np.all(logit.cdf(frame, above) == 1.0) and np.all(logit.cdf(frame, above + 3.0) == 1.0)
    positive = train.assign(y=np.exp(train["y"]))
    boxcox = _model(target_transform="boxcox", transform_kwargs={"shift": 1.0}).fit(positive)
    frame = positive.iloc[:6]
    for value in (-1.0, -4.0):
        assert np.all(boxcox.cdf(frame, np.full(6, value)) == 0.0)
    inner = boxcox.cdf(frame, positive["y"].iloc[:6].to_numpy())
    assert np.all(np.isfinite(inner)) and np.all((inner >= 0.0) & (inner <= 1.0))


def test_log_with_a_shift_accepts_non_positive_targets_and_maps_cdf_at_the_bound():
    train = _hetero_frame()
    model = _model(target_transform="log", transform_kwargs={"shift": 20.0}).fit(train.assign(y=train["y"] - 5.0))
    frame = train.iloc[:5]
    assert np.all(model.cdf(frame, np.full(5, -20.0)) == 0.0)
    assert np.all(np.isfinite(model.predict_mean(frame)))
