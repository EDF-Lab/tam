# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""``tweedie`` strings, the gamma location-scale law and the binary CRPS of ``TAMv1``."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from tam.estimators import TAMv1
from tam.estimators._gamma import gamma_crps
from tam.estimators._tweedie import estimate_power


def _tweedie_sample(n, power, seed=0, phi=0.8):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    mu = np.exp(0.7 + np.sin(5 * x))
    jumps = rng.poisson(mu ** (2 - power) / (phi * (2 - power)))
    scale = phi * (power - 1) * mu ** (power - 1)
    y = np.where(jumps > 0, rng.gamma(np.maximum(jumps, 1) * (2 - power) / (power - 1), scale), 0.0)
    return pd.DataFrame({"x": x, "y": y}), mu


@pytest.mark.parametrize("power", [1.25, 1.65])
def test_the_power_is_recovered_from_the_data(power):
    data, mu = _tweedie_sample(3000, power)
    assert abs(estimate_power(data["y"].to_numpy(), mu) - power) < 0.08


def test_a_written_power_is_used():
    data, _ = _tweedie_sample(400, 1.3)
    model = TAMv1("y ~ e(x)", basis="s", family="tweedie(1.326)").fit(data)
    assert model.summary()["tweedie_power"] == pytest.approx(1.326)
    same = TAMv1("y ~ e(x)", basis="s", family="tweedie", engine_kwargs={"loss_kwargs": {"power": 1.326}}).fit(data)
    assert np.allclose(model.predict_mean(data), same.predict_mean(data))


def test_tweedie_alone_estimates_the_power():
    data, _ = _tweedie_sample(1500, 1.3)
    model = TAMv1("y ~ e(x)", family="tweedie").fit(data.iloc[:1100], val_data=data.iloc[1100:])
    assert 1.15 < model.summary()["tweedie_power"] < 1.45


def test_two_different_powers_are_refused():
    with pytest.raises(ValueError, match="power"):
        TAMv1("y ~ e(x)", family="tweedie(1.3)", engine_kwargs={"loss_kwargs": {"power": 1.6}})


@pytest.mark.parametrize("family", ["tweedie()", "tweedie(2.4)", "tweedie(a)"])
def test_a_bad_tweedie_string_is_refused(family):
    with pytest.raises(ValueError):
        TAMv1("y ~ e(x)", family=family)


def test_gamma_crps_matches_the_integral():
    y, shape, scale = np.array([0.1, 1.0, 4.0]), np.array([0.7, 2.0, 5.0]), np.array([1.5, 0.5, 1.0])
    grid = np.linspace(0, 80, 400001)
    exact = [np.trapezoid((stats.gamma.cdf(grid, a, scale=b) - (grid >= v)) ** 2, grid) for v, a, b in zip(y, shape, scale)]
    assert np.allclose(gamma_crps(y, shape, scale), exact, atol=2e-4)


@pytest.mark.parametrize("basis", ["s", "s|p"])
def test_gamma_distributional_has_positive_support(basis):
    rng = np.random.default_rng(5)
    x = rng.uniform(0, 1, 500)
    mu = np.exp(0.5 + np.sin(6 * x))
    data = pd.DataFrame({"x": x, "y": rng.gamma(0.8, mu / 0.8)})
    model = TAMv1("y ~ e(x)", basis=basis, family="gamma").fit(data.iloc[:350], val_data=data.iloc[350:420])
    test = data.iloc[420:]
    q = model.predict_quantiles(test, taus=[0.01, 0.05, 0.5, 0.95]).to_numpy()
    assert np.all(q >= 0.0) and np.all(np.diff(q, axis=1) >= 0.0)
    assert np.all(model.cdf(test, y=0.0) == 0.0)
    crps = model.crps(test)
    assert np.all(np.isfinite(crps)) and np.all(crps >= 0.0)
    assert 0.8 < np.mean(test["y"].to_numpy() <= model.predict_quantile(test, 0.9)) <= 1.0


@pytest.mark.parametrize("basis", ["s", "classic"])
def test_binomial_crps_is_the_brier_score_of_the_predictive_probability(basis):
    rng = np.random.default_rng(6)
    x = rng.uniform(0, 1, 500)
    data = pd.DataFrame({"x": x, "y": rng.binomial(1, 1 / (1 + np.exp(-2 * np.sin(6 * x)))).astype(float)})
    model = TAMv1("y ~ e(x)", basis=basis, family="binomial").fit(data.iloc[:350], val_data=data.iloc[350:420])
    test = data.iloc[420:]
    observed = test["y"].to_numpy()
    probability = 1.0 - model.cdf(test, y=0.0)
    assert np.allclose(model.crps(test.drop(columns="y"), y=observed), (observed - probability) ** 2)
