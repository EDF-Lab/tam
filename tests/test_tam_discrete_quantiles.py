# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Quantiles of a count or binary target: integers, from the exact pooled distribution function of the bases."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from tam import oTAM, sTAM
from tam.estimators.otam import CRPS_TAUS_19, invert_mixture_cdf, tau_col

LEVELS = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)


def _frame(kind: str, n: int = 2400, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, n)
    if kind == "poisson":
        y = rng.poisson(np.exp(1.2 + 0.8 * np.sin(2.0 * x)))
    elif kind == "negative_binomial":
        mean = np.exp(1.5 + 0.6 * x)
        y = rng.negative_binomial(2.0, 2.0 / (2.0 + mean))
    else:
        y = rng.binomial(1, 0.5 + 0.35 * np.sin(2.5 * x))
    return pd.DataFrame({"x": x, "y": y.astype(float)})


def _pooled(model: sTAM) -> sTAM:
    """Give the three bases the same weight, so that the quantiles come from the pooled distribution."""
    share = {b: 1.0 / 3.0 for b in model.location_models_}
    model.aggregator_.weights_dist_ = dict(share)
    model.weights_["distributional"] = dict(share)
    return model


def _fit(kind: str, frame: pd.DataFrame, rows: int = 1800) -> sTAM:
    model = sTAM("y ~ e(x)", basis="s|f|p", family=kind, distributional=True, quantiles=LEVELS).fit(frame.iloc[:rows])
    return _pooled(model)


@pytest.mark.parametrize("kind", ["poisson", "negative_binomial", "binomial"])
def test_the_blended_quantiles_of_a_discrete_target_are_integers_and_do_not_cross(kind):
    frame = _frame(kind)
    model = _fit(kind, frame)
    q = model.predict_quantiles(frame.iloc[1800:]).to_numpy(float)
    np.testing.assert_array_equal(q, np.round(q))
    assert q.min() >= 0.0
    assert np.all(np.diff(q, axis=1) >= 0.0)
    if kind == "binomial":
        assert q.max() <= 1.0


@pytest.mark.parametrize("kind", ["poisson", "negative_binomial", "binomial"])
def test_a_discrete_quantile_is_the_smallest_integer_that_reaches_the_level(kind):
    frame = _frame(kind)
    model = _fit(kind, frame)
    test = frame.iloc[1800:]
    q = model.predict_quantiles(test).to_numpy(float)
    for j, tau in enumerate(LEVELS):
        k = q[:, j]
        reached = model.cdf(test, k)
        assert np.all(reached >= tau - 1e-9)
        below = model.cdf(test, np.maximum(k - 1.0, -1.0))
        assert np.all((k == 0.0) | (below < tau + 1e-9))


@pytest.mark.parametrize("kind", ["poisson", "negative_binomial", "binomial"])
def test_the_quantiles_of_a_discrete_target_cover_at_the_level_they_state(kind):
    frame = _frame(kind, n=7200)
    model = _fit(kind, frame, rows=2400)
    test = frame.iloc[2400:]
    q = model.predict_quantiles(test).to_numpy(float)
    y = test["y"].to_numpy(float)
    se = np.sqrt(0.25 / len(test))
    for j, tau in enumerate(LEVELS):
        assert np.mean(y <= q[:, j]) >= tau - 4 * se
        assert np.mean(y < q[:, j]) <= tau + 4 * se


def test_the_exact_pooled_distribution_is_inverted_on_the_integers():
    mu = {"a": np.array([0.7, 3.0, 12.0, 40.0]), "b": np.array([1.5, 6.0, 9.0, 55.0])}
    weights = {"a": 0.35, "b": 0.65}
    blend = oTAM(loss_name="poisson")
    blend.weights_dist_ = dict(weights)

    def cdf(b, k):
        return stats.poisson.cdf(np.floor(k), mu[b])

    def provider(b, taus):
        return np.stack([stats.poisson.ppf(t, mu[b]) for t in taus], axis=1)

    got = blend.blend_quantiles(provider, LEVELS, quantile_method="mixture", discrete_cdf=cdf)
    support = np.arange(0, 400)
    for i in range(4):
        pooled = sum(weights[b] * stats.poisson.cdf(support, mu[b][i]) for b in mu)
        for j, tau in enumerate(LEVELS):
            assert got[i, j] == support[np.argmax(pooled >= tau - 1e-12)]


def test_a_continuous_target_does_not_change():
    rng = np.random.default_rng(4)
    x = rng.uniform(-1.0, 1.0, 900)
    frame = pd.DataFrame({"x": x, "y": np.sin(2.0 * x) + 0.3 * rng.standard_normal(900)})
    model = sTAM("y ~ e(x)", basis="s|f|p", distributional=True, quantiles=LEVELS).fit(frame.iloc[:700])
    test = frame.iloc[700:]
    got = model.predict_quantiles(test).to_numpy(float)
    expected = model.aggregator_.blend_quantiles(
        lambda b, taus: model._param_q_grid(b, test, taus), LEVELS, quantile_method=model.quantile_method_
    )
    np.testing.assert_array_equal(got, expected)
    assert not np.all(got == np.round(got))


@pytest.mark.parametrize("kind", ["poisson", "binomial", "l2"])
@pytest.mark.parametrize("basis", ["s", "s|f|p"])
def test_the_quantile_columns_keep_the_order_the_caller_asked_for(kind, basis):
    frame = _frame("poisson" if kind == "l2" else kind, n=600)
    model = sTAM("y ~ e(x)", basis=basis, family="gaussian" if kind == "l2" else kind, distributional=True).fit(frame.iloc[:450])
    test = frame.iloc[450:]
    ordered = model.predict_quantiles(test, taus=[0.1, 0.5, 0.9])
    shuffled = model.predict_quantiles(test, taus=[0.9, 0.1, 0.5])
    assert list(shuffled.columns) == ["q_90", "q_10", "q_50"]
    for column in ordered.columns:
        np.testing.assert_allclose(shuffled[column], ordered[column])


def test_levels_that_round_to_the_same_percent_have_their_own_column():
    assert len({tau_col(t) for t in (0.02, 0.025, 0.005, 0.0049, 0.995, 0.999, 0.99)}) == 7
    assert [tau_col(t) for t in (0.05, 0.5, 0.95)] == ["q_05", "q_50", "q_95"]


def test_the_aggregator_keeps_the_order_of_the_levels_for_every_method():
    rng = np.random.default_rng(0)
    base = {b: rng.normal(m, 1.0, 50) for b, m in (("a", 0.0), ("b", 0.5))}

    def provider(b, taus):
        return np.stack([base[b] + stats.norm.ppf(t) for t in taus], axis=1)

    blend = oTAM(loss_name="l2")
    blend.weights_dist_ = blend.weights_quant_ = {"a": 0.5, "b": 0.5}
    blend.group_weights_dist_ = blend.group_weights_quant_ = {}
    for method in ("parametric", "expectile"):
        ordered = blend.blend_quantiles(provider, (0.1, 0.5, 0.9), quantile_method=method)
        shuffled = blend.blend_quantiles(provider, (0.9, 0.1, 0.5), quantile_method=method)
        np.testing.assert_allclose(shuffled, ordered[:, [2, 0, 1]])
    mixture = invert_mixture_cdf({b: provider(b, CRPS_TAUS_19) for b in base}, np.array([0.5, 0.5]), (0.9, 0.1))
    assert (mixture[:, 0] > mixture[:, 1]).all()


@pytest.mark.parametrize("kind", ["negative_binomial", "tweedie"])
def test_the_distribution_function_of_a_count_or_tweedie_basis_is_exact(kind):
    frame = _frame("poisson" if kind == "tweedie" else kind, n=600)
    model = sTAM("y ~ e(x)", basis="s", family=kind).fit(frame.iloc[:450])
    test = frame.iloc[450:]
    basis = next(iter(model.location_models_))
    location = model.location_models_[basis]
    mu = location.predict(test)["Estimatedy"].to_numpy(float)
    y = test["y"].to_numpy(float)
    law = location._reweighting_strategy_
    if kind == "tweedie":
        expected = law.cdf(y, mu)
    else:
        theta = 1.0 / law.dispersion
        expected = stats.nbinom.cdf(y, theta, theta / (theta + mu))
    np.testing.assert_allclose(model.cdf(test, y), expected, atol=1e-10)
