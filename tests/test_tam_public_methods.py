# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""``predict_quantiles``, ``predict_expectiles``, ``edf`` and the ``expectiles=`` argument of ``TAMv1``."""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from tam.estimators import TAMv1

TAUS = [0.1, 0.5, 0.9]
MESSAGE = (
    "Direct fitting with `distributional=False` estimates asymmetric-L2 expectiles (narrower than nominal quantiles "
    "and without GLM support bounds). For calibrated quantiles and faster fitting, pass `distributional=True` "
    "(optionally with `{'mu': ..., 'sigma': ...}` for heteroscedastic scale); if expectiles are intended, use "
    "`expectiles=...` explicitly."
)


def _frame(n=600, seed=2):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    return pd.DataFrame({"x": x, "z": rng.standard_normal(n), "y": np.sin(6 * x) + 0.4 * rng.standard_normal(n)})


DATA = _frame()
TRAIN, VAL, TEST = DATA.iloc[:400], DATA.iloc[400:500], DATA.iloc[500:]


def _gaussian_expectile(tau):
    low, high = -10.0, 10.0
    for _ in range(80):
        e = 0.5 * (low + high)
        above = stats.norm.pdf(e) - e * stats.norm.sf(e)
        below = stats.norm.pdf(e) + e * stats.norm.cdf(e)
        low, high = (e, high) if tau * above > (1 - tau) * below else (low, e)
    return e


def test_direct_expectiles_with_their_own_argument():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        model = TAMv1("y ~ e(x)", expectiles=TAUS).fit(TRAIN, val_data=VAL)
    got = model.predict_expectiles(TEST)
    assert list(got.columns) == ["e_10", "e_50", "e_90"]
    assert np.all(np.diff(got.to_numpy(), axis=1) >= 0.0)
    assert model.summary()["expectiles"] == TAUS and "expectiles" in model.summary()["weights"]
    # on a Gaussian sample the 0.9 expectile sits well inside the 0.9 quantile
    truth = np.sin(6 * TEST["x"].to_numpy())
    assert abs(np.mean(got["e_90"] - truth) - 0.4 * _gaussian_expectile(0.9)) < 0.08


def test_expectiles_derived_from_the_fitted_distribution():
    model = TAMv1("y ~ e(x)", basis="s").fit(TRAIN)
    derived = model.predict_expectiles(TEST, taus=TAUS)
    mean, sigma = model.predict_mean(TEST), model.predict(TEST)["sigma"].to_numpy()
    for tau, column in zip(TAUS, derived.columns):
        assert np.allclose(derived[column], mean + sigma * _gaussian_expectile(tau), atol=0.02 * sigma.max())


def test_the_all_in_one_fit_agrees_with_the_separate_fits():
    formula = {"mu": "y ~ e(x)", "sigma": "~ e(x)"}
    both = TAMv1(formula, distributional=True, quantiles=TAUS).fit(TRAIN, val_data=VAL)
    mean_only = TAMv1("y ~ e(x)", distributional=False, quantiles=False).fit(TRAIN, val_data=VAL)
    dist_only = TAMv1(formula, mean=False, distributional=True, quantiles=TAUS).fit(TRAIN, val_data=VAL)
    assert not both.expectile_models_
    assert np.allclose(both.predict(TEST)["y_pred"], mean_only.predict(TEST)["y_pred"])
    assert np.allclose(both.crps(TEST), dist_only.crps(TEST))
    assert np.allclose(both.predict_quantiles(TEST), dist_only.predict_quantiles(TEST))


@pytest.mark.parametrize("quantiles", [TAUS, True])
def test_the_direct_path_says_that_it_fits_expectiles(quantiles):
    with pytest.warns(UserWarning) as caught:
        model = TAMv1("y ~ e(x)", basis="s", distributional=False, quantiles=quantiles).fit(TRAIN, val_data=VAL)
    assert [str(w.message) for w in caught if str(w.message).startswith("Direct fitting")] == [MESSAGE]
    assert np.all(np.isfinite(model.predict_quantiles(TEST)))


def test_the_tournament_warns_once():
    with pytest.warns(UserWarning) as caught:
        TAMv1("y ~ e(x)", basis="s|p", distributional=False, quantiles=TAUS, strategy="select").fit(DATA)
    assert sum(str(w.message) == MESSAGE for w in caught) == 1


def test_no_expectile_is_available_without_a_fit_or_a_distribution():
    model = TAMv1("y ~ e(x)", basis="s", distributional=False, quantiles=False).fit(TRAIN)
    with pytest.raises(ValueError, match="expectiles="):
        model.predict_expectiles(TEST, taus=TAUS)


def test_expectiles_of_a_transformed_target_are_refused():
    with pytest.raises(ValueError, match="target_transform"):
        TAMv1("y ~ e(x)", expectiles=TAUS, target_transform="asinh")


def test_edf_total_and_by_term():
    model = TAMv1("y ~ e(x) + z").fit(TRAIN, val_data=VAL)
    total, parts = model.edf(), model.edf(by_term=True)
    assert isinstance(total, float) and 2.0 < total < 30.0
    assert set(parts) == set(model.location_models_)
    weights = model.summary()["weights"]["mean"]
    assert total == pytest.approx(sum(weights.get(b, 0.0) * sum(terms.values()) for b, terms in parts.items()))
    single = TAMv1("y ~ e(x) + z", basis="s").fit(TRAIN)
    terms = single.edf(by_term=True)["s"]
    assert {"e(x)", "z"} <= set(terms) and single.edf() == pytest.approx(sum(terms.values()))
    assert single.edf(TEST) == pytest.approx(single.edf(TEST.drop(columns="y")))
