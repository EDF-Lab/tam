# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""The four calls a user writes, with raw columns: no ``engine_kwargs``, no casting, no private attribute."""

import numpy as np
import pandas as pd
import pytest

from tam.estimators import TAMv1

TAUS = [0.1, 0.5, 0.9]


def _frame(family, n=600, seed=4):
    rng = np.random.default_rng(seed)
    x, g = rng.uniform(0, 1, n), rng.choice(["a", "b", "c"], n)
    eta = np.sin(6 * x) + 0.5 * (g == "b")
    mean = np.exp(eta)
    y = {
        "gaussian": lambda: eta + 0.3 * rng.standard_normal(n),
        "gamma": lambda: rng.gamma(2.0, mean / 2.0),
        "binomial": lambda: rng.binomial(1, 1 / (1 + np.exp(-eta))).astype(float),
        "poisson": lambda: rng.poisson(mean).astype(float),
        "tweedie(1.4)": lambda: np.where(rng.uniform(size=n) < 0.2, 0.0, rng.gamma(2.0, mean / 2.0)),
    }[family]()
    return pd.DataFrame({"x": x, "g": g, "w": rng.uniform(0, 1, n), "y": y})


@pytest.mark.parametrize("family", ["gaussian", "gamma", "binomial", "poisson", "tweedie(1.4)"])
def test_the_four_calls(family):
    data = _frame(family)
    train, val, test = data.iloc[:400], data.iloc[400:500], data.iloc[500:520]
    mu_f, f_dist = "y ~ e(x) + g", {"mu": "y ~ e(x) + g", "sigma": "~ e(x)"}
    m_b = TAMv1(mu_f, basis="s", family=family).fit(train)
    m_pt = TAMv1(mu_f, family=family).fit(train, val_data=val)
    m_all = TAMv1(f_dist, family=family, distributional=True, quantiles=TAUS).fit(train, val_data=val)
    m_exp = TAMv1(mu_f, family=family, expectiles=TAUS).fit(train, val_data=val)
    for model in (m_b, m_pt, m_all, m_exp):
        assert np.all(np.isfinite(model.predict(test)["y_pred"]))
        assert isinstance(model.edf(), float)
    assert np.all(np.isfinite(m_all.predict_quantiles(test, taus=TAUS)))
    assert np.all(np.isfinite(m_all.crps(test.drop(columns="y"), y=test["y"].to_numpy())))
    for model in (m_all, m_exp):
        values = model.predict_expectiles(test, taus=TAUS).to_numpy()
        assert np.all(np.isfinite(values)) and np.all(np.diff(values, axis=1) >= -1e-12)


def test_an_offset_and_raw_columns():
    data = _frame("poisson")
    data["exposure"] = np.log1p(data["w"])
    train, val, test = data.iloc[:400], data.iloc[400:500], data.iloc[500:520]
    model = TAMv1("y ~ e(x) + g + offset(exposure)", family="poisson", expectiles=TAUS).fit(train, val_data=val)
    higher = test.assign(exposure=test["exposure"] + np.log(2.0))
    assert np.allclose(model.predict_mean(higher), 2.0 * model.predict_mean(test), rtol=1e-5)
    assert np.all(np.isfinite(model.predict_quantiles(test)))
