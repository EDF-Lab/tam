# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""A target with a tiny variance is fitted in internal units, so ``criterion="reml"`` does not depend on its units."""

import numpy as np
import pandas as pd
import pytest

from tam.estimators import TAMv1


def _fit(factor, shift, n=600):
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 1, n)
    base = np.sin(6 * x) + (0.1 + 0.4 * x) * rng.standard_normal(n)
    data = pd.DataFrame({"x": x, "y": shift + factor * base})
    train, val, test = data.iloc[:350], data.iloc[350:450], data.iloc[450:]
    model = TAMv1("y ~ e(x)", basis="s|p", quantiles=[0.05, 0.5, 0.95]).fit(train, val_data=val)
    return model, test


@pytest.mark.parametrize("factor, shift", [(1e-4, 0.709), (1e-6, 0.0), (1e-6, 0.709)])
def test_tiny_targets_do_not_depend_on_their_units(factor, shift):
    reference, test0 = _fit(1e-3, 0.0)
    model, test = _fit(factor, shift)
    assert test["y"].var() < 1e-4
    expected, got = reference.predict(test0), model.predict(test)
    for column in ("y_pred", "q_05", "q_95"):
        assert np.allclose((got[column] - shift) / factor, expected[column] / 1e-3, atol=1e-6)
    # the weights of the blend are solved to a tolerance, which shows when two bases are close
    assert np.allclose(got["sigma"] / factor, expected["sigma"] / 1e-3, rtol=3e-5)
    assert np.allclose(model.crps(test) / factor, reference.crps(test0) / 1e-3, rtol=3e-5)
    assert np.allclose(model.cdf(test), reference.cdf(test0), atol=1e-5)
    parts = model.decompose(test)
    total = parts[[c for c in parts.columns if c.startswith("effect_")]].sum(axis=1) + parts["intercept"]
    assert np.allclose(total, got["y_pred"], atol=1e-9 * max(1.0, abs(shift)))
    assert model.summary()["target_units"] is not None


def test_a_target_of_ordinary_size_is_not_rescaled():
    model, _ = _fit(1.0, 0.0)
    assert model.summary()["target_units"] is None
