# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""A formula without ``e()`` has nothing to vary between the bases: it is fitted once, as written."""

import numpy as np
import pandas as pd
import pytest

from tam.estimators import TAMv1


def _frame(n=300, seed=1):
    rng = np.random.default_rng(seed)
    x, z = rng.uniform(0, 1, n), rng.standard_normal(n)
    g = rng.choice(["a", "b"], n)
    return pd.DataFrame({"x": x, "z": z, "g": g, "y": np.sin(6 * x) + 0.5 * z + (g == "b") + 0.1 * rng.standard_normal(n)})


@pytest.mark.parametrize("formula", ["y ~ z + g", "y ~ s(x) + g", "y ~ f(x) + z", {"mu": "y ~ s(x) + g", "sigma": "~ z"}])
def test_one_fit_without_an_e_term(formula):
    data = _frame()
    model = TAMv1(formula).fit(data.iloc[:220], val_data=data.iloc[220:])
    assert model.bases_ == ("s",)
    assert model.summary()["weights"]["mean"] == {"s": 1.0}
    written = formula["mu"] if isinstance(formula, dict) else formula
    for term in ("s(x)", "f(x)"):
        assert (term in model.compiled_formulas_["s"]) == (term in written)


def test_an_e_term_keeps_the_bases():
    data = _frame()
    model = TAMv1("y ~ e(x) + g").fit(data.iloc[:220], val_data=data.iloc[220:])
    assert model.bases_ == ("s", "f", "p", "w")


def test_one_basis_still_rewrites_a_written_spline():
    data = _frame()
    model = TAMv1("y ~ s(x)", basis="f").fit(data)
    assert model.bases_ == ("f",) and "f(x" in model.compiled_formulas_["f"]


def test_select_with_a_formula_without_e_fits_one_model():
    data = _frame()
    model = TAMv1("y ~ s(x) + g", strategy="select").fit(data)
    assert model.summary()["strategy_resolved"] == "single_basis"
