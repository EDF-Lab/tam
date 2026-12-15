# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""The opt-in bases ``sq`` and ``wq``: splines and wavelets with quantile placement, as further entries of the blend."""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

from tam import TAM, TAMv1
from tam.estimators.formula_compiler import compile_tam_formula
from tam.estimators.registry import resolve_bases

pytestmark = pytest.mark.filterwarnings("ignore::tam.common.exceptions.TAMExtrapolationWarning")

_SIX = "s|sq|f|p|w|wq"


def _frame(n=500, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.lognormal(0.0, 1.0, n)
    u = rng.uniform(-1.0, 1.0, n)
    y = np.sin(3.0 * np.log(x)) + np.cos(np.pi * u) + (0.1 + 0.1 * (u > 0)) * rng.standard_normal(n)
    return pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n), "x": x, "u": u, "y": y})


def _fit(formula, basis, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return TAMv1(formula, basis=basis, date_col="date", **kwargs).fit(_frame())


def test_the_classic_basis_is_unchanged_and_the_default_placement_is_auto():
    assert resolve_bases("classic") == resolve_bases("auto") == ("s", "f", "p", "w")
    assert resolve_bases("classic_q") == ("s", "sq", "f", "p", "w", "wq")
    model = TAM(method="v1", formula="y ~ e(x)")
    assert model.estimator_.placement == "auto" and TAMv1("y ~ e(x)").estimator_.placement == "auto"


@pytest.mark.parametrize("basis, base", [("sq", "s"), ("wq", "w")])
def test_a_quantile_basis_is_its_base_with_quantiles_on_the_non_cyclic_e_terms(basis, base):
    frame = _frame()
    text = compile_tam_formula("y ~ e(x) + e(u, cyclic=True)", frame, basis)[0]
    assert text.startswith(f"y ~ {base}(x,") and text.count("placement='quantile'") == 1
    cycle = text.split(" + ")[1]
    assert cycle.startswith(f"{base}(u,") and "cyclic=True" in cycle and "placement" not in cycle
    plain = compile_tam_formula("y ~ e(x) + e(u, cyclic=True)", frame, base, placement="uniform")[0]
    assert text.replace(", placement='quantile'", "") == plain
    default = compile_tam_formula("y ~ e(x) + e(u, cyclic=True)", frame, base)[0]
    assert default == (text if base == "s" else plain)  # by default the splines, and not the wavelets, are at quantiles


@pytest.mark.parametrize("basis", ["sq", "wq"])
def test_the_choice_written_on_a_term_wins_over_the_basis(basis):
    assert "quantile" not in compile_tam_formula("y ~ e(x, placement='uniform')", _frame(), basis)[0]
    for term in ("s(x, placement='uniform')", "s(x, knots='uniform')"):
        assert "quantile" not in compile_tam_formula(f"y ~ {term} + l(u)", _frame(), basis)[0]


@pytest.mark.parametrize("basis, base", [("sq", "s"), ("wq", "w")])
def test_a_formula_without_e_gets_quantiles_on_its_spline_terms(basis, base):
    frame = _frame()
    text = compile_tam_formula("y ~ s(x) + s(u, cyclic=True) + l(x)", frame, basis)[0]
    plain = compile_tam_formula("y ~ s(x) + s(u, cyclic=True) + l(x)", frame, base)[0]
    assert text.count("placement='quantile'") == 1 and text.replace(", placement='quantile'", "") == plain
    assert text.split(" + ")[0].endswith("placement='quantile')") and "placement" not in plain
    tensor = compile_tam_formula("y ~ te(s(x), s(u))", frame, basis)[0]
    assert tensor.count("placement='quantile'") == 2 and tensor.startswith(f"y ~ te({base}(x")
    colon = compile_tam_formula("y ~ s(x):l(u)", frame, basis)[0]
    assert colon.count("placement='quantile'") == 1


def test_the_spline_terms_of_a_formula_without_e_keep_their_text_in_their_own_basis():
    frame = _frame()
    assert compile_tam_formula("y ~ s(x, k=10)", frame, "sq")[0] == "y ~ s(x, k=10, placement='quantile')"
    assert compile_tam_formula("y ~ s(x, k=10)", frame, "s")[0] == "y ~ s(x, k=10)"
    assert compile_tam_formula("y ~ w(x)", frame, "sq")[0] == "y ~ w(x, placement='quantile')"
    assert compile_tam_formula("y ~ s(x)", frame, "s", placement="quantile")[0] == "y ~ s(x, placement='quantile')"
    assert "placement" not in compile_tam_formula("y ~ s(x)", frame, "f", placement="quantile")[0]
    # next to an e() term, a spline term is used as written
    assert compile_tam_formula("y ~ s(x, k=10) + e(u)", frame, "sq")[0].startswith("y ~ s(x, k=10) + s(u,")


def test_a_formula_without_e_places_quantiles_with_a_quantile_basis_alone():
    placed = _fit("y ~ s(x, k=10) + s(u, k=8)", "sq", strategy="holdout")
    assert "placement='quantile'" in placed.estimator_.compiled_formulas_["sq"]
    many = _fit("y ~ s(x, k=10) + s(u, k=8)", "classic_q", strategy="holdout")
    assert set(many.estimator_.location_models_) == {"s"} and "placement" not in many.estimator_.compiled_formulas_["s"]
    assert many.summary()["degradations"] == [] and np.all(np.isfinite(many.predict_mean(_frame(30, 5))))


@pytest.mark.parametrize("basis", ["s|sq|f|p|w", _SIX, "classic_q"])
@pytest.mark.parametrize("strategy", ["holdout", "cv"])
def test_the_blend_of_five_or_six_bases(basis, strategy):
    bases = resolve_bases(basis)
    model = _fit("y ~ e(x) + e(u, cyclic=True)", basis, strategy=strategy)
    info = model.summary()
    assert tuple(info["bases"]) == bases and info["degradations"] == []
    for head, weights in info["weights"].items():
        assert set(weights) <= set(bases) and sum(weights.values()) == pytest.approx(1.0), head
    inner = model.estimator_
    assert set(inner.location_models_) == set(bases)
    assert inner.compiled_formulas_["sq"] == inner.compiled_formulas_["s"] and "placement='quantile'" in inner.compiled_formulas_["s"]
    assert "placement" not in inner.compiled_formulas_["w"]
    test = _frame(60, 5)
    out = model.predict(test)
    assert np.all(np.isfinite(out.drop(columns=[c for c in out.columns if c == "date"]).to_numpy(float)))
    again = pickle.loads(pickle.dumps(model))
    pd.testing.assert_frame_equal(again.predict(test), out)
    assert model.describe()


def test_a_quantile_basis_that_compiles_to_its_base_is_not_fitted_twice():
    model = _fit("y ~ e(u, cyclic=True) + l(x)", "s|sq|f", strategy="holdout")
    inner = model.estimator_
    assert inner.location_models_["sq"] is inner.location_models_["s"]
    assert inner.location_models_["f"] is not inner.location_models_["s"]
    assert inner.basis_fit_times_["sq"] == 0.0 and model.summary()["short_circuit"] is False
    alone = _fit("y ~ e(u, cyclic=True) + l(x)", "s|f", strategy="holdout")
    test = _frame(60, 5)
    np.testing.assert_allclose(model.predict_mean(test), alone.predict_mean(test), atol=1e-6)


@pytest.mark.parametrize("strategy", ["holdout", "cv"])
def test_a_formula_without_a_smooth_term_is_fitted_once(strategy):
    model = _fit("y ~ l(x) + l(u)", _SIX, strategy=strategy)
    inner = model.estimator_
    assert model.summary()["short_circuit"] is True
    assert set(inner.location_models_) == {"s"} and model.summary()["bases"] == ("s",)
    assert np.all(np.isfinite(model.predict_mean(_frame(30, 5))))


@pytest.mark.parametrize("formula, basis, counted", [
    ("y ~ e(u, cyclic=True) + l(x)", "s|sq|f", ("s", "f")),
    ("y ~ l(x) + l(u)", _SIX, ("s",)),
])
def test_a_learner_shared_by_several_bases_is_counted_once(formula, basis, counted):
    model = _fit(formula, basis, strategy="holdout")
    inner = model.estimator_
    expected = sum(int(inner.location_models_[b].coefficients_.shape[1]) for b in counted)
    assert model.summary()["total_params"] == expected
    assert pickle.loads(pickle.dumps(model)).summary()["total_params"] == expected
    assert f"params={expected}" in repr(inner)
