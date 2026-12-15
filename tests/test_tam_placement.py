# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Quantile placement of spline knots and wavelet centres, an option everywhere."""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
import torch

from tam import TAM, TAMv1
from tam.estimators.formula_compiler import compile_tam_formula
from tam.estimators.stam import sTAM
from tam.model.additive import StaticTAM
from tam.model.spectrum._spline import SplineEffect
from tam.model.spectrum._wavelet import WaveletEffect

pytestmark = pytest.mark.filterwarnings("ignore::tam.common.exceptions.TAMExtrapolationWarning")


def _skewed(n=600, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.lognormal(0.0, 1.2, n)
    d = pd.DataFrame({"x": x, "u": rng.uniform(-1, 1, n)})
    d["y"] = np.sin(3 * np.log(x)) + 0.1 * rng.normal(size=n)
    return d


def _spline(strategy="quantile", penalty=None, k=10, deg=3, p=2, m_pen=1, cyclic=False):
    return SplineEffect("x", k, deg, p, 1.0, "linear", m_pen, cyclic=cyclic, knot_strategy=strategy, knot_penalty=penalty)


def _x(values):
    return torch.tensor(np.asarray(values, dtype=float), dtype=torch.get_default_dtype()).reshape(1, -1)


def _scaled_skew(n=600, seed=0):
    x = np.random.default_rng(seed).lognormal(0.0, 1.2, n)
    return 2.0 * (x - x.min()) / (x.max() - x.min()) - 1.0


def test_quantile_knots_follow_the_data():
    x = np.random.default_rng(0).lognormal(0.0, 0.5, 600)
    values = 2.0 * (x - x.min()) / (x.max() - x.min()) - 1.0
    effect = _spline()
    effect.initialize(_x(values))
    knots = effect._cached_knots.cpu().numpy()
    internal = knots[4:-4]
    assert internal.size == 9
    assert np.all(np.diff(knots[3:-3]) > 0)
    np.testing.assert_allclose(internal, np.quantile(values, np.linspace(0, 1, 11)[1:-1]), atol=0.02)
    assert effect._is_uniform_knots is False


def test_uniform_knots_are_unchanged_by_default():
    values = _x(_scaled_skew())
    default = SplineEffect("x", 10, 3, 2, 1.0, "linear")
    explicit = _spline("uniform")
    default.initialize(values)
    explicit.initialize(values)
    assert torch.equal(default._cached_knots, explicit._cached_knots)
    assert torch.equal(default.build_penalty_matrix(), explicit.build_penalty_matrix())
    assert default._is_uniform_knots is True


@pytest.mark.parametrize("values", [
    np.r_[np.zeros(700), np.linspace(0.0, 1.0, 100)],
    np.r_[np.full(500, -1.0), np.full(500, 1.0)],
    np.repeat(np.linspace(-1, 1, 5), 50),
], ids=["zero_inflated", "two_values", "few_values"])
def test_tied_values_give_distinct_knots(values):
    effect = _spline()
    effect.initialize(_x(values))
    inner = effect._cached_knots.cpu().numpy()[3:-3]
    span = values.max() - values.min()
    assert np.all(np.diff(inner) >= 0.05 * span / 10 - 1e-10)
    assert np.isfinite(effect.build_penalty_matrix().cpu().numpy()).all()


@pytest.mark.parametrize("m_pen", [1, 3])
@pytest.mark.parametrize("order", [1, 2, 3])
def test_greville_penalty_leaves_low_degree_polynomials_unpenalised(order, m_pen):
    effect = _spline(p=order, m_pen=m_pen)
    effect.initialize(_x(_scaled_skew()))
    knots = effect._cached_knots.cpu().numpy()
    greville = np.array([knots[j + 1:j + 4].mean() for j in range(effect.get_n_coeffs())])
    penalty = effect.build_penalty_matrix().cpu().numpy()
    for power in range(order if order <= 2 else 2):
        c = greville ** power
        assert abs(c @ penalty @ c) < 1e-8 * max(1.0, np.abs(penalty).max())
    assert np.linalg.eigvalsh(penalty).min() > -1e-8 * np.abs(penalty).max()


def test_index_penalty_keeps_the_plain_differences():
    effect = _spline(penalty="index")
    effect.initialize(_x(_scaled_skew()))
    d = np.diff(np.eye(effect.get_n_coeffs()), n=2, axis=0)
    np.testing.assert_allclose(effect.build_penalty_matrix().cpu().numpy(), d.T @ d, atol=1e-12)


def test_non_uniform_evaluation_matches_dense_cox_de_boor():
    values = _scaled_skew(2000)
    effect = _spline(k=25)
    effect.initialize(_x(values))
    x = _x(values)
    phi = effect.build_feature_map(x)[0]
    knots = effect._cached_knots.to(x.dtype)
    from scipy.interpolate import BSpline

    reference = BSpline.design_matrix(
        np.clip(values, knots[3].item(), knots[-4].item() - 1e-6), knots.cpu().numpy(), 3, extrapolate=True
    ).toarray()
    np.testing.assert_allclose(phi.cpu().numpy(), reference, atol=1e-8)
    coef = torch.randn(1, effect.get_n_coeffs(), 1, dtype=x.dtype)
    np.testing.assert_allclose(
        effect.contract_coefficients(x, coef.to(phi.device))[0, :, 0].cpu().numpy(),
        (phi @ coef[0].to(phi.device))[:, 0].cpu().numpy(), atol=1e-8,
    )


@pytest.mark.parametrize("cls", ["spline", "wavelet"])
def test_cyclic_with_quantile_placement_is_rejected(cls):
    with pytest.raises(ValueError, match="cyclic"):
        if cls == "spline":
            _spline(cyclic=True)
        else:
            WaveletEffect("x", 2, 6, 1.0, "continue", cyclic=True, loc_strategy="quantile")


@pytest.mark.parametrize("formula", ["y ~ s(x, knots='middle')", "y ~ s(x, knot_penalty='other')", "y ~ w(x, locations='middle')"])
def test_unknown_placement_names_are_rejected(formula):
    with pytest.raises(ValueError):
        StaticTAM(formula).fit(_skewed())


@pytest.mark.parametrize("term", ["s(x, k=12, knots='quantile')", "s(x, k=12, placement='quantile')",
                                  "w(x, locations='quantile')", "w(x, placement='quantile')"])
def test_static_model_accepts_the_keywords_and_survives_pickle(term):
    d = _skewed()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = StaticTAM(f"y ~ {term}").auto_fit(d, criterion="reml")
        first = model.predict(d)["Estimatedy"].to_numpy()
    again = pickle.loads(pickle.dumps(model)).predict(d)["Estimatedy"].to_numpy()
    np.testing.assert_array_equal(first, again)
    effect = model.effects_list_[1]
    assert getattr(effect, "knot_strategy", getattr(effect, "loc_strategy", None)) == "quantile"
    assert "quantile" in effect.summary_details()


def test_static_model_default_stays_uniform():
    d = _skewed()
    for term, attribute in (("s(x)", "knot_strategy"), ("w(x)", "loc_strategy")):
        model = StaticTAM(f"y ~ {term}").fit(d)
        assert getattr(model.effects_list_[1], attribute) == "uniform"


def test_quantile_knots_resolve_a_skewed_signal_better():
    d = _skewed(1500, 1)
    truth = np.sin(3 * np.log(d.x.to_numpy()))
    errors = {}
    for kind in ("uniform", "quantile"):
        model = StaticTAM(f"y ~ s(x, k=10, knots='{kind}')").auto_fit(d, criterion="reml")
        errors[kind] = np.sqrt(np.mean((model.predict(d)["Estimatedy"].to_numpy() - truth) ** 2))
    assert errors["quantile"] < 0.7 * errors["uniform"]


def test_wavelet_centres_follow_quantiles_with_local_widths():
    values = _scaled_skew()
    effect = WaveletEffect("x", 3, 8, 1.0, "constant", loc_strategy="quantile")
    effect.initialize(_x(values))
    locs, scales = effect.locations.cpu().numpy(), effect.real_scales.cpu().numpy()
    assert np.all(np.diff(locs) > 0)
    assert locs[0] == pytest.approx(values.min()) and locs[-1] == pytest.approx(values.max())
    assert scales.shape == (3, 8)
    span = values.max() - values.min()
    assert np.all(scales[0] >= 0.01 * span - 1e-12) and np.all(scales[0] <= 0.5 * span + 1e-12)
    assert scales[0].max() > 3 * scales[0].min()
    np.testing.assert_allclose(scales[1], 0.5 * scales[0])
    assert effect.build_feature_map(_x(values)).shape == (1, values.size, 24)


def _compiled(formula, basis, **kwargs):
    return compile_tam_formula(formula, _skewed(), basis, **kwargs)[0]


def test_compiler_places_the_smooth_terms_on_request():
    assert "placement='quantile'" in _compiled("y ~ e(x)", "s")  # the default places the splines of e() only
    assert "placement" not in _compiled("y ~ e(x)", "s", placement="uniform")
    assert "placement" not in _compiled("y ~ e(x)", "w") and "placement" not in _compiled("y ~ s(x)", "s")
    assert "placement='quantile'" in _compiled("y ~ e(x)", "s", placement="quantile")
    assert "placement='quantile'" in _compiled("y ~ e(x)", "w", placement="quantile")
    assert _compiled("y ~ e(x, u)", "s", placement="quantile").count("placement='quantile'") == 2
    for basis in ("f", "p", "l"):
        assert "placement" not in _compiled("y ~ e(x)", basis, placement="quantile")
    assert "placement='quantile'" in _compiled("y ~ s(x)", "s", placement="quantile")
    assert "placement" not in _compiled("y ~ s(x) + e(u)", "s", placement="quantile").split(" + ")[0]


def test_compiler_keeps_cyclic_and_user_choices():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert "placement" not in _compiled("y ~ e(x, cyclic=True)", "s", placement="quantile")
        assert "uniform" in _compiled("y ~ e(x, placement='uniform')", "s", placement="quantile")
        assert "quantile" not in _compiled("y ~ e(x, placement='uniform')", "w", placement="quantile")
        assert "placement" not in _compiled("y ~ e(x, placement='quantile')", "f")
        assert "placement='quantile'" in _compiled("y ~ s(x, knots='quantile')", "w")


@pytest.mark.parametrize("make", [lambda **kw: TAM("v1", **kw), TAMv1], ids=["TAM", "TAMv1"])
def test_the_estimator_places_the_splines_of_e_at_quantiles_unless_told(make):
    model = make(formula="y ~ e(x)", basis="s").fit(_skewed())
    assert "placement='quantile'" in model.compiled_formulas_["s"]
    plain = make(formula="y ~ e(x)", basis="s", placement="uniform").fit(_skewed())
    assert "placement" not in plain.compiled_formulas_["s"]
    wavelets = make(formula="y ~ e(x)", basis="w").fit(_skewed())
    assert "placement" not in wavelets.compiled_formulas_["w"]


def test_stam_validates_placement():
    with pytest.raises(ValueError, match="placement"):
        sTAM("y ~ e(x)", placement="middle")


def test_a_pickle_without_placement_keeps_uniform():
    model = sTAM("y ~ e(x)", basis="s").fit(_skewed())
    state = dict(model.__dict__)
    state.pop("placement")
    old = sTAM.__new__(sTAM)
    old.__dict__.update(state)
    old.fit(_skewed())
    assert "placement" not in old.compiled_formulas_["s"]


@pytest.mark.parametrize("basis", ["s", "f", "p", "w"])
@pytest.mark.parametrize("term", ["e(x, cyclic=True, placement='quantile')", "e(x, placement='quantile', cyclic=True)"])
def test_a_cyclic_term_that_asks_for_quantiles_is_rejected_on_every_basis(term, basis):
    with pytest.raises(ValueError, match="cyclic"):
        _compiled(f"y ~ {term}", basis)


def test_quantile_placement_of_the_estimator_leaves_cyclic_terms_uniform():
    frame = _skewed()
    frame["y"] = np.sin(frame.u * np.pi) + 0.1 * np.random.default_rng(1).standard_normal(len(frame))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = TAMv1("y ~ e(u, cyclic=True) + e(x)", basis="s", placement="quantile").fit(frame)
    effects = {e.feature_name: e for e in model.estimator_.location_models_["s"].effects_list_ if isinstance(e, SplineEffect)}
    assert effects["u"].knot_strategy == "uniform" and effects["x"].knot_strategy == "quantile"
    with pytest.raises(ValueError, match="cyclic"):
        TAMv1("y ~ e(u, cyclic=True, placement='quantile')", basis="s").fit(frame)


def test_the_lookup_tables_of_cached_knots_are_kept_for_quantile_knots_too():
    effect = _spline()
    effect.initialize(_x(_scaled_skew()))
    knots, uniform = effect._resolve_device_knots(effect._cached_knots, effect._cached_knots.device, effect._cached_knots.dtype)
    assert uniform is False
    assert effect._get_active_span_tables(knots, 3, is_uniform=False) is effect._get_active_span_tables(knots, 3, is_uniform=False)
    assert effect._get_dense_inv_tables(knots, 3, is_uniform=False) is effect._get_dense_inv_tables(knots, 3, is_uniform=False)
    kept = len(effect._active_table_cache), len(effect._dense_inv_cache)
    foreign = knots.clone()
    effect._get_active_span_tables(foreign, 3, is_uniform=False)
    effect._get_dense_inv_tables(foreign, 3, is_uniform=False)
    assert (len(effect._active_table_cache), len(effect._dense_inv_cache)) == kept
