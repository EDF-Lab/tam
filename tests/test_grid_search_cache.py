# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Tests for fast penalty-only covariance caching and memoization in StaticTAM.grid_search_fit()."""
import numpy as np
import pandas as pd
import pytest

from tam import StaticTAM


def _make_data(rng: np.random.Generator, n: int = 400):
    x1 = rng.uniform(0.0, 1.0, n)
    x2 = rng.uniform(0.0, 1.0, n)
    # Keep train endpoints covering [0, 1] so val/test stay strictly in-domain under -W error
    x1[0], x1[1] = 0.0, 1.0
    x2[0], x2[1] = 0.0, 1.0
    y = np.sin(2.0 * np.pi * x1) + 0.5 * np.cos(2.0 * np.pi * x2) + rng.normal(0.0, 0.2, n)
    yp = rng.poisson(np.exp(0.4 + 0.7 * np.sin(2.0 * np.pi * x1) + 0.3 * x2))
    df = pd.DataFrame({"x1": x1, "x2": x2, "y": y, "yp": yp})
    return df.iloc[:240].reset_index(drop=True), df.iloc[240:320].reset_index(drop=True), df.iloc[320:].reset_index(drop=True)


def test_grid_search_penalty_cache_matches_uncached_l2():
    rng = np.random.default_rng(123)
    tr, va, te = _make_data(rng)
    formula = "y ~ s(x1, k=10, ap=ap_0) + s(x2, k=10, ap=ap_1)"
    grid = {"ap_0": [-6.0, -4.0, -2.0, 0.0], "ap_1": [-6.0, -4.0, -2.0, 0.0]}

    m_cached = StaticTAM(formula=formula, loss="l2").grid_search_fit(tr, va, grid)

    m_ref_tmpl = StaticTAM(formula=formula, loss="l2")
    m_ref_tmpl._build_penalty_grid_cache = lambda *args, **kwargs: None  # force uncached path
    m_uncached = m_ref_tmpl.grid_search_fit(tr, va, grid)

    p_cached = m_cached.predict(te)["Estimatedy"].to_numpy()
    p_uncached = m_uncached.predict(te)["Estimatedy"].to_numpy()
    np.testing.assert_allclose(p_cached, p_uncached, rtol=1e-10, atol=1e-10)
    assert abs(m_cached.validation_rmse_ - m_uncached.validation_rmse_) < 1e-10


def test_grid_search_penalty_cache_matches_uncached_poisson():
    rng = np.random.default_rng(456)
    tr, va, te = _make_data(rng)
    formula = "yp ~ s(x1, k=8, ap=ap_0) + s(x2, k=8, ap=ap_0)"
    grid = {"ap_0": [-3.0, -1.0, 1.0, 3.0]}

    m_cached = StaticTAM(formula=formula, loss="poisson").grid_search_fit(tr, va, grid)

    m_ref_tmpl = StaticTAM(formula=formula, loss="poisson")
    m_ref_tmpl._build_penalty_grid_cache = lambda *args, **kwargs: None
    m_uncached = m_ref_tmpl.grid_search_fit(tr, va, grid)

    p_cached = m_cached.predict(te)["Estimatedyp"].to_numpy()
    p_uncached = m_uncached.predict(te)["Estimatedyp"].to_numpy()
    np.testing.assert_allclose(p_cached, p_uncached, rtol=1e-9, atol=1e-9)


def test_grid_search_structural_token_bypasses_penalty_cache():
    rng = np.random.default_rng(789)
    tr, va, te = _make_data(rng)
    formula = "y ~ s(x1, k=knots, ap=ap_0) + l(x2)"
    m = StaticTAM(formula=formula, loss="l2")
    assert not m._is_penalty_only_terms(m.parsed_terms_, {"knots", "ap_0"})
    fitted = m.grid_search_fit(tr, va, {"knots": [6, 10], "ap_0": [-4.0, -1.0]})
    assert np.all(np.isfinite(fitted.predict(te)["Estimatedy"].to_numpy()))


def test_grid_search_categorical_before_token():
    """c(...) without explicit n_cat before ap=ap_0 must still activate grid-search template mode."""
    rng = np.random.default_rng(101)
    n = 360
    grp = rng.integers(0, 4, n).astype(float)
    x1 = rng.uniform(0.0, 1.0, n)
    x1[0], x1[1] = 0.0, 1.0
    y = 0.5 * grp + np.sin(2.0 * np.pi * x1) + rng.normal(0.0, 0.2, n)
    df = pd.DataFrame({"grp": grp, "x1": x1, "y": y})
    tr, va, te = df.iloc[:220].reset_index(drop=True), df.iloc[220:290].reset_index(drop=True), df.iloc[290:].reset_index(drop=True)

    formula = "y ~ c(grp) + s(x1, k=8, ap=ap_0)"
    grid = {"ap_0": [-4.0, -2.0, 0.0, 2.0]}

    m_cached = StaticTAM(formula=formula, loss="l2")
    assert m_cached.is_grid_search_template_
    fit_cached = m_cached.grid_search_fit(tr, va, grid)

    m_uncached = StaticTAM(formula=formula, loss="l2")
    m_uncached._build_penalty_grid_cache = lambda *args, **kwargs: None
    fit_uncached = m_uncached.grid_search_fit(tr, va, grid)

    np.testing.assert_allclose(
        fit_cached.predict(te)["Estimatedy"].to_numpy(),
        fit_uncached.predict(te)["Estimatedy"].to_numpy(),
        rtol=1e-10,
        atol=1e-10,
    )


def test_grid_search_nested_te_with_categorical_and_token():
    """Nested te(s(..., ap=ap_0), c(...)) must detect grid tokens and match uncached grid_search_fit."""
    rng = np.random.default_rng(202)
    n = 400
    grp = rng.integers(0, 3, n).astype(float)
    x1 = rng.uniform(0.0, 1.0, n)
    x1[0], x1[1] = 0.0, 1.0
    y = (1.0 + 0.5 * grp) * np.sin(2.0 * np.pi * x1) + rng.normal(0.0, 0.2, n)
    df = pd.DataFrame({"grp": grp, "x1": x1, "y": y})
    tr, va, te = df.iloc[:240].reset_index(drop=True), df.iloc[240:320].reset_index(drop=True), df.iloc[320:].reset_index(drop=True)

    formula = "y ~ c(grp) + te(s(x1, k=6, ap=ap_0), c(grp))"
    grid = {"ap_0": [-3.0, -1.0, 1.0]}

    m_cached = StaticTAM(formula=formula, loss="l2")
    assert m_cached.is_grid_search_template_
    fit_cached = m_cached.grid_search_fit(tr, va, grid)

    m_uncached = StaticTAM(formula=formula, loss="l2")
    m_uncached._build_penalty_grid_cache = lambda *args, **kwargs: None
    fit_uncached = m_uncached.grid_search_fit(tr, va, grid)

    np.testing.assert_allclose(
        fit_cached.predict(te)["Estimatedy"].to_numpy(),
        fit_uncached.predict(te)["Estimatedy"].to_numpy(),
        rtol=1e-10,
        atol=1e-10,
    )


def _make_region_data(rng: np.random.Generator, n: int = 400):
    x1 = rng.uniform(0.0, 1.0, n) ** 3
    x2 = rng.uniform(0.0, 1.0, n)
    x1[0], x1[1] = 0.0, 1.0
    x2[0], x2[1] = 0.0, 1.0
    reg = rng.integers(0, 5, n).astype(float)
    reg[:5] = np.arange(5)
    y = np.sin(6.0 * x1) * (1.0 + x2) + 0.4 * reg + rng.normal(0.0, 0.2, n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "reg": reg, "lat": (0.7 * reg) % 1.1, "lon": (reg ** 2) % 3, "y": y})
    return df.iloc[:240].reset_index(drop=True), df.iloc[240:320].reset_index(drop=True), df.iloc[320:].reset_index(drop=True)


def _assert_cache_used_and_equal(formula: str, grid: dict, seed: int):
    tr, va, te = _make_region_data(np.random.default_rng(seed))
    caches = []

    m_cached = StaticTAM(formula=formula, loss="l2")
    build = m_cached._build_penalty_grid_cache

    def recording(*args, **kwargs):
        caches.append(build(*args, **kwargs))
        return caches[-1]

    m_cached._build_penalty_grid_cache = recording
    fit_cached = m_cached.grid_search_fit(tr, va, grid)

    m_uncached = StaticTAM(formula=formula, loss="l2")
    m_uncached._build_penalty_grid_cache = lambda *args, **kwargs: None
    fit_uncached = m_uncached.grid_search_fit(tr, va, grid)

    assert caches and all(c is not None for c in caches), "the penalty-only sweep did not build its shared design"
    assert abs(fit_cached.validation_rmse_ - fit_uncached.validation_rmse_) < 1e-10
    np.testing.assert_allclose(
        fit_cached.predict(te)["Estimatedy"].to_numpy(),
        fit_uncached.predict(te)["Estimatedy"].to_numpy(),
        rtol=1e-10,
        atol=1e-10,
    )


def test_grid_search_cache_graph_categorical_builds_its_laplacian_per_candidate():
    """The penalty of c(topo='graph') is the Laplacian of the levels, which the training rows set."""
    formula = "y ~ c(reg, topo='graph', coords='lat:lon', k_neighbors=2, ap=ap_1) + s(x1, k=8, ap=ap_0)"
    _assert_cache_used_and_equal(formula, {"ap_0": [-4.0, -1.0], "ap_1": [-2.0, 0.0, 1.0]}, seed=11)


@pytest.mark.parametrize(
    "formula, grid",
    [
        ("y ~ te(s(x1, k=5, ap=ap_0), s(x2, k=5, ap=ap_1))", {"ap_0": [-4.0, -1.0], "ap_1": [-3.0, 0.0]}),
        (
            "y ~ te(c(reg, topo='graph', coords='lat:lon', k_neighbors=2, ap=ap_1), s(x1, k=5, ap=ap_0))",
            {"ap_0": [-4.0, -1.0], "ap_1": [-2.0, 1.0]},
        ),
        ("y ~ te(t(x1, n_trees=8, max_depth=2, sp_alpha=1.0), s(x2, k=5, ap=ap_0))", {"ap_0": [-4.0, -1.0, 1.0]}),
    ],
    ids=["two_splines", "graph_margin", "tree_margin"],
)
def test_grid_search_cache_covers_tensor_margins(formula, grid):
    """Penalty tokens written inside te() margins sweep on the shared design; stateful margins are still initialised."""
    _assert_cache_used_and_equal(formula, grid, seed=12)


@pytest.mark.parametrize("key", ["ap", "lambda_p"])
def test_penalty_tokens_of_te_margins_count_as_penalty_only(key):
    """te() margins store their keys as ``__sub_<feature>_<key>_<i>_<j>``; the margin text itself carries no value."""
    margins = {"type": "te", "params": {f"s(x1, k=5, {key}=tok)": None, "__sub_x1_k_0_0": 5, f"__sub_x1_{key}_0_0": "tok"}}
    structural = {"type": "te", "params": {"s(x1, k=tok)": None, "__sub_x1_k_0_0": "tok"}}
    model = StaticTAM("y ~ s(x1)")
    assert model._is_penalty_only_terms([margins], {"tok"})
    assert not model._is_penalty_only_terms([structural], {"tok"})


@pytest.mark.parametrize(
    "formula",
    [
        "y ~ s(x1, k=8, placement='quantile', ap=ap_0) + l(x2)",
        "y ~ te(s(x1, k=6, placement='quantile', ap=ap_0), s(x2, k=5))",
    ],
    ids=["term", "te_margin"],
)
def test_grid_search_cache_quantile_spline_builds_its_penalty_per_candidate(formula):
    """The divided differences of quantile knots need the knots, which the training rows set."""
    _assert_cache_used_and_equal(formula, {"ap_0": [-2.0, 0.0, 2.0]}, seed=13)
