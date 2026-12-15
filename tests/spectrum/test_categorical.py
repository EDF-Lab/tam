# SPDX-FileCopyrightText: 2025-2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

r"""Tests for ``tam.model.spectrum._categorical.CategoricalEffect``."""

import pytest
import torch

import tam
from tam.model.spectrum import CategoricalEffect


def test_nominal_contract(normalized, penalty_shape):
    effect = CategoricalEffect("x", n_categories=5, topology="nominal", lambda_p=1.0, penalty_order=1, extrapolate="continue")
    assert effect.get_n_coeffs() == 5

    phi = effect.build_feature_map(normalized(4, 12))
    assert phi.shape == (4, 12, 5)
    # One-hot rows sum to exactly one.
    assert torch.allclose(phi.sum(dim=-1), torch.ones(4, 12, dtype=phi.dtype, device=phi.device))

    assert penalty_shape(effect) == (5, 5)


def test_ordinal_contract(normalized, penalty_shape):
    effect = CategoricalEffect("x", n_categories=5, topology="ordinal", lambda_p=1.0, penalty_order=2, extrapolate="continue")
    assert effect.get_n_coeffs() == 5
    phi = effect.build_feature_map(normalized(4, 12))
    assert phi.shape == (4, 12, 5)
    assert penalty_shape(effect) == (5, 5)


def test_fourier_topology_contract(normalized, penalty_shape):
    effect = CategoricalEffect("x", n_categories=6, topology="fourier", lambda_p=1.0, penalty_order=1, extrapolate="continue")
    # m = n // 2 + n % 2 = 3 ; get_n_coeffs = 2m = 6
    assert effect.get_n_coeffs() == 6
    phi = effect.build_feature_map(normalized(4, 12))
    assert phi.shape == (4, 12, 6)
    assert penalty_shape(effect) == (6, 6)


def test_topology_is_case_insensitive():
    effect = CategoricalEffect("x", n_categories=3, topology="NOMINAL", lambda_p=1.0, penalty_order=1, extrapolate="continue")
    assert effect.topology == "nominal"


def test_invalid_topology_raises():
    with pytest.raises(ValueError, match="invalid"):
        CategoricalEffect("x", n_categories=4, topology="diagonal", lambda_p=1.0, penalty_order=1, extrapolate="continue")


def test_circular_categories_take_a_sobolev_order_with_default_two():
    default = CategoricalEffect("x", n_categories=6, topology="fourier", lambda_p=1.0, penalty_order=1, extrapolate="continue")
    flat = CategoricalEffect("x", n_categories=6, topology="fourier", lambda_p=1.0, penalty_order=1, extrapolate="continue", s=0)
    assert default.s == 2 and flat.s == 0
    freqs = torch.arange(1, 4, dtype=torch.get_default_dtype())
    expected = torch.cat([1 + freqs**4, 1 + freqs**4])
    assert torch.allclose(torch.diagonal(default.build_penalty_matrix()), expected, atol=1e-12)
    assert torch.allclose(torch.diagonal(flat.build_penalty_matrix()), torch.full((6,), 2.0, dtype=expected.dtype), atol=1e-12)


def test_a_negative_order_is_refused():
    with pytest.raises(ValueError):
        CategoricalEffect("x", n_categories=6, topology="fourier", lambda_p=1.0, penalty_order=1, extrapolate="continue", s=-1)


def test_the_formula_passes_s_to_the_circular_categories():
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"g": np.tile(np.arange(12), 20)})
    df["y"] = np.cos(2 * np.pi * df["g"] / 12) + 0.3 * rng.normal(size=len(df))
    default = tam.StaticTAM("y ~ c(g, n_cat=12, topo='fourier', ap=-2)").fit(df)
    flat = tam.StaticTAM("y ~ c(g, n_cat=12, topo='fourier', s=0, ap=-2)").fit(df)
    assert default.effects_list_[1].s == 2 and flat.effects_list_[1].s == 0

    def roughness(model):
        pred = model.predict(df.iloc[:12])["Estimatedy"].to_numpy()
        return float(np.mean(np.diff(np.append(pred, pred[0])) ** 2))

    assert roughness(default) < roughness(flat)
