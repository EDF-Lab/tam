# SPDX-FileCopyrightText: 2025-2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

r"""Tests for ``tam.model.spectrum._chebyshev.ChebyshevEffect``."""

import pytest
import torch

import tam
from tam.model.spectrum import ChebyshevEffect


def test_chebyshev_contract(normalized, penalty_shape):
    effect = ChebyshevEffect("x", degree=6, s=1, lambda_p=1.0, extrapolate="continue")
    assert effect.get_n_coeffs() == 6

    phi = effect.build_feature_map(normalized(4, 12))
    assert phi.shape == (4, 12, 6)
    assert torch.isfinite(phi).all()

    assert penalty_shape(effect) == (6, 6)


def test_chebyshev_first_basis_is_identity(normalized):
    """The first Chebyshev polynomial T_1(x) equals x."""
    effect = ChebyshevEffect("x", degree=3, s=0, lambda_p=1.0, extrapolate="continue")
    x = normalized(2, 8)
    phi = effect.build_feature_map(x)
    assert torch.allclose(phi[..., 0], x)


@pytest.mark.parametrize("term, degree", [("p(x, k=8)", 8), ("p(x, deg=3, k=8)", 3), ("p(x)", 5)])
def test_k_sets_the_degree_when_deg_is_absent(term, degree):
    effects = tam.StaticTAM(f"y ~ {term}").effects_list_
    effect = next(e for e in effects if isinstance(e, ChebyshevEffect))
    assert effect.degree == degree


@pytest.mark.parametrize(("degree", "s"), [(0, 2), (5, -1)])
def test_a_degree_or_an_order_out_of_range_is_refused(degree, s):
    from tam.model.spectrum import ChebyshevEffect

    with pytest.raises(ValueError):
        ChebyshevEffect("x", degree, s, 1e-3, "linear")


def test_a_high_sobolev_order_does_not_overflow_the_integer_degrees():
    from tam.model.spectrum import ChebyshevEffect

    penalty = ChebyshevEffect("x", 100, 5, 1.0, "linear").build_penalty_matrix()
    assert float(penalty.diagonal()[-1]) == pytest.approx(1.0 + 100.0**10, rel=1e-6)
