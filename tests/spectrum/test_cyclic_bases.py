# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

r"""Tests for native ``cyclic=True`` support across ``s``, ``p``, ``w``, ``f``, and ``te``."""

import numpy as np
import pandas as pd
import pytest
import torch

import tam as ta
from tam.model._math import _predict_from_components
from tam.model.spectrum._chebyshev import ChebyshevEffect
from tam.model.spectrum._cyclic import CyclicBoundaryProjection, wrap_periodic_tensor
from tam.model.spectrum._fourier import FourierEffect
from tam.model.spectrum._spline import SplineEffect
from tam.model.spectrum._wavelet import WaveletEffect


def _make_effect(eff_cls, *args, x_fit=None, **kwargs):
    eff = eff_cls(*args, **kwargs)
    if x_fit is None:
        x_fit = torch.linspace(-1.0, 1.0, 201, dtype=torch.float64)
    eff.initialize(x_fit)
    return eff


def _seam_derivatives(fn, a: float, period: float, h: float = 1e-3):
    """Evaluates f, f', f'' at a^+ and b^- across the periodic seam using O(h^4) / O(h^3) one-sided stencils."""
    b = a + period
    x_right = torch.tensor([a, a + h, a + 2 * h, a + 3 * h, a + 4 * h], dtype=torch.float64)
    x_left = torch.tensor([b - 1e-14, b - h, b - 2 * h, b - 3 * h, b - 4 * h], dtype=torch.float64)
    yr = fn(x_right).detach().cpu().numpy()
    yl = fn(x_left).detach().cpu().numpy()
    f_a, f_b = float(yr[0]), float(yl[0])
    fp_a = float((-25.0 * yr[0] + 48.0 * yr[1] - 36.0 * yr[2] + 16.0 * yr[3] - 3.0 * yr[4]) / (12.0 * h))
    fp_b = float((25.0 * yl[0] - 48.0 * yl[1] + 36.0 * yl[2] - 16.0 * yl[3] + 3.0 * yl[4]) / (12.0 * h))
    fpp_a = float((35.0 * yr[0] - 104.0 * yr[1] + 114.0 * yr[2] - 56.0 * yr[3] + 11.0 * yr[4]) / (12.0 * (h ** 2)))
    fpp_b = float((35.0 * yl[0] - 104.0 * yl[1] + 114.0 * yl[2] - 56.0 * yl[3] + 11.0 * yl[4]) / (12.0 * (h ** 2)))
    return (f_a, f_b), (fp_a, fp_b), (fpp_a, fpp_b)


def test_cyclic_spline_invariants_and_null_space():
    eff = _make_effect(SplineEffect, "x", 10, 3, 2, 1e-3, "continue", cyclic=True)
    assert eff.get_n_coeffs() == 10
    assert eff._ood_slope_scale() == 1.0

    # Partition of unity across the entire circle and wrapped copies
    x = torch.linspace(-5.0, 7.0, 401, dtype=torch.float64)
    phi = eff.build_feature_map(x)
    assert phi.shape == (401, 10)
    np.testing.assert_allclose(phi.sum(dim=-1).cpu().numpy(), 1.0, atol=1e-14)

    # Circulant penalty rank = K - 1, null space = span(ones)
    s_mat = eff.build_penalty_matrix().detach().cpu().numpy()
    assert s_mat.shape == (10, 10)
    np.testing.assert_allclose(s_mat, s_mat.T, atol=1e-14)
    evals = np.linalg.eigvalsh(s_mat)
    assert np.sum(evals > 1e-12) == 9
    ones = np.ones(10)
    np.testing.assert_allclose(s_mat @ ones, 0.0, atol=1e-14)


def test_cyclic_spline_fast_predict_parity_with_dense():
    torch.manual_seed(0)
    eff1 = _make_effect(SplineEffect, "x1", 10, 3, 2, 1e-3, "continue", cyclic=True)
    eff2 = _make_effect(SplineEffect, "x2", 10, 3, 2, 1e-3, "continue", cyclic=True)
    x_grid = torch.linspace(-3.5, 4.5, 64, dtype=torch.float64)
    x_batch = torch.stack([x_grid, x_grid * 0.7 + 0.3], dim=-1).unsqueeze(0)  # (1, 64, 2)
    c1 = torch.randn(1, 10, 1, dtype=torch.float64)
    c2 = torch.randn(1, 10, 1, dtype=torch.float64)

    dense = (eff1.build_feature_map(x_batch[..., 0]) @ c1 + eff2.build_feature_map(x_batch[..., 1]) @ c2)
    single_1 = eff1.contract_coefficients(x_batch[..., 0], c1)
    single_2 = eff2.contract_coefficients(x_batch[..., 1], c2)
    np.testing.assert_allclose((single_1 + single_2).cpu().numpy(), dense.cpu().numpy(), atol=1e-13)

    batched = _predict_from_components(x_batch, torch.cat([c1, c2], dim=1), [eff1, eff2], feature_columns=["x1", "x2"])
    np.testing.assert_allclose(batched.cpu().numpy(), dense.cpu().numpy(), atol=1e-13)


@pytest.mark.parametrize("basis_kind", ["s", "p_c1", "p_c2", "w", "f"])
def test_seam_continuity_and_period_wrapping(basis_kind):
    torch.manual_seed(42)
    if basis_kind == "s":
        eff = _make_effect(SplineEffect, "x", 10, 3, 2, 1e-3, "continue", cyclic=True)
    elif basis_kind == "p_c1":
        eff = _make_effect(ChebyshevEffect, "x", 10, 1, 1e-3, "continue", cyclic=True, cyclic_order=1)
    elif basis_kind == "p_c2":
        eff = _make_effect(ChebyshevEffect, "x", 10, 1, 1e-3, "continue", cyclic=True, cyclic_order=2)
    elif basis_kind == "w":
        eff = _make_effect(WaveletEffect, "x", 4, 12, 1e-3, "continue", cyclic=True)
    else:
        eff = _make_effect(FourierEffect, "x", 5, 1, 1e-3, True, "continue")

    theta = torch.randn(eff.get_n_coeffs(), dtype=torch.float64)
    fn = lambda t: eff.transform(t) @ theta
    (fa, fb), (fpa, fpb), (fppa, fppb) = _seam_derivatives(fn, -1.0, 2.0, h=2e-4)

    assert fa == pytest.approx(fb, abs=1e-11)
    assert fpa == pytest.approx(fpb, abs=1e-6, rel=1e-6)
    if basis_kind in ("s", "p_c2", "w", "f"):
        assert fppa == pytest.approx(fppb, abs=1e-4, rel=1e-4)

    # Out-of-range wrapping over [-5, 7] -> [-1, 1)
    x_base = torch.linspace(-0.99, 0.99, 50, dtype=torch.float64)
    y_base = fn(x_base).detach().cpu().numpy()
    for shift in (-4.0, -2.0, 2.0, 4.0, 6.0):
        np.testing.assert_allclose(fn(x_base + shift).detach().cpu().numpy(), y_base, atol=1e-12)


def test_cyclic_chebyshev_distinct_from_fourier_and_spd():
    eff_p = _make_effect(ChebyshevEffect, "x", 8, 1, 1e-2, "continue", cyclic=True, cyclic_order=1)
    eff_f = _make_effect(FourierEffect, "x", 3, 1, 1e-2, True, "continue")
    assert eff_p.get_n_coeffs() == 6
    s_proj = eff_p.build_penalty_matrix().detach().cpu().numpy()
    assert s_proj.shape == (6, 6)
    np.testing.assert_allclose(s_proj, s_proj.T, atol=1e-14)
    assert np.all(np.linalg.eigvalsh(s_proj) > 0.0)

    # Asymmetric periodic polynomial shape should not lie in the 3-mode Fourier span
    x = torch.linspace(-1.0, 1.0, 129, dtype=torch.float64)[:-1]
    phi_p = eff_p.build_feature_map(x)
    phi_f = eff_f.build_feature_map(x)
    resid = phi_p - phi_f @ torch.linalg.lstsq(phi_f, phi_p).solution
    assert float(resid.abs().max().item()) > 1e-2


def test_cyclic_validation_errors():
    with pytest.raises(ValueError):
        SplineEffect("x", 3, 3, 2, 1e-3, "continue", cyclic=True)
    with pytest.raises(ValueError):
        CyclicBoundaryProjection.chebyshev(degree=3, cyclic_order=1)
    with pytest.raises(ValueError):
        CyclicBoundaryProjection.chebyshev(degree=6, cyclic_order=3)
    with pytest.raises(ValueError):
        wrap_periodic_tensor(torch.tensor([0.0]), 0.0, 0.0)
    with pytest.raises(ValueError):
        ta.StaticTAM("y ~ s(x, k=6, cyclic=True, period=-1.0)")
    with pytest.raises(ValueError):
        ta.StaticTAM("y ~ p(x, k=6, cyclic=True, bounds=(10, 0))")


@pytest.mark.parametrize("term", [
    "s(t, k=12, cyclic=True, period=365.0)",
    "s(t, k=12, cyclic=True, bounds=(0, 365))",
    "p(t, k=12, cyclic=True, period=365.0)",
    "w(t, n_scales=3, n_locations=12, cyclic=True, period=365.0)",
    "f(t, m=5, s=1, cyclic=True, period=365.0)",
])
def test_end_to_end_reml_gcv_and_out_of_range_wrapping(term):
    rng = np.random.default_rng(7)
    t = np.linspace(0.0, 364.0, 240)
    y = 2.0 + np.sin(2.0 * np.pi * t / 365.0) + 0.5 * np.cos(4.0 * np.pi * t / 365.0) + 0.05 * rng.standard_normal(len(t))
    df = pd.DataFrame({"t": t, "y": y})

    model = ta.StaticTAM(f"y ~ {term}").auto_fit(df, criterion="reml")
    probe_in = pd.DataFrame({"t": np.linspace(5.0, 360.0, 30)})
    probe_out = pd.DataFrame({"t": probe_in["t"] + 3 * 365.0})
    pred_in = model.predict(probe_in)["Estimatedy"].to_numpy()
    pred_out = model.predict(probe_out)["Estimatedy"].to_numpy()
    np.testing.assert_allclose(pred_in, pred_out, atol=1e-11)
    assert np.corrcoef(model.predict(df)["Estimatedy"].to_numpy(), y)[0, 1] > 0.98

    model_gcv = ta.StaticTAM(f"y ~ {term}").auto_fit(df, criterion="gcv")
    np.testing.assert_allclose(
        model_gcv.predict(probe_in)["Estimatedy"].to_numpy(),
        model_gcv.predict(probe_out)["Estimatedy"].to_numpy(),
        atol=1e-11,
    )


def test_tensor_product_grid_search_and_location_scale_cyclic():
    rng = np.random.default_rng(11)
    n = 300
    doy = np.linspace(0.0, 365.0, n, endpoint=False)
    temp = rng.uniform(-5.0, 30.0, n)
    grp = rng.integers(0, 3, n)
    sigma_true = 0.25 + 0.15 * (1.0 + np.sin(2.0 * np.pi * doy / 365.0))
    y = (
        3.0
        + np.sin(2.0 * np.pi * doy / 365.0) * (1.0 + 0.04 * temp)
        + 0.4 * (grp == 1)
        + sigma_true * rng.standard_normal(n)
    )
    df = pd.DataFrame({"doy": doy, "temp": temp, "grp": grp, "y": y})

    # Tensor products with cyclic s, p, w margins
    for te_term in [
        "te(s(doy, k=10, cyclic=True, period=(0, 365)), s(temp, k=6))",
        "te(p(doy, k=10, cyclic=True, period=(0, 365)), c(grp, n_cat=3))",
        "te(w(doy, n_scales=3, n_locations=8, cyclic=True, period=(0, 365)), s(temp, k=6))",
    ]:
        m = ta.StaticTAM(f"y ~ {te_term}").auto_fit(df, criterion="reml")
        p1 = m.predict(df.iloc[:15])["Estimatedy"].to_numpy()
        p2 = m.predict(df.iloc[:15].assign(doy=df.iloc[:15]["doy"] + 730.0))["Estimatedy"].to_numpy()
        np.testing.assert_allclose(p1, p2, atol=1e-11)

    # grid_search_fit with cyclic term
    m_grid = ta.StaticTAM("y ~ s(doy, k=8, cyclic=True, period=(0, 365), ap=ap_0)").grid_search_fit(
        df.iloc[:240], df.iloc[240:], {"ap_0": [-2.0, 0.0]}
    )
    np.testing.assert_allclose(
        m_grid.predict(df.iloc[:10])["Estimatedy"].to_numpy(),
        m_grid.predict(df.iloc[:10].assign(doy=df.iloc[:10]["doy"] + 365.0))["Estimatedy"].to_numpy(),
        atol=1e-11,
    )

    # Distributional location-scale REML with cyclic mean & scale
    m_ls = ta.StaticTAM({
        "mu": "y ~ s(doy, k=10, cyclic=True, period=(0, 365)) + l(temp)",
        "sigma": "~ s(doy, k=8, cyclic=True, period=(0, 365))",
    }).auto_fit(df, criterion="reml")
    q_in = m_ls.predict_quantiles(df.iloc[:10], [0.1, 0.9]).select_dtypes(include="number")
    q_out = m_ls.predict_quantiles(df.iloc[:10].assign(doy=df.iloc[:10]["doy"] + 365.0), [0.1, 0.9]).select_dtypes(include="number")
    np.testing.assert_allclose(q_in.to_numpy(), q_out.to_numpy(), atol=1e-10)


def test_non_cyclic_backward_compatibility():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"x": np.linspace(0.0, 10.0, 120)})
    df["y"] = 1.5 * np.sin(df["x"]) + 0.1 * rng.standard_normal(len(df))
    m_default = ta.StaticTAM("y ~ s(x, k=8) + p(x, deg=4) + w(x, n_scales=3, n_locations=6)").fit(df)
    m_explicit = ta.StaticTAM(
        "y ~ s(x, k=8, cyclic=False) + p(x, deg=4, cyclic=False) + w(x, n_scales=3, n_locations=6, cyclic=False)"
    ).fit(df)
    np.testing.assert_allclose(
        m_default.predict(df)["Estimatedy"].to_numpy(),
        m_explicit.predict(df)["Estimatedy"].to_numpy(),
        atol=0.0,
    )
