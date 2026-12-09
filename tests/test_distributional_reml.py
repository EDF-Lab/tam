# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Tests for shared efs_newton REML smoothing selection in distributional (location-scale) StaticTAM."""
import numpy as np
import pandas as pd
import pytest

from tam import StaticTAM


def _heteroscedastic_data(rng: np.random.Generator, n: int = 800) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    x = rng.uniform(0.0, 1.0, n)
    mu = 2.0 * np.sin(2.0 * np.pi * x)
    sigma = 0.15 + 0.75 * np.exp(-((x - 0.5) ** 2) / 0.04)
    y = mu + sigma * rng.standard_normal(n)
    return pd.DataFrame({"x": x, "y": y}), mu, sigma


@pytest.mark.parametrize("refit_rounds", [0, 1])
@pytest.mark.filterwarnings("ignore:The weighted refit of the location did not converge:UserWarning")
def test_distributional_select_reml_tunes_both_mu_and_sigma(refit_rounds):
    rng = np.random.default_rng(42)
    train, _, _ = _heteroscedastic_data(rng, 700)
    test, mu_te, sigma_te = _heteroscedastic_data(rng, 400)

    model = StaticTAM(
        {"mu": "y ~ s(x, k=12)", "sigma": "~ s(x, k=10)"},
        loss={"mu": "l2", "sigma": "gamma"},
        dist_kwargs={"target_transform": "none", "scale_correction": "leverage", "refit_rounds": refit_rounds, "tail_family": "auto"},
    ).fit(train, select="reml")

    assert model._location_submodel_.smoothing_criterion_ == "reml"
    assert model._scale_submodel_.smoothing_criterion_ == "reml"
    assert model._location_submodel_.reml_stop_reason_ in ("newton_ok", "newton_bounds", "newton_step_limit")
    assert model._scale_submodel_.reml_stop_reason_ in ("newton_ok", "newton_bounds", "newton_step_limit")

    med = model.predict_median(test)
    q = model.predict_quantiles(test, taus=(0.05, 0.5, 0.95))
    crps = model.crps(test)
    cdf_vals = model.cdf(test)

    assert np.all(np.isfinite(med))
    assert np.all(q["q0.05"].to_numpy() < q["q0.5"].to_numpy())
    assert np.all(q["q0.5"].to_numpy() < q["q0.95"].to_numpy())
    assert np.all(np.isfinite(crps)) and float(np.mean(crps)) > 0.0
    assert np.all((cdf_vals >= 0.0) & (cdf_vals <= 1.0))
    assert np.corrcoef(med, mu_te)[0, 1] > 0.95
    est_sigma = (q["q0.95"].to_numpy() - q["q0.05"].to_numpy()) / (2.0 * 1.6448536)
    assert np.corrcoef(est_sigma, sigma_te)[0, 1] > 0.75
    cov90 = float(np.mean((test["y"].to_numpy() >= q["q0.05"].to_numpy()) & (test["y"].to_numpy() <= q["q0.95"].to_numpy())))
    assert 0.80 <= cov90 <= 0.97


def test_distributional_auto_fit_reml_matches_fit_select_reml():
    rng = np.random.default_rng(7)
    train, _, _ = _heteroscedastic_data(rng, 500)
    test, _, _ = _heteroscedastic_data(rng, 200)

    kwargs = dict(
        formula={"mu": "y ~ s(x, k=10)", "sigma": "~ s(x, k=8)"},
        loss={"mu": "l2", "sigma": "l2"},
        dist_kwargs={"target_transform": "none", "tail_family": "normal"},
    )
    m_fit = StaticTAM(**kwargs).fit(train, select="reml")
    m_auto = StaticTAM(**kwargs).auto_fit(train, criterion="reml")

    np.testing.assert_allclose(m_fit.predict_median(test), m_auto.predict_median(test), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(m_fit.crps(test), m_auto.crps(test), rtol=1e-10, atol=1e-10)


def test_distributional_auto_fit_invalid_criterion_raises():
    rng = np.random.default_rng(1)
    train, _, _ = _heteroscedastic_data(rng, 100)
    model = StaticTAM({"mu": "y ~ s(x, k=6)", "sigma": "~ s(x, k=6)"}, dist_kwargs={"target_transform": "none"})
    with pytest.raises(ValueError, match="criterion must be"):
        model.auto_fit(train, criterion="invalid")
