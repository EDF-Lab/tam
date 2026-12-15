# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""``TAM`` / ``sTAM`` inside the risk and distribution tools built for ``StaticTAM``.

The tools are ``ConformalDistributionalTAM`` (``predict_quantile``, ``anomaly_score``, ``_mu_sigma``,
``_to_model_scale``, ``_from_model_scale``, ``target_col_``), ``fit_gpd_tail`` (``anomaly_score``) and
``GaussianCopulaTAM`` (``cdf`` and ``fit`` of each margin).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from tam import TAM
from tam.model.statistics.distributions.copula import GaussianCopulaTAM
from tam.model.statistics.risk.conformal import ConformalDistributionalTAM
from tam.model.statistics.risk.extremes import fit_gpd_tail


def _series(n, seed, rho=0.6):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, n)
    e = rng.multivariate_normal([0.0, 0.0], [[1.0, rho], [rho, 1.0]], size=n)
    return pd.DataFrame(
        {
            "x": x,
            "y1": np.sin(3 * x) + (0.2 + 0.4 * x) * e[:, 0],
            "y2": 1.0 + x + (0.3 + 0.2 * x) * e[:, 1],
        }
    )


@pytest.fixture(scope="module")
def fitted():
    frame = _series(1800, 0)
    train, calib, test = frame.iloc[:700], frame.iloc[700:1300], frame.iloc[1300:]
    model = TAM(method="v1", formula="y1 ~ e(x)").fit(train.reset_index(drop=True))
    return model, train, calib.reset_index(drop=True), test.reset_index(drop=True)


# ---- the methods StaticTAM has ----------------------------------------------------------------------------------------------

def test_predict_quantile_has_the_shape_and_values_of_predict_quantiles(fitted):
    model, _, _, test = fitted
    q = model.predict_quantile(test, [0.1, 0.5, 0.9])
    assert q.shape == (len(test), 3) and np.all(np.diff(q, axis=1) >= 0.0)
    one = model.predict_quantile(test, 0.9)
    assert one.shape == (len(test),)
    np.testing.assert_allclose(one, q[:, 2])
    np.testing.assert_allclose(q, model.predict_quantiles(test, taus=[0.1, 0.5, 0.9]).to_numpy(float))


def test_cdf_and_crps_default_to_the_target_column(fitted):
    model, _, _, test = fitted
    np.testing.assert_allclose(model.cdf(test), model.cdf(test, test["y1"].to_numpy()))
    np.testing.assert_allclose(model.crps(test), model.crps(test, test["y1"].to_numpy()))


def test_anomaly_score_z_is_the_exact_normal_score_of_the_cdf(fitted):
    model, _, _, test = fitted
    score = model.anomaly_score(test)
    assert {"predicted_median", "z_score", "tail_pvalue", "anomaly_score", "side"} <= set(score.columns)
    pit = np.clip(model.cdf(test), 1e-12, 1.0 - 1e-12)
    np.testing.assert_allclose(score["z_score"].to_numpy(), stats.norm.ppf(pit))
    assert np.all(np.isfinite(score["anomaly_score"])) and set(score["side"]) <= {"over", "under"}


def test_the_conformal_hooks_are_on_the_response_scale(fitted):
    model, _, _, test = fitted
    mu, sigma = model._mu_sigma(test)
    np.testing.assert_allclose(mu, model.predict_mean(test))
    np.testing.assert_allclose(sigma, model.predict(test)["sigma"].to_numpy())
    values = np.array([1.0, 2.0])
    np.testing.assert_array_equal(model._to_model_scale(values), values)
    np.testing.assert_array_equal(model._from_model_scale(values, "the bound"), values)
    assert model.target_col_ == "y1"


def test_the_hooks_stay_on_the_response_scale_with_a_target_transform():
    frame = _series(500, 3)
    frame["y1"] = np.exp(frame["y1"])
    model = TAM(method="v1", formula="y1 ~ e(x)", target_transform="log").fit(frame)
    mu, sigma = model._mu_sigma(frame)
    np.testing.assert_allclose(mu, model.predict_mean(frame))
    assert np.all(mu > 0.0) and np.all(sigma > 0.0)
    score = model.anomaly_score(frame)
    assert np.all(np.isfinite(score["z_score"]))


# ---- conformal wrapper ---------------------------------------------------------------------------------------------------------

def test_the_conformal_wrapper_covers_at_the_nominal_level(fitted):
    model, _, calib, test = fitted
    conformal = ConformalDistributionalTAM(model, alpha=0.1).calibrate(calib)
    interval = conformal.predict_interval(test)
    covered = float(((test["y1"] >= interval["lower"]) & (test["y1"] <= interval["upper"])).mean())
    assert abs(covered - 0.9) < 0.05
    anomaly = conformal.anomaly(test)
    assert np.all((anomaly["conformal_pvalue"] > 0.0) & (anomaly["conformal_pvalue"] <= 1.0))
    aci = conformal.aci_intervals(test.iloc[:60])
    assert np.all(np.isfinite(aci[["lower", "upper"]].to_numpy()))


# ---- extreme-value tail --------------------------------------------------------------------------------------------------------

def test_the_gpd_tail_fits_and_returns_finite_parameters(fitted):
    model, _, calib, _ = fitted
    tail = fit_gpd_tail(model, calib, threshold_quantile=0.9)
    assert np.isfinite([tail.threshold_, tail.shape_, tail.scale_, tail.exceedance_rate_]).all()
    assert tail.scale_ > 0.0 and 0.0 < tail.exceedance_rate_ < 1.0
    assert np.all(np.isfinite(tail.anomaly_score(np.array([0.5, 3.0, 6.0]))))


# ---- copula ------------------------------------------------------------------------------------------------------------------------

def test_the_copula_binds_fitted_tam_margins_without_refitting_them():
    frame = _series(1500, 5)
    margins = {
        "y1": TAM(method="v1", formula="y1 ~ e(x)").fit(frame),
        "y2": TAM(method="v1", formula="y2 ~ e(x)").fit(frame),
    }
    before = {name: id(m.estimator_.location_models_) for name, m in margins.items()}
    copula = GaussianCopulaTAM(margins).fit(frame)
    assert {name: id(m.estimator_.location_models_) for name, m in margins.items()} == before
    scores = copula.normal_scores(frame)
    assert scores.shape == (len(frame), 2) and np.all(np.isfinite(scores))
    assert abs(copula.correlation_[0, 1] - 0.6) < 0.08
    assert copula.copula_log_density(frame).shape == (len(frame),) and np.all(np.isfinite(copula.copula_log_density(frame)))
    joint = copula.joint_anomaly_score(frame)
    assert list(joint.columns) == ["mahalanobis", "joint_pvalue", "joint_anomaly_score"]
    assert np.all(np.isfinite(joint.to_numpy(float)))


def test_the_copula_still_fits_a_margin_that_was_never_fitted():
    frame = _series(900, 6)
    margins = {"y1": TAM(method="v1", formula="y1 ~ e(x)"), "y2": TAM(method="v1", formula="y2 ~ e(x)").fit(frame)}
    kept = id(margins["y2"].estimator_.location_models_)
    copula = GaussianCopulaTAM(margins).fit(frame)
    assert margins["y1"].estimator_.location_models_
    assert id(margins["y2"].estimator_.location_models_) == kept
    assert np.all(np.isfinite(copula.normal_scores(frame)))


def test_the_cdf_has_no_cliff_in_the_tails(fitted):
    model, _, _, test = fitted
    base = test.iloc[:50].copy()
    mu, sigma = model._mu_sigma(base)
    cdfs = [model.cdf(base, mu + k * sigma) for k in (-4.0, -3.0, -2.5, 2.5, 3.0, 4.0)]
    assert all(np.all((c > 0.0) & (c < 1.0)) for c in cdfs)
    assert np.all(np.diff(np.stack(cdfs[:3]), axis=0) > 0.0) and np.all(np.diff(np.stack(cdfs[3:]), axis=0) > 0.0)
    z = model.anomaly_score(test)["z_score"].to_numpy()
    assert np.abs(z).max() < 6.0


def test_the_fitted_estimator_does_not_keep_the_training_frame(fitted):
    model, *_ = fitted
    assert getattr(model.estimator_, "_tr_view_", None) is None
