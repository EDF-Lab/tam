# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""The weighted refit of the location (``refit_rounds``) and the joint location-scale solver (``solver="joint_efs"``)."""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

from tam import TAM, StaticTAM
from tam.model.statistics.estimation import _distributional

pytestmark = [
    pytest.mark.filterwarnings("ignore:The weighted refit of the location"),
    pytest.mark.filterwarnings("ignore::tam.common.exceptions.TAMExtrapolationWarning"),
]

_LOSS = {"mu": "l2", "sigma": "gamma"}


def _data(n=800, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, n)
    sigma = 0.15 * np.exp(1.8 * x)
    frame = pd.DataFrame({"x": x, "y": np.sin(6 * x) + sigma * rng.standard_normal(n)})
    return frame, sigma


def _dummies(head, frame):
    from tam.common.utils import _ensure_dummies

    return _ensure_dummies(frame.copy(), head.group_col_, head.date_col_)


def _model(mu="y ~ s(x, k=15)", sigma="y ~ s(x, k=8)", loss=_LOSS, **dist_kwargs):
    kwargs = {"target_transform": "none", "tail_family": "normal"}
    kwargs.update(dist_kwargs)
    return StaticTAM({"mu": mu, "sigma": sigma}, loss=loss, dist_kwargs=kwargs)


# --- weighted REML of the location ---------------------------------------------------------------------------------
def test_reml_of_a_weighted_model_uses_the_weights():
    frame, sigma = _data()
    frame = frame.assign(w=(1.0 / sigma**2) / np.mean(1.0 / sigma**2))
    model = StaticTAM("y ~ s(x, k=15)")
    model._weight_col_ = "w"
    model.auto_fit(frame, criterion="reml")
    chosen = model.coefficients_.clone()
    model.fit(frame)  # the weighted solve at the selected smoothing
    np.testing.assert_allclose(chosen.numpy(), model.coefficients_.numpy(), atol=1e-6)


def test_the_refit_with_reml_selects_the_smoothing_with_the_weights():
    frame, _ = _data()
    model = _model(refit_rounds=1).auto_fit(frame, criterion="reml")
    location = model._location_submodel_
    assert location.smoothing_criterion_ == "reml"
    working = frame.assign(__mu__=frame.y)
    chosen = location.coefficients_.clone()
    location.fit(working.assign(__w__=location._observation_weights(working)))
    np.testing.assert_allclose(chosen.numpy(), location.coefficients_.numpy(), atol=1e-6)


# --- weight range and rollback ------------------------------------------------------------------------------------
def test_the_inverse_variance_weights_stay_within_the_range():
    variance = np.r_[np.ones(900), np.full(50, 1e-6), np.full(50, 1e6)]
    weights, clipped = _distributional._inverse_variance_weights(variance)
    assert clipped == 100
    assert weights.max() / np.median(weights) <= 25.0 + 1e-9
    assert np.median(weights) / weights.min() <= 25.0 + 1e-9
    wide, _ = _distributional._inverse_variance_weights(variance, 1e3)
    assert wide.max() / np.median(wide) == pytest.approx(1e3)
    with pytest.raises(ValueError, match="weight_range"):
        _model(weight_range=0.5)


@pytest.mark.parametrize("bad", [-1e9, np.nan])
def test_a_round_that_lowers_the_likelihood_is_rolled_back(monkeypatch, bad):
    frame, _ = _data()
    plain = _model().fit(frame).predict_quantiles(frame).to_numpy()
    real = _distributional._log_likelihood
    calls = []

    def scripted(model, working, residual):
        calls.append(None)
        return bad if len(calls) == 2 else real(model, working, residual)

    monkeypatch.setattr(_distributional, "_log_likelihood", scripted)
    with pytest.warns(UserWarning, match="rolled back"):
        model = _model(refit_rounds=3).fit(frame)
    assert model.refit_history_[-1]["rolled_back"] is True
    assert model.n_refits_ == 0 and model.converged_ is False
    np.testing.assert_allclose(model.predict_quantiles(frame).to_numpy(), plain, atol=1e-10)


def test_leverage_of_a_refitted_location_needs_no_weight_column():
    frame, _ = _data(400)
    first = _model().fit(frame)
    weights, _ = _distributional._inverse_variance_weights(_distributional._unshrunk_variance(first, frame))
    location = _model(refit_rounds=1).fit(frame)._location_submodel_
    working = frame.assign(__mu__=frame.y)
    np.testing.assert_allclose(location.leverage(working), location.leverage(working.assign(__w__=weights)), atol=1e-10)
    again = pickle.loads(pickle.dumps(location))
    np.testing.assert_allclose(again.leverage(working), location.leverage(working), atol=1e-12)


def _facade(**kwargs):
    settings = dict(method="static", basis="s", formula={"mu": "y ~ e(x)", "sigma": "~ e(x)"}, criterion="reml")
    settings.update(kwargs)
    return TAM(**settings)


@pytest.mark.parametrize("options", [{"refit_rounds": 2}, {"engine_kwargs": {"dist_kwargs": {"solver": "joint_efs"}}}],
                         ids=["refit", "joint"])
def test_the_estimator_predicts_the_mean_from_the_refitted_location(options):
    frame, _ = _data()
    plain = _facade().fit(frame)
    model = _facade(**options).fit(frame)
    inner = model.estimator_
    head = inner.dist_models_["s"]
    np.testing.assert_allclose(model.predict_mean(frame), head.predict_median(frame), atol=1e-10)
    assert np.max(np.abs(model.predict_mean(frame) - plain.predict_mean(frame))) > 1e-6
    again = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(again.predict_mean(frame), model.predict_mean(frame))
    assert len(model.decompose(frame)) == len(frame)


# --- the joint solver -----------------------------------------------------------------------------------------------
def test_the_solver_option_is_validated():
    with pytest.raises(ValueError, match="solver"):
        _model(solver="newton")
    frame, _ = _data(200)
    with pytest.raises((ValueError, NotImplementedError), match="l2"):
        _model(solver="joint_efs", loss={"mu": "huber", "sigma": "gamma"}).fit(frame)
    panel = pd.concat([frame.assign(g="a"), frame.assign(g="b")], ignore_index=True)
    with pytest.raises((ValueError, NotImplementedError), match="group"):
        StaticTAM({"mu": "y ~ s(x)", "sigma": "y ~ s(x)"}, group_col="g", loss=_LOSS,
                  dist_kwargs={"solver": "joint_efs", "target_transform": "none"}).fit(panel)


def test_the_default_solver_is_decoupled_and_unchanged():
    frame, _ = _data()
    a = _model().fit(frame).predict_quantiles(frame).to_numpy()
    b = _model(solver="decoupled").fit(frame).predict_quantiles(frame).to_numpy()
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("criterion", [None, "reml"], ids=["fixed", "reml"])
def test_the_joint_fit_recovers_both_heads(criterion):
    frame, sigma = _data(1500)
    model = _model(solver="joint_efs")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = model.fit(frame) if criterion is None else model.auto_fit(frame, criterion=criterion)
    mu, sigma_hat = model._mu_sigma(frame)
    # the formula's own (weak) smoothing is noisier than the selected one
    assert np.sqrt(np.mean((mu - np.sin(6 * frame.x.to_numpy())) ** 2)) < (0.1 if criterion is None else 0.085)
    assert np.sqrt(np.mean((np.log(sigma_hat) - np.log(sigma)) ** 2)) < 0.15
    n_mu = model._location_submodel_.coefficients_.numel()
    n_sigma = model._scale_submodel_.coefficients_.numel()
    assert model.joint_covariance_.shape == (n_mu + n_sigma, n_mu + n_sigma)
    assert 1.0 < model.joint_edf_mu_ <= n_mu and 1.0 <= model.joint_edf_sigma_ <= n_sigma
    assert model.joint_n_iter_ >= (0 if criterion is None else 1) and np.isfinite(model.joint_laml_) and model.converged_
    assert len(model.joint_lambdas_) == 2
    again = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(again.predict_quantiles(frame).to_numpy(), model.predict_quantiles(frame).to_numpy())


def test_the_joint_fit_zeroes_the_penalised_score_at_the_selected_smoothing():
    frame, _ = _data(600)
    model = _model(solver="joint_efs").auto_fit(frame, criterion="reml")
    working = frame.assign(__mu__=frame.y, __sigma__=1.0)
    heads = (model._location_submodel_, model._scale_submodel_)
    designs = []
    for head in heads:
        x, _, _ = head._prepare_data(_dummies(head, working), target_col=head.target_col_)
        designs.append(head._build_design_matrix(x)[0].cpu().numpy())
    theta = [head.coefficients_.numpy().reshape(-1) for head in heads]
    mu, eta = designs[0] @ theta[0], designs[1] @ theta[1]
    residual = frame.y.to_numpy() - mu
    n = len(frame)
    penalties = [head._build_penalty_matrix().cpu().numpy() for head in heads]
    # the engine's own stationary conditions: weighted least squares at unit-mean weights, Gamma scoring for the scale
    score_mu = designs[0].T @ (residual * np.exp(-eta)) - n * np.mean(np.exp(-eta)) * penalties[0] @ theta[0]
    score_sigma = designs[1].T @ (0.5 * (residual**2 * np.exp(-eta) - 1.0)) - 0.5 * n * penalties[1] @ theta[1]
    assert np.max(np.abs(score_mu)) < 1e-3 and np.max(np.abs(score_sigma)) < 1e-3


def test_the_location_of_a_joint_fit_refits_to_itself_with_its_weights():
    frame, _ = _data(600)
    location = _model(solver="joint_efs").auto_fit(frame, criterion="reml")._location_submodel_
    working = frame.assign(__mu__=frame.y)
    before = location.predict(working)["Estimated__mu__"].to_numpy()
    location.fit(working.assign(__w__=location._observation_weights(working)))
    # the engine's solver adds its stability ridge (1e-6 n), which the joint solve does not
    np.testing.assert_allclose(before, location.predict(working)["Estimated__mu__"].to_numpy(), atol=5e-4)


def test_the_joint_covariance_follows_the_columns_wherever_the_intercept_is(monkeypatch):
    from tam.model.statistics.estimation import _joint_lss

    frame, _ = _data(400)
    plain = _model(solver="joint_efs").auto_fit(frame, criterion="reml")
    original = _joint_lss.design_and_penalties
    moved = []

    def intercept_last(submodel, working):
        X, y, offset, blocks, constant, coordinates = original(submodel, working)
        order = list(range(1, X.shape[1])) + [0]
        moved.append(order)
        turned_x = X[:, order].clone()
        turned_x[:, -1] *= 2.0  # an intercept column of twos: its coefficient halves
        return turned_x, y, offset, [b[order][:, order] for b in blocks], constant[order][:, order], coordinates

    monkeypatch.setattr(_joint_lss, "design_and_penalties", intercept_last)
    turned = _model(solver="joint_efs").auto_fit(frame, criterion="reml")
    order = moved[0] + [len(moved[0]) + j for j in moved[1]]
    unit = np.ones(len(order))
    unit[[len(moved[0]) - 1, len(order) - 1]] = 0.5
    expected = plain.joint_covariance_[np.ix_(order, order)] * np.outer(unit, unit)
    np.testing.assert_allclose(turned.joint_covariance_, expected, rtol=1e-6, atol=1e-12)


def test_the_weights_of_a_joint_fit_do_not_depend_on_the_unit_of_the_target():
    frame, _ = _data(400)
    weights = []
    for unit in (1.0, 1e5):  # at 1e5 the log variance of the target is above the bound of the standardised solve
        scaled = frame.assign(y=frame.y * unit)
        location = _model(solver="joint_efs").auto_fit(scaled, criterion="reml")._location_submodel_
        weights.append(location._observation_weights(scaled.assign(__mu__=scaled.y)))
    np.testing.assert_allclose(np.asarray(weights[1]), np.asarray(weights[0]), rtol=1e-4)
    np.testing.assert_allclose(np.mean(np.asarray(weights[1])), 1.0, rtol=1e-4)


def test_a_joint_reml_fit_marks_the_effects_of_both_heads_as_reml_fitted():
    frame, _ = _data(400)
    model = _model(solver="joint_efs").fit(frame, select="reml")
    for sub in (model._location_submodel_, model._scale_submodel_):
        assert all(getattr(effect, "_reml_fitted", False) for effect in sub.effects_list_ if effect.n_penalty_coordinates)


def test_the_joint_solver_evaluates_the_criterion_once_per_smoothing_step(monkeypatch):
    from tam.model.statistics.estimation import _joint_lss

    calls = []
    original = _joint_lss._block_pinv_logdet
    monkeypatch.setattr(_joint_lss, "_block_pinv_logdet", lambda *args, **kwargs: calls.append(1) or original(*args, **kwargs))
    frame, _ = _data(400)
    model = _model(solver="joint_efs").fit(frame, select="reml")
    # an evaluation takes the two penalty blocks: one evaluation per smoothing step and the first one (a halved step adds one)
    assert len(calls) / 2 <= model.joint_n_iter_ + 3


@pytest.mark.parametrize("loss", ["huber", "student_t"])
def test_a_weighted_refit_of_a_robust_location_is_refused(loss):
    with pytest.raises(ValueError, match="refit_rounds"):
        _model(refit_rounds=1, loss={"mu": loss, "sigma": "gamma"})
    frame, _ = _data(300)
    with pytest.raises(ValueError, match="refit_rounds"):
        TAM(method="static", basis="s", formula="y ~ e(x)", family=loss, refit_rounds=1).fit(frame)
