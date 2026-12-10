# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""A scale head that failed, saturated or ran away is replaced by the constant residual scale; a healthy one is only bounded."""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from tam import TAM, StaticTAM
from tam.estimators._fitting import _guard_scale_head
from tam.model.statistics.estimation import _distributional
from tam.model.statistics.estimation._glm import at_eta_clamp

pytestmark = pytest.mark.filterwarnings("ignore::tam.common.exceptions.TAMExtrapolationWarning")

_HIGH, _LOW = float(np.exp(30.0)), float(np.exp(-30.0))


class _Scale:
    def __init__(self, values, status=None):
        self.values = np.asarray(values, dtype=float)
        if status is not None:
            self._irls_status_ = status

    def predict(self, data):
        return pd.DataFrame({"Estimated__sigma__": self.values[: len(data)]})


class _Mean:
    def predict(self, data):
        return pd.DataFrame({"Estimated__mu__": np.zeros(len(data))})


def _guarded(values, global_variance=2.0, status=None):
    head = SimpleNamespace(
        _scale_submodel_=_Scale(values, status), _global_scale_variance_=global_variance, _location_submodel_=_Mean(),
        target_col_="y", _target_transform_="none", _transform_params_={}, _scale_loss_="gamma", scale_shrinkage=0.0,
        tail_family="auto", kurtosis_threshold=1.0, tail_family_="normal", nu_=None, log_likelihood_=0.0,
    )
    result = SimpleNamespace(scale_guards_={}, degradations_=[])
    _guard_scale_head(result, head, pd.DataFrame({"y": np.random.default_rng(0).standard_normal(len(values))}), "s")
    return head._scale_submodel_, result


def _later(guard, values):
    guard._scale.values = np.asarray(values, dtype=float)
    return guard.predict(pd.DataFrame(index=range(len(values))))["Estimated__sigma__"].to_numpy()


def test_a_healthy_scale_head_keeps_the_range_of_its_training_rows():
    guard, result = _guarded(np.linspace(0.5, 10.8, 200))
    assert (guard.lower, guard.upper) == (0.5, 10.8)
    assert result.degradations_ == [] and guard.constant_fallback is False and guard.clamp_share == 0.0
    np.testing.assert_allclose(_later(guard, [1e-9, 3.0, 1e12]), [0.5, 3.0, 10.8])


def test_a_row_is_at_the_clamp_within_the_tolerance_of_the_bound_of_the_predictor():
    eta = np.array([30.0, -30.0, 30.0 - 5e-6, -30.0 + 5e-6, 30.0 - 2e-5, -30.0 + 2e-5, 0.0])
    assert at_eta_clamp(eta).tolist() == [True, True, True, True, False, False, False]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_variance_at_the_clamp_is_recognised_in_single_and_double_precision(dtype):
    variance = np.exp(np.array([30.0, -30.0, 29.9, -29.9], dtype=dtype))
    assert at_eta_clamp(np.log(variance)).tolist() == [True, True, False, False]
    eta = torch.log(torch.exp(torch.tensor([30.0, -30.0, 29.9], dtype=getattr(torch, dtype.__name__))))
    assert at_eta_clamp(eta).tolist() == [True, True, False]


def test_the_scale_guard_counts_the_clamp_rows_with_the_same_rule():
    inside, outside = float(np.exp(30.0 - 2e-5)), float(np.exp(30.0 - 5e-6))
    guard, _ = _guarded(np.r_[np.full(199, 1e12), inside], global_variance=1e12)
    assert guard.clamp_share == 0.0 and guard.upper == inside
    guard, _ = _guarded(np.r_[np.full(199, 1e12), outside], global_variance=1e12)
    assert guard.clamp_share == pytest.approx(0.005) and guard.upper == 1e12


def test_the_bounds_of_a_head_without_clamp_rows_are_its_training_range_to_the_last_bit():
    values = np.random.default_rng(3).lognormal(0.0, 2.0, 500)
    guard, result = _guarded(values)
    assert guard.lower == float(values.min()) and guard.upper == float(values.max()) and result.degradations_ == []


def test_a_few_rows_at_the_upper_clamp_do_not_make_the_head_constant():
    # one clamp row is far beyond the runaway threshold: the threshold reads the other rows only
    values = np.r_[np.linspace(0.8, 3.8e5, 531), np.full(5, _HIGH)]
    guard, result = _guarded(values, global_variance=2.0)
    assert guard.constant_fallback is False and (guard.lower, guard.upper) == (0.8, 3.8e5)
    assert guard.fallback_reason is None and result.degradations_ == []


def test_every_row_at_the_clamp_makes_the_head_constant():
    guard, result = _guarded(np.full(10, _HIGH))
    assert guard.constant_fallback is True and result.degradations_[0]["reason"] == "clamp_share"


def test_a_few_saturated_rows_do_not_set_the_bounds():
    values = np.r_[np.linspace(0.5, 4.0, 198), _HIGH, _LOW]
    guard, result = _guarded(values)
    assert (guard.lower, guard.upper) == (0.5, 4.0)
    assert guard.clamp_share == pytest.approx(0.01) and guard.constant_fallback is False and result.degradations_ == []


@pytest.mark.parametrize("values, status, reason", [
    (np.r_[np.ones(180), np.full(20, _HIGH)], None, "clamp_share"),
    (np.r_[np.ones(180), np.full(20, _HIGH)], {"failed": True, "saturated_share": 0.1}, "clamp_share"),
    (np.r_[np.ones(199), 1e9], None, "var_ratio"),
    (np.r_[np.ones(197), 1e9, _HIGH, _HIGH], None, "var_ratio"),
    (np.r_[np.ones(199), np.nan], None, "pirls_failed"),
    (np.linspace(0.5, 2.0, 200), {"failed": True, "saturated_share": 0.0}, "pirls_failed"),
], ids=["saturated", "saturated_and_failed", "runaway", "runaway_beside_clamp_rows", "non_finite", "not_converged"])
def test_a_pathological_scale_head_becomes_constant(values, status, reason):
    guard, result = _guarded(values, global_variance=2.0, status=status)
    assert guard.constant_fallback is True and guard.lower == guard.upper == 2.0
    np.testing.assert_allclose(_later(guard, [1e-9, 1e12]), [2.0, 2.0])
    assert result.degradations_[0]["basis"] == "s" and result.degradations_[0]["step"] == "constant_scale"
    assert len(result.degradations_) == 1 and result.degradations_[0]["reason"] == reason == guard.fallback_reason


def test_one_row_at_the_clamp_does_not_set_the_tail_family():
    rng = np.random.default_rng(4)
    x = rng.uniform(0.0, 1.0, 500)
    frame = pd.DataFrame({"x": x, "y": np.sin(6.0 * x) + 0.3 * rng.standard_normal(500)})
    model = StaticTAM({"mu": "y ~ s(x)", "sigma": "y ~ l(x)"}, dist_kwargs={"target_transform": "none"}).fit(frame)
    assert model.tail_family_ == "normal"
    fitted = model._scale_submodel_

    class _OneRowAtTheClamp:
        def predict(self, data):
            out = fitted.predict(data).copy()
            out.iloc[0, out.columns.get_loc("Estimated__sigma__")] = _LOW
            return out

        def __getattr__(self, name):
            return getattr(fitted, name)

    model._scale_submodel_ = _OneRowAtTheClamp()
    residual = frame.y.to_numpy() - _distributional.mu_sigma(model, frame)[0]
    _distributional.fit_tail_family(model, residual / _distributional.mu_sigma(model, frame)[1])
    assert model.tail_family_ == "student_t"  # what the row at the clamp does to the unguarded head
    result = SimpleNamespace(scale_guards_={}, degradations_=[])
    _guard_scale_head(result, model, frame, "s")
    assert model._scale_submodel_.clamp_share == pytest.approx(0.002)
    assert model.tail_family_ == "normal" and model.nu_ is None
    assert model.log_likelihood_ == pytest.approx(_distributional._log_likelihood(model, frame, residual))


def test_the_reweighted_fit_records_how_it_ended():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 400)
    healthy = StaticTAM("y ~ l(x)", loss="gamma").fit(pd.DataFrame({"x": x, "y": rng.gamma(2.0, 1.0 + x)}))
    assert healthy._irls_status_ == {"failed": False, "saturated_share": 0.0}
    extreme = np.exp(90.0 * (x - 0.5))  # the linear predictor leaves the range of the log link on both sides
    steep = StaticTAM("y ~ l(x)", loss="gamma").fit(pd.DataFrame({"x": x, "y": extreme}))
    assert steep._irls_status_["saturated_share"] > 0.1


def test_the_estimator_reports_the_constant_scale():
    rng = np.random.default_rng(1)
    g = rng.integers(0, 2, 600).astype(float)
    frame = pd.DataFrame({"g": g, "x": rng.uniform(0, 1, 600)})
    frame["y"] = frame.x + np.where(g == 0, 0.0, rng.standard_normal(600))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = TAM(method="static", basis="s", formula={"mu": "y ~ l(x) + c(g)", "sigma": "~ c(g)"}).fit(frame)
    info = model.summary()["scale_guard"]["bases"]["s"]
    assert set(info) >= {"train_clamp_row_share", "train_clamp_cap_hit", "constant_fallback", "fallback_reason", "eta_range"}
    assert info["train_clamp_cap_hit"] == (info["train_clamp_row_share"] > 0.0)
    sigma = model.predict(frame)["sigma"].to_numpy()
    assert np.all(np.isfinite(sigma)) and sigma.max() < 10.0
