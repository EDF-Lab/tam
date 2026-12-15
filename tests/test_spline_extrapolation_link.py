# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

r"""
The default extrapolation of a non-cyclic ``s()`` term follows the link of the head it belongs to: ``'linear'`` with an identity or
logit link, ``'constant'`` with a log link (a straight line on the log scale grows exponentially on the response scale). A written
``extrapolate=`` is kept, and a cyclic term keeps ``'continue'``.
"""
import numpy as np
import pandas as pd
import pytest

from tam import StaticTAM
from tam.model.spectrum import SplineEffect

_LOG_LINK_LOSSES = ("poisson", "negative_binomial", "gamma", "tweedie")


def _data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, n)
    z = rng.uniform(0.0, 1.0, n)
    mean = np.exp(0.2 + 1.5 * x + 0.5 * z)
    return pd.DataFrame({"x": x, "z": z, "y": 1.0 + rng.poisson(mean)})


def _beyond(frame):
    """Rows far above the training range of ``x``, and the same rows held at its upper edge."""
    far = pd.DataFrame({"x": [2.0, 4.0], "z": [0.5, 0.5], "y": [1.0, 1.0]})
    return far, far.assign(x=float(frame["x"].max()))


def _splines(model):
    return [effect for effect in model.effects_list_ if isinstance(effect, SplineEffect)]


def _binary(frame):
    return frame.assign(y=(frame["y"] > frame["y"].median()).astype(float))


@pytest.mark.parametrize("loss", ("l2", "huber", "binomial"))
def test_a_spline_keeps_linear_extrapolation_with_an_identity_or_logit_link(loss):
    frame = _binary(_data()) if loss == "binomial" else _data()
    model = StaticTAM("y ~ s(x, k=8)", loss=loss).fit(frame)
    assert [effect.extrapolate for effect in _splines(model)] == ["linear"]
    far, edge = _beyond(frame)
    assert not np.allclose(model.predict(far)["Estimatedy"], model.predict(edge)["Estimatedy"])


@pytest.mark.parametrize("loss", _LOG_LINK_LOSSES)
def test_a_spline_holds_its_edge_value_with_a_log_link(loss):
    frame = _data()
    model = StaticTAM("y ~ s(x, k=8)", loss=loss).fit(frame)
    assert [effect.extrapolate for effect in _splines(model)] == ["constant"]
    far, edge = _beyond(frame)
    np.testing.assert_allclose(model.predict(far)["Estimatedy"], model.predict(edge)["Estimatedy"], rtol=1e-6)


def test_the_margins_of_a_tensor_product_follow_the_link():
    frame = _data()
    model = StaticTAM("y ~ te(s(x, k=5), s(z, k=5))", loss="poisson").fit(frame)
    assert [margin.extrapolate for margin in model.effects_list_[1].effects] == ["constant", "constant"]


@pytest.mark.parametrize("scale_loss", ("gamma", "l2"))
def test_a_spline_of_the_scale_of_a_distributional_model_holds_its_edge_value(scale_loss):
    frame = _data()
    model = StaticTAM({"mu": "y ~ s(x, k=8)", "sigma": "~ s(x, k=6)"}, loss={"mu": "l2", "sigma": scale_loss},
                      dist_kwargs={"log_target": False, "tail_family": "normal"}).fit(frame)
    assert [effect.extrapolate for effect in _splines(model._scale_submodel_)] == ["constant"]
    assert [effect.extrapolate for effect in _splines(model._location_submodel_)] == ["linear"]
    far, edge = _beyond(frame)
    np.testing.assert_allclose(model._scale_submodel_.predict(far)["Estimated__sigma__"],
                               model._scale_submodel_.predict(edge)["Estimated__sigma__"], rtol=1e-6)


def test_a_written_linear_extrapolation_is_kept_with_a_log_link():
    frame = _data()
    model = StaticTAM("y ~ s(x, k=8, extrapolate='linear')", loss="poisson").fit(frame)
    assert [effect.extrapolate for effect in _splines(model)] == ["linear"]
    far, edge = _beyond(frame)
    assert not np.allclose(model.predict(far)["Estimatedy"], model.predict(edge)["Estimatedy"])


def test_a_cyclic_spline_continues_with_a_log_link():
    frame = _data()
    model = StaticTAM("y ~ s(x, k=8, cyclic=True, period=1.0)", loss="poisson").fit(frame)
    assert [effect.extrapolate for effect in _splines(model)] == ["continue"]
    rows = frame.head(20)
    shifted = rows.assign(x=rows["x"] + 1.0)
    np.testing.assert_allclose(model.predict(shifted)["Estimatedy"], model.predict(rows)["Estimatedy"], rtol=1e-4)
