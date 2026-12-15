# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""A fitted model survives ``pickle.dumps`` / ``pickle.loads`` and predicts the same."""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest
import torch

import tam as ta
from tam import TAM
from tam.model.statistics.estimation import _glm


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(3)
    n = 400
    df = pd.DataFrame({"x1": rng.uniform(size=n), "x2": rng.uniform(size=n)})
    mu = np.exp(0.5 + np.sin(3 * df["x1"]))
    df["y"] = np.sin(3 * df["x1"]) + (0.2 + df["x1"]) * rng.normal(size=n)
    df["count"] = rng.poisson(mu).astype(float)
    return df


def _round_trip(model):
    return pickle.loads(pickle.dumps(model))


def _same(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    assert np.max(np.abs(a - b)) < 1e-12


def test_static_tam_with_a_scale_head(frame):
    model = ta.StaticTAM(
        formula={"mu": "y ~ s(x1, k=8) + s(x2, k=6)", "sigma": "~ s(x1, k=5)"},
        loss={"mu": "l2", "sigma": "gamma"},
        dist_kwargs={"log_target": False},
    ).fit(frame)
    copy = _round_trip(model)
    _same(model.predict_median(frame), copy.predict_median(frame))


def test_poisson_static_tam(frame):
    model = ta.StaticTAM("count ~ s(x1, k=8) + s(x2, k=6)", loss="poisson").fit(frame)
    copy = _round_trip(model)
    _same(model.predict(frame)["Estimatedcount"], copy.predict(frame)["Estimatedcount"])


def test_tam_v1_with_a_scale_head(frame):
    model = TAM(method="v1", formula="y ~ e(x1) + e(x2)", distributional=True, quantiles=True).fit(frame)
    copy = _round_trip(model)
    _same(model.predict_mean(frame), copy.predict_mean(frame))
    _same(model.predict_quantiles(frame), copy.predict_quantiles(frame))


def test_tam_static(frame):
    model = TAM(method="static", basis="s", formula="y ~ e(x1) + e(x2)", criterion="reml").fit(frame)
    copy = _round_trip(model)
    _same(model.predict_mean(frame), copy.predict_mean(frame))


@pytest.mark.parametrize("name", ["gaussian", "gamma", "poisson", "binomial"])
def test_the_variance_functions_are_named_and_unchanged(name):
    family = getattr(_glm, f"{name}_family")()
    mu = torch.tensor([0.05, 0.3, 0.5, 0.9], dtype=torch.float64)
    expected = {
        "gaussian": torch.ones_like(mu),
        "gamma": mu * mu,
        "poisson": mu,
        "binomial": (mu * (1.0 - mu)).clamp_min(_glm._TINY),
    }[name]
    variance = family.variance
    assert variance.__module__ == _glm.__name__ and "<lambda>" not in variance.__qualname__
    assert torch.equal(variance(mu), expected)
