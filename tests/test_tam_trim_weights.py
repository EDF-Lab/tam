# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""The trimmed weights of the bases: equal weights on those near the best validation loss."""

import contextlib
import io
import warnings

import numpy as np
import pandas as pd
import pytest

from tam.estimators import TAM, TAMv1, sTAM
from tam.estimators.otam import fit_simplex_weights_crps, fit_simplex_weights_deviance, oTAM, trim_weights

HEADS = ("mean", "distributional", "quantiles")


def _quiet(call):
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        return call()


def _frame(n=500, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"x": rng.uniform(0, 10, n), "z": rng.uniform(0, 1, n)})
    d["y"] = np.sin(d.x) + 0.4 * d.x + d.z + 0.3 * rng.standard_normal(n)
    return d


def test_the_rule_keeps_the_bases_near_the_best_loss():
    got = trim_weights(["a", "b", "c", "d"], [1.0, 1.25, 1.2501, np.nan], 1.25)
    assert got == {"a": 0.5, "b": 0.5, "c": 0.0, "d": 0.0}
    assert trim_weights(["a", "b"], [np.inf, np.nan], 1.25) is None
    assert trim_weights(["a", "b"], [0.0, 1e-9], 1.25) == {"a": 1.0, "b": 0.0}


def test_a_fit_listed_twice_counts_once():
    a, b = np.zeros(3), np.ones(3)
    assert trim_weights(["s", "sq", "f"], [1.0, 1.0, 1.1], 1.25, [a, a.copy(), b]) == {"s": 0.25, "sq": 0.25, "f": 0.5}


def test_a_basis_that_blows_up_out_of_range_is_dropped():
    rng = np.random.default_rng(1)
    y = rng.standard_normal(200)
    noise = rng.standard_normal(200)
    good = {b: y + s * noise for b, s in (("s", 0.30), ("p", 0.31), ("w", 0.32))}
    mu = {**good, "f": np.where(np.arange(200) < 150, y, 1e6)}
    levels = np.linspace(-1.6, 1.6, 19)
    q19 = {b: m[:, None] + 0.3 * levels[None, :] for b, m in mu.items()}
    agg = oTAM(weighting="trim").fit_weights(y, mu, q19_val_preds=q19)
    for head in HEADS:
        assert agg.weights_[head] == {"s": 1 / 3, "p": 1 / 3, "w": 1 / 3, "f": 0.0}
    # a basis that is not finite is dropped too, and the others keep their own scores
    broken = {**q19, "f": np.full((200, 19), np.nan)}
    assert fit_simplex_weights_crps(y, broken, "l2", trim_ratio=1.25)["f"] == 0.0
    np.testing.assert_allclose(fit_simplex_weights_deviance(y, {**good, "f": np.full(200, np.nan)}, "l2", trim_ratio=1.25)["s"], 1 / 3)


def test_every_head_has_equal_weights_when_all_bases_are_near():
    frame = _frame()
    model = _quiet(lambda: TAMv1("y ~ e(x) + e(z)", trim_ratio=1e6).fit(frame))
    for head in HEADS:
        assert model.weights_[head] == dict.fromkeys("sfpw", 0.25)


def test_the_default_trims_and_the_kept_bases_are_equal():
    frame = _frame()
    model = _quiet(lambda: TAMv1("y ~ e(x) + e(z)").fit(frame))
    assert model.estimator_.weighting == "trim" and model.estimator_.trim_ratio == 1.25
    for weights in model.weights_.values():
        kept = [w for w in weights.values() if w > 0.0]
        assert kept and np.allclose(kept, 1.0 / len(kept))
    assert np.all(np.isfinite(_quiet(lambda: model.predict(frame))["y_pred"]))


def test_each_group_is_trimmed_on_its_own_rows():
    frame = _frame().assign(g=lambda d: np.where(d.z > 0.5, "a", "b"))
    model = _quiet(lambda: sTAM("y ~ e(x) | g").fit(frame))
    assert model.group_weights_
    for per_group in model.group_weights_.values():
        for weights in per_group.values():
            kept = [w for w in weights.values() if w > 0.0]
            assert np.allclose(kept, 1.0 / len(kept))


@pytest.mark.parametrize("make", [
    lambda **k: sTAM("y ~ e(x)", **k), lambda **k: TAM("v1", formula="y ~ e(x)", **k),
    lambda **k: TAM("static", formula="y ~ e(x)", **k),
])
def test_the_simplex_stays_available_and_options_are_checked(make):
    frame = _frame()
    model = _quiet(lambda: make(weighting="simplex").fit(frame))
    assert model.weights_["mean"] and sum(model.weights_["mean"].values()) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="weighting"):
        make(weighting="equal")
    with pytest.raises(ValueError, match="trim_ratio"):
        make(trim_ratio=0.9)
