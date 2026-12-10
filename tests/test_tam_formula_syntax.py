# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""The writings of an interaction in a ``TAM`` formula: ``e(a, b)``, ``te(...)`` and ``a:b`` mean the same, a factor may be an
``e()`` feature, a bare column or a term as written, and a formula that cannot be read raises."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import tam as ta
from tam.estimators.formula_compiler import compile_tam_formula

N = 400
BASES = ("s", "f", "p", "w", "sq", "wq", "l", "rbf")

SAME_WRITINGS = (
    ("e(x, z)", "te(e(x), e(z))", "e(x):e(z)"),
    ("e(x, v, z)", "te(e(x), e(v), e(z))", "e(x):e(v):e(z)", "e(x, v):e(z)", "te(e(x, v), e(z))", "te(te(e(x), e(v)), e(z))", "e(x):te(e(v), e(z))"),
    ("te(e(x), l(z))", "e(x):l(z)"),
    ("te(e(x), z)", "e(x):z"),
    ("te(e(x), c(g))", "e(x):c(g)"),
    ("te(e(x), g)", "e(x):g", "e(x, g)", "e(x):e(g)", "te(e(x), e(g))"),
    ("e(x, month)", "e(x):e(month)", "te(e(x), e(month))"),  # month inside e() is a smooth, integer codes included
    ("te(e(x), month)", "e(x):month"),  # the bare month is a category
    ("e(g, month)", "e(g):e(month)", "te(e(g), e(month))"),
    ("e(g):month", "g:month"),
    ("te(x, z)", "x:z"),
    ("te(s(x, k=5), z)", "s(x, k=5):z"),
    ("e(x, z, d=6)", "te(e(x), e(z), d=6)", "e(x, d=6):e(z, d=6)", "te(e(x, d=6), e(z, d=6))"),
)


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"x": rng.uniform(0, 1, N), "v": rng.uniform(0, 1, N), "z": rng.uniform(0, 1, N),
                         "g": rng.choice(list("abc"), N), "month": rng.integers(1, 7, N)})
    data["y"] = np.sin(4 * data["x"]) * data["z"] + data["v"] * (data["g"] == "a") + 0.1 * rng.normal(size=N)
    return data


def _compiled(terms, frame, basis, **kwargs):
    return compile_tam_formula(f"y ~ {terms}", frame, basis, **kwargs)[0]


@pytest.mark.parametrize("basis", BASES)
@pytest.mark.parametrize("writings", SAME_WRITINGS, ids=lambda w: w[0])
def test_the_writings_of_an_interaction_compile_to_one_formula(frame, writings, basis):
    compiled = [_compiled(term, frame, basis) for term in writings]
    assert compiled == [compiled[0]] * len(writings)


def test_three_features_give_one_tensor_product_of_three_margins(frame):
    out = _compiled("e(x, v, z)", frame, "s")
    assert out.count("te(") == 1 and out.count("s(") == 3


def test_the_pairs_are_written_on_request_for_every_writing(frame):
    pairs = {_compiled(term, frame, "s", high_dim_strategy="pairwise") for term in ("e(x, v, z)", "te(e(x), e(v), e(z))", "e(x):e(v):e(z)")}
    assert len(pairs) == 1 and next(iter(pairs)).count("te(") == 3


def test_a_key_of_the_tensor_product_stays_on_it_and_a_margin_key_reaches_the_margins(frame):
    out = _compiled("te(e(x), e(z, d=9), d=6, ap=-2)", frame, "s")
    assert out == ("y ~ te(s(x, k=3, extrapolate='constant', placement='quantile'), s(z, k=6, extrapolate='constant', placement='quantile'), ap=-2)")


def test_an_e_inside_te_leaves_the_other_written_terms_as_written(frame):
    out = _compiled("s(v, k=5) + te(e(x), e(z))", frame, "f")
    assert out.startswith("y ~ s(v, k=5) + te(f(x, ")


def test_a_formula_of_written_terms_is_rewritten_as_before(frame):
    assert _compiled("te(s(x, k=5), s(z, k=5))", frame, "s") == "y ~ te(s(x, k=5), s(z, k=5))"


@pytest.mark.parametrize("term", ("te(e(x), e(z))", "te(x, z)", "e(x, v, z)", "te(e(x), c(g))"))
def test_tamv1_fits_the_interaction_it_is_given(frame, term):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        model = ta.TAMv1(f"y ~ {term}", min_ls_samples=100).fit(frame)
    summary = model.estimator_.summary()
    assert summary["degradations"] == []
    assert "te(" in model.estimator_.compiled_formulas_["s"]
    assert np.std(model.predict(frame)["y_pred"]) > 0.05


@pytest.mark.parametrize("formula", ("y ~ x*z", "y ~ s(x) + unknown(z)", "y ~ te(unknown(x), z)", "y ~ te(e(x))", "y ~ x - 1"))
def test_a_formula_that_cannot_be_read_raises(frame, formula):
    with pytest.raises((ValueError, RuntimeError), match="Malformed|Unknown effect|two factors|failed to parse"):
        ta.TAMv1(formula, min_ls_samples=100).fit(frame)
