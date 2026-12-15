# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Text, categorical and boolean columns go into ``TAMv1`` as they are, in training, validation and prediction."""

import numpy as np
import pandas as pd
import pytest

from tam.common.exceptions import TAMExtrapolationWarning
from tam.estimators import TAMv1


def _frame(n=420, seed=0):
    rng = np.random.default_rng(seed)
    x, k = rng.uniform(0, 1, n), rng.integers(0, 4, n)
    g, flag = rng.choice(["a", "b", "c"], n), rng.integers(0, 2, n).astype(bool)
    y = np.sin(6 * x) + 0.8 * (g == "b") + 0.5 * flag + 0.3 * (k == 2) + 0.15 * rng.standard_normal(n)
    return pd.DataFrame({"x": x, "g": g, "flag": flag, "k": k, "y": y})


def test_bare_strings_and_booleans_with_an_integer_category():
    data = _frame()
    train, val, test = data.iloc[:260], data.iloc[260:340], data.iloc[340:].copy()
    model = TAMv1("y ~ e(x) + g + flag + c(k)").fit(train, val_data=val)
    predicted = model.predict(test)["y_pred"].to_numpy()
    assert np.sqrt(np.mean((predicted - test["y"]) ** 2)) < 0.25
    for dtype in ("string", "category"):
        assert np.allclose(model.predict(test.astype({"g": dtype}))["y_pred"], predicted)
    unseen = test.assign(g="never seen")
    with pytest.warns(TAMExtrapolationWarning, match="not seen in training"):
        assert np.all(np.isfinite(model.predict(unseen)["y_pred"]))
    assert pd.api.types.is_string_dtype(test["g"]) and test["flag"].dtype == bool  # the caller's frame is left alone
