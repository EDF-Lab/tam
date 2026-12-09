# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""With an explicit ``val_data`` and default arguments, ``TAM`` predicts the stored reference values, in any environment."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from tam import TAM, TAMv1


def _frame(n=420, seed=7):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"date": pd.date_range("2021-01-01", periods=n), "x": rng.uniform(-3, 3, n), "z": rng.normal(size=n),
                      "k": rng.integers(0, 3, n).astype(float)})
    d["y"] = 2 * np.sin(d.x) + 0.5 * d.z + 0.3 * d.k + (0.2 + 0.15 * np.abs(d.x)) * rng.normal(size=n)
    return d


# The fit sums in another order from one BLAS, Python or thread count to the next: differences of about 1e-8.
TOLERANCE = 1e-6

REFERENCE = {
    "scale_head": {
        "scale_mode": "heteroscedastic",
        "mean": [-1.0505893659551957, -2.174369572499921, 0.6602775602312764, -1.7162597664807433, -1.1853827106639445, -0.8684824998694809, 0.9380093173097652, 2.7379221720177194],
        "q": [
            [-2.0424714143080953, -1.8389396629635224, -1.0504365078211424, -0.2612301191093786, -0.055157641295933424],
            [-2.71398198922835, -2.609783776146437, -2.174144241380122, -1.7387542871582984, -1.6293815833364451],
            [0.23042270626564537, 0.3016376348062029, 0.6582243632988449, 1.0106577673304205, 1.102605472394875],
            [-2.709956236468138, -2.5064445034156724, -1.7166173578221595, -0.9280957947387263, -0.7308159016598013],
            [-1.8573185587693726, -1.7321363799541878, -1.182512025529854, -0.6336581063414848, -0.5026256014641534],
            [-1.2634647503398404, -1.1874901760990497, -0.8665556980445427, -0.5442776430541519, -0.47371466538490686],
            [0.15054570549349028, 0.30895151813984845, 0.9363384432053945, 1.5618694602800007, 1.7168664433145213],
            [1.9465478973254666, 2.1023928599049517, 2.741451258027403, 3.3762588618599296, 3.5314987395448223],
        ],
    },
    "no_scale_head": {
        "scale_mode": "constant_guard",
        "mean": [-1.0505893659551957, -2.174369572499921, 0.6602775602312764, -1.7162597664807433, -1.1853827106639445, -0.8684824998694809, 0.9380093173097652, 2.7379221720177194],
        "q": [
            [-1.7324898510745361, -1.5751148243528483, -1.050872316028585, -0.5637223700708863, -0.4321957460573596],
            [-2.4458195271138856, -2.39806599255895, -2.1747133947807074, -1.8438496197334073, -1.7199273099396521],
            [0.4019138923250543, 0.4583877027595914, 0.6643726056095998, 0.9129242372872911, 0.9888389334142123],
            [-2.425475947351094, -2.258392539815306, -1.7156098200731573, -1.1535862286247007, -1.0024844375541833],
            [-1.60091721092082, -1.520380481037699, -1.1898550774781005, -0.8522418392971286, -0.7332328952804288],
            [-1.1462548087230915, -1.0829544467650143, -0.8718278094382585, -0.6022742454585079, -0.5061428140487423],
            [0.5025472963978189, 0.5869260959896014, 0.9408443399036214, 1.3125261614978567, 1.3909237751401153],
            [2.127819589788091, 2.2847298321547096, 2.733326020993652, 3.1803416828704303, 3.318007140991145],
        ],
    },
}


@pytest.mark.parametrize("name", sorted(REFERENCE))
@pytest.mark.parametrize("make", [lambda **kw: TAM("v1", **kw), TAMv1], ids=["TAM", "TAMv1"])
def test_explicit_validation_data_gives_the_reference_predictions(name, make):
    d = _frame()
    train, val, test = d.iloc[:300].reset_index(drop=True), d.iloc[300:380].reset_index(drop=True), d.iloc[380:388].reset_index(drop=True)
    # without a predictive distribution the levels are direct fits, made only when they are asked for
    kw = {} if name == "scale_head" else {"distributional": False, "quantiles": (0.05, 0.10, 0.50, 0.90, 0.95)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = make(formula="y ~ e(x) + z + k", date_col="date", **kw).fit(train, val_data=val)
    reference = REFERENCE[name]
    assert model.summary()["scale_mode"] == reference["scale_mode"]
    np.testing.assert_allclose(model.predict_mean(test), reference["mean"], rtol=0.0, atol=TOLERANCE)
    np.testing.assert_allclose(model.predict_quantiles(test).to_numpy(), reference["q"], rtol=0.0, atol=TOLERANCE)
