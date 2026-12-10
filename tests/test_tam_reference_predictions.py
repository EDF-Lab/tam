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
        "mean": [-1.0461235898872345, -2.1713147864738787, 0.6355357998467295, -1.7034806058864103, -1.1614799148876076, -0.8475949065746406, 0.9101526654704778, 2.769924080691979],
        "q": [
            [-2.0189490274485236, -1.846407380188265, -1.045841820256991, -0.24828056490351064, -0.052576065001399164],
            [-2.7093280460719407, -2.605605852064478, -2.1713282403145984, -1.7369402209800844, -1.6389512506729382],
            [0.17525611649957334, 0.2626202186701023, 0.6356571975192568, 1.0073714322206833, 1.0972446786497434],
            [-2.681731529397142, -2.505061968213883, -1.7032832378148606, -0.9030289708446319, -0.7069555853132135],
            [-1.8391786007393285, -1.7162675927383815, -1.161306842874899, -0.60896346928802, -0.4689063928430878],
            [-1.2364669068876386, -1.1666604485092855, -0.847487000786863, -0.5293777666356908, -0.46316457573299064],
            [0.1290904669637157, 0.2685556085072322, 0.9110536921913663, 1.5494356267585254, 1.6932129930556306],
            [2.0136567439804773, 2.1552159750993263, 2.770085807287507, 3.383284649760443, 3.521333226881043],
        ],
    },
    "no_scale_head": {
        "scale_mode": "constant_guard",
        "mean": [-1.0461235898872345, -2.1713147864738787, 0.6355357998467295, -1.7034806058864103, -1.1614799148876076, -0.8475949065746406, 0.9101526654704778, 2.769924080691979],
        "q": [
            [-1.7289249209084747, -1.5691766964122416, -1.0461228543566312, -0.5564139078129205, -0.4391303975078322],
            [-2.45661000569225, -2.392457720333608, -2.171314644761967, -1.8283276592935704, -1.690964153366613],
            [0.32097609562088614, 0.4029823145674072, 0.6355358386361845, 0.9056872678841301, 0.9881715362964383],
            [-2.4252209529033495, -2.2425861045833715, -1.7034801515766178, -1.125229332700716, -0.9742920031406637],
            [-1.5794679417331234, -1.498552458400538, -1.1614801100427592, -0.8137592433062634, -0.6931098865078724],
            [-1.105584081295905, -1.0352731484212527, -0.8475953451567229, -0.6020023430092791, -0.5190813991040452],
            [0.44536487853511864, 0.5435263380821298, 0.9101518425473333, 1.2894596505367368, 1.3685485229919574],
            [2.1890915182060384, 2.334503059588326, 2.7699250268816336, 3.1922596489146784, 3.329229744134668],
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
