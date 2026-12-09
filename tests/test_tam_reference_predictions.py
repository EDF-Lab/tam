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
        "mean": [-1.05527942104117, -2.180379477218654, 0.639614172503009, -1.7302811801675422, -1.1481135953631953, -0.8408476135621223, 0.9221289896339315, 2.764223050391232],
        "q": [
            [-2.0703742279543556, -1.87652233364361, -1.0546557346651313, -0.23367739304983834, -0.043397403376443114],
            [-2.709574026986856, -2.609380918215014, -2.178457450631681, -1.746953986214756, -1.6428449385948378],
            [0.1732040080005563, 0.26746669357167924, 0.6395790348097335, 1.0117514094977138, 1.106228506066227],
            [-2.7385671409642054, -2.535860338930898, -1.7280691498309089, -0.918088773012306, -0.7248490224463597],
            [-1.8295060068957254, -1.6931215961191957, -1.148582693373568, -0.6041203307303802, -0.4679346520189426],
            [-1.2422748064182694, -1.168108997740346, -0.8430861011747776, -0.519425203628395, -0.4434959686223463],
            [0.17039945122771552, 0.28094936306923696, 0.9240585424250816, 1.5642093574240108, 1.6934937550909754],
            [2.0294540741304243, 2.163731693501497, 2.763419855472832, 3.360966249756004, 3.505283875685537],
        ],
    },
    "no_scale_head": {
        "scale_mode": "constant_guard",
        "mean": [-1.05527942104117, -2.180379477218654, 0.639614172503009, -1.7302811801675422, -1.1481135953631953, -0.8408476135621223, 0.9221289896339315, 2.764223050391232],
        "q": [
            [-1.7271498194709003, -1.5709266921434257, -1.0573088511193263, -0.5620293689168737, -0.4394360795919018],
            [-2.477704115225663, -2.418692150381294, -2.1874349908364006, -1.8467294184723912, -1.7157562981431114],
            [0.3139971882207149, 0.3970093519389364, 0.639734485087418, 0.9091654423817205, 0.99323586037716],
            [-2.449335254563807, -2.2756389285944625, -1.7386247032062725, -1.1702183232071688, -1.0151082758268966],
            [-1.5686429245229334, -1.4811483380078336, -1.1464230710300465, -0.778294732563285, -0.6546619511796635],
            [-1.1055364203461142, -1.028559913087916, -0.8322832243582494, -0.5768313498098391, -0.48399905758353345],
            [0.43078037825076543, 0.5333538683830396, 0.917311763730553, 1.3268971139401624, 1.40656405541023],
            [2.2009527256297057, 2.344485986435494, 2.767740284556648, 3.181703817611102, 3.3080124563009705],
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
