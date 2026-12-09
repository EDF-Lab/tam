# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""What the grid search and the GCV search of ``StaticTAM`` hand over to the fitted model."""

import numpy as np
import pandas as pd

from tam import StaticTAM


def _counts(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    mean = np.exp(1.0 + np.sin(6 * x))
    return pd.DataFrame({"x": x, "y": rng.negative_binomial(2.0, 2.0 / (2.0 + mean)).astype(float)})


def test_the_grid_search_keeps_the_dispersion_of_the_winner():
    df = _counts()
    train, val = df.iloc[:400], df.iloc[400:]
    # the first candidate wins: the dispersion left by the last one evaluated would be that of a far poorer fit
    model = StaticTAM("y ~ s(x, k=12, ap='a')", loss="negative_binomial").grid_search_fit(train, val, {"a": [-4, 6]})
    alone = StaticTAM("y ~ s(x, k=12, ap=-4)", loss="negative_binomial")
    alone.fit(train)
    assert model.token_values_ == {"a": -4}
    assert model.dispersion_ == model._reweighting_strategy_.dispersion
    np.testing.assert_allclose(model.dispersion_, alone._reweighting_strategy_.dispersion, rtol=0.02)


def test_the_grid_search_counts_the_levels_of_a_category_as_a_fit_does():
    rng = np.random.default_rng(1)
    g = rng.choice([0, 5, 9], 300)
    x = rng.uniform(0, 1, 300)
    df = pd.DataFrame({"g": g, "x": x, "y": g / 3.0 + x + 0.1 * rng.standard_normal(300)})
    model = StaticTAM("y ~ c(g) + s(x, k='k')").grid_search_fit(df.iloc[:200], df.iloc[200:], {"k": [6]})
    alone = StaticTAM("y ~ c(g) + s(x, k=6)")
    alone.fit(df.iloc[:200])
    assert [e.get_n_coeffs() for e in model.effects_list_] == [e.get_n_coeffs() for e in alone.effects_list_]


def test_the_gcv_search_uses_the_observation_weights():
    rng = np.random.default_rng(2)
    x = rng.uniform(0, 1, 400)
    y = np.sin(6 * x) + 0.05 * rng.standard_normal(400)
    weight = np.ones(400)
    y[:100] += rng.normal(0.0, 5.0, 100)  # rows that carry no weight
    weight[:100] = 0.0
    df = pd.DataFrame({"x": x, "y": y, "w": weight})
    model = StaticTAM("y ~ s(x, k=12)")
    model._weight_col_ = "w"
    model.auto_fit(df, criterion="gcv")
    error = model.predict(df.iloc[100:])["Estimatedy"].to_numpy() - np.sin(6 * x[100:])
    assert np.sqrt(np.mean(error**2)) < 0.05


def test_the_syntax_guide_shows_the_current_defaults(capsys, caplog):
    caplog.set_level("INFO")
    StaticTAM.show_syntax()
    shown = capsys.readouterr().out + caplog.text
    rows = {token: next(line for line in shown.splitlines() if token in line) for token in ("s(x)", "f(x)", "p(x)", "w(x)")}
    assert "s=2" in rows["f(x)"] and "s=2" in rows["p(x)"]
    for token in ("s(x)", "p(x)", "w(x)"):
        assert "cyclic" in rows[token]
    for token in ("s(x)", "w(x)"):
        assert "placement" in rows[token]
    assert "log link" in rows["s(x)"]


def test_a_formula_with_a_plus_inside_a_term_is_split_at_the_top_level():
    from tam.common.utils import parse_formula_to_terms

    _, terms = parse_formula_to_terms("y ~ s(x, bounds=(0, +1)) + l(z)")
    assert [term["feature"] for term in terms] == ["x", "z"]
