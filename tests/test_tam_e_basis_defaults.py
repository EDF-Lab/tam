# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""The sizes and orders an ``e()`` term takes in each basis, the linear column of the wavelets, and the family names."""

import contextlib
import io
import time
import warnings

import numpy as np
import pandas as pd
import pytest

from tam import StaticTAM
from tam.estimators import TAM, TAMv1, sTAM
from tam.estimators.formula_compiler import compile_tam_formula
from tam.estimators.stam import _FAMILY_ALIASES, _FAMILY_TO_LOSS, _canonical_family
from tam.model.statistics.estimation._count_families import TweedieFamily


def _frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"x": rng.uniform(0, 10, n), "z": rng.uniform(0, 1, n), "g": rng.choice(list("abc"), n)})
    d["y"] = np.sin(d.x) + 0.4 * d.x + d.z + 0.1 * rng.standard_normal(n)
    return d


def _one(formula, basis):
    return compile_tam_formula(formula, _frame(), basis)[0].split("~", 1)[1].strip()


def _quiet(call):
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        return call()


def _n_columns(model):
    coefficients = next(iter(model.coefficients_.values())) if isinstance(model.coefficients_, dict) else model.coefficients_
    return int(np.asarray(coefficients).size) - 1


def test_a_curve_of_size_8():
    assert _one("y ~ e(x, d=8)", "s") == "s(x, k=5, extrapolate='constant', placement='quantile')"
    assert _one("y ~ e(x, d=8)", "f") == "f(x, m=4, extrapolate='constant', s=1)"
    assert _one("y ~ e(x, d=8)", "p") == "p(x, deg=8, extrapolate='constant', s=1)"
    assert _one("y ~ e(x, d=8)", "w") == "w(x, n_scales=2, n_locations=8, extrapolate='constant', backbone=True)"


@pytest.mark.parametrize("basis, columns", [("s", 8), ("f", 8), ("p", 8), ("w", 17)])
def test_the_number_of_columns_that_d_gives(basis, columns):
    frame = _frame()
    model = _quiet(lambda: StaticTAM(compile_tam_formula("y ~ e(x, d=8)", frame, basis)[0]).fit(frame))
    assert _n_columns(model) == columns


@pytest.mark.parametrize("formula", ["y ~ e(x, z, d=8)", "y ~ e(x, d=8):e(z, d=8)", "y ~ te(e(x), e(z), d=8)"])
def test_the_margins_of_a_tensor_product_are_capped(formula):
    assert _one(formula, "w").count("n_scales=2, n_locations=5,") == 2 and "backbone" not in _one(formula, "w")
    large = formula.replace("d=8", "d=30")
    assert _one(large, "w").count("n_locations=5,") == 2
    assert _one(large, "p").count("deg=10,") == 2
    assert _one(formula, "p").count("s=1)") == 2 and _one(formula, "f").count("s=1)") == 2


def test_a_slope_is_not_capped_and_a_category_caps_the_margin():
    for formula in ("y ~ e(x, d=8):z", "y ~ te(e(x, d=8), l(z))"):
        assert "n_scales=2, n_locations=8," in _one(formula, "w") and "backbone" not in _one(formula, "w")
        assert "deg=12," in _one(formula.replace("d=8", "d=30"), "p")
    assert "n_scales=2, n_locations=5," in _one("y ~ e(x, d=8):g", "w")
    assert "deg=10," in _one("y ~ e(x, d=30):g", "p")


def test_the_degree_and_the_orders_of_a_curve():
    assert "deg=12," in _one("y ~ e(x, d=30)", "p")
    assert "deg=12," in _one("y ~ e(x, cyclic=True, d=30)", "p")
    for basis in ("f", "p"):
        assert "s=1" in _one("y ~ e(x)", basis)
        assert "s=3" in _one("y ~ e(x, s=3)", basis) and "s=1" not in _one("y ~ e(x, s=3)", basis)
        assert "s=2" in _one("y ~ e(x, smoothness=2)", basis) and "s=1" not in _one("y ~ e(x, smoothness=2)", basis)


def test_written_terms_keep_the_defaults_of_their_basis():
    for term in ("f(x, m=4)", "p(x, deg=8)", "s(x, k=5)", "w(x, n_scales=2, n_locations=4)"):
        assert _one(f"y ~ {term}", term[0]) == term


def test_the_wavelets_are_placed_by_the_distinct_values():
    frame = _frame().assign(x=lambda d: np.floor(d.x / 2.5))  # four values
    assert "n_locations=3," in compile_tam_formula("y ~ e(x)", frame, "w")[0]  # the default size follows the values


@pytest.mark.parametrize("basis", ["s", "f", "p", "w"])
def test_a_curve_stays_flat_beyond_the_training_range(basis):
    train = _frame()
    model = _quiet(lambda: sTAM("y ~ e(x)", basis=basis, distributional=False).fit(train))
    for edge, far in ((train.x.max(), (12.0, 99.0)), (train.x.min(), (-1.0, -50.0))):
        out = model.predict(pd.DataFrame({"x": [edge, *far], "z": 0.5, "g": "a"}))["y_pred"].to_numpy(float)
        np.testing.assert_allclose(out[1:], out[0], atol=1e-8)


def test_the_linear_column_carries_a_straight_line_and_extrapolates_when_asked():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 10, 300)
    train = pd.DataFrame({"x": x, "y": 2.0 * x + 1.0 + 0.01 * rng.standard_normal(300)})
    far = pd.DataFrame({"x": [10.0, 12.0]})
    flat = _quiet(lambda: StaticTAM("y ~ w(x, n_scales=2, n_locations=6, backbone=True)").fit(train))
    held = _quiet(lambda: flat.predict(far))["Estimatedy"].to_numpy(float)
    assert held[1] == pytest.approx(held[0], abs=0.01)
    inside = flat.predict(train)["Estimatedy"].to_numpy(float)
    assert np.sqrt(np.mean((inside - train.y) ** 2)) < 0.02
    line = _quiet(lambda: StaticTAM("y ~ w(x, n_scales=2, n_locations=6, backbone=True, extrapolate='linear')").fit(train))
    out = _quiet(lambda: line.predict(far))["Estimatedy"].to_numpy(float)
    assert out[1] - out[0] > 1.0


def test_the_linear_column_is_part_of_the_one_term():
    train = _frame()
    model = _quiet(lambda: sTAM("y ~ e(x) + z", basis="w", distributional=False).fit(train))
    parts = model.decompose(train)
    assert list(parts.columns) == ["intercept", "effect_e(x)", "effect_z"]
    total = parts.sum(axis=1)
    np.testing.assert_allclose(total, model.predict(train)["y_pred"], atol=1e-9)


def test_a_cyclic_wavelet_has_no_linear_column():
    assert "backbone" not in _one("y ~ e(x, cyclic=True)", "w")
    with pytest.raises(ValueError, match="backbone"):
        _quiet(lambda: StaticTAM("y ~ w(x, n_scales=2, n_locations=4, cyclic=True, backbone=True)").fit(_frame()))


@pytest.mark.parametrize("values", [np.repeat(np.arange(4.0), 50), np.r_[np.zeros(180), np.arange(20.0)], np.arange(12.0)])
def test_quantile_knots_on_ties_few_values_and_few_rows(values):
    rng = np.random.default_rng(2)
    frame = pd.DataFrame({"x": values, "y": np.sin(values) + 0.1 * rng.standard_normal(len(values))})
    model = _quiet(lambda: sTAM("y ~ e(x)", basis="s", distributional=False).fit(frame))
    assert np.all(np.isfinite(model.predict(frame)["y_pred"]))
    assert not model.summary()["degradations"]


@pytest.mark.parametrize("formula", ["y ~ p(x, deg=10, extrapolate='constant'):l(z)",
                                     "y ~ te(p(x, deg=8, extrapolate='constant'), p(z, deg=8, extrapolate='constant'))",
                                     "y ~ e(x, z)"])
def test_the_chebyshev_margins_of_a_tensor_product_are_held_at_the_edges(formula):
    train = _frame()
    if "e(" in formula:
        formula = compile_tam_formula(formula, train, "p")[0]
    formula = formula.replace("p(x, deg=10, extrapolate='constant'):l(z)", "te(p(x, deg=10, extrapolate='constant'), l(z))")
    model = _quiet(lambda: StaticTAM(formula).fit(train))
    edge = model.predict(pd.DataFrame({"x": [train.x.max()], "z": [0.5]}))["Estimatedy"].to_numpy(float)
    far = model.predict(pd.DataFrame({"x": [1000.0], "z": [0.5]}))["Estimatedy"].to_numpy(float)
    np.testing.assert_allclose(far, edge, atol=1e-8)


@pytest.mark.parametrize("make", [lambda family: TAMv1("y ~ e(x)", family=family),
                                  lambda family: TAM("v1", formula="y ~ e(x)", family=family)])
def test_an_unknown_family_is_refused_before_any_fit(make):
    with pytest.raises(ValueError, match="Supported"):
        make("lognormale")
    with pytest.raises(ValueError, match=r"expectiles=\("):
        make("expectile")
    with pytest.raises(ValueError, match=r"quantiles=\("):
        make("quantile")
    for family in ("auto", "Gamma", "negative-binomial", "tweedie", "tweedie(1.5)", "student_t"):
        make(family)


@pytest.mark.parametrize("power, phi", [(1.99, 0.8), (1.99, 3.0), (1.9, 0.2), (1.5, 0.2)])
def test_interpolated_tweedie_quantiles_are_the_solved_ones(power, phi):
    law = TweedieFamily(power)
    law.dispersion = phi
    mu = np.exp(np.random.default_rng(0).uniform(np.log(1.0), np.log(100.0), 120))
    levels = [0.05, 0.5, 0.95]
    np.testing.assert_allclose(law.quantiles(mu, levels), law._solved_quantiles(mu, levels), rtol=1e-5)


def test_a_power_close_to_2_is_quick_and_calibrated():
    rng = np.random.default_rng(4)
    n, power, phi = 3000, 1.99, 0.8
    x = rng.uniform(0, 1, n)
    mu = np.exp(1.5 + np.sin(5 * x))
    jumps = rng.poisson(mu ** (2 - power) / (phi * (2 - power)))
    y = rng.gamma(jumps * (2 - power) / (power - 1), phi * (power - 1) * mu ** (power - 1))
    frame = pd.DataFrame({"x": x, "y": y})
    start = time.perf_counter()
    model = _quiet(lambda: TAMv1("y ~ e(x)", family="tweedie(1.99)", basis="s").fit(frame.iloc[:2000]))
    test = frame.iloc[2000:]
    quantiles = _quiet(lambda: model.predict_quantiles(test, taus=[0.1, 0.5, 0.9]))
    crps = _quiet(lambda: model.crps(test))
    assert time.perf_counter() - start < 30.0  # about a second; the bisection of every row took minutes
    assert np.all(np.isfinite(quantiles.to_numpy())) and np.all(np.isfinite(crps))
    for column, level in zip(quantiles.columns, (0.1, 0.5, 0.9)):
        assert float((test.y.to_numpy() <= quantiles[column].to_numpy()).mean()) == pytest.approx(level, abs=0.05)


_TARGETS = {
    "gaussian": lambda rng, m: np.log(m) + 0.2 * rng.standard_normal(len(m)),
    "huber": lambda rng, m: np.log(m) + 0.2 * rng.standard_t(3, len(m)),
    "student_t": lambda rng, m: np.log(m) + 0.2 * rng.standard_t(3, len(m)),
    "binomial": lambda rng, m: rng.binomial(1, m / (1.0 + m)).astype(float),
    "poisson": lambda rng, m: rng.poisson(m).astype(float),
    "negative_binomial": lambda rng, m: rng.negative_binomial(2, 2.0 / (2.0 + m)).astype(float),
    "gamma": lambda rng, m: rng.gamma(3.0, m / 3.0),
    "tweedie": lambda rng, m: np.where(rng.uniform(size=len(m)) < 0.2, 0.0, rng.gamma(2.0, m / 2.0)),
}
_OTHER_NAMES = {
    "gaussian": ("normal", "l2"), "binomial": ("bernoulli",), "negative_binomial": ("nb", "negbin"),
    "tweedie": ("compound_poisson",), "student_t": ("t", "student", "studentt"),
}


def _spellings(name):
    return (name, name.upper(), f"  {name.title()} ", name.replace("_", "-"), name.replace("_", " "))


def test_the_family_tables_are_those_tested():
    assert set(_FAMILY_TO_LOSS) == set(_TARGETS)
    assert dict(_FAMILY_ALIASES) == {alias: name for name, aliases in _OTHER_NAMES.items() for alias in aliases}
    for name in _TARGETS:
        for written in (name, *_OTHER_NAMES.get(name, ())):
            for spelling in _spellings(written):
                assert _canonical_family(spelling) == name
                sTAM("y ~ e(x)", family=spelling)
                assert sTAM("y ~ e(x)", family=spelling).family == spelling
    assert _canonical_family(" Tweedie (1.5) ") == "tweedie" and _canonical_family("AUTO ") == "auto"


def _family_outputs(frame, family):
    model = _quiet(lambda: TAMv1("y ~ e(x)", family=family, basis="s").fit(frame.iloc[:200]))
    test = frame.iloc[200:]
    point = _quiet(lambda: model.predict(test))
    quantiles = _quiet(lambda: model.predict_quantiles(test, taus=[0.1, 0.5, 0.9]))
    return model.family_, model.loss_name_, np.column_stack([point.to_numpy(float), quantiles.to_numpy(float)])


@pytest.mark.parametrize("name", sorted(_TARGETS))
def test_every_name_of_a_family_gives_the_same_model(name):
    rng = np.random.default_rng(5)
    x = rng.uniform(0, 1, 260)
    frame = pd.DataFrame({"x": x, "y": _TARGETS[name](rng, np.exp(1.0 + np.sin(4 * x)))})
    family, loss, expected = _family_outputs(frame, name)
    assert family == ("gaussian" if name in ("huber", "student_t") else name)  # the deviance the model is judged by
    assert loss == ("l2" if name == "gaussian" else name)
    written = [f"  {name.upper().replace('_', '-')} ", *_OTHER_NAMES.get(name, ())]
    for other in written:
        got = _family_outputs(frame, other)
        assert got[:2] == (family, loss), other
        np.testing.assert_allclose(got[2], expected, rtol=1e-10, err_msg=other)


def test_a_written_tweedie_power_in_any_case():
    rng = np.random.default_rng(6)
    x = rng.uniform(0, 1, 260)
    frame = pd.DataFrame({"x": x, "y": _TARGETS["tweedie"](rng, np.exp(1.0 + np.sin(4 * x)))})
    np.testing.assert_allclose(_family_outputs(frame, " Tweedie(1.4) ")[2], _family_outputs(frame, "tweedie(1.4)")[2], rtol=1e-10)


def _few_values(values, n=300):
    rng = np.random.default_rng(7)
    d = pd.DataFrame({"x": rng.choice(values, n).astype(float), "z": rng.uniform(0, 1, n), "g": rng.choice(list("abc"), n)})
    d["y"] = d.x + d.z + 0.1 * rng.standard_normal(n)
    return d


@pytest.mark.parametrize("values", [[0, 1], [0, 1, 2]])
@pytest.mark.parametrize("formula", ["y ~ e(x)", "y ~ e(x, z)", "y ~ te(e(x), c(g))"])
@pytest.mark.parametrize("basis", ["s", "f", "p", "w"])
def test_a_column_of_few_values_keeps_a_small_basis(values, formula, basis):
    frame = _few_values(values)
    text = compile_tam_formula(formula, frame, basis)[0]
    category = len(values) == 2 and formula != "y ~ e(x)"  # a binary factor of an interaction is a category
    if category:
        assert "c(x," in text
    else:
        size = {"s": "(x, k=3,", "f": "(x, m=1,", "p": "(x, deg=2,", "w": "(x, n_scales=2, n_locations=2,"}[basis]
        assert basis + size in text
    model = _quiet(lambda: sTAM(formula, basis=basis, distributional=False).fit(frame))
    assert np.all(np.isfinite(model.predict(frame)["y_pred"]))
    assert not model.summary()["degradations"]


def test_the_default_size_is_clamped_by_the_values_only():
    frame = _few_values(list(range(6)))
    assert "deg=5," in compile_tam_formula("y ~ e(x)", frame, "p")[0]
    assert "deg=5," in compile_tam_formula("y ~ e(x, s=2)", frame, "p")[0]
    assert "n_locations=5," in compile_tam_formula("y ~ e(x)", frame, "w")[0]
    assert "deg=10," in compile_tam_formula("y ~ e(x)", _frame(24), "p")[0]  # many values, few rows: unchanged
    model = _quiet(lambda: sTAM("y ~ e(x)", basis="p", distributional=False).fit(frame))
    assert model.summary()["clamped_d"] == [{"term": "e(x)", "given": "10", "used": 5}]


@pytest.mark.parametrize("power", [1.99, 1.99997, 1.99999])
def test_a_power_next_to_2_gives_finite_ordered_quantiles(power):
    rng = np.random.default_rng(8)
    x = rng.uniform(0, 1, 400)
    frame = pd.DataFrame({"x": x, "y": rng.gamma(2.0, np.exp(1.5 + np.sin(5 * x)) / 2.0)})
    model = _quiet(lambda: TAMv1("y ~ e(x)", family=f"tweedie({power})", basis="s").fit(frame.iloc[:200]))
    quantiles = _quiet(lambda: model.predict_quantiles(frame.iloc[200:], taus=[0.1, 0.5, 0.9])).to_numpy(float)
    assert np.all(np.isfinite(quantiles)) and np.all(np.diff(quantiles, axis=1) >= 0.0) and np.all(quantiles >= 0.0)
    crps = _quiet(lambda: model.crps(frame.iloc[200:]))
    assert np.all(np.isfinite(crps)) and np.all(crps >= 0.0)


@pytest.mark.parametrize("power", [1.99997, 1.99999, 1.999999])
def test_the_interpolation_gives_way_where_a_node_cannot_be_computed(power):
    law = TweedieFamily(power)
    law.dispersion = 0.5
    mu = np.exp(np.random.default_rng(0).uniform(0.0, 4.0, 400))
    got = law.quantiles(mu, [0.1, 0.9])
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, law._solved_quantiles(mu, [0.1, 0.9]), rtol=1e-5)
