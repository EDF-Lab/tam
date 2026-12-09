# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tam.estimators.formula_compiler import (
    MULTIVARIATE_BASES,
    SEPARABLE_BASES,
    compile_tam_formula,
    synthesize_tam_formula,
)


def _sample_df(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "y": rng.normal(size=n),
            "x1": rng.uniform(0, 1, size=n),
            "x2": rng.uniform(-1, 1, size=n),
            "x3": rng.uniform(0, 2, size=n),
            "cat": pd.Categorical(rng.choice(["a", "b", "c"], size=n)),
            "g": rng.choice(["grp1", "grp2"], size=n),
            "dt": pd.date_range("2025-01-01", periods=n, freq="h"),
            "off": rng.uniform(0.1, 0.5, size=n),
        }
    )


def test_synthesize_tam_formula_excludes_target_group_date_offset():
    df = _sample_df()
    formula = synthesize_tam_formula(
        df,
        target_col="y",
        group_col="g",
        date_col="dt",
        offset_col="off",
    )
    assert formula.startswith("y ~ ")
    assert "e(x1)" in formula
    assert "e(x2)" in formula
    assert "e(x3)" in formula
    assert "cat" in formula
    assert "g" not in formula.split("~", 1)[1]
    assert "dt" not in formula.split("~", 1)[1]
    assert "offset(off)" in formula.split("~", 1)[1]


def test_compile_bare_columns_numeric_vs_categorical():
    df = _sample_df()
    compiled, term_map = compile_tam_formula("y ~ x1 + cat", df, target_basis="s")
    assert "l(x1)" in compiled
    assert "c(cat, topo='nominal', unseen='mean')" in compiled
    assert term_map["x1"] == ["effect_x1"]
    assert term_map["cat"] == ["effect_cat"]


def test_compile_1d_effects_and_kwargs():
    df = _sample_df()
    for basis in ("s", "f", "p", "w"):
        compiled, term_map = compile_tam_formula(
            "y ~ e(x1, cyclic=True, extrapolate='linear')",
            df,
            target_basis=basis,
        )
        assert f"{basis}(x1," in compiled
        assert "cyclic=True, extrapolate='linear'" in compiled
        assert "e(x1" in next(iter(term_map))


def test_compile_2d_separable_vs_multivariate():
    df = _sample_df()
    for basis in sorted(SEPARABLE_BASES):
        compiled, _ = compile_tam_formula("y ~ e(x1, x2)", df, target_basis=basis)
        assert f"te({basis}(x1" in compiled and f"{basis}(x2" in compiled

    for basis in sorted(MULTIVARIATE_BASES):
        compiled, _ = compile_tam_formula("y ~ e(x1, x2)", df, target_basis=basis)
        assert f"{basis}(x1, others='x2')" in compiled


def test_compile_3d_high_dim_pairwise_vs_multivariate():
    df = _sample_df()
    compiled_sep, term_map = compile_tam_formula(
        "y ~ e(x1, x2, x3)",
        df,
        target_basis="s",
        high_dim_strategy="pairwise",
        max_te_dim=2,
    )
    assert "te(s(x1" in compiled_sep
    assert "s(x2" in compiled_sep
    assert "s(x3" in compiled_sep
    assert len(next(iter(term_map.values()))) == 3

    compiled_mv, _ = compile_tam_formula(
        "y ~ e(x1, x2, x3)",
        df,
        target_basis="rbf",
    )
    assert "rbf(x1, others='x2|x3')" in compiled_mv


def test_compile_pinned_basis_preserved():
    df = _sample_df()
    compiled, _ = compile_tam_formula("y ~ f(x1) + e(x2)", df, target_basis="s")
    assert "f(x1)" in compiled
    assert "s(x2, k=7, extrapolate='constant', placement='quantile')" in compiled


def test_compile_group_col_orthogonality():
    df = _sample_df()
    compiled, term_map = compile_tam_formula("y ~ e(x1) + e(x2)", df, target_basis="s")
    assert "g" not in compiled
    assert "g" not in term_map


def test_compile_linear_neural_tree_strip_smooth_kwargs_and_te():
    df = _sample_df()
    formula = "y ~ s(x1, k=10, ap=-3, cyclic=True) + te(s(x1, k=5), s(x2, k=5)) + c(cat)"

    with pytest.warns(UserWarning, match="cyclic"):
        comp_l, _ = compile_tam_formula(formula, df, target_basis="l")
    assert "l(x1" in comp_l
    assert "l(x2)" in comp_l
    assert comp_l.count("l(x1") == 1
    assert "k=" not in comp_l
    assert "cyclic" not in comp_l
    assert "te(" not in comp_l

    for b in ("n", "t"):
        with pytest.warns(UserWarning, match="cyclic"):
            comp_mv, _ = compile_tam_formula(formula, df, target_basis=b)
        assert f"{b}(x1, ap=-3)" in comp_mv
        assert f"{b}(x1, others='x2')" in comp_mv
        assert "k=" not in comp_mv
        assert "cyclic" not in comp_mv
        assert "te(" not in comp_mv


def test_compile_representative_biblio_te_and_mixed_categorical():
    df = _sample_df()
    df["Y"] = df["x1"]
    df["X"] = df["x2"]
    df["log_conc"] = df["x1"]
    df["Plant_uo"] = df["cat"]

    # 1. Pure continuous te(): collapses for n/t, bounded for w, linear for l
    comp_w, _ = compile_tam_formula("y ~ te(s(Y, k=10, ap=-3), s(X, k=10, ap=-3))", df, target_basis="w")
    assert "n_scales=2, n_locations=3" in comp_w
    for b in ("n", "t"):
        comp_mv, _ = compile_tam_formula("y ~ te(s(Y, k=10, ap=-3), s(X, k=10, ap=-3))", df, target_basis=b)
        assert f"{b}(Y, others='X'" in comp_mv
        assert "te(" not in comp_mv

    # 2. Mixed smooth x categorical te(..., c(...)): preserves c(Plant_uo) inside te()
    f_mix = "y ~ s(log_conc, k=5, ap=-3) + te(s(log_conc, k=5, ap=-3), c(Plant_uo, ap=-3))"
    for b in ("l", "n", "t"):
        comp_mix, _ = compile_tam_formula(f_mix, df, target_basis=b)
        assert f"te({b}(log_conc, ap=-3), c(Plant_uo, ap=-3))" in comp_mix


def test_compile_integer_categorical_and_colon_interactions():
    rng = np.random.default_rng(7)
    n = 120
    df = pd.DataFrame({
        "Load": rng.normal(50000.0, 4000.0, size=n),
        "temperature": rng.uniform(0.0, 30.0, size=n),
        "toy": rng.uniform(0.0, 1.0, size=n),
        "day_type_week": rng.integers(0, 7, size=n),
    })

    surface, _ = compile_tam_formula("Load ~ e(temperature, day_type_week)", df, target_basis="s")
    assert surface.startswith("Load ~ te(s(temperature,") and ", s(day_type_week," in surface and "c(" not in surface
    c1, _ = compile_tam_formula("Load ~ te(e(temperature), day_type_week) + e(toy) + day_type_week", df, target_basis="s")
    c2, _ = compile_tam_formula("Load ~ e(temperature): day_type_week + e(toy) + day_type_week", df, target_basis="s")
    assert c1 == c2
    assert "te(s(temperature, k=7, extrapolate='constant', placement='quantile'), c(day_type_week, topo='nominal', unseen='mean'))" in c1
    assert "s(toy, k=7, extrapolate='constant', placement='quantile')" in c1
    assert "c(day_type_week, topo='nominal', unseen='mean')" in c1
    assert "l(day_type_week)" not in c1

    c3, _ = compile_tam_formula("Load ~ e(temperature):day_type_week + e(toy):day_type_week", df, target_basis="s")
    assert "te(s(temperature, k=7, extrapolate='constant', placement='quantile'), c(day_type_week, topo='nominal', unseen='mean'))" in c3
    assert "te(s(toy, k=7, extrapolate='constant', placement='quantile'), c(day_type_week, topo='nominal', unseen='mean'))" in c3


def test_compile_d_basis_dim_and_dotted_names_and_univariate_e() -> None:
    """d= is the number of columns in s/f/p and half that of w (plus its line), dotted bare names work, e() stays smooth."""
    import numpy as np
    from tam import StaticTAM

    rng = np.random.default_rng(123)
    n = 120
    df = pd.DataFrame({
        "x": np.linspace(0.0, 1.0, n),
        "month": np.tile(np.arange(1, 13), n // 12),
        "log.net.area": rng.normal(size=n),
        "day.of.week": np.tile(np.arange(7), n // 7 + 1)[:n],
        "y": rng.normal(size=n),
    })

    for cyclic in (False, True):
        cyc_str = ", cyclic=True" if cyclic else ""
        formula = f"y ~ e(x, d=10{cyc_str})"
        for b in ("s", "f", "p", "w"):
            comp, _ = compile_tam_formula(formula, df, b)
            m = StaticTAM(formula=comp).fit(df)
            g0 = next(iter(m.coefficients_.values())) if isinstance(m.coefficients_, dict) else m.coefficients_
            basis_cols = int(np.asarray(g0).size) - 1
            expected_cols = 10 if b != "w" else 20 + (not cyclic)  # w: two scales of d locations, and the line
            assert basis_cols == expected_cols, f"basis={b}, cyclic={cyclic}, comp={comp}, basis_cols={basis_cols}"

    c_dotted, _ = compile_tam_formula("y ~ e(x, d=8) + log.net.area + day.of.week", df, "s")
    assert c_dotted == "y ~ s(x, k=5, extrapolate='constant', placement='quantile') + l(log.net.area) + c(day.of.week, topo='nominal', unseen='mean')"

    for b, expected in [
        ("s", "y ~ s(month, k=10, cyclic=True, period='auto')"),
        ("f", "y ~ f(month, m=5, cyclic=True, period='auto', s=1)"),
        ("p", "y ~ p(month, deg=12, cyclic=True, period='auto', s=1)"),
        ("w", "y ~ w(month, n_scales=2, n_locations=10, cyclic=True, period='auto')"),
    ]:
        c_uni, _ = compile_tam_formula("y ~ e(month, d=10, cyclic=True)", df, b)
        assert c_uni == expected


def test_compile_default_d10_cat_kwargs_and_extrapolate() -> None:
    """Bare e(x) and e(x):cat default to d=10, ordered pandas Categoricals emit topo='ordinal', and extrapolate/cat kwargs forward."""
    import numpy as np

    n = 60
    df = pd.DataFrame({
        "x": np.linspace(0.0, 1.0, n),
        "day_type_week": np.tile(np.arange(7), n // 7 + 1)[:n],
        "ord_cat": pd.Categorical(["low", "mid", "high"] * (n // 3), categories=["low", "mid", "high"], ordered=True),
        "nom_cat": pd.Categorical(["a", "b", "c"] * (n // 3), categories=["a", "b", "c"], ordered=False),
        "y": np.linspace(1.0, 2.0, n),
    })

    for b, expected in [
        ("s", "y ~ s(x, k=7, extrapolate='constant', placement='quantile')"),
        ("f", "y ~ f(x, m=5, extrapolate='constant', s=1)"),
        ("p", "y ~ p(x, deg=10, extrapolate='constant', s=1)"),
        ("w", "y ~ w(x, n_scales=2, n_locations=10, extrapolate='constant', backbone=True)"),
    ]:
        comp, _ = compile_tam_formula("y ~ e(x)", df, b)
        assert comp == expected

    c_colon, _ = compile_tam_formula("y ~ e(x):day_type_week", df, "s")
    assert c_colon == "y ~ te(s(x, k=7, extrapolate='constant', placement='quantile'), c(day_type_week, topo='nominal', unseen='mean'))"

    c_cats, _ = compile_tam_formula("y ~ ord_cat + nom_cat + day_type_week", df, "s")
    assert c_cats == "y ~ c(ord_cat, topo='ordinal', unseen='mean') + c(nom_cat, topo='nominal', unseen='mean') + c(day_type_week, topo='nominal', unseen='mean')"

    for b, expected in [
        ("s", "y ~ s(x, k=7, extrapolate='linear', placement='quantile') + c(nom_cat, topo='ordinal', unseen='zero')"),
        ("f", "y ~ f(x, m=5, extrapolate='linear', s=1) + c(nom_cat, topo='ordinal', unseen='zero')"),
        ("p", "y ~ p(x, deg=10, extrapolate='linear', s=1) + c(nom_cat, topo='ordinal', unseen='zero')"),
        ("w", "y ~ w(x, n_scales=2, n_locations=10, extrapolate='linear', backbone=True) + c(nom_cat, topo='ordinal', unseen='zero')"),
    ]:
        c_ext, _ = compile_tam_formula(
            "y ~ e(x, extrapolate='linear') + e(nom_cat, topo='ordinal', unseen='zero')", df, b
        )
        assert c_ext == expected


def test_factory_fpw_defaults() -> None:
    """f/p default to Sobolev order s=2, a non-cyclic w extrapolates as a constant, and explicit arguments win."""
    import numpy as np
    from tam import StaticTAM

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": np.linspace(0.0, 1.0, 40), "y": rng.normal(size=40)})

    def effect(formula: str):
        return StaticTAM(formula=formula).fit(df).effects_list_[1]

    # Defaults
    assert effect("y ~ f(x, m=5)").s == 2
    assert effect("y ~ f(x, m=4, cyclic=True)").s == 2
    assert effect("y ~ p(x, deg=10)").s == 2
    assert effect("y ~ p(x, deg=10)").extrapolate == "saturation"
    assert effect("y ~ p(x, deg=10, cyclic=True)").extrapolate == "continue"
    assert effect("y ~ w(x, n_scales=2, n_locations=5)").extrapolate == "constant"
    assert effect("y ~ w(x, n_scales=2, n_locations=5, cyclic=True)").extrapolate == "continue"

    # Explicit arguments are kept
    assert effect("y ~ f(x, m=5, s=1)").s == 1
    assert effect("y ~ p(x, deg=10, s=0)").s == 0
    assert effect("y ~ w(x, n_scales=2, n_locations=5, extrapolate='continue')").extrapolate == "continue"


def test_wavelet_default_extrapolates_as_constant() -> None:
    """A non-cyclic wavelet term gives the same prediction at any point beyond the training range."""
    import numpy as np
    from tam import StaticTAM

    rng = np.random.default_rng(1)
    x = np.linspace(0.0, 1.0, 60)
    df = pd.DataFrame({"x": x, "y": np.sin(4.0 * x) + 0.05 * rng.normal(size=x.size)})
    model = StaticTAM(formula="y ~ w(x, n_scales=2, n_locations=5)").fit(df)
    far = pd.DataFrame({"x": [2.0, 5.0]})
    pred = model.predict(far)["Estimatedy"].to_numpy(float)
    assert abs(pred[0] - pred[1]) < 1e-10


_E_CONSTANT = {
    "s": "y ~ s(x1, k=7, extrapolate='constant', placement='quantile')",
    "f": "y ~ f(x1, m=5, extrapolate='constant', s=1)",
    "p": "y ~ p(x1, deg=10, extrapolate='constant', s=1)",
    "w": "y ~ w(x1, n_scales=2, n_locations=10, extrapolate='constant', backbone=True)",
}


def test_e_term_defaults_to_constant_extrapolation():
    df = _sample_df()
    for basis, expected in _E_CONSTANT.items():
        compiled, _ = compile_tam_formula("y ~ e(x1)", df, target_basis=basis)
        assert compiled == expected


def test_e_term_cyclic_and_user_extrapolate_are_respected():
    df = _sample_df()
    for basis in sorted(SEPARABLE_BASES):
        cyc, _ = compile_tam_formula("y ~ e(x1, cyclic=True)", df, target_basis=basis)
        assert "extrapolate" not in cyc
        lin, _ = compile_tam_formula("y ~ e(x1, extrapolate='linear')", df, target_basis=basis)
        assert lin.count("extrapolate") == 1 and "extrapolate='linear'" in lin


def test_e_tensor_and_pairwise_margins_carry_the_default():
    df = _sample_df()
    two, _ = compile_tam_formula("y ~ e(x1, x2)", df, target_basis="s")
    assert two.count("extrapolate='constant'") == 2
    three, _ = compile_tam_formula("y ~ e(x1, x2, x3)", df, target_basis="s", high_dim_strategy="pairwise", max_te_dim=2)
    assert three.count("extrapolate='constant'") == 6
    mixed, _ = compile_tam_formula("y ~ e(x1, cat)", df, target_basis="s")
    assert mixed == "y ~ te(s(x1, k=7, extrapolate='constant', placement='quantile'), c(cat, topo='nominal', unseen='mean'))"


def test_e_colon_interaction_margin_carries_the_default():
    df = _sample_df()
    compiled, _ = compile_tam_formula("y ~ e(x1, d=9):cat", df, target_basis="s")
    assert compiled == "y ~ te(s(x1, k=6, extrapolate='constant', placement='quantile'), c(cat, topo='nominal', unseen='mean'))"


def test_e_default_is_not_added_outside_e_or_to_other_bases():
    df = _sample_df()
    for basis in sorted(MULTIVARIATE_BASES | {"l"}):
        compiled, _ = compile_tam_formula("y ~ e(x1) + e(x2, x3)", df, target_basis=basis)
        assert "extrapolate" not in compiled
    for basis in sorted(SEPARABLE_BASES):
        explicit, _ = compile_tam_formula("y ~ s(x1, k=6)", df, target_basis=basis)
        assert "extrapolate" not in explicit


def test_e_term_holds_its_edge_value_beyond_the_training_range():
    from tam import TAM

    rng = np.random.default_rng(3)
    x = rng.uniform(0.0, 1.0, size=200)
    train = pd.DataFrame({"x": x, "y": np.sin(3.0 * x) + 0.05 * rng.normal(size=x.size)})
    far = pd.DataFrame({"x": [2.0, 5.0]})
    for basis in sorted(SEPARABLE_BASES):
        model = TAM(method="static", basis=basis, formula="y ~ e(x)", distributional=False, quantiles=False).fit(train)
        pred = np.asarray(model.predict_mean(far), dtype=float)
        assert abs(pred[0] - pred[1]) < 1e-8, basis


def _compile_warnings(formula, df, basis):
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compile_tam_formula(formula, df, target_basis=basis)
    return [str(w.message) for w in caught if issubclass(w.category, UserWarning)]


def test_dropped_kwarg_raises_one_named_warning():
    df = _sample_df()
    msgs = _compile_warnings("y ~ e(x1, m_pen=2)", df, "p")
    assert len(msgs) == 1
    assert "m_pen" in msgs[0] and "'p'" in msgs[0] and "e(x1, m_pen=2)" in msgs[0]


def test_dropped_kwargs_of_several_terms_share_one_warning():
    df = _sample_df()
    msgs = _compile_warnings("y ~ e(x1, m_pen=2) + e(x2, cyclic_order=2)", df, "f")
    assert len(msgs) == 1
    assert "m_pen" in msgs[0] and "cyclic_order" in msgs[0]


def test_dimension_keys_and_clean_formulas_do_not_warn():
    df = _sample_df()
    for basis in sorted(SEPARABLE_BASES | MULTIVARIATE_BASES | {"l"}):
        assert _compile_warnings("y ~ e(x1, d=9) + e(x2, k=6) + e(x3)", df, basis) == []
    assert _compile_warnings("y ~ x1 + cat + e(x2, extrapolate='linear')", df, "s") == []


_DEGRADE_FORMULA = "y ~ e(t, d=9) + e(x1, x2) + x3 + c(cat) + s(x1, k=8) + te(s(x1), s(x2)) + e(z):cat + offset(off)"


def test_degrade_formula_halves_dimensions():
    from tam.estimators.formula_compiler import degrade_formula

    halved = degrade_formula(_DEGRADE_FORMULA, "halve_dimensions")
    assert halved == "y ~ e(t, d=4) + e(x1, x2, d=5) + x3 + c(cat) + s(x1, k=4) + te(s(x1), s(x2)) + e(z, d=5):cat + offset(off)"
    # Dimensions already at their floor are left alone, so repeated halving ends.
    assert degrade_formula("y ~ e(t, d=4) + s(x1, k=4)", "halve_dimensions") == "y ~ e(t, d=4) + s(x1, k=4)"


def test_degrade_formula_drops_interactions_then_linearizes():
    from tam.estimators.formula_compiler import degrade_formula

    dropped = degrade_formula(_DEGRADE_FORMULA, "drop_interactions")
    assert dropped == "y ~ e(t, d=9) + x3 + c(cat) + s(x1, k=8) + offset(off)"
    assert degrade_formula(dropped, "linearize_smooths") == "y ~ l(t) + x3 + c(cat) + l(x1) + offset(off)"
    assert degrade_formula("y ~ e(a, b) + te(s(a), s(b)) + e(a):c(g)", "linearize_smooths") == "y ~ l(a) + l(b)"


def test_degrade_formula_intercept_only_keeps_offsets_and_scale_formulas_work():
    from tam.estimators.formula_compiler import degrade_formula

    assert degrade_formula(_DEGRADE_FORMULA, "intercept_only") == "y ~ 1 + offset(off)"
    assert degrade_formula("~ s(x, k=8) + z", "linearize_smooths") == "~ l(x) + z"
    assert degrade_formula("~ s(x, k=8)", "intercept_only") == "~ 1"
    assert degrade_formula("y ~ x", "halve_dimensions") == "y ~ x"
    with pytest.raises(ValueError, match="step"):
        degrade_formula("y ~ x", "nonsense")


def _promote_frame(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(21)
    return pd.DataFrame(
        {
            "y": rng.normal(size=n),
            "t": np.arange(n, dtype=float),
            "y_lag": rng.normal(size=n),
            "flag": rng.integers(0, 2, size=n),
            "z": rng.uniform(size=n),
            "w": rng.uniform(size=n),
            "g": rng.choice(["a", "b", "c"], size=n),
            "hol": rng.integers(0, 2, size=n),
            "level": rng.integers(0, 7, size=n),
        }
    )


def test_promote_continuous_terms_rewrites_only_bare_continuous_columns():
    from tam.estimators.formula_compiler import promote_continuous_terms

    df = _promote_frame()
    formula, promoted = promote_continuous_terms("y ~ t + y_lag + flag + c(g) + l(z) + hol:t + level", df, protected={"y"})
    assert formula == "y ~ e(t) + e(y_lag) + flag + c(g) + l(z) + hol:t + level"
    assert promoted == ["t", "y_lag"]


def test_promote_continuous_terms_leaves_protected_columns_functions_and_the_intercept_alone():
    from tam.estimators.formula_compiler import promote_continuous_terms

    df = _promote_frame()
    formula, promoted = promote_continuous_terms("y ~ 1 + w + z + offset(off) + e(t) + s(z, k=5)", df, protected={"w", "y"})
    assert formula == "y ~ 1 + w + e(z) + offset(off) + e(t) + s(z, k=5)"
    assert promoted == ["z"]
    # A scale formula (no response) is handled the same way, and an unchanged formula is returned as given.
    assert promote_continuous_terms("~ t + flag", df, protected=set()) == ("~ e(t) + flag", ["t"])
    assert promote_continuous_terms("y ~ flag + c(g)", df, protected={"y"}) == ("y ~ flag + c(g)", [])


def test_fourier_extrapolates_as_a_constant_unless_cyclic_or_explicit() -> None:
    import numpy as np
    from tam import StaticTAM

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": np.linspace(0.0, 1.0, 60), "y": rng.normal(size=60)})

    def effect(formula: str):
        return StaticTAM(formula=formula).fit(df).effects_list_[1]

    assert effect("y ~ f(x, m=5)").extrapolate == "constant"
    assert effect("y ~ f(x, m=4, cyclic=True)").extrapolate == "continue"
    assert effect("y ~ f(x, m=5, extrapolate='continue')").extrapolate == "continue"
    assert effect("y ~ f(x, m=5, extrapolate='linear')").extrapolate == "linear"


def test_a_default_fourier_term_is_flat_beyond_the_training_range() -> None:
    import numpy as np
    from tam import StaticTAM

    rng = np.random.default_rng(1)
    train = pd.DataFrame({"x": rng.uniform(0.0, 1.0, 200)})
    train["y"] = np.sin(5 * train["x"]) + 0.1 * rng.normal(size=200)
    model = StaticTAM("y ~ f(x, m=6)").fit(train)
    at = lambda v: model.predict(pd.DataFrame({"x": [v]}))["Estimatedy"].to_numpy()[0]  # noqa: E731
    edge = at(float(train["x"].max()))
    assert abs(at(2.0) - edge) < 1e-8
    assert abs(at(5.0) - edge) < 1e-8
