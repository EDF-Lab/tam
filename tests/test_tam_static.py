# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

from __future__ import annotations

import contextlib
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

from tam import TAM, StaticTAM, TAMExtrapolationWarning, ValidationOverlapWarning, oTAM, sTAM
from tam.estimators.registry import resolve_bases


def _make_heteroscedastic_df(n: int = 240, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(0.0, 2.0 * np.pi, size=n)
    x2 = rng.uniform(-1.0, 1.0, size=n)
    x1[0], x1[1] = 0.0, 2.0 * np.pi
    x2[0], x2[1] = -1.0, 1.0
    mu = 2.0 + np.sin(x1) + 0.8 * (x2 ** 2)
    sigma = 0.2 + 0.35 * (x1 / (2.0 * np.pi))
    y = mu + rng.normal(0.0, sigma)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


def _make_binomial_df(n: int = 180, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(-2.0, 2.0, size=n)
    x2 = rng.uniform(-1.0, 1.0, size=n)
    x1[0], x1[1] = -2.0, 2.0
    x2[0], x2[1] = -1.0, 1.0
    p = 1.0 / (1.0 + np.exp(-(0.5 * x1 - 0.6 * x2)))
    y = rng.binomial(1, p).astype(float)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


def test_single_basis_parity_with_statictam():
    df = _make_heteroscedastic_df(n=200)
    train, test = df.iloc[:150].copy(), df.iloc[150:].copy()

    stam_raw = StaticTAM(
        formula="y ~ s(x1, k=7, extrapolate='constant') + s(x2, k=7, extrapolate='constant')"
    ).auto_fit(train, criterion="reml")
    tam_s = TAM(
        method="static",
        formula="y ~ e(x1, extrapolate='constant') + e(x2, extrapolate='constant')",
        basis="s",
        family="gaussian",
        distributional=False,
        quantiles=False,
        criterion="reml",
    ).fit(train)

    pred_raw = stam_raw.predict(test)["Estimatedy"].to_numpy(float)
    pred_tam = tam_s.predict_mean(test)
    assert np.max(np.abs(pred_raw - pred_tam)) < 1e-10


def test_parity_across_tam_presets_and_direct_stam():
    df = _make_heteroscedastic_df(n=200)
    train, test = df.iloc[:150].copy(), df.iloc[150:].copy()
    f = "y ~ e(x1, extrapolate='constant') + e(x2, extrapolate='constant')"

    models = [
        TAM(formula=f, random_state=42).fit(train),
        TAM(method="static", formula=f, random_state=42).fit(train),
        TAM(method="static", formula=f, basis="classic", random_state=42).fit(train),
        TAM(method="v1", formula=f, random_state=42).fit(train),
        TAM(method="static_classical", formula=f, random_state=42).fit(train),
        sTAM(formula=f, basis="classic", random_state=42).fit(train),
    ]
    ref = models[0].predict(test)
    for m in models[1:]:
        cur = m.predict(test)
        for col in ref.columns:
            assert np.max(np.abs(ref[col].to_numpy() - cur[col].to_numpy())) < 1e-12


def test_tam_default_fit_predict_non_crossing_and_gaussian_additivity():
    df = _make_heteroscedastic_df(n=260)
    train, test = df.iloc[:200].copy(), df.iloc[200:].copy()

    model = TAM(
        method="static",
        formula="y ~ e(x1, extrapolate='constant') + e(x2, extrapolate='constant')",
        family="gaussian",
        random_state=42,
    ).fit(train)

    out = model.predict(test)
    expected_cols = {"y_pred", "q_05", "q_10", "q_50", "q_90", "q_95", "sigma"}
    assert expected_cols.issubset(out.columns)
    assert np.all(out["sigma"].to_numpy() > 0)
    q_mat = out[["q_05", "q_10", "q_50", "q_90", "q_95"]].to_numpy()
    assert np.all(np.diff(q_mat, axis=1) >= -1e-12)

    decomp_mu = model.decompose(test, head="mu")
    assert decomp_mu.attrs["exact_additive"] is True
    effect_cols = [c for c in decomp_mu.columns if c.startswith("effect_") or c == "intercept"]
    reconstructed = decomp_mu[effect_cols].sum(axis=1).to_numpy()
    assert np.max(np.abs(out["y_pred"].to_numpy() - reconstructed)) < 1e-6

    decomp_sigma = model.decompose(test, head="sigma")
    assert decomp_sigma.attrs["head"] == "sigma"
    assert "intercept" in decomp_sigma.columns

    cdf_vals = model.cdf(test, test["y"].to_numpy())
    crps_vals = model.crps(test, test["y"].to_numpy())
    assert np.all((cdf_vals >= 0.0) & (cdf_vals <= 1.0))
    assert np.all(crps_vals >= 0.0)


def test_tam_binomial_non_additive_flag():
    df = _make_binomial_df(n=180)
    train, test = df.iloc[:140].copy(), df.iloc[140:].copy()
    model = TAM(
        method="static",
        formula="y ~ e(x1, extrapolate='constant') + e(x2, extrapolate='constant')",
        family="binomial",
        distributional=False,
        quantiles=False,
    ).fit(train)
    assert model.decompose(test, head="mu").attrs["exact_additive"] is False


def test_tam_min_ls_samples_guard():
    df = _make_heteroscedastic_df(n=80)
    model = TAM(
        method="static",
        formula="y ~ e(x1, extrapolate='constant') + e(x2, extrapolate='constant')",
        min_ls_samples=100,
    ).fit(df)
    assert model.summary()["scale_mode"] == "constant_guard"


def test_tam_dict_formula_mu_sigma_and_group_col():
    df1 = _make_heteroscedastic_df(n=140, seed=1).assign(panel="A")
    df2 = _make_heteroscedastic_df(n=140, seed=2).assign(panel="B")
    df = pd.concat([df1, df2], ignore_index=True)

    model = TAM(
        method="static",
        formula={
            "mu": "y ~ e(x1, extrapolate='constant') + e(x2, extrapolate='constant')",
            "sigma": "~ e(x1, extrapolate='constant')",
        },
        basis="s|p",
        group_col="panel",
    ).fit(df)
    out = model.predict(df.iloc[:10])
    assert np.all(np.isfinite(out["y_pred"].to_numpy()))
    assert np.all(out["sigma"].to_numpy() > 0)
    decomp = model.decompose(df.iloc[:10], head="mu")
    assert "panel" in decomp.columns
    assert decomp.attrs["exact_additive"] is True


def test_resolve_bases_composable():
    assert resolve_bases("classic") == ("s", "f", "p", "w")
    assert resolve_bases("s") == ("s",)
    assert resolve_bases("s|f") == ("s", "f")
    assert resolve_bases("s|f|p|w|l") == ("s", "f", "p", "w", "l")
    assert resolve_bases("classic|random") == ("s", "f", "p", "w", "n", "pspec", "t")
    assert resolve_bases("classic|ml") == ("s", "f", "p", "w", "n", "pspec", "t", "lt", "rbf", "kan", "si")


def test_otam_direct_simplex_and_parity():
    rng = np.random.default_rng(123)
    y_val = rng.normal(0.0, 1.0, size=60)
    mu_val = {"s": y_val + rng.normal(0.0, 0.2, size=60), "f": y_val + rng.normal(0.0, 0.4, size=60)}
    agg = oTAM(loss_name="l2").fit_weights(y_val, mu_val, distributional=False)
    assert abs(sum(agg.weights_mean_.values()) - 1.0) < 1e-8
    blended = agg.blend_mean(mu_val)
    assert blended.shape == (60,)
    assert np.all(np.isfinite(blended))

    df = _make_heteroscedastic_df(n=200)
    m = TAM(method="v1", formula="y ~ e(x1, extrapolate='constant') + e(x2, extrapolate='constant')", random_state=42).fit(df)
    assert isinstance(m.estimator_.aggregator_, oTAM)
    assert type(m.estimator_.aggregator_).__module__ == "tam.estimators.otam"


def test_otam_slsqp_scale_invariance():
    from tam.estimators.otam import fit_simplex_weights_deviance, fit_simplex_weights_pinball

    rng = np.random.default_rng(99)
    n = 120
    y = rng.normal(5.0, 1.0, size=n)
    mu = {
        "s": y + rng.normal(0.0, 0.1, size=n),
        "f": y + rng.normal(0.0, 0.8, size=n),
        "p": y + rng.normal(0.0, 3.0, size=n),
        "w": y + rng.normal(0.0, 4.0, size=n),
    }
    w1 = fit_simplex_weights_deviance(y, mu, "l2")
    w2 = fit_simplex_weights_deviance(1e4 * y, {k: 1e4 * v for k, v in mu.items()}, "l2")
    for k in ("s", "f", "p", "w"):
        assert abs(w1[k] - w2[k]) < 1e-5
    assert w1["s"] > 0.8

    taus = (0.1, 0.5, 0.9)
    q = {k: np.column_stack([v - 0.5, v, v + 0.5]) for k, v in mu.items()}
    wq1 = fit_simplex_weights_pinball(y, q, taus)
    wq2 = fit_simplex_weights_pinball(1e4 * y, {k: 1e4 * v for k, v in q.items()}, taus)
    for k in ("s", "f", "p", "w"):
        assert abs(wq1[k] - wq2[k]) < 1e-5


def test_strict_validation_and_lifecycle_guards():
    with pytest.raises(TypeError):
        TAM(method="v1", unknown_arg=1)
    with pytest.raises(TypeError):
        TAM(method="static", horizon=24)
    for m in ("online", "adaptive", "kalman", "opera", "hierarchical"):
        with pytest.raises(NotImplementedError):
            TAM(method=m)
    with pytest.raises(ValueError):
        TAM(method="auto")

    df = _make_heteroscedastic_df(n=120)
    fitted = TAM(method="static", basis="s").fit(df)
    assert fitted.is_online is False
    with pytest.raises(TypeError):
        fitted.update(df)
    with pytest.raises(TypeError):
        fitted.predict_and_update(df)


def test_tam_v1_expectile_and_pickle_roundtrip():
    df = _make_heteroscedastic_df(n=180)
    train, test = df.iloc[:140].copy(), df.iloc[140:].copy()
    m = TAM(
        method="v1",
        formula="y ~ e(x1, extrapolate='constant') + e(x2, extrapolate='constant')",
        basis="s",
        mean=True,
        quantiles=(0.1, 0.5, 0.9),
        distributional=False,
        quantile_method="expectile",
    ).fit(train)
    assert type(m).__module__ == "tam.estimators.tam"
    assert type(m.estimator_).__module__ == "tam.estimators.stam"

    restored = pickle.loads(pickle.dumps(m))
    p1 = m.predict(test)
    p2 = restored.predict(test)
    for col in p1.columns:
        assert np.max(np.abs(p1[col].to_numpy() - p2[col].to_numpy())) < 1e-12


def test_otam_group_col_simplex_per_group() -> None:
    """oTAM learns distinct validation simplex weights per group_col and preserves exact additivity."""
    rng = np.random.default_rng(7)
    n_per_group = 150
    x_a = np.linspace(0.0, 1.0, n_per_group)
    y_a = 10.0 * np.sin(2.0 * np.pi * x_a) + rng.normal(0.0, 0.2, n_per_group)
    x_b = np.linspace(0.0, 1.0, n_per_group)
    y_b = 5.0 * (x_b - 0.5) ** 3 + 2.0 * x_b + rng.normal(0.0, 0.2, n_per_group)

    df = pd.DataFrame({
        "x": np.concatenate([x_a, x_b]),
        "grp": ["A"] * n_per_group + ["B"] * n_per_group,
        "y": np.concatenate([y_a, y_b]),
    })

    m = TAM(
        method="v1",
        formula="y ~ e(x, k=10)",
        group_col="grp",
        distributional=True,
        quantiles=(0.10, 0.50, 0.90),
        random_state=42,
    ).fit(df)

    gw = m.estimator_.group_weights_["mean"]
    assert set(gw.keys()) == {"A", "B"}
    assert gw["A"] != gw["B"]

    pred_df = m.predict(df)
    y_pred = m.estimator_.predict_mean(df)
    assert np.allclose(pred_df["y_pred"].to_numpy(), y_pred, atol=1e-12)
    q_df = m.estimator_.predict_quantiles(df)
    assert q_df.shape == (len(df), 3)
    c_arr = m.estimator_.cdf(df, df["y"].to_numpy())
    crps_arr = m.estimator_.crps(df, df["y"].to_numpy())
    assert c_arr.shape == (len(df),) and np.all(np.isfinite(c_arr))
    assert crps_arr.shape == (len(df),) and np.all(np.isfinite(crps_arr))

    dec = m.estimator_.decompose(df, head="mu")
    eff_cols = [c for c in dec.columns if c.startswith("effect_")]
    recon = dec["intercept"].to_numpy() + dec[eff_cols].sum(axis=1).to_numpy()
    assert np.max(np.abs(recon - y_pred)) < 1e-8

    # oTAM falls back cleanly to global weights for an unseen group key
    unseen_blend = m.estimator_.aggregator_.blend_mean(
        {b: np.array([1.0, 2.0]) for b in m.estimator_.bases_},
        groups=np.array(["C", "C"]),
    )
    assert unseen_blend.shape == (2,) and np.all(np.isfinite(unseen_blend))


def _scale_guard_frames():
    """Autoregressive series whose forecast rows push two scale-head regressors far past their training range."""
    rng = np.random.default_rng(0)
    n = 300
    t = np.arange(n, dtype=float)
    lag = np.zeros(n)
    y = np.zeros(n)
    y[0] = 10.0
    for i in range(1, n):
        lag[i] = y[i - 1]
        scale = 1.0 + 0.5 * abs(lag[i] - 10.0) / 3.0
        y[i] = 10.0 + 0.01 * t[i] + 0.6 * (lag[i] - 10.0) + scale * rng.normal()
    df = pd.DataFrame(
        {"t": t, "lag": lag, "rm": pd.Series(y).rolling(7, min_periods=1).mean().shift(1).fillna(10.0), "y": y}
    )
    train = df.iloc[:241].reset_index(drop=True)
    hi = float(train["lag"].max())
    span = hi - float(train["lag"].min())
    forecast = df.iloc[241:].reset_index(drop=True).copy()
    forecast["lag"] = hi + np.linspace(0.1, 5.0, len(forecast)) * span
    forecast["rm"] = forecast["lag"]
    return train, forecast


def _scale_guard_model(train: pd.DataFrame, formula=None, **kwargs) -> TAM:
    formula = formula if formula is not None else "y ~ e(t, d=9) + lag + rm"
    model = TAM(method="static", basis="s", formula=formula, distributional=True, quantiles=True, criterion="reml", **kwargs)
    return model.fit(train)


def test_scale_guard_bounds_forecast_scale_to_the_training_range():
    train, forecast = _scale_guard_frames()
    guarded = _scale_guard_model(train)
    sigma_train = guarded.predict(train)["sigma"].to_numpy(float)
    sigma_forecast = guarded.predict(forecast)["sigma"].to_numpy(float)
    assert np.all(np.isfinite(sigma_forecast))
    assert sigma_forecast.max() <= sigma_train.max() * (1.0 + 1e-9)
    assert sigma_forecast.min() >= sigma_train.min() * (1.0 - 1e-9)

    unguarded = _scale_guard_model(train, scale_guard=False)
    sigma_unguarded = unguarded.predict(forecast)["sigma"].to_numpy(float)
    assert sigma_unguarded.max() > 10.0 * sigma_train.max()


def test_scale_guard_off_reproduces_the_unguarded_reference():
    """Reference values were taken from the tree before the guard existed (same data, same settings)."""
    train, forecast = _scale_guard_frames()
    model = _scale_guard_model(train, scale_guard=False)
    p_forecast = model.predict(forecast)
    p_train = model.predict(train)
    np.testing.assert_allclose(
        p_forecast["sigma"].to_numpy(float)[[0, 1, 2, 30, 58]],
        [5.851251856506884, 7.324599784537875, 9.168937403367977, 4935.169007846378, 2656348.501960628],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        p_train["sigma"].to_numpy(float)[[0, 10, 100]],
        [1.6781527339017732, 1.6139614206166162, 1.3977533123100594],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        p_train["q_50"].to_numpy(float)[[0, 10, 100]],
        [4.506957544007717, 10.633974981076236, 11.406294777801063],
        rtol=1e-6,
    )


def test_scale_guard_does_not_change_rows_inside_the_training_range():
    train, _ = _scale_guard_frames()
    on = _scale_guard_model(train).predict(train)
    off = _scale_guard_model(train, scale_guard=False).predict(train)
    np.testing.assert_allclose(on.to_numpy(float), off.to_numpy(float), rtol=0.0, atol=1e-12)


def test_scale_guard_with_an_explicit_scale_formula():
    train, forecast = _scale_guard_frames()
    formula = {"mu": "y ~ e(t, d=9) + lag + rm", "sigma": "~ lag + rm"}
    guarded = _scale_guard_model(train, formula=formula)
    sigma_train = guarded.predict(train)["sigma"].to_numpy(float)
    sigma_forecast = guarded.predict(forecast)["sigma"].to_numpy(float)
    assert sigma_forecast.max() <= sigma_train.max() * (1.0 + 1e-9)
    assert sigma_forecast.min() >= sigma_train.min() * (1.0 - 1e-9)

    unguarded = _scale_guard_model(train, formula=formula, scale_guard=False)
    assert unguarded.predict(forecast)["sigma"].to_numpy(float).max() > 10.0 * sigma_train.max()


def test_scale_guard_summary_reports_range_and_clipped_share():
    train, forecast = _scale_guard_frames()
    model = _scale_guard_model(train)
    info = model.summary()["scale_guard"]
    assert info["enabled"] is True and info["applicable"] is True
    lo, hi = info["bases"]["s"]["eta_range"]
    assert np.isfinite(lo) and np.isfinite(hi) and lo < hi

    model.predict(train)
    assert model.summary()["scale_guard"]["bases"]["s"]["clipped_share_last_predict"] == 0.0
    model.predict(forecast)
    assert model.summary()["scale_guard"]["bases"]["s"]["clipped_share_last_predict"] > 0.5

    off = _scale_guard_model(train, scale_guard=False).summary()["scale_guard"]
    assert off["enabled"] is False and "bases" not in off


def test_scale_guard_is_not_applicable_to_a_constant_or_a_parametric_scale():
    train, _ = _scale_guard_frames()
    short = _scale_guard_model(train.iloc[:60].reset_index(drop=True))
    assert short.estimator_.scale_mode_ == "constant_guard"
    assert short.summary()["scale_guard"]["applicable"] is False

    binom = _make_binomial_df()
    model = TAM(method="static", basis="s", formula="y ~ e(x1) + e(x2)", family="binomial", criterion="reml").fit(binom)
    assert model.estimator_.scale_mode_ == "parametric"
    assert model.summary()["scale_guard"]["applicable"] is False


# --- validation overlap, refit_on_full, short-circuit, short-history degradation -------------------------------------


def _overlap_frames():
    df = _make_heteroscedastic_df(n=240)
    train = df.iloc[:200].reset_index(drop=True)
    return train, train.iloc[180:].reset_index(drop=True)


def _mean_model(basis="classic", formula="y ~ e(x1) + e(x2)") -> TAM:
    return TAM(method="static", basis=basis, formula=formula, distributional=False, quantiles=False, criterion="reml")


def test_validation_rows_that_are_also_training_rows_warn_once():
    train, val = _overlap_frames()
    with pytest.warns(ValidationOverlapWarning) as record:
        _mean_model().fit(train, val_data=val)
    overlap = [w for w in record if issubclass(w.category, ValidationOverlapWarning)]
    assert len(overlap) == 1
    assert "20 of 20" in str(overlap[0].message) and "refit_on_full=True" in str(overlap[0].message)


def test_a_disjoint_validation_set_does_not_warn():
    import warnings

    train, val = _overlap_frames()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ValidationOverlapWarning)
        model = _mean_model().fit(train.iloc[:180].reset_index(drop=True), val_data=val)
    assert model.summary()["weights_fitted_on"] == "validation"
    assert model.summary()["n_val_overlap"] == 0


def test_refit_on_full_takes_the_weights_from_the_model_fitted_without_the_validation_rows():
    import warnings

    train, val = _overlap_frames()
    clean = _mean_model().fit(train.iloc[:180].reset_index(drop=True), val_data=val)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ValidationOverlapWarning)
        refit = _mean_model().fit(train, val_data=val, refit_on_full=True)

    for head, weights in clean.estimator_.weights_.items():
        for basis, w in weights.items():
            assert abs(refit.estimator_.weights_[head][basis] - w) < 1e-10, (head, basis)
    assert refit.estimator_.n_train_ == 200 and clean.estimator_.n_train_ == 180
    assert np.max(np.abs(clean.predict_mean(train) - refit.predict_mean(train))) > 1e-6
    info = refit.summary()
    assert info["refit_on_full"] is True
    assert info["weights_fitted_on"] == "validation_out_of_sample"
    assert info["n_val_overlap"] == 20


def test_refit_on_full_needs_validation_data():
    train, _ = _overlap_frames()
    with pytest.raises(ValueError, match="val_data"):
        _mean_model().fit(train, refit_on_full=True)


def test_refit_on_full_with_a_disjoint_validation_set_is_the_plain_fit():
    train, val = _overlap_frames()
    base = train.iloc[:180].reset_index(drop=True)
    plain = _mean_model().fit(base, val_data=val)
    refit = _mean_model().fit(base, val_data=val, refit_on_full=True)
    np.testing.assert_allclose(refit.predict_mean(val), plain.predict_mean(val), rtol=0.0, atol=1e-12)


def test_formula_without_smooth_terms_is_fitted_once(monkeypatch):
    df = _make_heteroscedastic_df(n=200)
    fast = TAM(method="static", basis="classic", formula="y ~ x1 + x2", criterion="reml").fit(df)
    models = list(fast.estimator_.location_models_.values())
    assert len(models) == 4 and len({id(m) for m in models}) == 1
    info = fast.summary()
    assert info["short_circuit"] is True
    assert abs(sum(info["weights"]["mean"].values()) - 1.0) < 1e-9

    # The same fit with the shortcut switched off: four identical fits, same results.
    monkeypatch.setattr(sTAM, "_identical_compiled_formulas", lambda self, *args, **kwargs: False)
    slow = TAM(method="static", basis="classic", formula="y ~ x1 + x2", criterion="reml").fit(df)
    assert slow.summary()["short_circuit"] is False
    assert len({id(m) for m in slow.estimator_.location_models_.values()}) == 4
    np.testing.assert_allclose(fast.predict_mean(df), slow.predict_mean(df), rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(fast.predict(df).to_numpy(float), slow.predict(df).to_numpy(float), rtol=0.0, atol=1e-8)


def test_formula_with_a_smooth_term_is_not_short_circuited():
    df = _make_heteroscedastic_df(n=200)
    smooth = _mean_model(basis="classic", formula="y ~ e(x1) + x2").fit(df)
    assert smooth.summary()["short_circuit"] is False
    assert len({id(m) for m in smooth.estimator_.location_models_.values()}) == 4


def _normal_series():
    rng = np.random.default_rng(11)
    n = 500
    t = np.arange(n, dtype=float)
    df = pd.DataFrame({"t": t, "x": rng.uniform(-1, 1, size=n)})
    df["y"] = 2.0 + np.sin(t / 40.0) + 0.5 * df["x"] ** 2 + rng.normal(scale=0.3, size=n)
    return df.iloc[:400].reset_index(drop=True), df.iloc[400:].reset_index(drop=True)


def _fail_when(monkeypatch, predicate, message="design matrix is rank deficient"):
    """Make the base-learner fit of a compiled formula fail when ``predicate(compiled formula)`` holds."""
    original = sTAM._fit_single_stam

    def guarded(self, model, df_tr, df_va):
        if predicate(model.formula_["mu"] if isinstance(model.formula_, dict) else model.formula_):
            raise RuntimeError(message)
        return original(self, model, df_tr, df_va)

    monkeypatch.setattr(sTAM, "_fit_single_stam", guarded)


def test_a_fit_that_succeeds_is_never_degraded():
    train, test = _normal_series()
    model = TAM(
        method="static", basis="classic", formula="y ~ e(t, d=9) + e(x, d=7)", distributional=False, quantiles=False,
        criterion="reml", strategy="holdout",
    ).fit(train)
    assert model.summary()["degradations"] == []
    np.testing.assert_allclose(
        model.predict_mean(test)[[0, 1, 50, 99]],
        [1.5127902484796785, 1.5181595577623068, 1.5381653308739545, 1.6011814591909332],
        rtol=1e-6,
    )


@pytest.mark.parametrize(
    "formula, fails_while, expected_steps",
    [
        ("y ~ e(t, d=9) + e(x, d=9)", lambda f: "k=6" in f, ["halve_dimensions"]),
        ("y ~ e(t, x) + x", lambda f: "te(" in f, ["halve_dimensions", "drop_interactions"]),
        ("y ~ e(t, d=9) + x", lambda f: "s(" in f, ["halve_dimensions", "linearize_smooths"]),
        (
            "y ~ e(t, d=9) + x",
            lambda f: "l(" in f or "s(" in f,
            ["halve_dimensions", "linearize_smooths", "intercept_only"],
        ),
    ],
)
def test_a_failing_single_basis_fit_degrades_step_by_step(monkeypatch, formula, fails_while, expected_steps):
    train, test = _normal_series()
    _fail_when(monkeypatch, fails_while)
    left_out = expected_steps != ["halve_dimensions"]
    with pytest.warns(UserWarning, match="could not fit the formula") if left_out else contextlib.nullcontext():
        model = _mean_model(basis="s", formula=formula).fit(train)
    steps = [entry["step"] for entry in model.summary()["degradations"]]
    assert steps == expected_steps
    assert all(entry["basis"] == "s" and "rank deficient" in entry["reason"] for entry in model.summary()["degradations"])
    assert np.all(np.isfinite(model.predict_mean(test)))


def test_the_original_error_is_raised_when_every_step_fails(monkeypatch):
    train, _ = _normal_series()
    _fail_when(monkeypatch, lambda f: True, message="first failure")
    with pytest.raises(RuntimeError, match="first failure"):
        _mean_model(basis="s", formula="y ~ e(t, d=9)").fit(train)


def test_a_failing_basis_in_a_multi_basis_fit_degrades_on_its_own(monkeypatch):
    train, test = _normal_series()
    _fail_when(monkeypatch, lambda f: "f(" in f)
    with pytest.warns(UserWarning, match="basis 'f' could not fit the formula"):
        model = _mean_model(basis="classic", formula="y ~ e(t, d=9) + e(x, d=7)").fit(train)
    entries = model.summary()["degradations"]
    assert [e["basis"] for e in entries] == ["f", "f"]
    assert [e["step"] for e in entries] == ["halve_dimensions", "linearize_smooths"]
    assert model.estimator_.failed_bases_ == {}
    assert np.all(np.isfinite(model.predict_mean(test)))


def test_every_basis_failing_at_every_step_still_raises(monkeypatch):
    train, _ = _normal_series()
    _fail_when(monkeypatch, lambda f: True, message="first failure")
    with pytest.raises(RuntimeError, match="All bases failed"):
        _mean_model(basis="classic", formula="y ~ e(t, d=9)").fit(train)


# --- promote ------------------------------------------------------------------------------------------------------------------


def test_promote_is_off_by_default_and_rejects_other_values():
    df = _make_heteroscedastic_df(n=200)
    omitted = _mean_model(basis="s", formula="y ~ x1 + x2").fit(df)
    explicit = TAM(
        method="static", basis="s", formula="y ~ x1 + x2", promote=None, distributional=False, quantiles=False, criterion="reml"
    ).fit(df)
    np.testing.assert_array_equal(omitted.predict_mean(df), explicit.predict_mean(df))
    assert explicit.summary()["promoted_terms"] == []
    with pytest.raises(ValueError, match="promote"):
        TAM(method="static", formula="y ~ x1", promote="all")


def test_promote_continuous_equals_writing_the_e_terms_by_hand():
    df = _make_heteroscedastic_df(n=200)
    by_hand = _mean_model(basis="s", formula="y ~ e(x1) + e(x2)").fit(df)
    promoted = TAM(
        method="static", basis="s", formula="y ~ x1 + x2", promote="continuous", distributional=False, quantiles=False, criterion="reml"
    ).fit(df)
    np.testing.assert_array_equal(by_hand.predict_mean(df), promoted.predict_mean(df))
    info = promoted.summary()
    assert info["promoted_terms"] == ["x1", "x2"] and info["promote"] == "continuous"
    assert "s(x1, k=7, extrapolate='constant')" in promoted.estimator_.compiled_formulas_["s"]


def test_promote_continuous_applies_to_both_heads_of_a_dict_formula():
    df = _make_heteroscedastic_df(n=200)
    model = TAM(
        method="static", basis="s", formula={"mu": "y ~ x1 + x2", "sigma": "~ x1"}, promote="continuous", criterion="reml"
    ).fit(df)
    assert model.summary()["promoted_terms"] == ["x1", "x2"]
    assert model.estimator_.scale_mode_ == "heteroscedastic"


def test_a_smooth_by_integer_category_interaction_fits_under_reml():
    rng = np.random.default_rng(1)
    n = 500
    df = pd.DataFrame({"z": rng.uniform(size=n), "g": rng.integers(0, 5, n)})
    df["y"] = np.sin(4 * df["z"]) + 0.3 * df["g"] + 0.2 * rng.normal(size=n)
    model = TAM(method="static", basis="s", formula="y ~ e(z):c(g)", criterion="reml").fit(df)
    assert np.all(np.isfinite(model.predict_mean(df)))


# ---- extrapolation warning: only for terms that really extrapolate -------------------------------------------------

def _range_frame(n=300, seed=4):
    rng = np.random.default_rng(seed)
    train = pd.DataFrame({"x": rng.uniform(0, 1, n)})
    train["y"] = np.sin(3 * train["x"]) + 0.1 * rng.normal(size=n)
    test = pd.DataFrame({"x": np.linspace(0, 3, 40)})
    return train, test


@pytest.mark.parametrize("term", [
    "s(x, k=8, extrapolate='constant')",
    "f(x, m=4, extrapolate='constant')",
    "p(x, deg=5, extrapolate='constant')",
    "w(x, n_scales=2, n_locations=4, extrapolate='constant')",
    "s(x, k=8, extrapolate='periodic')",
])
def test_no_warning_for_a_term_that_holds_its_edge_value(term):
    train, test = _range_frame()
    model = StaticTAM(f"y ~ {term}").fit(train)
    with warnings.catch_warnings():
        warnings.simplefilter("error", TAMExtrapolationWarning)
        model.predict(test)


def test_a_linear_term_still_warns_and_the_text_names_a_value_not_yet_set():
    train, test = _range_frame()
    model = StaticTAM("y ~ s(x, k=8, extrapolate='linear')").fit(train)
    with pytest.warns(TAMExtrapolationWarning) as caught:
        model.predict(test)
    assert "extrapolate='constant'" in str(caught[0].message)


def test_the_saturation_default_of_p_is_not_flat_so_it_keeps_its_warning():
    train, test = _range_frame()
    model = StaticTAM("y ~ p(x, deg=5, extrapolate='saturation')").fit(train)
    with pytest.warns(TAMExtrapolationWarning):
        pred = model.predict(test)["Estimatedy"].to_numpy()
    edge = model.predict(pd.DataFrame({"x": [1.0]}))["Estimatedy"].to_numpy()[0]
    assert np.max(np.abs(pred - edge)) > 1e-3


# ---- compiler upgrade: `| g`, the codec, `y ~ .`, reporting --------------------------------------------------------------

def _panel_frame(sizes=(150, 150, 150), seed=7):
    rng = np.random.default_rng(seed)
    parts = []
    for i, n in enumerate(sizes):
        d = pd.DataFrame(
            {
                "date": pd.date_range("2021-01-01", periods=n, freq="D"),
                "grp": f"g{i}",
                "x": rng.normal(size=n),
                "z": rng.uniform(size=n),
                "g5": rng.integers(0, 5, n),
                "flag": rng.integers(0, 2, n).astype(bool),
            }
        )
        d["cls"] = np.array(["a", "b", "c"])[rng.integers(0, 3, n)]
        d["y"] = np.sin(2 * d["z"]) + 0.5 * d["x"] + 0.4 * (d["cls"] == "b") + 0.3 * i + 0.2 * rng.normal(size=n)
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def test_a_group_bar_in_the_formula_sets_the_group_column():
    model = sTAM("y ~ e(x) | grp", basis="s")
    assert model.group_col == "grp"
    assert model.group_routing_ == {"from_formula": True, "group_col": "grp"}
    assert sTAM("y ~ e(x)", basis="s").group_col is None


def test_a_bar_inside_a_quoted_argument_is_not_a_group_bar():
    assert sTAM("y ~ e(x, others='z|w')", basis="s").group_col is None
    assert sTAM("y ~ c(g, topo='graph', coords='lat|lon')", basis="s").group_col is None
    assert sTAM("y ~ e(x, others='z|w') | grp", basis="s").group_col == "grp"


def test_a_group_bar_contradicting_group_col_raises():
    with pytest.raises(ValueError, match="grp"):
        sTAM("y ~ e(x) | grp", group_col="other")
    assert sTAM("y ~ e(x) | grp", group_col="grp").group_col == "grp"


def test_the_group_bar_works_with_a_dict_formula():
    model = sTAM({"mu": "y ~ e(x) | grp", "sigma": "~ e(x) | grp"}, basis="s")
    assert model.group_col == "grp"
    with pytest.raises(ValueError):
        sTAM({"mu": "y ~ e(x) | grp", "sigma": "~ e(x) | other"})


def test_a_group_bar_fits_and_scale_by_group_needs_no_group_col(recwarn):
    df = _panel_frame()
    model = sTAM("y ~ e(x) + e(z) | grp", basis="s", date_col="date", scale_by_group=True).fit(df)
    assert model.summary()["group_routing"] == {"from_formula": True, "group_col": "grp"}
    assert np.all(np.isfinite(model.predict_mean(df)))


def test_a_truncation_of_more_than_ten_percent_warns():
    df = _panel_frame(sizes=(300, 200, 100))
    with pytest.warns(UserWarning, match="balance"):
        sTAM("y ~ e(x) | grp", basis="s", date_col="date").fit(df)


def test_balanced_groups_do_not_warn_about_truncation():
    df = _panel_frame()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sTAM("y ~ e(x) | grp", basis="s", date_col="date").fit(df)
    assert not [w for w in caught if "balance" in str(w.message)]


@pytest.mark.parametrize("formula", ["y ~ e(z):c(g5)", "y ~ e(z):g5"])
def test_a_smooth_by_category_interaction_fits_with_no_degradation(formula):
    df = _panel_frame()
    model = sTAM(formula, basis="s", criterion="reml").fit(df)
    assert model.summary()["degradations"] == []
    assert np.all(np.isfinite(model.predict_mean(df)))


def test_the_codec_fits_and_predicts_strings_categoricals_and_booleans():
    df = _panel_frame()
    df["ordc"] = pd.Categorical(df["cls"], categories=["c", "b", "a"], ordered=True)
    df["unordc"] = pd.Categorical(df["cls"])
    model = sTAM("y ~ e(x) + cls + ordc + unordc + flag", basis="s", date_col="date", group_col="grp").fit(df)
    out = model.predict_mean(df)
    assert np.all(np.isfinite(out))
    terms = {e["column"]: e for e in model.summary()["inferred_terms"]}
    assert terms["cls"]["rule"] == 4 and terms["ordc"]["rule"] == 3 and terms["flag"]["rule"] == 1
    assert "topo='ordinal'" in terms["ordc"]["compiled"]
    # the order of an ordered Categorical is the order of its categories
    assert model.codec_.maps["ordc"]["categories"] == ["c", "b", "a"]


@pytest.mark.filterwarnings("ignore::tam.common.exceptions.TAMExtrapolationWarning")
def test_an_unseen_test_string_gets_the_mean_effect_of_the_levels():
    df = _panel_frame()
    model = sTAM("y ~ e(x) + cls", basis="s", date_col="date", group_col="grp").fit(df)
    test = df.iloc[:12].copy()
    unseen = test.assign(cls="never_seen")
    out = model.predict_mean(unseen)
    assert np.all(np.isfinite(out))
    # With an identity link the unseen level takes the average of the levels, weighted by their share of the training rows.
    shares = df["cls"].value_counts(normalize=True)
    expected = sum(share * model.predict_mean(test.assign(cls=level)) for level, share in shares.items())
    assert np.allclose(out, expected, atol=1e-8)


def test_the_codec_survives_a_pickle_round_trip():
    df = _panel_frame()
    model = sTAM("y ~ e(x) + cls + flag", basis="s", date_col="date", group_col="grp").fit(df)
    copy = pickle.loads(pickle.dumps(model))
    assert copy.codec_.maps == model.codec_.maps
    assert np.allclose(copy.predict_mean(df), model.predict_mean(df), atol=1e-12)


@pytest.mark.parametrize("formula", ["y ~ .", "y ~ . | grp"])
def test_y_tilde_dot_compiles_and_fits(formula):
    df = _panel_frame()[["date", "grp", "x", "z", "g5", "cls", "y"]]
    model = sTAM(formula, basis="s", date_col="date", group_col="grp" if "|" not in formula else None).fit(df)
    text = model.summary()["formula"]
    assert text.startswith("y ~ ") and "grp" not in text and "date" not in text
    assert "e(x)" in text and "c(cls" in text
    assert np.all(np.isfinite(model.predict_mean(df)))


def test_the_summary_reports_clamps_and_inferred_terms():
    df = _panel_frame(sizes=(40,))
    model = sTAM("y ~ e(x, d=20) + e(z, d='auto') + cls", basis="s", date_col="date").fit(df)
    summary = model.summary()
    assert [c["given"] for c in summary["clamped_d"]] == ["20", "'auto'"]
    assert all(c["used"] <= 5 for c in summary["clamped_d"])
    assert [t["column"] for t in summary["inferred_terms"]] == ["cls"]


# ---- summary(): parameter count and EDF --------------------------------------------------------------------------------

def test_summary_counts_the_coefficients_of_every_base_learner_and_leaves_edf_unset():
    df = _panel_frame()
    model = sTAM("y ~ e(x) + e(z)", basis=("s", "f"), date_col="date", group_col="grp").fit(df)
    summary = model.summary()
    expected = sum(int(model.location_models_[b].coefficients_.shape[1]) for b in model.location_models_)
    assert len(model.location_models_) == 2
    assert summary["total_params"] == expected > 0
    assert summary["weighted_edf"] is None


# ---- family inference and robust losses ----------------------------------------------------------------------------------

def _target_frame(y, n_x=2, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    frame = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(n_x)})
    frame["y"] = y
    return frame


def test_infer_family_picks_the_family_in_order():
    from tam.estimators.otam import infer_family

    rng = np.random.default_rng(0)
    assert infer_family(rng.integers(0, 2, 300).astype(float)) == "binomial"
    assert infer_family(rng.poisson(5.0, 500).astype(float)) == "poisson"
    overdispersed = rng.negative_binomial(2, 0.2, 500).astype(float)  # mean 8, variance 40
    assert infer_family(overdispersed) == "negative_binomial"
    zero_inflated = np.where(rng.uniform(size=500) < 0.2, 0.0, rng.gamma(2.0, 3.0, 500))
    assert infer_family(zero_inflated) == "tweedie"
    assert infer_family(rng.gamma(2.0, 3.0, 500)) == "l2"
    assert infer_family(rng.normal(size=500)) == "l2"


@pytest.mark.parametrize("family", ["negative_binomial", "tweedie"])
def test_the_inferred_count_and_zero_inflated_families_fit_end_to_end(family):
    rng = np.random.default_rng(1)
    n = 400
    x = rng.normal(size=n)
    if family == "negative_binomial":
        y = rng.negative_binomial(2, 2 / (2 + 8 * np.exp(0.3 * x))).astype(float)
    else:
        y = np.where(rng.uniform(size=n) < 0.2, 0.0, rng.gamma(2.0, 3.0 * np.exp(0.3 * x)))
    frame = pd.DataFrame({"x": x, "y": y})
    model = sTAM("y ~ e(x)", basis="s").fit(frame)
    assert model.summary()["family"] == family
    assert np.all(np.isfinite(model.predict_mean(frame)))


@pytest.mark.parametrize("family", ["huber", "student_t"])
def test_robust_losses_pass_through_with_a_distributional_fit(family):
    rng = np.random.default_rng(2)
    n = 300
    x = rng.normal(size=n)
    frame = pd.DataFrame({"x": x, "y": np.sin(x) + 0.3 * rng.standard_t(4, n)})
    model = sTAM("y ~ e(x)", basis="s", family=family, distributional=True).fit(frame)
    q = model.predict_quantiles(frame)
    assert np.all(np.isfinite(q.to_numpy())) and np.all(np.diff(q.to_numpy(), axis=1) >= -1e-9)
    assert np.all(np.isfinite(model.predict(frame)["sigma"].to_numpy()))


# ---- date_col="auto" and group_col="auto" -----------------------------------------------------------------------------------

def _renamed(df, date="ts"):
    return df.rename(columns={"date": date})


def test_date_col_auto_takes_the_only_datetime_column():
    df = _renamed(_panel_frame(sizes=(200,)))
    model = sTAM("y ~ e(x)", basis="s", date_col="auto").fit(df)
    assert model.date_col_ == "ts"
    assert model.summary()["auto_detection"]["date_col"]["detected"] == "ts"
    assert model.date_col == "auto"


def test_date_col_auto_needs_exactly_one_datetime_column():
    df = _renamed(_panel_frame(sizes=(200,))).drop(columns="ts")
    with pytest.raises(ValueError, match="datetime"):
        sTAM("y ~ e(x)", basis="s", date_col="auto").fit(df)
    two = _renamed(_panel_frame(sizes=(200,)))
    two["ts2"] = two["ts"] + pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="ts.*ts2|ts2.*ts"):
        sTAM("y ~ e(x)", basis="s", date_col="auto").fit(two)


def test_group_col_auto_accepts_a_balanced_panel():
    df = _panel_frame(sizes=(200, 200, 200))
    model = sTAM("y ~ e(x)", basis="s", date_col="auto", group_col="auto").fit(df)
    assert model.group_col_ == "grp" and model.date_col_ == "date"
    entry = model.summary()["auto_detection"]["group_col"]
    assert entry["detected"] == "grp" and entry["min_len"] == entry["max_len"] == 200
    assert np.all(np.isfinite(model.predict_mean(df)))


@pytest.mark.parametrize("sizes", [(300, 200, 150), (60, 60, 60)])
def test_group_col_auto_stays_pooled_for_an_unbalanced_or_a_short_panel(sizes):
    df = _panel_frame(sizes=sizes)
    model = sTAM("y ~ e(x)", basis="s", date_col="auto", group_col="auto").fit(df)
    assert model.group_col_ is None
    entry = model.summary()["auto_detection"]["group_col"]
    assert entry["detected"] is None and entry["candidate"] == "grp"
    assert "c(grp, topo='nominal', unseen='mean')" in model.summary()["formula"]
    assert np.all(np.isfinite(model.predict_mean(df)))


def test_group_col_auto_with_two_candidates_raises():
    df = _panel_frame(sizes=(200, 200, 200))
    df["grp_copy"] = df["grp"].str.upper()
    with pytest.raises(ValueError, match="grp.*grp_copy|grp_copy.*grp"):
        sTAM("y ~ e(x)", basis="s", date_col="auto", group_col="auto").fit(df)


def test_group_col_auto_without_duplicated_dates_has_no_panel():
    df = _panel_frame(sizes=(300,))
    model = sTAM("y ~ e(x)", basis="s", date_col="auto", group_col="auto").fit(df)
    assert model.group_col_ is None
    assert "unique" in model.summary()["auto_detection"]["group_col"]["reason"]


def test_an_accepted_auto_panel_still_warns_when_balancing_drops_more_than_ten_percent():
    df = _panel_frame(sizes=(250, 220, 200))  # 200 / 250 = 0.8: accepted; 70 of 670 rows are dropped
    with pytest.warns(UserWarning, match="balance"):
        model = sTAM("y ~ e(x)", basis="s", date_col="auto", group_col="auto").fit(df)
    assert model.group_col_ == "grp"


def _moderate_binomial_df(n: int = 600, seed: int = 5) -> pd.DataFrame:
    """A binary target whose probability stays between 0.1 and 0.9."""
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(-1.0, 1.0, size=n)
    x1[0], x1[1] = -1.0, 1.0
    y = rng.binomial(1, 0.5 + 0.4 * np.sin(2.5 * x1)).astype(float)
    return pd.DataFrame({"y": y, "x1": x1})


@pytest.mark.parametrize("basis", ["s", "s|p"])
def test_binomial_crps_is_the_brier_score_of_the_predicted_probability(basis):
    df = _moderate_binomial_df()
    train, test = df.iloc[:450].copy(), df.iloc[450:].copy()
    model = sTAM("y ~ e(x1, extrapolate='constant')", basis=basis, family="binomial", distributional=True)
    model.fit(train)
    y = test["y"].to_numpy(float)
    probability = 1.0 - model.cdf(test, np.zeros(len(test)))
    assert probability.min() > 0.02 and probability.max() < 0.98
    if basis == "s":
        np.testing.assert_allclose(probability, model.predict_mean(test), rtol=0, atol=1e-12)
    np.testing.assert_allclose(model.crps(test), (y - probability) ** 2, rtol=0, atol=1e-12)


def _binary_experts(n: int = 800, seed: int = 9):
    """Two sets of probabilities, their 19-level quantiles of the 0/1 law, and a target drawn between them."""
    from tam.estimators.otam import CRPS_TAUS_19

    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, n)
    probabilities = {"a": 0.15 + 0.5 * x, "b": 0.85 - 0.6 * x * x}
    y = rng.binomial(1, 0.65 * probabilities["a"] + 0.35 * probabilities["b"]).astype(float)
    grids = {k: (np.asarray(CRPS_TAUS_19)[None, :] > 1.0 - p[:, None]).astype(float) for k, p in probabilities.items()}
    return y, probabilities, grids


def test_binomial_blend_weights_minimise_the_brier_score_of_the_probabilities():
    y, probabilities, grids = _binary_experts()
    blend = oTAM(loss_name="binomial").fit_weights(y, probabilities, q19_val_preds=grids, distributional=True)

    def brier(w):
        return float(np.mean((y - w * probabilities["a"] - (1.0 - w) * probabilities["b"]) ** 2))

    best = min(np.linspace(0.0, 1.0, 2001), key=brier)
    assert 0.05 < best < 0.95
    assert blend.weights_dist_["a"] == pytest.approx(best, abs=5e-3)
    mixture = sum(blend.weights_dist_[k] * probabilities[k] for k in probabilities)
    np.testing.assert_allclose(blend.blend_crps(grids, y, mu_preds=probabilities), (y - mixture) ** 2, rtol=0, atol=1e-12)


def test_binomial_blend_crps_asks_for_the_probabilities():
    y, probabilities, grids = _binary_experts(n=100)
    blend = oTAM(loss_name="binomial").fit_weights(y, probabilities, q19_val_preds=grids, distributional=True)
    with pytest.raises(ValueError, match="mu_preds"):
        blend.blend_crps(grids, y)
