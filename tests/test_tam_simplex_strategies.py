# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""``strategy`` and ``split`` of ``TAM``: how the data is cut, where the blending weights are learned, and the tournament."""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

import tam
from tam import TAM, TAMv1
from tam.estimators import sTAM
from tam.estimators.otam import make_cv_folds

SINGLE = ("holdout", "holdout_refit", "cv")
FORMULA = "y ~ e(x) + z"


def _series(n=300, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"date": pd.date_range("2022-01-01", periods=n), "x": rng.uniform(-3, 3, n), "z": rng.normal(size=n)})
    df["y"] = np.sin(df.x) + 0.3 * df.z + (0.2 + 0.1 * np.abs(df.x)) * rng.normal(size=n)
    return df


def _panel(n=120, seed=1):
    rng = np.random.default_rng(seed)
    frames = []
    for g in ("a", "b", "c"):
        f = pd.DataFrame({"date": pd.date_range("2022-01-01", periods=n), "g": g, "x": rng.uniform(-3, 3, n)})
        f["y"] = np.cos(f.x) + 0.5 * rng.normal(size=n)
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def _model(**kw):
    kw.setdefault("date_col", "date")
    return TAMv1(kw.pop("formula", FORMULA), **kw)


def _fit(model, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(*args, **kw)


# --- the public surface -------------------------------------------------------------------------------------------
def test_the_names_stay_importable():
    from tam.estimators._transforms import ALL_TARGET_TRANSFORMS, PARAMETRIC_TRANSFORMS  # noqa: F401
    from tam.estimators.formula_compiler import (  # noqa: F401
        compile_tam_formula, degrade_formula, promote_continuous_terms,
    )
    from tam.estimators.otam import (  # noqa: F401
        fit_simplex_weights_deviance, fit_simplex_weights_pinball, infer_family, make_cv_folds, split_train_val,
        validation_overlap_mask,
    )
    from tam.estimators.registry import resolve_bases  # noqa: F401

    assert tam.TAMv1 is tam.estimators.TAMv1 and issubclass(TAMv1, TAM)


def test_tamv1_is_the_v1_preset():
    df = _series()
    a, b = _fit(TAM("v1", FORMULA, date_col="date"), df), _fit(_model(), df)
    assert np.array_equal(a.predict_mean(df), b.predict_mean(df))
    assert a.summary()["strategy"] == "auto" and a.summary()["criterion"] == "reml"


@pytest.mark.parametrize("name", ["combine", "val_strategy", "joint_budget", "device"])
def test_the_removed_arguments_are_refused(name):
    with pytest.raises(TypeError, match=name):
        TAMv1(FORMULA, **{name: "x"})
    with pytest.raises(TypeError, match=name):
        sTAM(FORMULA, **{name: "x"})


@pytest.mark.parametrize("strategy", ["in_sample", "cv_fixed_lambda", "joint", "nonsense"])
def test_an_unknown_strategy_is_refused(strategy):
    with pytest.raises(ValueError, match="strategy"):
        _model(strategy=strategy)


# --- auto ---------------------------------------------------------------------------------------------------------
def test_auto_takes_cv_when_the_validation_part_is_tiny():
    model = _fit(_model(), _series(40))
    assert model.summary()["strategy_resolved"] == "cv"


def test_auto_takes_holdout_refit_for_a_point_forecast():
    model = _fit(_model(quantiles=False, distributional=False), _series())
    assert model.summary()["strategy_resolved"] == "holdout_refit" and model.summary()["n_train"] == 300


def test_auto_takes_holdout_otherwise():
    info = _fit(_model(), _series()).summary()
    assert info["strategy_resolved"] == "holdout" and info["n_train"] == 240 and info["n_val"] == 60


def test_auto_counts_the_rows_of_the_shortest_group():
    model = _fit(TAMv1("y ~ e(x) | g", date_col="date"), _panel(40))
    assert model.summary()["strategy_resolved"] == "cv"


def test_a_validation_frame_and_one_basis_resolve_to_their_own_names():
    df = _series()
    assert _fit(_model(), df.iloc[:250], val_data=df.iloc[250:]).summary()["strategy_resolved"] == "val_data"
    assert _fit(_model(basis="s"), df).summary()["strategy_resolved"] == "single_basis"


# --- the fixed strategies -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("strategy", SINGLE)
def test_every_strategy_fits_predicts_and_pickles(strategy):
    df = _series()
    model = _fit(_model(strategy=strategy), df)
    info = model.summary()
    assert info["strategy"] == strategy and info["strategy_resolved"] == strategy
    for head in ("mean", "distributional", "quantiles"):
        w = np.array(list(info["weights"][head].values()))
        assert np.all(w >= -1e-12) and abs(w.sum() - 1.0) < 1e-6
    assert info["n_train"] == (240 if strategy == "holdout" else 300)
    assert np.all(np.isfinite(model.predict_mean(df))) and np.all(np.isfinite(model.crps(df)))
    again = pickle.loads(pickle.dumps(model))
    assert np.array_equal(again.predict_mean(df), model.predict_mean(df))


def test_the_second_fit_forgets_the_first():
    df = _series()
    model = _fit(_model(strategy="cv"), df)
    assert model.summary()["cv_folds_used"] == 5
    model.estimator_.strategy = "holdout"
    info = _fit(model, df).summary()
    assert info["cv_folds_used"] is None and info["cv_fold_failures"] == {} and info["selection_scores"] == {}
    model.estimator_.strategy = "select"
    assert _fit(model, df).summary()["selection_scores"]
    model.estimator_.strategy = "holdout"
    info = _fit(model, df).summary()
    assert info["selection_scores"] == {} and info["selection_errors"] == {} and info["selection_split_sizes"] == {}


# --- split --------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("split", [(70, 30), (0.7, 0.3), (7, 3)])
def test_the_shares_are_normalised(split):
    info = _fit(_model(strategy="holdout"), _series(), split=split).summary()
    assert info["n_train"] == 210 and info["n_val"] == 90


@pytest.mark.parametrize("split, folds", [(3, 3), ((50, 30, 20), 3), ((1, 1, 1, 1), 4)])
def test_cv_takes_a_number_of_folds_or_their_shares(split, folds):
    assert _fit(_model(strategy="cv"), _series(), split=split).summary()["cv_folds_used"] == folds


def test_unequal_shares_give_unequal_blocks():
    folds = make_cv_folds(_series(100), "y", "l2", 3, None, "date", 0, shares=(0.5, 0.3, 0.2))
    assert [len(v) for _, v in folds] == [50, 30, 20]


def test_the_groups_of_a_panel_are_cut_on_the_same_dates():
    df = _panel(100)
    df = df[~((df.g == "b") & (df.date < "2022-01-21"))].reset_index(drop=True)
    from tam.estimators.otam import split_train_val

    train, val, _ = split_train_val(df, "y", "l2", 4, 0.2, None, "date", 0, None, group_col="g")
    assert val.groupby("g")["date"].min().nunique() == 1 and train.date.max() < val.date.min()


@pytest.mark.parametrize("strategy, split", [
    ("holdout", (50, 30, 20)), ("holdout", 3), ("holdout", (1, -1)), ("cv", 1), ("cv", (1,)), ("select", 3),
    ("select", (1, 1, 1, 1)), ("holdout", "80/20"),
])
def test_a_split_that_does_not_fit_the_strategy_raises(strategy, split):
    with pytest.raises(ValueError, match="split"):
        _fit(_model(strategy=strategy), _series(), split=split)


def test_the_old_spellings_still_work_and_must_agree_with_split():
    df = _series()
    assert _fit(_model(strategy="holdout", val_size=0.3), df).summary()["n_val"] == 90
    assert _fit(_model(strategy="cv", cv_folds=3), df).summary()["cv_folds_used"] == 3
    # a default is not a disagreement
    assert _fit(_model(strategy="holdout"), df, split=(70, 30)).summary()["n_val"] == 90
    assert _fit(_model(strategy="cv"), df, split=3).summary()["cv_folds_used"] == 3
    assert _fit(_model(strategy="holdout", val_size=0.3), df, split=(70, 30)).summary()["n_val"] == 90
    with pytest.raises(ValueError, match="val_size"):
        _fit(_model(strategy="holdout", val_size=0.2), df, split=(70, 30))
    with pytest.raises(ValueError, match="cv_folds"):
        _fit(_model(strategy="cv", cv_folds=5), df, split=3)


def test_the_frame_arguments_are_checked():
    df = _series()
    a, b = df.iloc[:200], df.iloc[200:]
    with pytest.raises(ValueError, match="split"):
        _fit(_model(), a, val_data=b, split=(80, 20))
    with pytest.raises(ValueError, match="dev_data"):
        _fit(_model(strategy="select"), a, dev_data=b)
    with pytest.raises(ValueError, match="dev_data"):
        _fit(_model(strategy="holdout"), a, dev_data=b, val_data=b)
    with pytest.raises(ValueError, match="select"):
        _fit(_model(strategy="holdout"), [a, b, b])
    with pytest.raises(ValueError, match="needs val_data"):
        _fit(_model(), df, refit_on_full=True)


# --- frame lists --------------------------------------------------------------------------------------------------
def test_two_frames_are_a_fit_and_a_validation_frame():
    df = _series()
    a, b = df.iloc[:240], df.iloc[240:]
    assert np.array_equal(_fit(_model(), [a, b]).predict_mean(df), _fit(_model(), a, val_data=b).predict_mean(df))


def test_cv_takes_the_frames_as_its_blocks():
    df = _series()
    parts = [df.iloc[:60], df.iloc[60:150], df.iloc[150:]]
    info = _fit(_model(strategy="cv"), parts).summary()
    assert info["cv_folds_used"] == 3 and info["n_train"] == 300 and info["n_val"] == 300


@pytest.mark.parametrize("order", [(1, 0), (0, 2)])
def test_blocks_that_overlap_or_go_back_in_time_raise(order):
    df = _series()
    parts = [df.iloc[:150], df.iloc[150:], df.iloc[100:200]]
    with pytest.raises(ValueError, match="follow each other"):
        _fit(_model(strategy="cv"), [parts[i] for i in order])


def test_a_group_with_one_row_cannot_be_cut_into_folds():
    df = pd.DataFrame({"y": np.arange(11.0), "g": ["a"] * 10 + ["b"]})
    for ordered in (True, False):
        with pytest.raises(ValueError, match="at least 2 rows"):
            make_cv_folds(df, "y", "l2", 5, ordered, None, 0, group_col="g")


# --- select -------------------------------------------------------------------------------------------------------
def test_select_runs_a_tournament_and_refits_the_winner_on_everything():
    df = _series(400)
    model = _fit(_model(strategy="select"), df)
    info = model.summary()
    assert set(info["selection_scores"]) == {"holdout_refit", "cv"} and not info["selection_errors"]
    winner = min(info["selection_scores"], key=info["selection_scores"].get)
    assert info["strategy_resolved"] == f"select->{winner}" and info["strategy"] == "select"
    assert info["selection_split_sizes"] == {"fit": 280, "dev": 60, "val": 60}
    assert info["n_train"] == 400
    again = pickle.loads(pickle.dumps(model))
    assert np.array_equal(again.predict_mean(df), model.predict_mean(df))


def test_the_default_select_winner_is_trained_on_every_row():
    model = _model(strategy="select")
    assert tuple(model.select_candidates) == ("holdout_refit", "cv")
    info = _fit(model, _series(400)).summary()
    assert info["refit_on_full"] is True and info["strategy_resolved"] in ("select->holdout_refit", "select->cv")


def test_select_on_two_parts_and_without_a_refit():
    info = _fit(_model(strategy="select"), _series(400), split=(80, 20), refit_on_full=False).summary()
    assert info["selection_split_sizes"] == {"fit": 320, "val": 80}
    assert info["n_train"] <= 320


def test_select_goes_to_two_parts_when_dev_would_be_tiny():
    assert _fit(_model(strategy="select"), _series(62)).summary()["selection_split_sizes"] == {"fit": 50, "val": 12}


def test_select_folds_a_tiny_dev_part_into_the_fit_part():
    with pytest.warns(UserWarning, match="dev"):
        model = _model(strategy="select").fit(_series(200), split=(90, 3, 7))
    assert "dev" not in model.summary()["selection_split_sizes"]


def test_select_falls_back_to_cv_when_val_is_tiny():
    info = _fit(_model(strategy="select"), _series(40)).summary()
    assert info["strategy_resolved"] == "select->cv" and info["selection_scores"] == {} and info["n_train"] == 40


def test_select_takes_your_own_frames_and_does_not_refit_them():
    df = _series(400)
    a, b, c = df.iloc[:280], df.iloc[280:340], df.iloc[340:]
    model = _fit(_model(strategy="select"), a, dev_data=b, val_data=c)
    assert model.summary()["selection_split_sizes"] == {"fit": 280, "dev": 60, "val": 60}
    assert model.summary()["n_train"] <= 340
    refit = _fit(_model(strategy="select"), [a, b, c], refit_on_full=True)
    assert model.summary()["n_train"] <= refit.summary()["n_train"] <= 400
    two = _fit(_model(strategy="select"), [a, c])
    assert two.summary()["selection_split_sizes"] == {"fit": 280, "val": 60}


@pytest.mark.parametrize("kw", [{}, {"distributional": False}, {"distributional": False, "quantiles": False}])
def test_select_scores_what_is_predicted(kw):
    info = _fit(_model(strategy="select", **kw), _series(300)).summary()
    assert info["selection_scores"] and all(np.isfinite(v) and v > 0 for v in info["selection_scores"].values())


def test_select_skips_a_candidate_that_fails(monkeypatch):
    def broken(self, *args, **kw):
        raise RuntimeError("no folds today")

    monkeypatch.setattr(sTAM, "_fit_cv", broken)
    info = _fit(_model(strategy="select"), _series(300)).summary()
    assert "no folds today" in info["selection_errors"]["cv"] and "cv" not in info["selection_scores"]
    monkeypatch.setattr(sTAM, "_fit_candidate", broken)
    with pytest.raises(RuntimeError, match="every candidate"):
        _fit(_model(strategy="select"), _series(300))


def test_select_candidates_are_checked():
    for name in ("select", "joint"):
        with pytest.raises(ValueError, match="select_candidates"):
            _model(strategy="select", select_candidates=(name,))


# --- diagnostics --------------------------------------------------------------------------------------------------
def test_edf_per_basis_and_for_one_model():
    df = _series()
    model = _fit(_model(), df)
    terms = model.edf(by_term=True)
    assert set(terms) == {"s", "f", "p", "w"}
    each = {basis: sum(values.values()) for basis, values in terms.items()}
    assert all(1.0 < v < 60.0 for v in each.values())
    assert model.edf() == pytest.approx(sum(model.summary()["weights"]["mean"].get(b, 0.0) * v for b, v in each.items()))
    assert isinstance(model.edf(df), float)
    assert isinstance(_fit(_model(basis="s"), df).edf(), float)


def test_the_training_rows_are_not_pickled():
    df = _series(3000)
    model = _fit(_model(basis="s"), df)
    size = len(pickle.dumps(model))
    assert "_train_frame_" not in model.estimator_.__getstate__() and size < 8 * 3000 * 3
    with pytest.raises(RuntimeError, match="pass df"):
        pickle.loads(pickle.dumps(model)).edf()
    value = model.edf()
    again = pickle.loads(pickle.dumps(model))
    assert again.edf() == pytest.approx(value) and again.edf(df) == pytest.approx(value)
    assert len(pickle.dumps(model)) < size + 500


def test_describe_and_repr():
    df = _series(400)
    model = _model()
    assert "fitted=False" in repr(model)
    with pytest.raises(RuntimeError):
        model.describe()
    _fit(model, df)
    assert repr(model).startswith("TAMv1(basis='s|f|p|w', strategy='auto->holdout', fitted=True, n_train=320, params=")
    text = model.describe()
    for word in ("strategy", "holdout", "formula", "weights", "scale"):
        assert word in text
    assert "scores" in _fit(_model(strategy="select"), df).describe()


# --- foundations ---------------------------------------------------------------------------------------------------
def test_the_fixed_smoothing_weights_reproduce_the_reml_fit():
    from tam import StaticTAM
    from tam.model.statistics.estimation._distributional import fit_at_lambdas

    df = _series(200)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = StaticTAM(formula="y ~ s(x, k=10) + l(z)")
        a.auto_fit(df, criterion="reml")
        lam = [float(v) for e in a.effects_list_ for v in e.penalty_coordinates()]
        b = fit_at_lambdas(StaticTAM(formula="y ~ s(x, k=10) + l(z)"), df, lam)
    assert float((a.coefficients_ - b.coefficients_).abs().max()) < 1e-10


@pytest.mark.parametrize("strategy", SINGLE + ("auto", "select"))
def test_a_formula_without_smooth_terms_works_under_every_strategy(strategy):
    df = _series()
    model = _fit(_model(formula="y ~ x + z", strategy=strategy), df)
    assert np.all(np.isfinite(model.predict_mean(df)))
    assert model.summary()["short_circuit"] is True


def test_a_panel_is_cross_validated():
    df = _panel()
    model = _fit(TAMv1("y ~ e(x) | g", date_col="date", strategy="cv", cv_folds=3), df)
    assert model.summary()["cv_folds_used"] == 3 and np.all(np.isfinite(model.predict_mean(df)))


# --- select: the judge rows stay unseen -----------------------------------------------------------------------------
def _spy_candidate_rows(monkeypatch):
    seen = {}
    original = sTAM._fit_candidate

    def spy(self, name, pool, fit, dev, *args):
        seen[name] = (pool, fit, dev)
        return original(self, name, pool, fit, dev, *args)

    monkeypatch.setattr(sTAM, "_fit_candidate", spy)
    return seen


def test_validation_rows_taken_from_the_training_frame_are_kept_away_from_every_candidate(monkeypatch):
    train = _series(400)
    val = train.tail(40)
    seen = _spy_candidate_rows(monkeypatch)
    every = ("holdout", "holdout_refit", "cv")
    info = _fit(_model(strategy="select", select_candidates=every), train, val_data=val, refit_on_full=True).summary()
    assert info["selection_split_sizes"] == {"fit": 360, "val": 40}
    assert set(seen) == {"holdout", "holdout_refit", "cv"}
    for pool, fit, _ in seen.values():
        assert not pool.date.isin(val.date).any() and not fit.date.isin(val.date).any()
    assert info["n_train"] == 400


def test_the_dev_rows_are_kept_away_from_the_fit_and_validation_rows(monkeypatch):
    df = _series(400)
    seen = _spy_candidate_rows(monkeypatch)
    info = _fit(_model(strategy="select"), df, dev_data=df.iloc[280:360], val_data=df.iloc[340:]).summary()
    assert info["selection_split_sizes"] == {"fit": 280, "dev": 60, "val": 60}
    pool, fit, dev = seen["cv"]
    assert len(pool) == 340 and pool.date.is_unique and dev.date.max() < df.date.iloc[340]


def test_a_validation_frame_that_covers_the_whole_training_frame_raises():
    df = _series(200)
    with pytest.raises(ValueError, match="every training row"):
        _fit(_model(strategy="select"), df, val_data=df)


@pytest.mark.parametrize("split", [(70, 15, 15), (80, 20)])
@pytest.mark.parametrize("winner", ["holdout", "holdout_refit", "cv"])
def test_the_refit_of_the_winner_respects_the_validation_boundary(winner, split):
    df = _series(400)
    info = _fit(_model(strategy="select", select_candidates=(winner,)), df, split=split).summary()
    assert info["strategy_resolved"] == f"select->{winner}" and info["refit_on_full"] is (winner != "holdout")
    n_val = info["selection_split_sizes"]["val"]
    if winner == "holdout":
        assert info["n_train"] == 400 - n_val and info["n_val"] == n_val
    else:
        assert info["n_train"] == 400
    if winner == "holdout_refit":
        assert info["n_val"] == n_val


def test_the_summary_says_whether_the_winner_was_refitted():
    df = _series(400)
    a, b, c = df.iloc[:280], df.iloc[280:340], df.iloc[340:]
    assert _fit(_model(strategy="select"), df).summary()["refit_on_full"] is True
    assert _fit(_model(strategy="select"), a, dev_data=b, val_data=c, refit_on_full=True).summary()["refit_on_full"] is True
    assert _fit(_model(strategy="select"), a, dev_data=b, val_data=c).summary()["refit_on_full"] is False
    assert _fit(_model(strategy="select"), df, refit_on_full=False).summary()["refit_on_full"] is False
    one = _fit(_model(strategy="select", basis="s"), a, val_data=c).summary()
    assert one["refit_on_full"] is False and one["n_train"] == 280


def test_identical_rows_of_one_frame_without_dates_are_still_different_rows():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"a": rng.integers(0, 2, 300), "b": rng.integers(0, 3, 300)})
    df["y"] = (df.a + df.b + rng.integers(0, 2, 300)).astype(float)
    model = _fit(TAMv1("y ~ e(b) + a", strategy="select", family="gaussian", ordered=False), df)
    info = model.summary()
    assert not info["selection_errors"] and info["n_train"] == 300


# --- blends, panels and reports --------------------------------------------------------------------------------------
def test_a_pooled_mixture_asks_each_basis_for_its_grid_once():
    from tam.estimators.otam import CRPS_TAUS_19, oTAM

    agg = oTAM()
    agg.weights_dist_ = {"s": 0.4, "f": 0.6}
    calls = []

    def provider(b, taus):
        calls.append((b, len(taus)))
        return np.tile(np.asarray(taus, dtype=float), (7, 1))

    out = agg.blend_quantiles(provider, (0.1, 0.9), quantile_method="mixture")
    assert out.shape == (7, 2) and sorted(calls) == [("f", len(CRPS_TAUS_19)), ("s", len(CRPS_TAUS_19))]


def test_a_group_that_starts_after_the_date_cut_is_still_trained_on():
    rng = np.random.default_rng(4)
    dates = pd.date_range("2022-01-01", periods=400)
    parts = []
    for g, days in (("a", dates), ("b", dates[330:])):
        part = pd.DataFrame({"date": days, "g": g, "x": rng.uniform(-3, 3, len(days))})
        part["y"] = np.sin(part.x) + 0.3 * rng.normal(size=len(days))
        parts.append(part)
    df = pd.concat(parts, ignore_index=True)
    from tam.estimators.otam import split_train_val

    train, val, _ = split_train_val(df, "y", "l2", 4, 0.2, None, "date", 0, None, group_col="g")
    assert set(train.g) == set(val.g) == {"a", "b"} and len(train) + len(val) == len(df)
    model = _fit(TAMv1("y ~ e(x)", date_col="date", group_col="g"), df)
    assert model.summary()["strategy_resolved"] == "holdout" and not model.summary()["degradations"]
    assert not model.summary()["cv_fold_failures"] and np.all(np.isfinite(model.predict_mean(df)))


def test_edf_takes_rows_without_the_target():
    df = _series(300)
    df["y"] = np.exp(0.3 * df.y)
    model = _fit(_model(target_transform="log1p"), df)
    assert model.edf(df.drop(columns=["y"])) == pytest.approx(model.edf(df))
    plain = _fit(_model(basis="s", date_col=None), df)
    assert plain.edf(df.drop(columns=["y"])) == pytest.approx(plain.edf(df))


# --- cross-validation of panels with a late group -------------------------------------------------------------------
def _late_panel(start, seed=4):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=400)
    parts = []
    for g, days in (("a", dates), ("b", dates[start:])):
        part = pd.DataFrame({"date": days, "g": g, "x": rng.uniform(-3, 3, len(days))})
        part["y"] = np.sin(part.x) + 0.3 * rng.normal(size=len(days))
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


@pytest.mark.parametrize("strategy, start", [("cv", 340), ("auto", 360)])
def test_a_late_group_is_in_every_training_fold(strategy, start):
    df = _late_panel(start)
    folds = make_cv_folds(df, "y", "l2", 5, None, "date", 0, group_col="g")
    _partition = np.sort(np.concatenate([va for _, va in folds]))
    assert np.array_equal(_partition, np.arange(len(df)))
    for train, val in folds:
        assert set(df.g.iloc[train]) == {"a", "b"} and not np.intersect1d(train, val).size
    info = _fit(TAMv1("y ~ e(x)", date_col="date", group_col="g", strategy=strategy), df).summary()
    assert info["strategy_resolved"] == "cv"
    assert info["cv_fold_failures"] == {} and info["weights_fitted_on"] == "cv_oof"


def test_the_blocks_of_a_late_group_follow_its_dates_whatever_the_row_order():
    df = _late_panel(360).sample(frac=1.0, random_state=0).reset_index(drop=True)
    for _, val in make_cv_folds(df, "y", "l2", 5, True, "date", 0, group_col="g"):
        block = df.iloc[val]
        late = block[block.g == "b"].date.sort_values()
        assert (late.diff().dropna() == pd.Timedelta(1, unit="D")).all()


def test_a_balanced_panel_keeps_the_shared_date_cuts():
    df = _panel(100)
    folds = make_cv_folds(df, "y", "l2", 4, None, "date", 0, group_col="g")
    pooled = make_cv_folds(df, "y", "l2", 4, None, "date", 0)
    for (train, val), (pooled_train, pooled_val) in zip(folds, pooled):
        assert np.array_equal(train, pooled_train) and np.array_equal(val, pooled_val)


def test_a_cross_validation_without_out_of_fold_predictions_warns(monkeypatch):
    from tam.estimators import stam

    monkeypatch.setattr(stam, "out_of_fold_weights", lambda *a, **k: (None, 0, {"*": ["forced"]}))
    df = _series()
    with pytest.warns(UserWarning, match="unit weights"):
        model = _model(strategy="cv").fit(df)
    info = model.summary()
    assert info["weights_fitted_on"] == "none" and np.all(np.isfinite(model.predict_mean(df)))
    assert list(info["weights"]["mean"].values()) == [1.0]


# --- term maps of the scale head and the fall-back weights ---------------------------------------------------------
@pytest.mark.parametrize("basis", ["classic", "s"])
def test_the_scale_head_with_its_own_formula_has_its_own_term_map(basis):
    df = _series()
    model = _fit(_model(formula={"mu": "y ~ e(x) + z", "sigma": "~ e(z)"}, basis=basis), df)
    out = model.decompose(df, head="sigma")
    effects = [c for c in out.columns if c.startswith("effect_")]
    assert effects == ["effect_e(z)"] and np.abs(out[effects[0]]).max() > 0


def test_the_unit_weight_goes_to_a_fitted_basis():
    from tam.estimators._fitting import unit_weights

    assert unit_weights({"f": None, "p": None}) == {h: {"f": 1.0} for h in ("mean", "distributional", "quantiles")}


# --- select: the report, a tiny validation frame, the resolved columns ---------------------------------------------
def test_a_select_model_is_described_without_a_repeated_prefix():
    text = _fit(_model(strategy="select", select_candidates=("cv",)), _series(300)).describe()
    assert "strategy:    select->cv (weights fitted on: cv_oof)" in text and "select -> select" not in text


@pytest.mark.parametrize("refit, n_train", [(None, 300), (False, 300), (True, 306)])
def test_a_tiny_validation_frame_is_refitted_on_only_when_asked(refit, n_train):
    df = _series(306)
    info = _fit(_model(strategy="select"), df.iloc[:300], val_data=df.iloc[300:], refit_on_full=refit).summary()
    assert info["strategy_resolved"] == "select->cv" and info["refit_on_full"] is bool(refit)
    assert info["n_train"] == n_train


@pytest.mark.parametrize("refit, n_train", [(None, 40), (False, 32)])
def test_a_tiny_cut_of_one_frame_follows_refit_on_full(refit, n_train):
    info = _fit(_model(strategy="select"), _series(40), refit_on_full=refit).summary()
    assert info["strategy_resolved"] == "select->cv" and info["n_train"] == n_train


@pytest.mark.parametrize("n, group", [(120, "g"), (90, None)])
def test_every_candidate_of_a_tournament_uses_the_same_columns(monkeypatch, n, group):
    """120 rows per group make a panel on the whole frame but not on its fit part; 90 stay pooled with a group term."""
    df = _panel(n)
    df = df[df.g != "c"].reset_index(drop=True)
    seen = {}
    original = sTAM._judge

    def spy(self, model, val, target_col, *args):
        seen[model.strategy] = (model.group_col_, model.date_col_, model._pooled_group_term_)
        return original(self, model, val, target_col, *args)

    monkeypatch.setattr(sTAM, "_judge", spy)
    model = _fit(TAMv1("y ~ e(x)", date_col="auto", group_col="auto", strategy="select",
                         select_candidates=("holdout", "holdout_refit", "cv")), df, split=(70, 15, 15))
    expected = (group, "date", None if group else "g")
    assert set(seen) == {"holdout", "holdout_refit", "cv"} and set(seen.values()) == {expected}
    assert (model.group_col_, model.date_col_) == expected[:2]
    assert model.estimator_.group_col == "auto" and model.estimator_.date_col == "auto"


# --- numerical-zero weights ------------------------------------------------------------------------------------------
_DUST_W = np.array([1.0 - 3.5e-18, 3.5e-18])
_TAUS = (0.05, 0.1, 0.5, 0.9, 0.95)


def _sound_and_other(low, high, rows=3):
    """A basis whose quantiles lie in [10, 12] (span 2), and one running from ``low`` to ``high`` on the same rows."""
    return {"w": np.tile(np.linspace(10.0, 12.0, 19), (rows, 1)), "s": np.tile(np.linspace(low, high, 19), (rows, 1))}


def test_the_simplex_fit_returns_numerical_zero_weights_as_zeros(monkeypatch):
    from types import SimpleNamespace

    from tam.estimators import otam

    found = np.array([1.0, 3.5e-18])
    monkeypatch.setattr(otam, "minimize", lambda *args, **kwargs: SimpleNamespace(success=True, x=found.copy()))
    weights = otam._solve_simplex_slsqp(["w", "s"], [1.0, 1.0], lambda w: 1.0)
    assert weights == {"w": 1.0, "s": 0.0}


@pytest.mark.parametrize("low, high", [(-3.5e6, 3.5e6), (8.0, 18.0), (1.0, 20.5)])
@pytest.mark.parametrize("dust", [3.5e-18, 1e-12])
def test_a_numerical_zero_weight_never_enters_the_mixture(low, high, dust):
    from tam.estimators.otam import invert_mixture_cdf

    quantiles = _sound_and_other(low, high)
    out = invert_mixture_cdf(quantiles, np.array([1.0 - dust, dust]), _TAUS)
    np.testing.assert_array_equal(out, invert_mixture_cdf({"w": quantiles["w"]}, np.array([1.0]), _TAUS))


def test_a_basis_with_a_small_but_genuine_weight_stays_in_the_mixture():
    from tam.estimators.otam import invert_mixture_cdf

    quantiles = _sound_and_other(-3.5e6, 3.5e6)
    out = invert_mixture_cdf(quantiles, np.array([1.0 - 1e-6, 1e-6]), _TAUS)
    assert np.max(np.abs(out - invert_mixture_cdf({"w": quantiles["w"]}, np.array([1.0]), _TAUS))) > 1.0


@pytest.mark.parametrize("low, high", [(-3.5e6, 3.5e6), (8.0, 18.0)])
def test_quantiles_and_crps_of_a_blend_ignore_a_numerical_zero_weight(low, high):
    from tam.estimators.otam import CRPS_TAUS_19, oTAM

    quantiles = _sound_and_other(low, high)
    y = np.array([10.5, 11.0, 11.5])

    def provider(b, taus):
        return np.array([np.interp(taus, CRPS_TAUS_19, row) for row in quantiles[b]])

    def blend(weights):
        agg = oTAM()
        agg.weights_dist_ = dict(weights)
        return agg.blend_quantiles(provider, _TAUS, quantile_method="mixture"), agg.blend_crps(quantiles, y)

    q, crps = blend({"w": _DUST_W[0], "s": _DUST_W[1]})
    q_alone, crps_alone = blend({"w": 1.0, "s": 0.0})
    np.testing.assert_array_equal(q, q_alone)
    np.testing.assert_array_equal(crps, crps_alone)


# --- selection, group weights and degrees of freedom --------------------------------------------------------------
def test_select_judges_a_tweedie_fit_with_its_power():
    from tam.evaluation.metrics import unit_deviance

    df = _series(300)
    rng = np.random.default_rng(3)
    df["y"] = np.where(rng.uniform(size=len(df)) < 0.3, 0.0, rng.gamma(2.0, np.exp(0.4 * df.z)))
    model = _fit(
        _model(basis="s", family="tweedie", distributional=False, quantiles=False, engine_kwargs={"loss_kwargs": {"power": 1.8}}),
        df,
    )
    pred, y = model.predict_mean(df), df["y"].to_numpy(float)
    expected = float(np.mean(unit_deviance(y, pred, family="tweedie", power=1.8)))
    assert expected != pytest.approx(float(np.mean(unit_deviance(y, pred, family="tweedie", power=1.5))), rel=1e-3)
    assert model.estimator_._judge(model.estimator_, df, "y") == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("distributional", [False, True])
def test_the_scale_of_a_transformed_target_uses_the_weights_of_each_group(monkeypatch, distributional):
    df = _panel()
    df["y"] = np.exp(0.2 * df.y)
    model = _fit(TAMv1("y ~ e(x)", date_col="date", group_col="g", target_transform="log", distributional=distributional), df).estimator_
    model.homoscedastic_scale_ = {"s": 1.0, "f": 2.0}
    only_s, only_f, half = {"s": 1.0, "f": 0.0}, {"s": 0.0, "f": 1.0}, {"s": 0.5, "f": 0.5}
    model.weights_ = {**model.weights_, "mean": half}
    model.group_weights_ = {**model.group_weights_, "mean": {"a": only_s, "b": only_f}}
    rows = model._encode(df)
    factor = np.ones(len(rows))
    groups = df["g"].to_numpy()
    if distributional:
        monkeypatch.setattr(model, "_predict_scale", lambda frame: np.full(len(frame), 100.0))
        capped = {"a": np.sqrt(10.0), "b": np.sqrt(40.0), "c": np.sqrt(25.0)}  # ten times the training variance
        np.testing.assert_allclose(model._correction_scale(rows, factor), [capped[g] for g in groups])
    else:
        scale = {"a": 1.0, "b": 2.0, "c": 1.5}
        np.testing.assert_allclose(model._moment_scale(rows, factor), [scale[g] for g in groups])
        np.testing.assert_allclose(model._correction_scale(rows, factor), [scale[g] for g in groups])


def test_a_holdout_that_wins_select_reports_that_it_was_not_refitted():
    info = _fit(_model(strategy="select", select_candidates=("holdout",)), _series(400)).summary()
    assert info["strategy_resolved"] == "select->holdout"
    assert info["refit_on_full"] is False and info["n_train"] < 400


def test_edf_does_not_read_or_transform_the_target():
    df = _series(300)
    df["y"] = np.exp(0.3 * df.y)
    model = _fit(_model(target_transform="log"), df)
    assert model.edf(df.assign(y=-1.0)) == pytest.approx(model.edf(df.drop(columns=["y"])))
    assert model.edf(df.assign(y=np.nan)) == pytest.approx(model.edf(df))
