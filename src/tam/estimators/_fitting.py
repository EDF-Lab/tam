# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Fitting the base learners: one function of a read-only :class:`_FitContext` that returns a new :class:`_FitResult`."""

from __future__ import annotations

import contextlib
import dataclasses
import io
import re
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from ..common.exceptions import collect_extrapolation
from ..model._math import OffsetEffect, decomposition_names
from ..model.additive import StaticTAM
from ..model.statistics.estimation import _distributional
from ..model.statistics.estimation._glm import at_eta_clamp
from ._gamma import gamma_parameters, uses_gamma_law
from ._tweedie import estimate_power
from .formula_compiler import (
    DEGRADATION_STEPS,
    QUANTILE_TWINS,
    compile_tam_formula,
    degrade_formula,
    normalize_formula,
    promote_continuous_terms,
    synthesize_tam_formula,
)
from .otam import CRPS_TAUS_19, oTAM

#: Losses that model a real-valued target around a location, like ``l2``: they get a scale head and a Gaussian-type deviance.
_L2_LIKE = ("l2", "huber", "student_t")

_DEVIANCE_FAMILY = {
    "l2": "gaussian",
    "huber": "gaussian",
    "student_t": "gaussian",
    "binomial": "binomial",
    "poisson": "poisson",
    "gamma": "gamma",
    "negative_binomial": "negative_binomial",
    "tweedie": "tweedie",
}

_HEADS = ("mean", "distributional", "quantiles")


class _LocationSubmodelAdapter:
    """Zero-refit adapter exposing ``Estimated__mu__`` on an already-fitted ``StaticTAM``."""

    def __init__(self, loc_model: StaticTAM, orig_target: str) -> None:
        self._loc = loc_model
        self._orig_target = orig_target

    def predict(self, data: pd.DataFrame, *args: Any, **kwargs: Any) -> pd.DataFrame:
        out = self._loc.predict(data, *args, **kwargs)
        col = f"Estimated{self._orig_target}"
        if "Estimated__mu__" not in out.columns and col in out.columns:
            out = out.copy()
            out["Estimated__mu__"] = out[col].to_numpy()
        return out

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name == "_loc":
            raise AttributeError(name)
        return getattr(self._loc, name)


#: <scale_guard>
class _ScaleSubmodelGuard:
    """Holds the prediction of a fitted scale head inside the range it took on the training rows.

    The scale head is a Gamma model with a log link, so its prediction is ``exp(eta)`` of a linear predictor
    ``eta``. A linear term of the scale formula can take ``eta`` far beyond what the training rows showed once a
    forecast row leaves their range. Clipping the prediction to its training minimum and maximum is the same as
    clipping ``eta`` to its training range, because ``exp`` is increasing. The bound is read from the data, not set.
    Training rows at the numerical limit of the link take no part in it. A scale head is replaced by the constant residual
    variance (``lower == upper``) when more than ``_CLAMP_SHARE`` of the rows are at that limit (``"clamp_share"``), its fit
    failed (``"pirls_failed"``) or a variance of the other rows exceeds ``_RUNAWAY_FACTOR`` times the residual variance
    (``"var_ratio"``).
    """

    def __init__(self, scale_model: Any, lower: float, upper: float, clamp_share: float = 0.0, fallback_reason: Optional[str] = None) -> None:
        self.clamp_share, self.fallback_reason = float(clamp_share), fallback_reason
        self.constant_fallback = fallback_reason is not None
        self._scale = scale_model
        self.lower = float(lower)
        self.upper = float(upper)
        self.last_clipped_share = 0.0

    def predict(self, data: pd.DataFrame, *args: Any, **kwargs: Any) -> pd.DataFrame:
        out = self._scale.predict(data, *args, **kwargs)
        column = "Estimated__sigma__"
        if column not in out.columns:
            return out
        raw = out[column].to_numpy(dtype=float)
        outside = (raw < self.lower) | (raw > self.upper)
        self.last_clipped_share = float(outside.mean()) if raw.size else 0.0
        if outside.any():
            out = out.copy()
            out[column] = np.clip(raw, self.lower, self.upper)
        return out

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name == "_scale":
            raise AttributeError(name)
        return getattr(self._scale, name)
#: </scale_guard>


class _LocationHeadAdapter:
    """The location sub-model of a distributional fit seen as a model of the target: ``Estimated<target>``."""

    def __init__(self, location: Any, target: str) -> None:
        self._location = location
        self._target = target

    def predict(self, data: pd.DataFrame, *args: Any, **kwargs: Any) -> pd.DataFrame:
        out = self._location.predict(data, *args, **kwargs)
        return out.rename(columns={"Estimated__mu__": f"Estimated{self._target}"})

    def leverage(self, data: pd.DataFrame) -> np.ndarray:
        if self._target in data.columns:
            data = data.assign(__mu__=data[self._target])
        return self._location.leverage(data)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name == "_location":
            raise AttributeError(name)
        return getattr(self._location, name)


def _use_refitted_location(
    ctx: _FitContext, result: _FitResult, b: str, ls_m: StaticTAM, df_tr: pd.DataFrame, df_va: Optional[pd.DataFrame]
) -> None:
    """After a weighted refit or a joint fit, the mean of entry ``b`` is the location of the distributional fit."""
    dist_kwargs = ctx.engine_kwargs.get("dist_kwargs", {})
    moved = ctx.refit_rounds > 0 or dist_kwargs.get("solver", "decoupled") != "decoupled"
    if not moved or dist_kwargs.get("target_transform", "none") != "none":
        return
    head = _LocationHeadAdapter(ls_m._location_submodel_, ctx.target_col)
    result.location_models_[b] = head
    column = f"Estimated{ctx.target_col}"
    if ctx.loss_name in _L2_LIKE:
        fitted = head.predict(df_tr)[column].to_numpy(float)
        result.homoscedastic_scale_[b] = max(float(np.std(df_tr[ctx.target_col].to_numpy(float) - fitted, ddof=1)), 1e-6)
    if df_va is not None:
        with collect_extrapolation():
            mu_va = head.predict(df_va)[column].to_numpy(float)
        if not np.all(np.isfinite(mu_va)):
            raise ValueError(f"Non-finite validation predictions for basis {b!r}")
        result.mu_val[b] = mu_va


@dataclass(frozen=True)
class _FitContext:
    """Everything the base learners need to be fitted, apart from the rows. It is never modified by a fit."""

    target_col: str
    bases: Tuple[str, ...]
    loss_name: str
    formula: Any  # the user formula, ``None`` to synthesize it
    pooled_group_term: Optional[str]
    group_col: Optional[str]
    date_col: Optional[str]
    offset_col: Optional[str]
    criterion: str
    engine_kwargs: Mapping[str, Any]
    taus: Tuple[float, ...]
    distributional: bool
    quantile_method: str
    refit_rounds: int
    weighting: str
    trim_ratio: float
    tail_family: str
    scale_guard: bool
    min_ls_samples: int
    promote: Optional[str]
    high_dim_strategy: str
    max_te_dim: int
    decode: Callable[[pd.DataFrame], pd.DataFrame]
    expand_formula: Callable[[Any, pd.DataFrame], Any]
    fit_single: Callable[[StaticTAM, pd.DataFrame, Optional[pd.DataFrame]], StaticTAM]
    identical: Callable[[Sequence[str], str, Optional[str], pd.DataFrame, Mapping[str, Any]], bool]
    fixed_lambdas: Optional[Mapping[Any, List[float]]] = None
    placement: str = "auto"
    expectiles: Tuple[float, ...] = ()
    single_fit: bool = False  # a formula without e(): one learner, whatever the bases asked
    bare_routes: Optional[Mapping[str, Tuple[str, int]]] = None  # auto_categorical: the routes fixed on the training rows

    @property
    def compile_kwargs(self) -> Dict[str, Any]:
        return {
            "high_dim_strategy": self.high_dim_strategy,
            "max_te_dim": self.max_te_dim,
            "offset_col": self.offset_col,
            "date_col": self.date_col,
            "placement": self.placement,
            "bare_routes": self.bare_routes,
        }

    @property
    def power(self) -> Optional[float]:
        """The Tweedie power given to the learners, if any."""
        found = self.engine_kwargs.get("loss_kwargs", None)
        return float(found["power"]) if self.loss_name == "tweedie" and found and "power" in found else None

    def with_power(self, power: float) -> "_FitContext":
        loss_kwargs = {**(self.engine_kwargs.get("loss_kwargs", None) or {}), "power": float(power)}
        return dataclasses.replace(self, engine_kwargs={**self.engine_kwargs, "loss_kwargs": loss_kwargs})


@dataclass
class _FitResult:
    """The fitted base learners. The field names are the attributes of a fitted ``sTAM``."""

    target_col_: str
    bases_: Tuple[str, ...]
    loss_name_: str
    family_: str
    formula_: Any
    quantile_method_: str
    scale_mode_: str
    n_train_: int
    n_val_: int
    promoted_terms_: List[str] = field(default_factory=list)
    inferred_categoricals_: Tuple[str, ...] = ()
    short_circuit_: bool = False
    location_models_: Dict[str, StaticTAM] = field(default_factory=dict)
    dist_models_: Dict[str, StaticTAM] = field(default_factory=dict)
    expectile_models_: Dict[str, Dict[float, StaticTAM]] = field(default_factory=dict)
    compiled_formulas_: Dict[str, str] = field(default_factory=dict)
    compile_reports_: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    term_group_maps_: Dict[str, Dict[str, List[str]]] = field(default_factory=dict)
    scale_term_group_maps_: Dict[str, Dict[str, List[str]]] = field(default_factory=dict)
    homoscedastic_scale_: Dict[str, float] = field(default_factory=dict)
    scale_guards_: Dict[str, _ScaleSubmodelGuard] = field(default_factory=dict)
    failed_bases_: Dict[str, str] = field(default_factory=dict)
    basis_fit_times_: Dict[str, float] = field(default_factory=dict)
    degradations_: List[Dict[str, str]] = field(default_factory=list)
    mu_val: Dict[str, np.ndarray] = field(default_factory=dict)
    q19_val: Dict[str, np.ndarray] = field(default_factory=dict)
    exp_val: Dict[str, np.ndarray] = field(default_factory=dict)
    expectile_levels_: Tuple[float, ...] = ()  # the columns of ``exp_val``
    power_: Optional[float] = None
    train_frame: Optional[pd.DataFrame] = None

    def attributes(self) -> Dict[str, Any]:
        """The fields that become attributes of the estimator (those whose name ends with ``_``)."""
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self) if f.name.endswith("_")}

    def drop(self, b: str) -> None:
        for store in (
            self.location_models_, self.dist_models_, self.expectile_models_, self.scale_guards_,
            self.scale_term_group_maps_, self.mu_val, self.q19_val, self.exp_val,
        ):
            store.pop(b, None)

    def copy_basis(self, src: str, dst: str) -> None:
        """Give basis ``dst`` the fitted state of ``src`` (their formulas compile to the same model)."""
        if src not in self.location_models_:
            self.failed_bases_[dst] = self.failed_bases_.get(src, "the shared fit failed")
            return
        for store in (
            self.location_models_, self.dist_models_, self.expectile_models_, self.compiled_formulas_,
            self.term_group_maps_, self.scale_term_group_maps_, self.homoscedastic_scale_, self.scale_guards_,
            self.mu_val, self.q19_val, self.exp_val,
        ):
            if src in store:
                store[dst] = store[src]
        self.basis_fit_times_[dst] = 0.0


def fit_single_stam(
    model: StaticTAM,
    df_tr: pd.DataFrame,
    df_va: Optional[pd.DataFrame],
    criterion: str,
    engine_kwargs: Mapping[str, Any],
) -> StaticTAM:
    """Fit one ``StaticTAM`` with the smoothing criterion of the estimator."""
    if criterion in ("reml", "gcv"):
        model.auto_fit(df_tr, criterion=criterion)
    elif criterion == "fixed":
        model.fit(df_tr)
    elif criterion == "grid":
        grid_cfg = engine_kwargs.get("grid_search_config", {})
        if df_va is None or not grid_cfg:
            model.auto_fit(df_tr, criterion="gcv")
        else:
            model = model.grid_search_fit(df_tr, df_va, grid_cfg)
    else:
        raise ValueError(f"Unsupported criterion {criterion!r}.")
    return model


def _fit_model(ctx: _FitContext, key: Any, model: StaticTAM, df_tr: pd.DataFrame, df_va: Optional[pd.DataFrame]) -> StaticTAM:
    """``ctx.fit_single``, unless the smoothing weights of ``key`` are fixed (a cross-validation fold)."""
    if ctx.fixed_lambdas is not None and key in ctx.fixed_lambdas:
        return _distributional.fit_at_lambdas(model, df_tr, ctx.fixed_lambdas[key])
    return ctx.fit_single(model, df_tr, df_va)


def flat_lambdas(model: StaticTAM) -> List[float]:
    """The smoothing weights of a fitted model, effect after effect, as ``set_penalty_coordinates`` takes them."""
    return [float(v) for effect in model.effects_list_ for v in effect.penalty_coordinates()]


def collect_lambdas(result: _FitResult) -> Dict[Any, List[float]]:
    """The fitted smoothing weights of every fitted sub-model."""
    out: Dict[Any, List[float]] = {}
    for b, m in result.location_models_.items():
        out[(b, "loc")] = flat_lambdas(m)
    for b, ls in result.dist_models_.items():
        sub = getattr(ls, "_scale_submodel_", None)
        if sub is not None:
            out[(b, "scale")] = flat_lambdas(sub)
    for b, per_tau in result.expectile_models_.items():
        for tau, m in per_tau.items():
            out[(b, "exp", float(tau))] = flat_lambdas(m)
    return out


def _fit_ls_reusing_location(
    ctx: _FitContext,
    key: str,
    loc_model: StaticTAM,
    mu_formula: str,
    sigma_formula: str,
    df_tr: pd.DataFrame,
    loss_name: str,
) -> StaticTAM:
    dist_kw = dict(ctx.engine_kwargs.get("dist_kwargs", {}))
    dist_kw.setdefault("target_transform", "none")
    dist_kw.setdefault("scale_correction", "leverage")
    dist_kw["refit_rounds"] = ctx.refit_rounds
    dist_kw["tail_family"] = ctx.tail_family

    ls_loss_mu = "l2" if (loss_name == "l2" or dist_kw.get("target_transform", "none") == "log") else loss_name
    ls_m = StaticTAM(
        formula={"mu": mu_formula, "sigma": sigma_formula},
        group_col=ctx.group_col,
        date_col=ctx.date_col,
        loss={"mu": ls_loss_mu, "sigma": "gamma"},
        dist_kwargs=dist_kw,
    )
    plain_schedule = ctx.refit_rounds == 0 and dist_kw.get("solver", "decoupled") == "decoupled"
    if plain_schedule and dist_kw.get("target_transform", "none") == "none":
        working = df_tr.copy()
        working["__mu__"] = working[ctx.target_col].to_numpy(dtype=float)
        ls_m._location_submodel_ = _LocationSubmodelAdapter(loc_model, ctx.target_col)
        fixed = (ctx.fixed_lambdas or {}).get((key, "scale"))
        if fixed is not None:
            ls_m._scale_lambdas_fixed_ = fixed
        ls_m.refit_history_, ls_m.n_refits_, ls_m.converged_ = [], 0, True
        with collect_extrapolation():
            _, residual, _ = _distributional._fit_scale(ls_m, working, select="reml" if ctx.criterion == "reml" else "fixed")
            _, sigma_hat = _distributional.mu_sigma(ls_m, working)
            _distributional.fit_tail_family(ls_m, residual / sigma_hat)
            ls_m.log_likelihood_ = _distributional._log_likelihood(ls_m, working, residual)
        return ls_m

    if ctx.criterion in ("reml", "gcv"):
        ls_m.auto_fit(df_tr, criterion=ctx.criterion)
    else:
        ls_m.fit(df_tr)
    return ls_m


def identical_compiled(
    bases: Sequence[str], mu_raw: str, sig_raw: Optional[str], view: pd.DataFrame, compile_kwargs: Mapping[str, Any]
) -> bool:
    """Whether every basis compiles to the same formula (no smooth term), so one fit serves them all."""
    if len(bases) < 2:
        return False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            seen = set()
            for b in bases:
                comp_mu, _ = compile_tam_formula(mu_raw, view, b, **compile_kwargs)
                comp_sig = None
                if sig_raw is not None:
                    comp_sig, _ = compile_tam_formula(sig_raw, view, b, **compile_kwargs)
                seen.add((comp_mu, comp_sig))
        return len(seen) == 1
    except Exception:
        return False


def _effect_columns(model: Any, written: Dict[str, List[str]], positions: Mapping[str, List[int]]) -> Dict[str, List[str]]:
    """The columns of ``model.decompose_prediction`` that hold the effects of each user term.

    The model names an effect after its feature, with a prefix when several effects read it, so the names are taken from
    the fitted model at the ``positions`` of each term. Offsets keep their names.
    """
    effects = model.effects_list_
    names = [f"effect_{n}" for n, e in zip(decomposition_names(effects), effects) if not isinstance(e, OffsetEffect)]
    return {term: [names[i] for i in positions[term]] if term in positions else columns for term, columns in written.items()}


def _gamma_dispersion(model: Any, df_tr: pd.DataFrame, target: str) -> float:
    """Pearson dispersion of a gamma mean: the mean of ``((y - mu) / mu) ** 2`` over the training rows."""
    mu = model.predict(df_tr)[f"Estimated{target}"].to_numpy(float)
    relative = (df_tr[target].to_numpy(float) - mu) / np.clip(mu, 1e-9, None)
    return max(float(np.mean(relative**2)), 1e-6)


def _resolve_tokens(formula: Optional[str], values: Mapping[str, Any]) -> Optional[str]:
    """``formula`` with the grid tokens of ``values`` replaced by the values that the grid search selected."""
    for token, value in values.items():
        if formula is not None:
            pattern = rf"""=\s*(['"]?){re.escape(str(token))}\1(?=\s*[,)])"""
            formula = re.sub(pattern, lambda _: f"={value!r}", formula)
    return formula


def param_q_grid(fitted: Any, b: str, df_eval: pd.DataFrame, taus: Sequence[float]) -> np.ndarray:
    """Quantiles of entry ``b`` of a fitted estimator (or :class:`_FitResult`), in the model scale."""
    if fitted.scale_mode_ == "heteroscedastic":
        m_ls = fitted.dist_models_[b]
        if uses_gamma_law(fitted, b):
            shape, scale = gamma_parameters(m_ls, df_eval)
            return np.column_stack([stats.gamma.ppf(t, a=shape, scale=scale) for t in taus])
        return m_ls.predict_quantiles(df_eval, taus=list(taus))[[f"q{t}" for t in taus]].to_numpy(float)

    m_loc = fitted.location_models_[b]
    mu_arr = m_loc.predict(df_eval)[f"Estimated{fitted.target_col_}"].to_numpy(float)
    if fitted.loss_name_ == "gamma":
        phi = float(fitted.homoscedastic_scale_[b])
        sh = max(1.0 / phi, 1e-3)
        return np.column_stack([stats.gamma.ppf(t, a=sh, scale=np.clip(mu_arr, 1e-9, None) * phi) for t in taus])
    if fitted.scale_mode_ == "parametric":
        if fitted.loss_name_ in ("poisson", "negative_binomial", "tweedie"):
            return m_loc.predict_quantiles(df_eval, taus=list(taus))[[f"q{t}" for t in taus]].to_numpy(float)
        if fitted.loss_name_ == "binomial":
            p_b = np.clip(mu_arr, 1e-9, 1.0 - 1e-9)
            return np.column_stack([stats.bernoulli.ppf(t, p_b) for t in taus])

    sig = float(fitted.homoscedastic_scale_[b])
    return np.column_stack([mu_arr + sig * stats.norm.ppf(t) for t in taus])


#: Share of training rows at the numerical limit of the log link above which the scale head is not used.
_CLAMP_SHARE = 0.05
#: A training variance beyond this multiple of the residual variance means the scale head ran away.
_RUNAWAY_FACTOR = 1e6


#: <guard_scale_head>
def _guard_scale_head(result: _FitResult, ls_model: StaticTAM, df_tr: pd.DataFrame, b: str) -> None:
    """Bound the scale head of entry ``b`` to the range of its prediction on the training rows, or make it constant when it is unusable.

    The head is a Gamma model with a log link of the squared residuals, one of the location-scale models of Rigby and
    Stasinopoulos (2005). The rules are stated in ``THEORY.md``, "Variance guard".

    The bounds and the runaway test read the training rows that are not at the numerical limit of the log link. Both
    variances of that test are on the scale the model was fitted on.
    """
    scale_model = ls_model._scale_submodel_
    with collect_extrapolation():
        raw = _distributional._estimated(scale_model.predict(df_tr), "__sigma__")
    if raw.size == 0:
        return
    finite = np.isfinite(raw)
    with np.errstate(divide="ignore", invalid="ignore"):
        clamped = finite & at_eta_clamp(np.log(raw))
    free = raw[finite & ~clamped]
    share = float(clamped.mean())
    constant = getattr(ls_model, "_global_scale_variance_", None)
    constant = float(constant) if constant is not None and np.isfinite(constant) and constant > 0.0 else 0.0
    status = getattr(scale_model, "_irls_status_", None) or {}
    reason = None
    if share > _CLAMP_SHARE:
        reason = "clamp_share"
    elif status.get("failed") or not finite.all():
        reason = "pirls_failed"
    elif free.size == 0:
        reason = "clamp_share"
    elif constant > 0.0 and free.max() > _RUNAWAY_FACTOR * constant:
        reason = "var_ratio"
    if reason is not None and constant > 0.0:
        guard = _ScaleSubmodelGuard(scale_model, constant, constant, share, reason)
        result.degradations_.append({"basis": b, "step": "constant_scale", "reason": reason})
    elif free.size:
        guard = _ScaleSubmodelGuard(scale_model, float(free.min()), float(free.max()), share)
    else:
        return
    ls_model._scale_submodel_ = guard
    result.scale_guards_[b] = guard
    if guard.constant_fallback or guard.clamp_share > 0.0:
        _refit_tail_family(ls_model, df_tr)
#: </guard_scale_head>


def _refit_tail_family(ls_model: StaticTAM, df_tr: pd.DataFrame) -> None:
    """Select the tail family and the log-likelihood again, at the scale the guarded head predicts: a variance at the limit
    of the link would otherwise decide them."""
    with collect_extrapolation():
        mu_hat, sigma_hat = _distributional.mu_sigma(ls_model, df_tr)
        target = df_tr[ls_model.target_col_].to_numpy(dtype=float)
        residual = _distributional._to_model_scale(ls_model, target) - mu_hat
        _distributional.fit_tail_family(ls_model, residual / sigma_hat)
        ls_model.log_likelihood_ = _distributional._log_likelihood(ls_model, df_tr, residual)


def _record_categoricals(ctx: _FitContext, result: _FitResult, report: Mapping[str, Any], view: pd.DataFrame) -> None:
    """Add the bare numeric columns of ``report`` that ``auto_categorical`` made categories to ``inferred_categoricals_``."""
    if ctx.bare_routes is None:
        return
    found = [
        entry["column"] for entry in report["inferred_terms"]
        if entry["compiled"].startswith("c(") and entry["column"] in view.columns
        and pd.api.types.is_numeric_dtype(view[entry["column"]].dtype)
        and not pd.api.types.is_bool_dtype(view[entry["column"]].dtype)
    ]
    result.inferred_categoricals_ = tuple(dict.fromkeys((*result.inferred_categoricals_, *found)))


def _fit_entry(
    ctx: _FitContext,
    result: _FitResult,
    b: str,
    mu_raw: str,
    sig_raw: Optional[str],
    df_tr: pd.DataFrame,
    df_va: Optional[pd.DataFrame],
    view: pd.DataFrame,
    allow_skip: bool,
) -> None:
    """Fit every head of entry ``b`` (a basis) into ``result``."""
    report: Dict[str, Any] = {}
    comp_mu, tg_map = compile_tam_formula(mu_raw, view, b, report=report, **ctx.compile_kwargs)
    positions = report.pop("term_positions")
    result.compile_reports_[b] = report
    _record_categoricals(ctx, result, report, view)
    result.compiled_formulas_[b] = comp_mu
    target, loss_name = ctx.target_col, ctx.loss_name

    loc_m = StaticTAM(
        formula=comp_mu, group_col=ctx.group_col, date_col=ctx.date_col, loss=loss_name,
        loss_kwargs=ctx.engine_kwargs.get("loss_kwargs", None),
    )
    loc_m = _fit_model(ctx, (b, "loc"), loc_m, df_tr, df_va)
    result.term_group_maps_[b] = _effect_columns(loc_m, tg_map, positions)
    if df_va is not None:
        with collect_extrapolation():
            mu_va = loc_m.predict(df_va)[f"Estimated{target}"].to_numpy(float)
        if not np.all(np.isfinite(mu_va)):
            raise ValueError(f"Non-finite validation predictions for basis {b!r}")
        result.mu_val[b] = mu_va
    result.location_models_[b] = loc_m
    # The later heads are written with the values the grid search selected for the location.
    tokens = getattr(loc_m, "token_values_", None)
    if tokens:
        comp_mu = result.compiled_formulas_[b] = _resolve_tokens(comp_mu, tokens)

    if loss_name == "gamma":
        result.homoscedastic_scale_[b] = _gamma_dispersion(loc_m, df_tr, target)
    elif loss_name in _L2_LIKE:
        tr_pred = loc_m.predict(df_tr)[f"Estimated{target}"].to_numpy(float)
        result.homoscedastic_scale_[b] = max(float(np.std(df_tr[target].to_numpy(float) - tr_pred, ddof=1)), 1e-6)

    if ctx.distributional:
        if result.scale_mode_ == "heteroscedastic":
            if sig_raw is not None:
                sig_report: Dict[str, Any] = {}
                comp_sig, sig_map = compile_tam_formula(sig_raw, view, b, report=sig_report, **ctx.compile_kwargs)
                _record_categoricals(ctx, result, sig_report, view)
                comp_sig = _resolve_tokens(comp_sig, tokens or {})
            else:
                comp_sig, sig_map = "~ " + comp_mu.split("~", 1)[1].strip(), None
            try:
                ls_m = _fit_ls_reusing_location(ctx, b, loc_m, comp_mu, comp_sig, df_tr, loss_name)
            except Exception:
                if not allow_skip:
                    raise
            else:
                result.dist_models_[b] = ls_m
                _use_refitted_location(ctx, result, b, ls_m, df_tr, df_va)
                result.scale_term_group_maps_[b] = (
                    result.term_group_maps_[b]
                    if sig_map is None
                    else _effect_columns(ls_m._scale_submodel_, sig_map, sig_report["term_positions"])
                )
                if ctx.scale_guard:
                    _guard_scale_head(result, ls_m, df_tr, b)
        if df_va is not None and (result.scale_mode_ != "heteroscedastic" or b in result.dist_models_):
            with collect_extrapolation():
                q19 = param_q_grid(result, b, df_va, CRPS_TAUS_19)
            if np.all(np.isfinite(q19)):
                result.q19_val[b] = q19

    if result.expectile_levels_:
        per_tau: Dict[float, StaticTAM] = {}
        columns = []
        for tau in result.expectile_levels_:
            qm = StaticTAM(
                formula=comp_mu, group_col=ctx.group_col, date_col=ctx.date_col, loss="expectile",
                loss_kwargs={"tau": float(tau)},
            )
            qm = _fit_model(ctx, (b, "exp", float(tau)), qm, df_tr, df_va)
            per_tau[tau] = qm
            if df_va is not None:
                with collect_extrapolation():
                    qv = qm.predict(df_va)[f"Estimated{target}"].to_numpy(float)
                if not np.all(np.isfinite(qv)):
                    raise ValueError(f"Non-finite expectile predictions for basis {b!r}")
                columns.append(qv)
        result.expectile_models_[b] = per_tau
        if df_va is not None:
            result.exp_val[b] = np.column_stack(columns)


def _check_readable(ctx: _FitContext, mu_raw: str, sig_raw: Optional[str], view: pd.DataFrame) -> None:
    """Raise when the written formula cannot be read, so that the fallback below never replaces a mistake by a smaller model."""
    for raw in (mu_raw, sig_raw):
        if raw is None:
            continue
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            compiled, _ = compile_tam_formula(raw, view, "s", **ctx.compile_kwargs)
            target = compiled.split("~", 1)[0].strip() or "__scale__"
            StaticTAM(formula=f"{target} ~ " + compiled.split("~", 1)[1].strip())


#: <degradation_ladder>
def _fit_with_ladder(
    ctx: _FitContext,
    result: _FitResult,
    b: str,
    mu_raw: str,
    sig_raw: Optional[str],
    *args: Any,
) -> None:
    """Fit entry ``b``; when that fails, retry with a simpler formula, one step of the ladder at a time.

    The written formula is read first: one that cannot be read raises. A step that leaves terms out warns.
    """
    _check_readable(ctx, mu_raw, sig_raw, args[2])
    try:
        _fit_entry(ctx, result, b, mu_raw, sig_raw, *args)
        return
    except Exception as exc:
        first_error = exc
    reason = str(first_error)[:120]
    mu_cur, sig_cur = mu_raw, sig_raw
    for step in DEGRADATION_STEPS:
        mu_new = degrade_formula(mu_cur, step)
        sig_new = degrade_formula(sig_cur, step) if sig_cur is not None else None
        if mu_new == normalize_formula(mu_cur) and (sig_cur is None or sig_new == normalize_formula(sig_cur)):
            continue
        mu_cur, sig_cur = mu_new, sig_new
        result.drop(b)
        result.degradations_.append({"basis": b, "step": step, "reason": reason})
        try:
            _fit_entry(ctx, result, b, mu_cur, sig_cur, *args)
        except Exception as exc:
            reason = str(exc)[:120]
        else:
            if step != "halve_dimensions":
                warnings.warn(
                    f"basis {b!r} could not fit the formula and was fitted with {mu_cur!r} (step {step!r}): {reason}",
                    UserWarning, stacklevel=2,
                )
            return
    raise first_error
#: </degradation_ladder>


def _add_pooled_group_term(formula: Any, group: Optional[str]) -> Any:
    """A candidate group column that was not accepted as a panel enters the mean formula as a nominal category."""
    if not group:
        return formula
    term = f"c({group}, topo='nominal', unseen='mean')"

    def add(text: str) -> str:
        rhs = text.split("~", 1)[1]
        if re.search(rf"(?<![\w.]){re.escape(group)}(?![\w.])", rhs):
            return text
        return f"{text.rstrip()} + {term}"

    return {**formula, "mu": add(formula["mu"])} if isinstance(formula, dict) else add(formula)


def _warn_if_groups_are_truncated(df: pd.DataFrame, group_col: Optional[str]) -> None:
    """Warn when fitting drops more than 10% of the rows to balance the groups to the shortest one."""
    if not group_col or group_col not in df.columns:
        return
    counts = df[group_col].value_counts()
    if len(counts) < 2 or counts.min() == counts.max():
        return
    total = int(counts.sum())
    dropped = total - int(counts.min()) * len(counts)
    if dropped / total > 0.10:
        warnings.warn(
            f"{dropped / total:.0%} of the training rows ({dropped} of {total}) are dropped to balance the groups "
            f"of {group_col!r} to the shortest one ({int(counts.min())} rows).",
            UserWarning,
            stacklevel=5,
        )


def _estimated_power(ctx: _FitContext, mu_raw: str, df_tr: pd.DataFrame, view: pd.DataFrame) -> float:
    """The Tweedie power of the training rows, at the means of one fit of the first basis with power 1.5."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            compiled, _ = compile_tam_formula(mu_raw, view, ctx.bases[0], **ctx.compile_kwargs)
            first = StaticTAM(
                formula=compiled, group_col=ctx.group_col, date_col=ctx.date_col, loss="tweedie", loss_kwargs={"power": 1.5}
            )
            first = ctx.fit_single(first, df_tr, None)
            with collect_extrapolation():
                mu = first.predict(df_tr)[f"Estimated{ctx.target_col}"].to_numpy(float)
    except Exception as exc:
        warnings.warn(f"The Tweedie power could not be estimated ({str(exc)[:120]}); 1.5 is used.", UserWarning, stacklevel=2)
        return 1.5
    return estimate_power(df_tr[ctx.target_col].to_numpy(float), mu)


def fit_learners(ctx: _FitContext, df_tr: pd.DataFrame, df_va: Optional[pd.DataFrame] = None) -> _FitResult:
    """Fit the base learners on ``df_tr`` and predict ``df_va`` (when given) for the blending weights."""
    df_tr = df_tr.reset_index(drop=True)
    df_va = None if df_va is None else df_va.reset_index(drop=True)
    view = ctx.decode(df_tr)
    if ctx.formula is None:
        formula = synthesize_tam_formula(
            view, ctx.target_col, group_col=ctx.group_col, date_col=ctx.date_col, offset_col=ctx.offset_col,
            bare_routes=ctx.bare_routes,
        )
    else:
        formula = ctx.expand_formula(ctx.formula, view)
    formula = _add_pooled_group_term(formula, ctx.pooled_group_term)
    _warn_if_groups_are_truncated(df_tr, ctx.group_col)

    if ctx.quantile_method == "auto":
        quantile_method = "mixture" if ctx.distributional else "expectile"
    else:
        quantile_method = ctx.quantile_method
    if ctx.loss_name in (*_L2_LIKE, "gamma"):
        scale_mode = "heteroscedastic" if (ctx.distributional and len(df_tr) >= ctx.min_ls_samples) else "constant_guard"
    else:
        scale_mode = "parametric"

    levels = tuple(dict.fromkeys((*(ctx.taus if quantile_method == "expectile" else ()), *ctx.expectiles)))
    result = _FitResult(
        expectile_levels_=levels, target_col_=ctx.target_col, bases_=ctx.bases, loss_name_=ctx.loss_name,
        family_=_DEVIANCE_FAMILY.get(ctx.loss_name, ctx.loss_name), formula_=formula, quantile_method_=quantile_method,
        scale_mode_=scale_mode, n_train_=len(df_tr), n_val_=0 if df_va is None else len(df_va), train_frame=df_tr,
    )
    mu_raw = formula["mu"] if isinstance(formula, dict) else formula
    sig_raw = formula["sigma"] if isinstance(formula, dict) else None
    if ctx.promote == "continuous":
        protected = {c for c in (ctx.target_col, ctx.group_col, ctx.date_col, ctx.offset_col) if c}
        mu_raw, promoted = promote_continuous_terms(mu_raw, view, protected, ctx.date_col, ctx.bare_routes)
        if sig_raw is not None:
            sig_raw, more = promote_continuous_terms(sig_raw, view, protected, ctx.date_col, ctx.bare_routes)
            promoted = promoted + [c for c in more if c not in promoted]
        result.promoted_terms_ = promoted

    if ctx.loss_name == "tweedie":
        if ctx.power is None:
            ctx = ctx.with_power(_estimated_power(ctx, mu_raw, df_tr, view))
        result.power_ = ctx.power

    result.short_circuit_ = ctx.single_fit or ctx.identical(ctx.bases, mu_raw, sig_raw, view, ctx.compile_kwargs)
    entries = list(ctx.bases[:1] if result.short_circuit_ else ctx.bases)
    allow_skip = len(ctx.bases) > 1

    # A quantile twin that compiles to the formula of its basis (no term to place) takes the fit of that basis.
    twins = {
        b: QUANTILE_TWINS[b] for b in entries
        if QUANTILE_TWINS.get(b) in entries and ctx.identical((QUANTILE_TWINS[b], b), mu_raw, sig_raw, view, ctx.compile_kwargs)
    }

    for b in entries:
        if b in twins:
            continue
        start = time.perf_counter()
        try:
            _fit_with_ladder(ctx, result, b, mu_raw, sig_raw, df_tr, df_va, view, allow_skip)
        except Exception as exc:
            if not allow_skip:
                raise
            result.failed_bases_[b] = str(exc)
            result.drop(b)
        finally:
            result.basis_fit_times_[b] = time.perf_counter() - start

    for b, base in twins.items():
        result.copy_basis(base, b)
    if result.short_circuit_:
        for b in ctx.bases[1:]:
            result.copy_basis(entries[0], b)
    if not result.location_models_:
        raise RuntimeError(f"All bases failed to fit: {result.failed_bases_}")
    return result


def unit_weights(models: Mapping[str, Any], heads: Sequence[str] = _HEADS) -> Dict[str, Dict[str, float]]:
    """All the weight of every head on the first fitted entry."""
    first = next(iter(models))
    return {head: {first: 1.0} for head in heads}


@dataclass(frozen=True)
class _Weights:
    """The blending weights of the heads, and the aggregator that applies them (``None`` for a single learner)."""

    aggregator: Optional[oTAM]
    weights: Dict[str, Dict[str, float]]
    group_weights: Dict[str, Dict[Any, Dict[str, float]]]

    @classmethod
    def unit(cls, result: _FitResult) -> "_Weights":
        het = result.scale_mode_ == "heteroscedastic" and bool(result.dist_models_)
        heads = (*_HEADS, "expectiles") if result.expectile_levels_ else _HEADS
        return cls(None, unit_weights(result.dist_models_ if het else result.location_models_, heads), {})


def fitted_dispersion(models: Mapping[str, Any]) -> float:
    """The median dispersion that the negative binomial learners estimated; 1.0 when none of them did."""
    found = [getattr(getattr(m, "_reweighting_strategy_", None), "dispersion", None) for m in models.values()]
    values = [float(v) for v in found if v is not None and np.isfinite(v) and v > 0]
    return float(np.median(values)) if values else 1.0


def learn_weights(
    ctx: _FitContext,
    y: np.ndarray,
    mu: Dict[str, np.ndarray],
    q19: Dict[str, np.ndarray],
    exp: Dict[str, np.ndarray],
    quantile_method: str,
    groups: Optional[np.ndarray],
    dispersion: float = 1.0,
    levels: Tuple[float, ...] = (),
    power: Optional[float] = None,
) -> _Weights:
    """Convex weights of every head, learned on predictions of rows the learners did not train on.

    The columns of ``exp`` are the expectile fits at ``levels``.
    """
    if power is None:
        power = ctx.power if ctx.power is not None else 1.5

    def columns(wanted: Sequence[float]) -> Dict[str, np.ndarray]:
        picked = [levels.index(t) for t in wanted if t in levels]
        return {b: a[:, picked] for b, a in exp.items()} if len(picked) == len(wanted) and picked else {}

    agg = oTAM(
        loss_name=ctx.loss_name, power=power, dispersion=dispersion, weighting=ctx.weighting, trim_ratio=ctx.trim_ratio
    ).fit_weights(
        y, mu, q19_val_preds=q19, exp_val_preds=columns(ctx.taus), taus=ctx.taus, distributional=ctx.distributional,
        quantile_method=quantile_method, groups_val=groups,
        expectile_val_preds=columns(ctx.expectiles), expectiles=ctx.expectiles,
    )
    return _Weights(agg, agg.weights_, agg.group_weights_)


def weights_from_validation(ctx: _FitContext, result: _FitResult, df_va: pd.DataFrame) -> _Weights:
    """The weights that the validation predictions held by ``result`` give."""
    df_va = df_va.reset_index(drop=True)
    groups = df_va[ctx.group_col].to_numpy() if (ctx.group_col and ctx.group_col in df_va.columns) else None
    return learn_weights(
        ctx, df_va[ctx.target_col].to_numpy(float), result.mu_val, result.q19_val, result.exp_val,
        result.quantile_method_, groups, fitted_dispersion(result.location_models_),
        result.expectile_levels_, result.power_,
    )


def check_carried(weights: _Weights, result: _FitResult, distributional: bool) -> None:
    """Every learner that carries weight must also have been fitted in ``result`` (the refit on all the rows)."""
    needed = {b for head in weights.weights.values() for b, w in head.items() if w > 0.0}
    for per_group in weights.group_weights.values():
        for head in per_group.values():
            needed.update(b for b, w in head.items() if w > 0.0)
    missing = sorted(
        b for b in needed
        if b not in result.location_models_
        or (result.scale_mode_ == "heteroscedastic" and distributional and b not in result.dist_models_)
    )
    if missing:
        raise RuntimeError(
            f"refit_on_full: the basis fit(s) {missing} carry weight on the validation rows but failed on the "
            f"full data: {result.failed_bases_}"
        )


def out_of_fold_weights(
    ctx: _FitContext, final: _FitResult, df: pd.DataFrame, folds: Sequence[Tuple[np.ndarray, np.ndarray]]
) -> Tuple[Optional[_Weights], int, Dict[str, List[str]]]:
    """Weights learned on out-of-fold predictions at the smoothing weights of ``final``, the fit on all the rows.

    Returns ``(weights, folds_used, failures)``; ``weights`` is ``None`` when no learner predicts every row.
    """
    fold_ctx = dataclasses.replace(ctx, fixed_lambdas=collect_lambdas(final))
    if final.power_ is not None:
        fold_ctx = fold_ctx.with_power(final.power_)
    n = len(df)
    store: Dict[str, Dict[str, np.ndarray]] = {"mu": {}, "q19": {}, "exp": {}}
    failures: Dict[str, List[str]] = {}
    used = 0
    for tr_idx, va_idx in folds:
        try:
            fold = fit_learners(fold_ctx, df.iloc[tr_idx], df.iloc[va_idx])
        except Exception as exc:
            failures.setdefault("*", []).append(str(exc)[:120])
            continue
        used += 1
        for b, message in fold.failed_bases_.items():
            failures.setdefault(b, []).append(str(message)[:120])
        for kind, per_basis in (("mu", fold.mu_val), ("q19", fold.q19_val), ("exp", fold.exp_val)):
            for b, values in per_basis.items():
                full = store[kind].setdefault(b, np.full((n,) + values.shape[1:], np.nan, dtype=float))
                full[va_idx] = values

    covered = np.zeros(n, dtype=bool)
    for _, va_idx in folds:
        covered[va_idx] = True
    het = final.scale_mode_ == "heteroscedastic" and ctx.distributional
    mu = {b: a for b, a in store["mu"].items() if b in final.location_models_ and np.all(np.isfinite(a[covered]))}
    q19 = {
        b: a for b, a in store["q19"].items()
        if b in mu and (b in final.dist_models_ or not het) and np.all(np.isfinite(a[covered]))
    }
    exp = {
        b: a for b, a in store["exp"].items()
        if b in mu and b in final.expectile_models_ and np.all(np.isfinite(a[covered]))
    }
    if not mu or not covered.all():
        return None, used, failures
    groups = df[ctx.group_col].to_numpy() if (ctx.group_col and ctx.group_col in df.columns) else None
    weights = learn_weights(
        ctx, df[ctx.target_col].to_numpy(float), mu, q19, exp, final.quantile_method_, groups,
        fitted_dispersion(final.location_models_), final.expectile_levels_, final.power_,
    )
    return weights, used, failures
