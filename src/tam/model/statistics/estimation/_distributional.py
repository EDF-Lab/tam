# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""
Location-scale distributional schedule and numerics.

A 2-parameter location-scale fit is a schedule over the single P-WLS atom: fit the
location on log y, refit the scale as a Gamma GLM on the squared residuals, pick the
tail family from the residual kurtosis. The family of models is that of GAMLSS (Rigby and Stasinopoulos, 2005); the
simultaneous estimation of both heads is in ``_joint_lss``. StaticTAM stays a thin frontend and delegates
here; every function takes the model as first argument and builds sub-models with
type(model)(...) so this file never imports StaticTAM (no circular import).
"""
from __future__ import annotations

import copy
import warnings
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from . import _target_transform as _tt

_TINY: float = 1e-12
# Mean of log(chi^2_1); de-biases an L2 fit on log(r^2) back to log(sigma^2).
_LOG_CHI2_1_MEAN: float = -1.2703628454614782


# --- Standardized-residual law (Normal / Student-t) -------------------------------------------------
def select_tail_family(
    standardized_residual: np.ndarray,
    tail_family: str,
    kurtosis_threshold: float,
) -> Tuple[str, Optional[float]]:
    """Choose the standardized-residual law by excess kurtosis.

    'normal' / 'student_t' force the family; 'auto' picks Student-t only when the excess kurtosis
    exceeds kurtosis_threshold, fitting nu from it. Returns (family, nu); nu is None for the Normal.
    """
    centred = standardized_residual - standardized_residual.mean()
    variance = np.mean(centred ** 2)
    excess_kurtosis = float(np.mean(centred ** 4) / max(variance ** 2, _TINY) - 3.0)
    if tail_family == "normal":
        return "normal", None
    if tail_family == "student_t":
        return "student_t", float(np.clip(4.0 + 6.0 / max(excess_kurtosis, 1e-3), 3.0, 60.0))
    # "auto"
    if excess_kurtosis <= kurtosis_threshold:
        return "normal", None
    return "student_t", float(np.clip(4.0 + 6.0 / excess_kurtosis, 3.0, 60.0))


def standardized_ppf(tail_family: str, nu: Optional[float], tau: float) -> float:
    """Inverse CDF of the unit-variance standardized residual law at level tau."""
    if tail_family == "student_t":
        return float(stats.t.ppf(tau, nu) * np.sqrt((nu - 2.0) / nu))
    return float(stats.norm.ppf(tau))


def standardized_cdf(tail_family: str, nu: Optional[float], z: np.ndarray) -> np.ndarray:
    """CDF of the unit-variance standardized residual law at standardized value z."""
    if tail_family == "student_t":
        return stats.t.cdf(z * np.sqrt(nu / (nu - 2.0)), nu)
    return stats.norm.cdf(z)


# --- Guards / config --------------------------------------------------------------------------------
def require_distributional(model, method_name: str) -> None:
    if getattr(model, "_mode_", "plain") != "distributional":
        raise RuntimeError(
            f"{method_name}() is only available on a distributional StaticTAM "
            f"(a dict formula such as {{'mu': 'y ~ s(x)', 'sigma': '~ s(x)'}})."
        )


_SCALE_CORRECTIONS = ("none", "leverage", "edf")
# Leverage above this is clamped (a row the location interpolates would make r^2 / (1 - h) explode).
_LEVERAGE_MAX: float = 0.9
# The inverse-variance weights are normalised to unit mean, then kept within this factor of their median.
_WEIGHT_RANGE: float = 25.0
_SOLVERS = ("decoupled", "joint_efs")
# A round of the weighted refit is kept unless the log-likelihood falls by more than this share of its size.
_LIKELIHOOD_SLACK: float = 1e-8


def init_config(model, formulas, loss, group_col, date_col, default_alpha_p,
                tail_family, kurtosis_threshold, scale_shrinkage,
                location_alpha_p, scale_alpha_p,
                refit_rounds=0, refit_tol=1e-4, scale_correction="none", solver="decoupled", weight_range=_WEIGHT_RANGE) -> None:
    """Configure a location-scale distributional container from a {param: formula} dict."""
    if "mu" not in formulas:
        raise ValueError("A distributional formula dict must contain a 'mu' (location) entry.")
    if not 0.0 <= scale_shrinkage <= 1.0:
        raise ValueError(f"scale_shrinkage must lie in [0, 1]; got {scale_shrinkage!r}")
    if int(refit_rounds) != refit_rounds or refit_rounds < 0:
        raise ValueError(f"refit_rounds must be an integer >= 0; got {refit_rounds!r}")
    if not float(refit_tol) >= 0.0:
        raise ValueError(f"refit_tol must be >= 0; got {refit_tol!r}")
    if scale_correction not in _SCALE_CORRECTIONS:
        raise ValueError(f"scale_correction must be one of {_SCALE_CORRECTIONS}; got {scale_correction!r}")
    if solver not in _SOLVERS:
        raise ValueError(f"solver must be one of {_SOLVERS}; got {solver!r}")
    if not float(weight_range) > 1.0:
        raise ValueError(f"weight_range must be > 1; got {weight_range!r}")
    model._solver_, model._weight_range_ = solver, float(weight_range)
    model._refit_rounds_ = int(refit_rounds)
    model._refit_tol_ = float(refit_tol)
    model._scale_correction_ = scale_correction

    model.target_col_ = formulas["mu"].split("~", 1)[0].strip()
    model._mu_rhs_ = formulas["mu"].split("~", 1)[1].strip()
    model._sigma_rhs_ = (formulas["sigma"].split("~", 1)[1].strip() if "sigma" in formulas else model._mu_rhs_)

    losses = loss if isinstance(loss, dict) else {"mu": loss}
    model._location_loss_ = losses.get("mu", "l2")
    if int(refit_rounds) > 0 and str(model._location_loss_).lower() in ("huber", "student_t"):
        raise ValueError(
            f"refit_rounds > 0 refits the location by weighted least squares, which drops the {model._location_loss_!r} loss."
        )
    # 'gamma' -> Gamma GLM on r^2; anything else ('l2') -> L2 on log(r^2) with chi-square bias correction.
    model._scale_loss_ = "gamma" if str(losses.get("sigma", "gamma")).lower() == "gamma" else "l2"

    model.tail_family = tail_family
    model.kurtosis_threshold = float(kurtosis_threshold)
    model.scale_shrinkage = float(scale_shrinkage)
    model._location_alpha_p_ = location_alpha_p
    model._scale_alpha_p_ = scale_alpha_p if scale_alpha_p is not None else (default_alpha_p + 2.0)
    model._sub_group_col_ = group_col
    model._sub_date_col_ = date_col

    # Fitted state
    model._location_submodel_ = None
    model._scale_submodel_ = None
    model.tail_family_ = None
    model.nu_ = None
    model._global_scale_variance_ = None
    model._transform_params_ = {}
    model.refit_history_ = []
    model.n_refits_ = 0
    model.converged_ = True
    model.log_likelihood_ = -np.inf


# --- Helpers ----------------------------------------------------------------------------------------
def require_positive_target(model, y: np.ndarray) -> None:
    """Reject a training target with values <= 0 when the model works on log(y).

    Args:
        model: A distributional or mixture StaticTAM.
        y: The training target.

    Raises:
        ValueError: If ``log_target`` is on and some finite values are <= 0 (they would be clipped to a tiny constant
            before the log, i.e. turned into huge negative outliers).
    """
    if not model._log_target_:
        return
    values = np.asarray(y, dtype=float)
    finite = values[np.isfinite(values)]
    n_bad = int(np.count_nonzero(finite <= 0))
    if n_bad:
        raise ValueError(
            f"{n_bad} of {finite.size} training target values are <= 0, but the model works on log(y) "
            "(the default for a distributional or mixture StaticTAM). Pass dist_kwargs={'log_target': False} "
            "to model the target on its own scale, or shift it to positive values."
        )


_TRANSFORMS = tuple(name for name in _tt.TRANSFORMS)


def resolve_target_transform(dist_kwargs: dict, mixture: bool = False) -> Tuple[str, bool, Optional[Tuple[float, float]]]:
    """Read ``target_transform``, ``log_target`` and ``bounds`` of ``dist_kwargs``.

    Args:
        dist_kwargs: The ``dist_kwargs`` of the model.
        mixture: Whether the model is a mixture (only ``"none"`` and ``"log"`` are available there).

    Returns:
        ``(transform, log_target, bounds)``: the transform name, ``transform == "log"``, and the given bounds or None.

    Raises:
        ValueError: On an unknown transform, a contradiction with ``log_target``, invalid ``bounds``, or a mixture with
            ``"asinh"`` or ``"logit"``.
    """
    transform = dist_kwargs.get("target_transform")
    if transform is None:
        transform = "log" if bool(dist_kwargs.get("log_target", True)) else "none"
    elif transform not in _TRANSFORMS:
        raise ValueError(f"target_transform must be one of {_TRANSFORMS}; got {transform!r}")
    elif "log_target" in dist_kwargs and bool(dist_kwargs["log_target"]) != (transform == "log"):
        raise ValueError(
            f"dist_kwargs target_transform={transform!r} contradicts log_target={dist_kwargs['log_target']!r}; give one of them."
        )
    if mixture and transform not in ("none", "log"):
        raise ValueError(f"target_transform={transform!r} is not available for a mixture; use 'log' or 'none'.")
    bounds = dist_kwargs.get("bounds")
    if bounds is not None:
        if transform != "logit":
            raise ValueError("bounds applies to target_transform='logit' only.")
        low, high = float(bounds[0]), float(bounds[1])
        if not low < high:
            raise ValueError(f"bounds must be (low, high) with low < high; got {bounds!r}")
        bounds = (low, high)
    return transform, transform == "log", bounds


def fit_target_transform(model, y: np.ndarray) -> None:
    """Estimate and store the parameters of the target transform on the training target.

    ``"asinh"`` stores the median and a robust scale (normalised MAD, else the standard deviation, else 1); ``"logit"`` stores
    the bounds (given, or the observed range widened by a margin); ``"log1p"`` and ``"boxcox"`` check their domain (the Box-Cox
    exponent is estimated by maximum likelihood).

    Args:
        model: A distributional StaticTAM.
        y: The training target.

    Raises:
        ValueError: If a ``"logit"`` target has values outside the given bounds, or a ``"log1p"`` / ``"boxcox"`` target is outside its domain.
    """
    transform = model._target_transform_
    if transform == "logit":
        kwargs = {"bounds": model._transform_bounds_} if model._transform_bounds_ is not None else {}
    else:
        kwargs = {}
    # the log keeps its own check (require_positive_target) and its parameter-free form
    model._transform_params_ = {} if transform in ("none", "log") else _tt.estimate_params(transform, y, kwargs)


def _to_model_scale(model, y: np.ndarray) -> np.ndarray:
    return _tt.forward(model._target_transform_, model._transform_params_, y)


def from_model_scale(model, z: np.ndarray, quantity: str = "the back-transformed values") -> np.ndarray:
    """Back-transform model-scale values to the response scale (exact for a monotone transform, quantiles included).

    Args:
        model: A distributional StaticTAM.
        z: Values on the model scale.
        quantity: Name used in the overflow warning of the log transform.

    Returns:
        The values on the response scale.
    """
    values = np.asarray(z, dtype=float)
    transform = model._target_transform_
    if transform == "log":
        return _to_response_scale(values, quantity)
    return _tt.inverse(transform, model._transform_params_, values)


def _estimated(predicted: pd.DataFrame, internal_target: str) -> np.ndarray:
    return predicted[f"Estimated{internal_target}"].to_numpy(dtype=float, copy=True)


def _build_location_submodel(model, alpha_p: float):
    return type(model)(
        f"__mu__ ~ {model._mu_rhs_}", group_col=model._sub_group_col_, date_col=model._sub_date_col_,
        default_alpha_p=alpha_p, loss=model._location_loss_,
    )


def _build_scale_submodel(model):
    scale_loss = "gamma" if model._scale_loss_ == "gamma" else "l2"
    return type(model)(
        f"__sigma__ ~ {model._sigma_rhs_}", group_col=model._sub_group_col_, date_col=model._sub_date_col_,
        default_alpha_p=model._scale_alpha_p_, loss=scale_loss,
        _internal_log_head=scale_loss == "l2",  # the gamma loss says it by its log link
    )


def _select_location_alpha_by_cv(model, working, alpha_grid, cv_fraction) -> float:
    """Pick the location smoothing by held-out RMSE of the log target (chronological split)."""
    date_col = model._sub_date_col_
    ordered = working.sort_values(date_col) if date_col is not None else working
    split_index = int(len(ordered) * (1.0 - cv_fraction))
    split_index = min(max(split_index, 1), len(ordered) - 1)
    train_split, holdout_split = ordered.iloc[:split_index], ordered.iloc[split_index:]
    best_alpha, best_error = alpha_grid[0], np.inf
    for candidate in alpha_grid:
        sub = _build_location_submodel(model, candidate).fit(train_split)
        predicted = _estimated(sub.predict(holdout_split), "__mu__")
        error = float(np.sqrt(np.mean((holdout_split["__mu__"].to_numpy() - predicted) ** 2)))
        if error < best_error:
            best_error, best_alpha = error, candidate
    return best_alpha


# --- Schedule ---------------------------------------------------------------------------------------
def fit(model, data: pd.DataFrame, select: str = "fixed",
        cv_alpha_grid: Sequence[float] = (-6.0, -4.0, -2.0, 0.0), cv_fraction: float = 0.3):
    """Fit the location, then the scale on its squared residuals, then the tail family.

    select chooses the smoothing criterion: 'fixed' uses location_alpha_p and scale_alpha_p;
    'gcv' runs auto_fit(criterion='gcv') for the location (scale stays fixed since Gaussian GCV
    is invalid for the Gamma GLM); 'cv' picks location_alpha_p from cv_alpha_grid by held-out
    error; 'reml' runs the shared analytic Laplace-REML optimizer (efs_newton) for both the
    location sub-model and the scale sub-model.
    """
    working = data.copy()
    require_positive_target(model, working[model.target_col_].to_numpy())
    fit_target_transform(model, working[model.target_col_].to_numpy())
    working["__mu__"] = _to_model_scale(model, working[model.target_col_].to_numpy())

    if getattr(model, "_solver_", "decoupled") == "joint_efs":
        from . import _joint_lss

        return _joint_lss.fit_joint_efs(model, working, select=select)

    location_alpha = model._location_alpha_p_ if model._location_alpha_p_ is not None else model.default_alpha_p_
    if select == "reml":
        model._location_submodel_ = _build_location_submodel(model, location_alpha)
        try:
            model._location_submodel_.auto_fit(working, criterion="reml")
        except Exception as exc:
            warnings.warn(
                f"REML smoothing selection of the location sub-model failed ({exc}); fitted at the default penalty.",
                UserWarning, stacklevel=2,
            )
            model._location_submodel_.fit(working)
    elif select == "gcv":
        model._location_submodel_ = _build_location_submodel(model, location_alpha)
        try:
            model._location_submodel_.auto_fit(working)
        except Exception as exc:
            warnings.warn(
                f"GCV smoothing selection of the location sub-model failed ({exc}); fitted at the default penalty.",
                UserWarning, stacklevel=2,
            )
            model._location_submodel_.fit(working)
    elif select == "cv":
        location_alpha = _select_location_alpha_by_cv(model, working, cv_alpha_grid, cv_fraction)
        model._location_submodel_ = _build_location_submodel(model, location_alpha).fit(working)
    else:
        model._location_submodel_ = _build_location_submodel(model, location_alpha).fit(working)

    model.refit_history_, model.n_refits_, model.converged_ = [], 0, True
    mu_hat, residual, clamped = _fit_scale(model, working, select=select)
    rolled_back = False
    best = _log_likelihood(model, working, residual) if model._refit_rounds_ > 0 else -np.inf

    #: <refit_rollback>
    for round_index in range(1, model._refit_rounds_ + 1):
        # Efficient location: the weights are the inverse conditional variance of the scale model just fitted.
        kept = (copy.deepcopy(model._location_submodel_), model._scale_submodel_, model._global_scale_variance_)
        weight_function, clipped = _weight_function(model, working)
        working["__w__"] = weight_function(working)
        location = model._location_submodel_
        location._weight_col_, location._weight_function_ = "__w__", weight_function
        if select == "reml":
            try:
                location.auto_fit(working, criterion="reml")
            except Exception as exc:
                warnings.warn(
                    f"REML smoothing selection of the location sub-model failed ({exc}); fitted at its current penalty.",
                    UserWarning, stacklevel=2,
                )
                location.fit(working)
        else:
            location.fit(working)
        mu_new, residual_new, clamped = _fit_scale(model, working, select=select)
        change = float(np.linalg.norm(mu_new - mu_hat) / max(np.linalg.norm(mu_hat), _TINY))
        likelihood = _log_likelihood(model, working, residual_new)
        rolled_back = not (np.isfinite(likelihood) and likelihood >= best - _LIKELIHOOD_SLACK * abs(best))
        model.refit_history_.append({
            "round": round_index, "change": change, "log_likelihood": likelihood,
            "clipped_weights": clipped, "clamped_leverages": clamped, "rolled_back": rolled_back,
        })
        if rolled_back:
            model._location_submodel_, model._scale_submodel_, model._global_scale_variance_ = kept
            break
        mu_hat, residual, best = mu_new, residual_new, likelihood
        model.n_refits_ = round_index
        if change < model._refit_tol_:
            break
    #: </refit_rollback>
    if model._refit_rounds_ > 0:
        model.converged_ = not rolled_back and bool(model.refit_history_[-1]["change"] < model._refit_tol_)
        if rolled_back:
            warnings.warn(
                f"The weighted refit of the location was rolled back at round {len(model.refit_history_)}: the log-likelihood fell "
                f"or was not finite. The fit of {model.n_refits_} round(s) is kept.",
                UserWarning, stacklevel=3,
            )
        elif not model.converged_:
            warnings.warn(
                f"The weighted refit of the location did not converge in {model.n_refits_} round(s): the fitted location still moved by "
                f"{model.refit_history_[-1]['change']:.2e} (refit_tol={model._refit_tol_:g}). The last round is kept.",
                UserWarning, stacklevel=3,
            )

    _, sigma_hat = mu_sigma(model, working)
    fit_tail_family(model, residual / sigma_hat)
    model.log_likelihood_ = _log_likelihood(model, working, residual)
    return model


def _unshrunk_variance(model, data: pd.DataFrame) -> np.ndarray:
    """The conditional variance of the scale model, without the prediction-time shrinkage."""
    return _variance_of(model._scale_submodel_, model._scale_loss_, data)


def _variance_of(scale_model, scale_loss: str, data: pd.DataFrame) -> np.ndarray:
    scale_prediction = _estimated(scale_model.predict(data), "__sigma__")
    if scale_loss == "gamma":
        return np.clip(scale_prediction, _TINY, None)
    return np.exp(scale_prediction - _LOG_CHI2_1_MEAN)


def _inverse_variance_weights(variance: np.ndarray, weight_range: float = _WEIGHT_RANGE) -> Tuple[np.ndarray, int]:
    """``1 / variance`` normalised to unit mean (the penalty keeps its scale), then kept within ``weight_range`` of the median;
    returns them and the number of clipped weights."""
    raw = 1.0 / np.clip(variance, _TINY, None)
    weights = raw / np.mean(raw)
    median = float(np.median(weights))
    clipped = np.clip(weights, median / weight_range, median * weight_range)
    return clipped / np.mean(clipped), int(np.count_nonzero(clipped != weights))


#: <weighted_refit>
class InverseVarianceWeights:
    """The observation weights of a location sub-model as a function of the rows: ``1 / sigma^2(x)`` of a scale sub-model.

    The normalisation and the bounds are those of the training rows, so a row gets the weight it had in the fit.
    """

    def __init__(self, scale_model, scale_loss: str, mean_inverse: float, bounds: Tuple[float, float] = (0.0, np.inf),
                 mean_bounded: float = 1.0) -> None:
        self.scale_model, self.scale_loss = scale_model, scale_loss
        self.mean_inverse, self.bounds, self.mean_bounded = float(mean_inverse), bounds, float(mean_bounded)

    def __call__(self, data: pd.DataFrame) -> np.ndarray:
        variance = _variance_of(self.scale_model, self.scale_loss, data)
        relative = 1.0 / np.clip(variance, _TINY, None) / self.mean_inverse
        return np.clip(relative, *self.bounds) / self.mean_bounded


def _weight_function(model, working: pd.DataFrame) -> Tuple["InverseVarianceWeights", int]:
    """The weights of the current scale sub-model, and how many training weights hit the bounds."""
    weight_range = getattr(model, "_weight_range_", _WEIGHT_RANGE)
    raw = 1.0 / np.clip(_unshrunk_variance(model, working), _TINY, None)
    relative = raw / np.mean(raw)
    median = float(np.median(relative))
    bounds = (median / weight_range, median * weight_range)
    bounded = np.clip(relative, *bounds)
    function = InverseVarianceWeights(model._scale_submodel_, model._scale_loss_, float(np.mean(raw)), bounds, float(np.mean(bounded)))
    return function, int(np.count_nonzero(bounded != relative))
#: </weighted_refit>


def _corrected_squared_residual(model, working: pd.DataFrame, residual: np.ndarray) -> Tuple[np.ndarray, int]:
    """Squared residuals of the location fit, debiased for its leverage: ``r^2 / (1 - h)`` (``"leverage"``) or ``r^2 n / (n - edf)`` per
    group (``"edf"``); returns them and the number of leverages that hit the clamp."""
    squared = np.clip(residual ** 2, _TINY, None)
    if model._scale_correction_ == "none":
        return squared, 0
    leverage = model._location_submodel_.leverage(working)
    clamped = int(np.count_nonzero(leverage > _LEVERAGE_MAX))
    if model._scale_correction_ == "leverage":
        return squared / (1.0 - np.clip(leverage, 0.0, _LEVERAGE_MAX)), clamped
    group_col = model._sub_group_col_
    if group_col is not None and group_col in working.columns:
        keys = working[group_col].to_numpy()
    else:
        keys = np.zeros(len(working))
    factor = np.ones(len(working))
    for key in np.unique(keys):
        rows = keys == key
        n_rows = int(rows.sum())
        factor[rows] = n_rows / max(n_rows - float(leverage[rows].sum()), 0.1 * n_rows)
    return squared * factor, clamped


def fit_at_lambdas(model, data: pd.DataFrame, lambdas: Sequence[float]):
    """Fit ``model`` on ``data`` at the given smoothing weights (penalised solves, no outer smoothing search).

    The weights are those ``penalty_coordinates()`` of the effects returned for a model of the same formula, effect after
    effect. When the effects do not match them in number (a fold whose formula was simplified), the smoothing is searched
    instead (REML).
    """
    model.fit(data)  # builds the effects and the design at the formula's own weights
    coords = [effect.n_penalty_coordinates for effect in model.effects_list_]
    if sum(coords) != len(lambdas):
        model.auto_fit(data, criterion="reml")
        return model
    position = 0
    for effect, count in zip(model.effects_list_, coords):
        effect.set_penalty_coordinates([float(v) for v in lambdas[position:position + count]])
        position += count
    model.fit(data)
    return model


def _fit_scale(model, working: pd.DataFrame, select: str = "fixed"):
    """Fit the scale model on the (debiased) squared residuals of the current location; returns the fitted location, the residuals and
    the number of clamped leverages."""
    mu_hat = _estimated(model._location_submodel_.predict(working), "__mu__")
    residual = working["__mu__"].to_numpy() - mu_hat
    squared_residual, clamped = _corrected_squared_residual(model, working, residual)
    model._global_scale_variance_ = float(np.mean(squared_residual))
    if model._scale_loss_ == "gamma":
        working["__sigma__"] = squared_residual
    else:
        working["__sigma__"] = np.log(squared_residual + _TINY)
    scale_sub = _build_scale_submodel(model)
    fixed = getattr(model, "_scale_lambdas_fixed_", None)
    if fixed is not None:
        fit_at_lambdas(scale_sub, working, fixed)
    elif select == "reml":
        try:
            scale_sub.auto_fit(working, criterion="reml")
        except Exception as exc:
            warnings.warn(
                f"REML smoothing selection of the scale sub-model failed ({exc}); fitted at the default penalty.",
                UserWarning, stacklevel=2,
            )
            scale_sub.fit(working)
    else:
        scale_sub.fit(working)
    model._scale_submodel_ = scale_sub
    if clamped > 0.01 * len(working) and not getattr(model, "_leverage_warned_", False):
        model._leverage_warned_ = True
        warnings.warn(
            f"The location interpolates part of the training rows: {clamped} of {len(working)} leverages exceed {_LEVERAGE_MAX} and are "
            "clamped before the scale correction. A smoother location (larger penalty, fewer knots) gives a better scale.",
            UserWarning, stacklevel=4,
        )
    return mu_hat, residual, clamped


def _log_likelihood(model, working: pd.DataFrame, residual: np.ndarray) -> float:
    """Log-likelihood of the training rows at the fitted location and scale (Normal, or Student-t when that family is selected)."""
    _, sigma = mu_sigma(model, working)
    standardized = residual / sigma
    if model.tail_family_ == "student_t" and model.nu_ is not None:
        scale = np.sqrt((model.nu_ - 2.0) / model.nu_)
        return float(np.sum(stats.t.logpdf(standardized / scale, model.nu_) - np.log(scale) - np.log(sigma)))
    return float(np.sum(stats.norm.logpdf(standardized) - np.log(sigma)))


def fit_tail_family(model, standardized_residual: np.ndarray) -> None:
    model.tail_family_, model.nu_ = select_tail_family(
        standardized_residual, model.tail_family, model.kurtosis_threshold
    )


def _standardized_ppf(model, tau: float) -> float:
    return standardized_ppf(model.tail_family_, model.nu_, tau)


def _standardized_cdf(model, z: np.ndarray) -> np.ndarray:
    return standardized_cdf(model.tail_family_, model.nu_, z)


def mu_sigma(model, data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Return the location mu_hat (model scale) and scale sigma_hat for each row of data."""
    mu_hat = _estimated(model._location_submodel_.predict(data), "__mu__")
    scale_prediction = _estimated(model._scale_submodel_.predict(data), "__sigma__")
    if model._scale_loss_ == "gamma":
        conditional_variance = np.clip(scale_prediction, _TINY, None)
    else:
        conditional_variance = np.exp(scale_prediction - _LOG_CHI2_1_MEAN)
    if model.scale_shrinkage > 0.0 and model._global_scale_variance_ is not None:
        conditional_variance = (
            model.scale_shrinkage * model._global_scale_variance_
            + (1.0 - model.scale_shrinkage) * conditional_variance
        )
    return mu_hat, np.clip(np.sqrt(conditional_variance), _TINY, None)


def _to_response_scale(model_scale: np.ndarray, quantity: str) -> np.ndarray:
    """exp() of a model-scale value for a log target; a value beyond float64 is inf, with an explicit warning (not numpy's)."""
    with np.errstate(over="ignore"):
        response = np.exp(model_scale)
    overflowed = np.flatnonzero(np.isposinf(response) & (model_scale > 0))
    if overflowed.size:
        warnings.warn(
            f"exp overflow in {quantity}: {overflowed.size} row(s) exceed the float64 range on the response scale "
            f"and are returned as inf (first rows: {overflowed[:5].tolist()}). The location or scale prediction is "
            f"far outside the training range there.",
            UserWarning, stacklevel=3,
        )
    return response


# --- Prediction / scoring ---------------------------------------------------------------------------
def predict_median(model, data: pd.DataFrame) -> np.ndarray:
    require_distributional(model, "predict_median")
    mu_hat, _ = mu_sigma(model, data)
    return from_model_scale(model, mu_hat, "the median (predict_median)")


def predict_quantile(model, data: pd.DataFrame, tau) -> np.ndarray:
    require_distributional(model, "predict_quantile")
    mu_hat, sigma_hat = mu_sigma(model, data)
    tau_list = [tau] if np.isscalar(tau) else list(tau)
    columns = []
    for level in tau_list:
        model_scale_quantile = mu_hat + sigma_hat * _standardized_ppf(model, float(level))
        columns.append(from_model_scale(model, model_scale_quantile, f"the quantile at level {float(level)} (predict_quantile)"))
    stacked = np.stack(columns, axis=1)
    return stacked[:, 0] if np.isscalar(tau) else stacked


def predict_quantiles(model, data: pd.DataFrame, taus: Sequence[float] = (0.05, 0.5, 0.95)) -> pd.DataFrame:
    require_distributional(model, "predict_quantiles")
    levels = list(taus)
    stacked = predict_quantile(model, data, levels)
    return pd.DataFrame({f"q{level}": stacked[:, j] for j, level in enumerate(levels)}, index=data.index)


def cdf(model, data: pd.DataFrame) -> np.ndarray:
    require_distributional(model, "cdf")
    mu_hat, sigma_hat = mu_sigma(model, data)
    observed = _to_model_scale(model, data[model.target_col_].to_numpy())
    return _standardized_cdf(model, (observed - mu_hat) / sigma_hat)


def crps(model, data: pd.DataFrame, n_nodes: int = 64) -> np.ndarray:
    """CRPS per observation on the model (log) scale: closed form for Normal, else a quantile integral."""
    require_distributional(model, "crps")
    mu_hat, sigma_hat = mu_sigma(model, data)
    observed = _to_model_scale(model, data[model.target_col_].to_numpy())
    if model.tail_family_ == "normal":
        omega = (observed - mu_hat) / sigma_hat
        return sigma_hat * (
            omega * (2.0 * stats.norm.cdf(omega) - 1.0)
            + 2.0 * stats.norm.pdf(omega) - 1.0 / np.sqrt(np.pi)
        )
    nodes, weights = np.polynomial.legendre.leggauss(n_nodes)
    tau_grid = 0.5 * (nodes + 1.0)
    tau_weights = 0.5 * weights
    score = np.zeros_like(observed, dtype=float)
    for level, quad_weight in zip(tau_grid, tau_weights):
        quantile = mu_hat + sigma_hat * _standardized_ppf(model, float(level))
        residual = observed - quantile
        pinball = residual * (level - (residual < 0).astype(float))
        score += quad_weight * 2.0 * pinball
    return score


def anomaly_score(model, data: pd.DataFrame) -> pd.DataFrame:
    """Score each observation's abnormality against its conditional distribution."""
    require_distributional(model, "anomaly_score")
    mu_hat, sigma_hat = mu_sigma(model, data)
    observed = _to_model_scale(model, data[model.target_col_].to_numpy())
    z_score = (observed - mu_hat) / sigma_hat
    upper_tail = _standardized_cdf(model, z_score)
    tail_pvalue = np.clip(2.0 * np.minimum(upper_tail, 1.0 - upper_tail), _TINY, 1.0)
    median = from_model_scale(model, mu_hat, "the median (anomaly_score)")
    return pd.DataFrame({
        "predicted_median": median,
        "z_score": z_score,
        "tail_pvalue": tail_pvalue,
        "anomaly_score": -np.log(tail_pvalue),
        "side": np.where(z_score >= 0, "over", "under"),
    }, index=data.index)
