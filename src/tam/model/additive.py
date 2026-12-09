# SPDX-FileCopyrightText: 2023-2026 EDF (Electricité De France)
# SPDX-FileCopyrightText: 2023-2025 Sorbonne Université
# SPDX-FileContributor: Yann Allioux
# SPDX-FileContributor: Nathan Doumèche
# SPDX-License-Identifier: LGPL-3.0-or-later

"""
Implements the core Additive TAM (StaticTAM) model.

This module defines the primary user-facing class, `StaticTAM`.
It orchestrates the assembly of effects defined in the formula, manages
data preparation, solves the primal optimization problem, and provides
methods for hyperparameter tuning and model interpretation.
"""

from typing import Callable, Dict, List, Any, Tuple, Optional, Union, Sequence
import re
import warnings
import torch
import pandas as pd
import numpy as np 

from tam.common.utils import (
    TORCH_DEVICE, _check_features, _balance_groups, parse_formula_to_terms, 
    _ensure_dummies, _cleanup_dummies
)
from tam.common.exceptions import warn_extrapolation, EXTRAPOLATION_TOLERANCE
from ._base import BaseTAM, _index_state
from .safety import SafetyTAM
from ._data import (
    _resolve_fixed_ranges,
    _fit_normalization_params,
    _transform_data_stacked,
    _groups_in_data,
    _check_known_groups,
    _coefficients_of_groups,
    _reassemble_decomposed_predictions,
    _reassemble_predictions
)

from ._dispatcher import smart_solve, smart_evaluate_rmse, smart_decompose
from ._dispatcher_gcv import smart_solve_gcv
from ._reml import smart_solve_reml, PenaltyBasis
from ._math import _ridge_floor, _predict_from_components, _compute_weighted_covariances, decomposition_names, solve_linear_system
from tam.common.hardware import hw

from .spectrum import (
    BaseEffect, 
    OffsetEffect, LinearEffect, FourierEffect, SplineEffect,
    CategoricalEffect, ChebyshevEffect, WaveletEffect,
    NeuralEffect, RBFEffect, UniversalPhysicsEffect,
    TensorProductEffect, TreeEffect, LinearTreeEffect,
    create_effects_from_parsed_terms,
    initialize_effects,
    categorical_ranges,
    resolve_vocabulary,
    fixed_ranges,
    categorical_features,
    extrapolating_features,
    build_phi_from_effects,
    build_penalty_from_effects
)
from .statistics.estimation import LogLink, build_strategy, _distributional, _mixture
from .statistics.estimation._reweighting import _linear_predictor
from .statistics.estimation import _target_transform as _tt
from .statistics.estimation._count_families import predict_count_quantiles

_TINY: float = 1e-12
#: Reweighting passes of the working-weight GCV of a GLM loss, and the move (in log10 of lambda) under which they stop.
_GCV_REWEIGHTING_PASSES: int = 4
_GCV_REWEIGHTING_TOL: float = 0.25

class StaticTAM(BaseTAM):
    """
    Implements the formula-driven Additive TAM model.

    This class builds interpretable, physics-informed models by summing
    various functional effects (Linear, Splines, Fourier, Neural, etc.) defined
    via an R-style formula.

    The model minimizes the penalized empirical risk by solving the regularized
    normal equations in the primal space. See the theoretical documentation for
    exact mathematical proofs.

    Attributes:
        effects_list_ (List[BaseEffect]): The list of instantiated effect objects.
        coefficients_ (torch.Tensor): The fitted coefficients (batch, n_coeffs, 1).
        norm_params_ (dict): Parameters used for data normalization.
    """
    
#: <init_additive>
    def __init__(
        self,
        formula: Union[str, Dict[str, str]] = None,
        group_col: str = None,
        date_col: str = None,
        default_alpha_p: float = -9.0,
        loss: Union[str, Dict[str, str]] = "l2",
        loss_kwargs: Optional[dict] = None,
        dist_kwargs: Optional[dict] = None,
        mixture_components: Optional[int] = None,
        mixture_kwargs: Optional[dict] = None,
        _internal_effects_list: Optional[List[BaseEffect]] = None,
        _internal_features_config: Optional[dict] = None,
        target_transform: Optional[str] = None,
        transform_kwargs: Optional[dict] = None,
        _internal_log_head: bool = False
    ):
        """
        Initializes the StaticTAM model.

        Args:
            formula: R-style formula defining the model structure
                     (e.g., "Y ~ s(x) + l(t)").
            group_col: Column name used for grouping data (e.g., 'ID').
            date_col: Column name for time indexing. Defaults to None, in which
                case rows are tensorized in whatever order they were passed in.
                For formulas with temporal terms (lags, trend, or any term whose
                penalty assumes row-adjacency means chronological adjacency),
                you must pass date_col explicitly to guarantee correct results
                on data that isn't already sorted by time.
            default_alpha_p: Default log10(lambda_p) regularization strength.
            dist_kwargs: Options of the distributional and mixture modes: ``refit_rounds`` (weighted refits of the location, 0 by
                default), ``refit_tol`` (relative change of the location that stops them), ``weight_range`` (bound on the ratio of the
                inverse-variance weights to their median, 25), ``solver`` (``"decoupled"`` by default, or ``"joint_efs"``: both heads
                estimated together, Gaussian location, Gamma scale and one group), ``scale_correction`` (``"none"``, ``"leverage"`` or
                ``"edf"``: debias the squared residuals of the scale model), ``tail_family``, ``kurtosis_threshold``,
                ``scale_shrinkage``, ``location_alpha_p``, ``scale_alpha_p``, and the target scale: ``target_transform``
                (``"log"`` by default, ``"none"``, ``"asinh"`` for a skewed target with negative values, ``"logit"`` for a
                bounded one, with ``bounds=(low, high)`` or estimated) or the older ``log_target`` (True = ``"log"``).
            target_transform: Fit on ``g(y)`` and return the response scale: ``"log"``, ``"log1p"``, ``"asinh"`` (a skewed target with
                negative values), ``"logit"`` (a bounded one) or ``"boxcox"``. ``predict`` inverts the fitted value, ``predict_quantiles``
                inverts the quantiles of the model-scale residuals (exact for a monotone ``g``). Not available with a GLM loss (its link
                already is a transform), a dict formula or a mixture: those take ``dist_kwargs``.
            transform_kwargs: Parameters of the transform: ``shift`` (``log``, ``boxcox``), ``lam`` (``boxcox``, else maximum likelihood),
                ``centre`` and ``scale`` (``asinh``), ``bounds`` (``logit``), and ``mean_correction=True`` for a mean forecast
                (second-order correction ``E[y] = g^-1(z) + (g^-1)''(z) var / 2``) instead of the median-type back-transform.
            _internal_effects_list: (Internal) Used for restoring state during grid search.
            _internal_features_config: (Internal) Used for restoring state during grid search.
            _internal_log_head: (Internal) The target is already on a log scale (the log-variance model of a location-scale fit).
        """
        super().__init__()

        if target_transform is not None:
            if target_transform not in _tt.TRANSFORMS:
                raise ValueError(f"target_transform must be one of {_tt.TRANSFORMS}; got {target_transform!r}")
            if isinstance(formula, dict) or mixture_components is not None:
                raise ValueError("target_transform applies to a plain StaticTAM; a distributional or mixture model takes dist_kwargs={'target_transform': ...}.")
            _tt.check_kwargs(target_transform, dict(transform_kwargs or {}))
        self._offset_features_ = []
        if isinstance(formula, str) and "~" in formula:
            _, all_terms = parse_formula_to_terms(formula)
            self._offset_features_ = [term['feature'] for term in all_terms if term['type'] == 'offset']
            if self._offset_features_ and mixture_components is not None:
                raise ValueError("offset(...) is not available in a mixture model.")
        self._plain_transform_ = "none" if target_transform is None else target_transform
        self._plain_kwargs_ = dict(transform_kwargs or {})
        self._plain_params_ = {}
        self._plain_variance_ = 0.0
        self._plain_residual_levels_ = None
        self._plain_residual_values_ = None
        
        self.effects_list_ = []
        self.formula_ = formula 
        self._log_head_ = _internal_log_head
        self.default_alpha_p_ = default_alpha_p
        self.group_col_ = group_col or "__dummy_group__"
        self.date_col_ = date_col or "__dummy_date__"
        self.is_grid_search_template_ = False

        dk = dist_kwargs or {}
        # Extracted universally since both distributional and mixture modes use the target scale transformation.
        self._target_transform_, self._log_target_, self._transform_bounds_ = _distributional.resolve_target_transform(
            dk, mixture=mixture_components is not None
        )
        # Conformal state (set by calibrate_conformal; used by predict_intervals).
        self._safety_ = None
        self._conformal_studentized_ = False

        # Distributional mode: a dict formula makes StaticTAM a thin location-scale container;
        # the schedule and its predictions live in _distributional.py (sub-models hold the effects).
        if isinstance(formula, dict):
            if mixture_components is not None:
                raise ValueError("mixture_components is incompatible with a distributional (dict) formula.")
            self._mode_ = "distributional"
            _distributional.init_config(
                self, formula, loss, group_col, date_col, default_alpha_p,
                tail_family=dk.get("tail_family", "auto"),
                kurtosis_threshold=dk.get("kurtosis_threshold", 1.0),
                scale_shrinkage=dk.get("scale_shrinkage", 0.0),
                location_alpha_p=dk.get("location_alpha_p"),
                scale_alpha_p=dk.get("scale_alpha_p"),
                refit_rounds=dk.get("refit_rounds", 0),
                refit_tol=dk.get("refit_tol", 1e-4),
                scale_correction=dk.get("scale_correction", "none"),
                solver=dk.get("solver", "decoupled"),
                weight_range=dk.get("weight_range", _distributional._WEIGHT_RANGE),
            )
            return
        self._mode_ = "plain"

        # Mixture (mixture_components=K): EM whose M-step is the weighted atom; schedule in _mixture.py.
        mk = mixture_kwargs or {}
        self._mixture_components_ = int(mixture_components) if mixture_components is not None else None
        self._mixture_seed_ = int(mk.get("seed", 0))
        self._mixture_n_init_ = max(int(mk.get("n_init", 1)), 1)
        self._mixture_max_iter_ = int(mk.get("max_iter", 100))
        self._mixture_tol_ = float(mk.get("tol", 1e-5))
        self.component_coefficients_ = []
        self.component_scales_ = np.zeros(0)
        self.mixing_weights_ = np.zeros(0)
        self.log_likelihood_ = -np.inf

        # scalar-loss reweighting strategy. None (l2/gaussian/normal, or mixture mode) keeps the default
        # single unweighted solve; any other loss builds an IRLS strategy from loss_kwargs.
        self.loss_ = loss
        self._loss_kwargs_ = dict(loss_kwargs or {})
        self.dispersion_ = None
        if self._plain_transform_ != "none" and str(loss).lower() not in ("l2", "gaussian", "normal", "expectile", "huber", "student_t"):
            raise ValueError(f"target_transform={self._plain_transform_!r} cannot be combined with loss={loss!r}: the link of that family is already a transform.")
        if self._mixture_components_ is not None:
            self._reweighting_strategy_ = None
        else:
            self._reweighting_strategy_ = (
                None if str(loss).lower() in ("l2", "gaussian", "normal")
                else build_strategy(loss, **(loss_kwargs or {}))
            )

        if _internal_effects_list:
            self.effects_list_ = _internal_effects_list
            self.features_config_ = _internal_features_config
            self.is_grid_search_template_ = False

        elif formula:
            self.target_col_, self.parsed_terms_ = parse_formula_to_terms(formula)
            real_features = self._extract_recursive_features(self.parsed_terms_)
            if self._offset_features_:
                # An offset is read from the raw column: no effect, no coefficient, and no other term may read the same column.
                self.parsed_terms_ = [term for term in self.parsed_terms_ if term['type'] != 'offset']
                # The solvers route the feature columns to the effects by position: the offsets go last, after every column an effect reads.
                real_features = [name for name in real_features if name not in self._offset_features_] + list(self._offset_features_)
                shared = sorted(set(self._offset_features_) & set(self._extract_recursive_features(self.parsed_terms_)))
                if shared:
                    raise ValueError(f"offset({shared[0]}) reads the raw column; another term of the formula also reads '{shared[0]}'. "
                                     "Give the offset its own column.")
            self.features_config_ = { "features": real_features }
            
            self.is_grid_search_template_ = False
            
            try:
                # Attempt standard instantiation; valid string hyperparams will pass.
                self.effects_list_ = self._create_effects({})
            except Exception as e:
                # Detect grid tokens recursively (including inside te() sub-terms) even if an earlier c() raised "requires 'n_cat'".
                if self._has_grid_search_tokens(self.parsed_terms_):
                    self.is_grid_search_template_ = True
                    print("Model initialized with Grid Search tokens. Use 'grid_search_fit()'.")
                elif isinstance(e, ValueError) and "requires 'n_cat'" in str(e):
                    # Missing categorical counts are filled later in _prepare_data
                    pass
                else:
                    raise e
        else:
            raise ValueError("`formula` must be provided to initialize StaticTAM.")
#: </init_additive>

    #: <spline_extrapolation_default>
    def _spline_extrapolation_default(self) -> str:
        """Extrapolation of a non-cyclic ``s()`` term that writes none: ``'constant'`` when the head has a log link (a straight
        line there is an exponential on the response scale), else ``'linear'``."""
        link = getattr(getattr(self, "_reweighting_strategy_", None), "link", None)
        return "constant" if getattr(self, "_log_head_", False) or isinstance(link, LogLink) else "linear"
    #: </spline_extrapolation_default>

    def _create_effects(self, token_values: Dict[str, Any], data_info: Optional[Dict[str, Any]] = None) -> List[BaseEffect]:
        """The effects of the parsed formula, with the defaults of this model."""
        return create_effects_from_parsed_terms(
            self.parsed_terms_,
            token_values=token_values,
            default_alpha_p=self.default_alpha_p_,
            data_info=data_info,
            spline_extrapolate=self._spline_extrapolation_default(),
        )

    def fit(self, data_train: pd.DataFrame, **schedule_kwargs) -> "StaticTAM":
        """Fit, routing to the schedule implied by the constructor inputs.

        Distributional (dict formula) -> distributional; mixture (mixture_components) -> EM; otherwise the
        standard BaseTAM.fit (one exact solve for l2, else IRLS).
        """
        if getattr(self, "_mode_", "plain") == "distributional":
            return _distributional.fit(self, data_train, **schedule_kwargs)
        if getattr(self, "_mixture_components_", None) is not None:
            return _mixture.fit(self, data_train)
        if self._transform_active():
            working = self._transformed_frame(data_train, estimate=True)
            super().fit(working)
            self._finish_transform_fit(working)
            return self
        return super().fit(data_train)

    # --- Target transform of the plain mode (statistics.estimation._target_transform) ---
    def _transform_active(self) -> bool:
        return getattr(self, "_plain_transform_", "none") != "none"

    def _transformed_frame(self, data: pd.DataFrame, estimate: bool = False) -> pd.DataFrame:
        """A copy of ``data`` whose target is ``g(y)``; ``estimate`` fits the parameters of ``g`` on it first."""
        if not self._transform_active():
            return data
        values = data[self.target_col_].to_numpy(dtype=float)
        if estimate:
            self._plain_params_ = _tt.estimate_params(self._plain_transform_, values, self._plain_kwargs_)
        working = data.copy()
        working[self.target_col_] = _tt.forward(self._plain_transform_, self._plain_params_, values)
        return working

    def _finish_transform_fit(self, working: pd.DataFrame) -> None:
        """Store the law of the model-scale residuals (variance and quantile function) that ``predict_quantiles`` and the mean correction use."""
        fitted = BaseTAM.predict(self, working)[f"Estimated{self.target_col_}"].to_numpy(dtype=float)
        residual = working[self.target_col_].to_numpy(dtype=float) - fitted
        residual = residual[np.isfinite(residual)]
        if residual.size == 0:
            residual = np.zeros(1)
        self._plain_variance_ = float(np.var(residual))
        self._plain_residual_levels_ = np.linspace(0.0, 1.0, int(min(max(residual.size, 2), 20001)))
        self._plain_residual_values_ = np.quantile(residual, self._plain_residual_levels_)

    def _model_scale_prediction(self, data: pd.DataFrame) -> np.ndarray:
        return BaseTAM.predict(self, data)[f"Estimated{self.target_col_}"].to_numpy(dtype=float, copy=True)

    def predict(self, data: pd.DataFrame, continue_state: bool = False) -> pd.DataFrame:
        """Predict, mapping GLM losses back to the mean scale via the inverse link.

        For loss='l2' and the identity-link M-estimators (expectile / huber / student_t) the base
        prediction is returned unchanged. For GLM losses (gamma / poisson / binomial) the estimate is
        mapped from the link scale to the mean scale: mu = g^-1(eta). When `continue_state=True`,
        carries the end-of-training causal states (`_effect_states_`) of stateful temporal effects
        into the prediction pass.
        """
        if getattr(self, "_mode_", "plain") == "distributional":
            raise RuntimeError(
                "This is a distributional StaticTAM; use predict_median(), predict_quantiles(), "
                "cdf() or anomaly_score() instead of predict()."
            )
        if getattr(self, "_mixture_components_", None) is not None:
            raise RuntimeError(
                "This is a mixture StaticTAM; use predict_mean(), component_means(), "
                "responsibilities() or anomaly_score() instead of predict()."
            )
        self._active_state_in_ = getattr(self, "_effect_states_", None) if continue_state else None
        try:
            predicted = super().predict(data)
        finally:
            self._active_state_in_ = None
        strategy = getattr(self, "_reweighting_strategy_", None)
        if strategy is not None and getattr(strategy, "is_glm", False):
            estimated_column = f"Estimated{self.target_col_}"
            if estimated_column in predicted.columns:
                linear_predictor = torch.as_tensor(
                    predicted[estimated_column].to_numpy(copy=True), dtype=torch.get_default_dtype()
                )
                predicted[estimated_column] = strategy.inverse_link(linear_predictor).cpu().numpy()
        if self._transform_active():
            estimated_column = f"Estimated{self.target_col_}"
            if estimated_column in predicted.columns:
                z_hat = predicted[estimated_column].to_numpy(dtype=float, copy=True)
                if self._plain_kwargs_.get("mean_correction", False):
                    predicted[estimated_column] = _tt.inverse_mean(self._plain_transform_, self._plain_params_, z_hat, self._plain_variance_)
                else:
                    predicted[estimated_column] = _tt.inverse(self._plain_transform_, self._plain_params_, z_hat)
        return predicted

    # --- Distributional API: thin delegates to statistics.estimation._distributional ---
    def _to_model_scale(self, y: np.ndarray) -> np.ndarray:
        return _distributional._to_model_scale(self, y)

    def _from_model_scale(self, z: np.ndarray, quantity: str = "the back-transformed values") -> np.ndarray:
        return _distributional.from_model_scale(self, z, quantity)

    def _mu_sigma(self, data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        return _distributional.mu_sigma(self, data)

    def predict_median(self, data: pd.DataFrame) -> np.ndarray:
        return _distributional.predict_median(self, data)

    def predict_quantile(self, data: pd.DataFrame, tau: Union[float, Sequence[float]]) -> np.ndarray:
        return _distributional.predict_quantile(self, data, tau)

    def predict_quantiles(self, data: pd.DataFrame, taus: Sequence[float] = (0.05, 0.5, 0.95)) -> pd.DataFrame:
        """Quantiles on the response scale: of the location-scale law (distributional mode), or of the fitted law of a
        ``poisson``, ``negative_binomial`` or ``tweedie`` loss (discrete quantiles for the counts, the compound Poisson-gamma
        law for Tweedie; non-negative by construction)."""
        strategy = getattr(self, "_reweighting_strategy_", None)
        if getattr(self, "_mode_", "plain") != "distributional" and hasattr(strategy, "quantiles"):
            return predict_count_quantiles(self, data, taus)
        if self._transform_active():
            levels = list(taus)
            offsets = np.interp(levels, self._plain_residual_levels_, self._plain_residual_values_)
            z_hat = self._model_scale_prediction(data)
            quantiles = {f"q{level}": _tt.inverse(self._plain_transform_, self._plain_params_, z_hat + offset)
                         for level, offset in zip(levels, offsets)}
            return pd.DataFrame(quantiles, index=data.index)
        return _distributional.predict_quantiles(self, data, taus)

    def cdf(self, data: pd.DataFrame) -> np.ndarray:
        return _distributional.cdf(self, data)

    def crps(self, data: pd.DataFrame, n_nodes: int = 64) -> np.ndarray:
        return _distributional.crps(self, data, n_nodes)

    def anomaly_score(self, data: pd.DataFrame):
        """Distributional mode: a frame (z_score, tail_pvalue, ...). Mixture mode: the -log_density array."""
        if getattr(self, "_mode_", "plain") == "distributional":
            return _distributional.anomaly_score(self, data)
        if getattr(self, "_mixture_components_", None) is not None:
            return _mixture.anomaly_score(self, data)
        raise RuntimeError("anomaly_score() requires a distributional (dict-formula) or mixture StaticTAM.")

    # --- Mixture API: thin delegates to statistics.estimation._mixture ---
    def predict_mean(self, data: pd.DataFrame) -> np.ndarray:
        return _mixture.predict_mean(self, data)

    def component_means(self, data: pd.DataFrame) -> np.ndarray:
        return _mixture.component_means(self, data)

    def responsibilities(self, data: pd.DataFrame) -> np.ndarray:
        return _mixture.responsibilities(self, data)

    def log_density(self, data: pd.DataFrame) -> np.ndarray:
        return _mixture.log_density(self, data)

    # --- Conformal wrappers: thin delegates to SafetyTAM (static) / risk.aci (streaming). No conformal
    #     math here, this class only picks a point estimate / scale from its own predictions. ---
    def _point_prediction(self, data: pd.DataFrame) -> np.ndarray:
        """A single point-estimate array for conformal calibration, per mode."""
        if self._mode_ == "distributional":
            return self.predict_median(data)
        if self._mixture_components_ is not None:
            return self.predict_mean(data)
        return self.predict(data)[f"Estimated{self.target_col_}"].to_numpy(dtype=float, copy=True)

    def _conformal_scale(self, data: pd.DataFrame) -> np.ndarray:
        """Response-scale one-sigma half-width (Q0.841 - Q0.159)/2 used to studentize conformal scores."""
        lower = self.predict_quantile(data, 0.15865)
        upper = self.predict_quantile(data, 0.84135)
        return np.clip((upper - lower) / 2.0, _TINY, None)

    def calibrate_conformal(self, calibration_data: pd.DataFrame, alpha: float = 0.1,
                            studentized: bool = False) -> "StaticTAM":
        """Calibrate a distribution-free conformal engine on a hold-out set (delegates to SafetyTAM)."""
        y_true = calibration_data[self.target_col_].to_numpy()
        y_pred = self._point_prediction(calibration_data)
        self._conformal_studentized_ = bool(studentized and self._mode_ == "distributional")
        scale = self._conformal_scale(calibration_data) if self._conformal_studentized_ else None
        self._safety_ = SafetyTAM(alpha).calibrate(y_true, y_pred, scale=scale)
        return self

    def predict_intervals(self, data: pd.DataFrame, method: str = "static", gamma: float = 0.05,
                          y_true_online: Optional[np.ndarray] = None) -> pd.DataFrame:
        """Conformal prediction intervals around the point estimate (requires calibrate_conformal first)."""
        if self._safety_ is None:
            raise RuntimeError("Call calibrate_conformal() before predict_intervals().")
        y_pred = self._point_prediction(data)
        scale = self._conformal_scale(data) if getattr(self, "_conformal_studentized_", False) else None
        if method == "static":
            return self._safety_.predict_intervals(y_pred, y_true_online=y_true_online, scale=scale)
        if method == "aci":
            from .statistics.risk.aci import adaptive_conformal_intervals
            return adaptive_conformal_intervals(
                self._safety_.conformal_quantile, y_pred, y_true_online,
                self._safety_.alpha_target, gamma=gamma, scale=scale,
            )
        raise ValueError("method must be 'static' or 'aci'.")

    def calibrate_crc(
        self,
        calibration_data: pd.DataFrame,
        alpha: float = 0.1,
        w_under: float = 2.0,
        w_over: float = 1.0,
        bound_B: float = 1.0,
        loss_fn: Optional[Callable[..., Any]] = None,
        studentized: bool = False,
    ) -> "StaticTAM":
        """Calibrate Conformal Risk Control (CRC) on a hold-out set (delegates to SafetyTAM.calibrate_crc)."""
        y_true = calibration_data[self.target_col_].to_numpy()
        y_pred = self._point_prediction(calibration_data)
        self._conformal_studentized_ = bool(studentized and self._mode_ == "distributional")
        scale = self._conformal_scale(calibration_data) if self._conformal_studentized_ else None
        self._safety_ = SafetyTAM(alpha).calibrate_crc(
            y_true=y_true,
            y_pred=y_pred,
            alpha=alpha,
            loss_fn=loss_fn,
            bound_B=bound_B,
            w_under=w_under,
            w_over=w_over,
            scale=scale,
        )
        return self

    def predict_crc_intervals(
        self,
        data: pd.DataFrame,
        y_true_online: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        """Predict asymmetric risk-controlled intervals calibrated via `calibrate_crc()`."""
        if self._safety_ is None or getattr(self._safety_, "crc_lambda_", None) is None:
            raise RuntimeError("Call calibrate_crc() before predict_crc_intervals().")
        y_pred = self._point_prediction(data)
        scale = self._conformal_scale(data) if getattr(self, "_conformal_studentized_", False) else None
        return self._safety_.predict_crc_intervals(y_pred, y_true_online=y_true_online, scale=scale)

    def _extract_recursive_features(self, terms: List[Dict]) -> List[str]:
        """
        Recursively extracts physical feature names, preserving the order of appearance.
        Dives into Tensor Products and parses 'others' arguments.
        """
        features_ordered = []
        seen = set()

        def add_feature(f_name: str):
            if f_name not in seen:
                seen.add(f_name)
                features_ordered.append(f_name)

        for term in terms:
            if term['type'] != 'te':
                add_feature(term['feature'])
            
            if 'others' in term['params'] and isinstance(term['params']['others'], str):
                others_str = term['params']['others']
                extras = [s.strip() for s in others_str.split('|') if s.strip()]
                for extra in extras:
                    add_feature(extra)

            if 'slope' in term['params'] and isinstance(term['params']['slope'], str):
                add_feature(term['params']['slope'].strip())

            if 'by' in term['params'] and isinstance(term['params']['by'], str):
                add_feature(term['params']['by'].strip())

            if 'regime_feature' in term['params'] and isinstance(term['params']['regime_feature'], str):
                add_feature(term['params']['regime_feature'].strip())

            if term['type'] == 'c' and 'coords' in term['params'] and isinstance(term['params']['coords'], str):
                for extra in re.split(r"[:|]", term['params']['coords']):
                    if extra.strip():
                        add_feature(extra.strip())

            if term['type'] == 'te':
                for sub_term_raw in term['params'].keys():
                    if not sub_term_raw: continue
                    try:
                        _, sub_parsed = parse_formula_to_terms(f"DUMMY ~ {sub_term_raw}")
                        sub_features = self._extract_recursive_features(sub_parsed)
                        for sub_f in sub_features:
                            add_feature(sub_f)
                    except Exception:
                        pass
        
        return features_ordered
    
    def _get_data_info(self, data: pd.DataFrame, with_levels: bool = False) -> Dict[str, Any]:
        """Safely infers the number of categories (max + 1) for features.

        With ``with_levels`` the integer-coded features also get ``'__levels__'``: the number of distinct codes, which a ``c()`` term
        without ``n_cat`` takes as its level count (see ``resolve_vocabulary``).
        """
        info: Dict[str, Any] = {}
        levels: Dict[str, int] = {}
        for col in self.features_config_.get('features', []):
            if col in data.columns and pd.api.types.is_numeric_dtype(data[col]):
                col_arr = data[col].to_numpy(dtype=np.float64, copy=False) if not isinstance(data[col].dtype, pd.api.extensions.ExtensionDtype) else data[col].to_numpy(dtype=np.float64, na_value=np.nan)
                valid = col_arr[~np.isnan(col_arr)]
                info[col] = int(np.max(valid)) + 1 if len(valid) > 0 else 0
                if with_levels and len(valid):
                    head = valid[:64]
                    if bool(np.all(head == np.round(head))) and bool(np.all(valid == np.round(valid))):
                        levels[col] = int(np.unique(valid).size)
        if with_levels:
            info['__levels__'] = levels
        return info

    def _stacked_column(self, data: pd.DataFrame, column: str) -> torch.Tensor:
        """A column of ``data`` stacked like the target of the training tensors (same balancing, groups and order)."""
        _, stacked = _transform_data_stacked(
            data=self._apply_vocabulary(data), features=self.features_config_["features"], group_col=self.group_col_,
            norm_params=self.norm_params_, target_col=column, unique_groups=self.unique_groups_, date_col=self.date_col_
        )
        return stacked

    def _observation_weights(self, data: pd.DataFrame) -> np.ndarray:
        """The observation weights of the rows: the weight column when ``data`` has it, else the weight function of the fit."""
        column = getattr(self, "_weight_col_", None)
        if column is not None and column in data.columns:
            return data[column].to_numpy(dtype=float)
        return np.asarray(self._weight_function_(data), dtype=float)

    def leverage(self, data: pd.DataFrame) -> np.ndarray:
        r"""
        Leverage ``h_ii`` of every row of ``data`` in the penalized fit: ``h_ii = w_i phi_i' (Phi' W Phi + n P + ridge)^-1 phi_i`` per group,
        with the observation weights ``w`` of the fit (one when there are none). ``sum(h_ii)`` is the effective degrees of freedom, and
        under the Gaussian model ``E[r_i^2] = sigma_i^2 (1 - h_ii)``.

        Args:
            data: The rows (as for ``predict``). A weight column given by the user must be in it; the location of a weighted
                distributional fit computes its weights from the rows when the column is absent.

        Returns:
            One value per row of ``data``, in its order.
        """
        return self._leverage_parts(data, [slice(None)])[:, 0]

    def _effect_leverage(self, data: pd.DataFrame) -> Tuple[List[str], np.ndarray]:
        """The names of the effects that have coefficients, and the effective degrees of freedom of each on the rows of ``data``."""
        names, slices, start = [], [], 0
        for name, effect in zip(decomposition_names(self.effects_list_), self.effects_list_):
            size = effect.get_n_coeffs()
            if size:
                names.append(name)
                slices.append(slice(start, start + size))
            start += size
        return names, self._leverage_parts(data, slices).sum(axis=0)

    def _leverage_parts(self, data: pd.DataFrame, columns: List[slice]) -> np.ndarray:
        """Per row and per block of design columns, the part of the leverage that the block carries."""
        if self.coefficients_ is None:
            raise RuntimeError("Model must be fitted before computing the leverage.")
        data = _ensure_dummies(data, self.group_col_, self.date_col_)
        mask, balanced_data = _balance_groups(dataset=data, group_col=self.group_col_, date_col=self.date_col_, method="fill")
        x_data, _, groups_stacked = self._prepare_data(balanced_data)
        weight_column = getattr(self, "_weight_col_", None)
        if weight_column is not None and weight_column not in balanced_data.columns and getattr(self, "_weight_function_", None) is not None:
            balanced_data = balanced_data.assign(**{weight_column: self._observation_weights(balanced_data)})
        if weight_column is not None and weight_column not in balanced_data.columns:
            raise ValueError(f"This model was fitted with the observation weights in column '{weight_column}': the leverage needs that column in `data`.")
        weights = self._stacked_column(balanced_data, weight_column) if weight_column is not None else None
        penalty = self._build_penalty_matrix()
        n_samples = x_data.shape[1]
        stacked = [[] for _ in columns]
        for g in range(x_data.shape[0]):
            phi = self._build_design_matrix(x_data[g:g + 1])
            w = torch.ones(1, n_samples, 1, dtype=phi.dtype, device=phi.device) if weights is None else weights[g:g + 1].to(device=phi.device, dtype=phi.dtype).nan_to_num(0.0).clamp_min(0.0)
            root = w.sqrt()
            weighted = phi * root
            system = weighted.mT @ weighted + n_samples * penalty.to(phi.dtype) + _ridge_floor(n_samples, phi.shape[-1], phi.dtype, phi.device)
            solved = hw.safe_solve(system, phi.mT)  # (1, K, n)
            product = phi * solved.mT
            for parts, block in zip(stacked, columns):
                parts.append((w.squeeze(-1) * product[..., block].sum(dim=-1)).cpu())
        out = []
        for parts in stacked:
            frame = _reassemble_predictions(
                original_data=balanced_data, predictions_stacked=torch.cat(parts, dim=0), group_col=self.group_col_,
                unique_groups=groups_stacked, target_col=self.target_col_, date_col=self.date_col_
            )
            frame = _cleanup_dummies(frame[mask], self.group_col_, self.date_col_)
            out.append(frame[f"Estimated{self.target_col_}"].to_numpy(dtype=float))
        return np.stack(out, axis=1)

    def _offset_of(self, x_data: torch.Tensor) -> Optional[torch.Tensor]:
        """The sum of the ``offset(col)`` columns of the formula, read from the (identity-normalised) feature tensor."""
        names = getattr(self, "_offset_features_", None)
        if not names:
            return None
        features = self.features_config_['features']
        columns = [features.index(name) for name in names]
        return x_data[..., columns].sum(dim=-1, keepdim=True)

    def _apply_vocabulary(self, data: pd.DataFrame) -> pd.DataFrame:
        """Replaces the codes of the vocabulary features by their level index; a code not in the training vocabulary gets the index
        past the last level, where the categorical effect is zero. NaN stays NaN."""
        vocabulary = getattr(self, "_vocabulary_", None)
        if not vocabulary:
            return data
        mapped = data.copy()
        for name, codes in vocabulary.items():
            if name not in mapped.columns:
                continue
            values = mapped[name].to_numpy(dtype=float)
            position = np.clip(np.searchsorted(codes, values), 0, len(codes) - 1)
            known = codes[position] == values
            indices = np.where(known, position, len(codes)).astype(float)
            mapped[name] = np.where(np.isnan(values), np.nan, indices)
        return mapped
    
    def _warn_missing_levels(self, data: pd.DataFrame) -> None:
        r"""
        Training-time information: a ``c()`` term whose ``n_cat`` is given in the formula expects the levels ``0 .. n_cat - 1``
        (``1 .. n_cat`` when the codes do not fit there); the levels the training rows do not hold have no data behind them.
        Features with non-integer codes (a coordinate read by a Fourier topology) are skipped.
        """
        for effect in self.effects_list_:
            if not isinstance(effect, CategoricalEffect) or not getattr(effect, "n_cat_given", True):
                continue
            if effect.feature_name not in data.columns:
                continue
            codes = data[effect.feature_name].dropna()
            if codes.empty or not (codes == np.round(codes)).all():
                continue
            n = effect.n_categories
            start = 0 if codes.max() <= n - 1 else int(codes.min())
            missing = sorted(set(range(start, start + n)) - set(codes.astype(int).unique().tolist()))
            if not missing:
                continue
            effect_of_missing = {
                "nominal": "Their effect is regularized to 0.",
                "ordinal": "Their effect follows from their neighbours through the smoothness penalty.",
                "fourier": "They have no estimate of their own (the effect is a smooth periodic curve).",
                "graph": "They have no centroid, so no neighbour: they keep the zero effect.",
            }[effect.topology]
            warnings.warn(
                f"TAM [Info]: the categorical feature '{effect.feature_name}' is configured with {n} categories, but "
                f"{len(missing)} are missing from the training data: {missing[:12]}{'...' if len(missing) > 12 else ''}. {effect_of_missing}",
                UserWarning, stacklevel=4)

    def summary(self) -> pd.DataFrame:
        """
        Generates a structured summary of the model architecture.
        
        Returns:
            pd.DataFrame: A table describing each effect, its complexity (degrees of freedom),
                          structural parameters (e.g., knots, PDE weights), and regularization strength.
        """
        if not self.effects_list_:
            return pd.DataFrame()
            
        summary_data = []
        
        for effect in self.effects_list_:
            eff_type_raw = effect.summary_type()
            name = effect.feature_name
            complexity = effect.get_n_coeffs()
            details = effect.summary_details()

            coordinates = effect.penalty_coordinates()
            logs = [round(float(np.log10(c)), 2) if c > 0 else -np.inf for c in coordinates]
            lambda_p_log = logs[0] if len(logs) == 1 else " / ".join(f"{v:.2f}" for v in logs)

            summary_data.append({
                "Feature": name,
                "Type": eff_type_raw,
                "Complexity (D)": complexity,
                "Structure / Params": details,
                "Reg (log10)": lambda_p_log
            })

        for column in getattr(self, "_offset_features_", []):
            summary_data.append({
                "Feature": column,
                "Type": "ExposureOffset",
                "Complexity (D)": 0,
                "Structure / Params": "Fixed (coeff=1)",
                "Reg (log10)": "-"
            })
            
        return pd.DataFrame(summary_data)

    def _prepare_data(
        self, 
        data: pd.DataFrame, 
        target_col: Optional[str] = None,
        ignore_template_check: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, List]:
        """Prepares data for the additive model (normalization and stacking)."""
        
        if self.coefficients_ is None and self.is_grid_search_template_ and not ignore_template_check:
            raise RuntimeError("Model has grid tokens. Call 'grid_search_fit()' first.")
                             
        current_target_col = target_col if target_col is not None else self.target_col_

        if not self.effects_list_ and not self.is_grid_search_template_:
            data_info = self._get_data_info(data, with_levels=True)
            self.effects_list_ = self._create_effects({}, data_info)
            self._vocabulary_ = {
                name: np.unique(data[name].dropna().to_numpy(dtype=float))
                for name in resolve_vocabulary(self.effects_list_, data_info)
            }

        mapped_data = self._apply_vocabulary(data)
        if self.norm_params_ is None:
            self.norm_params_, self.unique_groups_ = _fit_normalization_params(
                data=mapped_data,  
                features=self.features_config_["features"], 
                group_col=self.group_col_,
                categorical_levels=categorical_ranges(self.effects_list_),
                fixed_ranges={**_resolve_fixed_ranges(data, fixed_ranges(self.effects_list_)),
                              **{name: (-1.0, 1.0) for name in getattr(self, "_offset_features_", [])}}
            )
            
        if target_col is not None:
            self._warn_missing_levels(data)

        x_stacked, y_stacked = _transform_data_stacked(
            data=mapped_data,
            features=self.features_config_["features"],
            group_col=self.group_col_,
            norm_params=self.norm_params_,
            target_col=current_target_col,  
            unique_groups=self.unique_groups_,
            date_col=self.date_col_
        )

        if torch.isnan(x_stacked).any():
            raise ValueError(
                "TAM [Data Error]: The input features (X) contain NaN values. "
                "Please clean or impute your dataset."
            )
            
        # Trees and RBF centres are set from the full training tensor, never from a memory probe or a chunk.
        # Only the training call reaches this with uninitialised effects; later calls leave them unchanged.
        if target_col is not None:
            feature_names = self.features_config_['features'] if self.features_config_ else None
            initialize_effects(x_stacked, self.effects_list_, feature_columns=feature_names)

        if target_col is not None and y_stacked is not None:
            if torch.isnan(y_stacked).any():
                raise ValueError(
                    f"TAM [Data Error]: The target column '{target_col}' "
                    "contains NaN values. Cannot proceed with optimization."
                )
        if target_col is not None:
            self._seen_levels_ = {
                name: set(np.unique(data[name].dropna().to_numpy()).tolist())
                for name in categorical_features(self.effects_list_) if name in data.columns
            }
        else:
            self._warn_extrapolation(data, x_stacked)

        # The groups stacked in x_stacked, in order: a frame holding only some of the fitted groups stacks only those.
        groups_stacked = _groups_in_data(data, self.group_col_, self.unique_groups_, self.norm_params_)
        return x_stacked, y_stacked, groups_stacked

    def _warn_extrapolation(self, data: pd.DataFrame, x_stacked: torch.Tensor) -> None:
        r"""
        Warns, once per model and feature, when a forecast leaves the trained range of a non-linear effect, or holds a categorical
        level that training never saw (``TAMExtrapolationWarning``). Features are normalised per group, so the range is the group's own.
        """
        warned = self.__dict__.setdefault("_extrapolation_warned_", set())
        features = self.features_config_['features'] if self.features_config_ else []
        nonlinear = extrapolating_features(self.effects_list_)
        for j, name in enumerate(features):
            if name not in nonlinear or name in warned:
                continue
            beyond = (x_stacked[..., j].abs() - 1.0).clamp(min=0)
            outside = beyond > EXTRAPOLATION_TOLERANCE
            if outside.any():
                warned.add(name)
                warn_extrapolation(name,
                    f"'{name}' leaves the range seen in training on {outside.double().mean().item():.1%} of the rows, by up to "
                    f"{beyond.max().item():.2f} half-ranges: its non-linear effect is extrapolated and can be far off. "
                    f"Set extrapolate='constant' on the term to hold it at the edge of the trained range.", stacklevel=4)
        seen = getattr(self, "_seen_levels_", None) or {}
        for name, levels in seen.items():
            key = f"{name} (levels)"
            if key in warned or name not in data.columns:
                continue
            unseen = sorted(set(np.unique(data[name].dropna().to_numpy()).tolist()) - levels)
            if unseen:
                warned.add(key)
                warn_extrapolation(key,
                    f"'{name}': level(s) {unseen[:10]} not seen in training; the categorical effect has no estimate for them "
                    f"(a code that is none of the levels has no categorical effect: the prediction falls back on the other terms).", stacklevel=4)

    def _build_design_matrix(self, x_data: torch.Tensor) -> torch.Tensor:
        """Builds the global design matrix."""
        feature_names = self.features_config_['features'] if self.features_config_ else None
        state_in = getattr(self, "_active_state_in_", None)
        if state_in is not None and getattr(self, "_state_chunk_", None) is not None:
            state_in = {i: _index_state(s, self._state_chunk_) for i, s in state_in.items()}
        return build_phi_from_effects(x_data, self.effects_list_, feature_columns=feature_names, state_in=state_in)

    def _predict_chunk_from_x(self, x_chunk: torch.Tensor, beta_chunk: torch.Tensor) -> torch.Tensor:
        """Streams Phi_j @ beta_j block-by-block without materializing the concatenated (G, T, D) design matrix."""
        if type(self)._build_design_matrix is not StaticTAM._build_design_matrix or not self.effects_list_:
            return super()._predict_chunk_from_x(x_chunk, beta_chunk)
        feature_names = self.features_config_['features'] if self.features_config_ else None
        state_in = getattr(self, "_active_state_in_", None)
        if state_in is not None and getattr(self, "_state_chunk_", None) is not None:
            state_in = {i: _index_state(s, self._state_chunk_) for i, s in state_in.items()}
        return _predict_from_components(
            x_chunk, beta_chunk, self.effects_list_, feature_columns=feature_names, state_in=state_in
        )

    def _build_penalty_matrix(self) -> torch.Tensor:
        """Builds the global penalty matrix."""
        return build_penalty_from_effects(self.effects_list_)

    def _build_loss_matrix(self) -> torch.Tensor:
        """Builds the Identity loss matrix (Standard Least Squares)."""
        return torch.eye(1, device=TORCH_DEVICE, dtype=torch.get_default_dtype())
    
#: <decompose_pred>
    def decompose_prediction(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Decomposes the prediction into additive components per feature.

        Args:
            data: DataFrame containing input features.

        Returns:
            DataFrame with original data and additional 'effect_feature' columns.
        """
        data = _ensure_dummies(data, self.group_col_, self.date_col_)

        if self.coefficients_ is None:
            raise RuntimeError("Model must be fitted first.")

        required_cols = self.features_config_['features'] + [self.group_col_, self.date_col_]
        _check_features(dataset=data, required_features=required_cols)
        _check_known_groups(data, self.group_col_, self.unique_groups_)
        
        mask, balanced_data = _balance_groups(
            dataset=data, group_col=self.group_col_, date_col=self.date_col_, method="fill"
        )

        x_predict, _, groups_stacked = self._prepare_data(balanced_data)
        
        final_decomposed_effects = smart_decompose(
            x_predict, _coefficients_of_groups(self.coefficients_, groups_stacked, self.unique_groups_), self.effects_list_
        )

        decomposed_df = _reassemble_decomposed_predictions(
            balanced_data, final_decomposed_effects, self.group_col_, groups_stacked, date_col=self.date_col_
        )

        decomposed_df = _cleanup_dummies(decomposed_df[mask], self.group_col_, self.date_col_)
        for name in getattr(self, "_offset_features_", []):
            decomposed_df[f"effect_offset_{name}"] = decomposed_df[name].to_numpy(dtype=float)
        return decomposed_df
#: </decompose_pred>
    
    # --- Grid Search (Coordinate Descent) Methods ---
    
    def _parse_grid_axes(self, grid_search_config: dict) -> Tuple[Dict[str, list], List[str]]:
        """Identifies which parameters are tokens to be optimized."""
        if not self.is_grid_search_template_:
            return {}, []
        
        tokens = {} 
        for term in self.parsed_terms_:
            for key, val in term['params'].items():
                if isinstance(val, str) and val in grid_search_config:
                    if val not in tokens:
                         tokens[val] = grid_search_config[val]

        token_names = self._extract_recursive_tokens(self.parsed_terms_, grid_search_config)
        search_axes = {tname: grid_search_config[tname] for tname in token_names}

        if token_names:
            print(f"Identified Coordinate Descent axes: {token_names}")
        return search_axes, token_names
    
    def _extract_recursive_tokens(self, terms: List[Dict], grid_config: Dict) -> List[str]:
        """Recursively extracts all token names used in the formula, diving into Tensor Products."""
        tokens = set()
        CONFIG_KEYS = {'basis', 'activation', 'act', 'topo', 'topology', 'op', 'others', 'extrapolate'}
        
        for term in terms:
            for key, val in term['params'].items():
                if isinstance(val, str) and val in grid_config:
                    tokens.add(val)
                if isinstance(key, str) and key in grid_config:
                    tokens.add(key)
            
            if term['type'] == 'te':
                for sub_term_raw in term['params'].keys():
                    if not sub_term_raw: continue
                    token_name_regex = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)')
                    dummy_token_map = {t: t for t in grid_config.keys()}
                    
                    def find_token_name(match):
                        token = match.group(1)
                        if token in dummy_token_map:
                            return token
                        return ""
                        
                    found_tokens = [t for t in token_name_regex.findall(sub_term_raw) if t in grid_config]
                    tokens.update(found_tokens)
                    
        return sorted(list(tokens))

    def _build_combo_from_tokens(self, token_values: Dict[str, Any], data_info: Optional[Dict[str, Any]] = None) -> Dict:
        """Creates a concrete configuration from tokens."""
        effects_list = self._create_effects(token_values, data_info)
        return {
            "effects_list": effects_list,
            "token_values": token_values
        }

    _NON_TOKEN_STRING_KEYS = frozenset({
        "basis", "activation", "act", "topo", "topology", "op", "others",
        "extrapolate", "pen", "penalty", "mode", "kind", "type", "cyclic",
        "method", "link", "bounds",
        # Plain string options of the effects (a word, a list or a tuple, never a grid-search token).
        "unseen", "coords", "period", "kernel", "prior", "qmc", "measure", "discretization", "readout",
        "inner", "inner_basis", "slope", "by", "regime_feature", "heat", "cool", "heat_thresholds",
        "cool_thresholds", "alphas", "alpha", "scales", "split_strategy", "inertia_type", "operator_type",
        "triads", "bicoherences", "lag_window", "lags", "knots", "locations", "placement", "knot_penalty", "backbone",
    })

    def _is_plain_string_key(self, key: str) -> bool:
        """True if ``key`` is a declared string option. Keys of te() margins read ``__sub_<feature>_<key>_<i>_<j>``."""
        if key in self._NON_TOKEN_STRING_KEYS:
            return True
        if isinstance(key, str) and key.startswith("__sub_"):
            stem = re.sub(r"_\d+_\d+$", "", key)
            return any(stem.endswith("_" + name) for name in self._NON_TOKEN_STRING_KEYS)
        return False

    def _has_grid_search_tokens(self, terms: List[Dict]) -> bool:
        """Recursively detect symbolic string grid-search tokens in top-level and nested te() terms."""
        for term in terms:
            for key, val in term["params"].items():
                if isinstance(val, str) and not self._is_plain_string_key(key):
                    return True
            if term["type"] == "te":
                for sub_term_raw in term["params"].keys():
                    if not sub_term_raw or "(" not in sub_term_raw:
                        continue
                    try:
                        _, sub_parsed = parse_formula_to_terms(f"DUMMY ~ {sub_term_raw}")
                    except Exception:
                        continue
                    if self._has_grid_search_tokens(sub_parsed):
                        return True
        return False

    #: <penalty_grid_cache>
    def _is_penalty_only_terms(self, terms: List[Dict], token_set: set) -> bool:
        """Returns True iff every grid token appears strictly as a penalty parameter ('ap' or 'lambda_p')."""
        penalty_keys = {"ap", "lambda_p"}

        def is_penalty_key(key: str) -> bool:
            if isinstance(key, str) and key.startswith("__sub_"):  # a key of a te() margin: __sub_<feature>_<key>_<i>_<j>
                stem = re.sub(r"_\d+_\d+$", "", key)
                return any(stem.endswith("_" + name) for name in penalty_keys)
            return key in penalty_keys

        for term in terms:
            for key, val in term["params"].items():
                if (isinstance(val, str) and val in token_set) and not is_penalty_key(key):
                    return False
                if isinstance(key, str) and key in token_set and not is_penalty_key(key):
                    return False
            if term["type"] == "te":
                for sub_term_raw in term["params"].keys():
                    if not sub_term_raw or "(" not in sub_term_raw:
                        continue
                    try:
                        _, sub_parsed = parse_formula_to_terms(f"DUMMY ~ {sub_term_raw}")
                    except Exception:
                        return False
                    if not self._is_penalty_only_terms(sub_parsed, token_set):
                        return False
        return True

    def _needs_training_rows(self, effect: BaseEffect) -> bool:
        """True if the penalty of ``effect``, or of a te() margin of it, may be set from the training rows."""
        if isinstance(effect, TensorProductEffect):
            return any(self._needs_training_rows(margin) for margin in effect.effects)
        if isinstance(effect, CategoricalEffect):
            return effect.topology == "graph"
        if isinstance(effect, SplineEffect):
            return effect.knot_strategy == "quantile"
        return not isinstance(effect, (LinearEffect, FourierEffect, ChebyshevEffect, WaveletEffect, OffsetEffect))

    def _build_penalty_grid_cache(
        self,
        token_names: List[str],
        search_axes: Dict[str, list],
        data_info: Dict[str, Any],
        x_train: torch.Tensor,
        y_train: torch.Tensor,
        x_val: torch.Tensor,
        y_val: torch.Tensor,
        loss_L_star_L: torch.Tensor,
    ) -> Optional[Dict[str, Any]]:
        """Precomputes design/covariance tensors once when grid search sweeps only penalty tokens."""
        if not token_names or not self._is_penalty_only_terms(self.parsed_terms_, set(token_names)):
            return None
        try:
            sample_tokens = {t: search_axes[t][0] for t in token_names}
            template_combo = self._build_combo_from_tokens(sample_tokens, data_info=data_info)
            template_effects = template_combo["effects_list"]
            feature_names = self.features_config_["features"] if self.features_config_ else None
            initialize_effects(x_train, template_effects, feature_columns=feature_names)
            total_d = sum(e.get_n_coeffs() for e in template_effects)
            if total_d > 4000:
                return None
            needs_init = any(self._needs_training_rows(e) for e in template_effects)
            strategy = getattr(self, "_reweighting_strategy_", None)
            if strategy is not None:
                from .statistics.estimation._reweighting import dense_design
                self.effects_list_ = template_effects
                design_matrix = dense_design(self, x_train)
                phi_val = build_phi_from_effects(x_val, template_effects, feature_columns=feature_names)
                return {
                    "mode": "glm",
                    "design_matrix": design_matrix,
                    "phi_val": phi_val,
                    "needs_init": needs_init,
                }
            offset_train, offset_val = self._offset_of(x_train), self._offset_of(x_val)
            y_tr_eff = y_train if offset_train is None else y_train - offset_train.to(y_train.dtype)
            y_va_eff = y_val if offset_val is None else y_val - offset_val.to(y_val.dtype)
            phi_tr = build_phi_from_effects(x_train, template_effects, feature_columns=feature_names)
            cov_x, cov_xy = _compute_weighted_covariances(phi_tr, y_tr_eff, loss_L_star_L, None)
            del phi_tr
            phi_val = build_phi_from_effects(x_val, template_effects, feature_columns=feature_names)
            return {
                "mode": "l2",
                "cov_x": cov_x,
                "cov_xy": cov_xy,
                "phi_val": phi_val,
                "y_va_eff": y_va_eff.to(device=phi_val.device, dtype=phi_val.dtype),
                "needs_init": needs_init,
            }
        except Exception:
            return None
    #: </penalty_grid_cache>

    def _evaluate_combination(
        self, combo: dict, 
        x_train: torch.Tensor, y_train: torch.Tensor,
        x_val: torch.Tensor, y_val: torch.Tensor,
        num_samples_train: int, loss_L_star_L: torch.Tensor,
        penalty_cache: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Evaluates a single hyperparameter configuration on validation data.
        
        Uses dynamic memory chunking to prevent OutOfMemory errors when 
        building the design matrix for massive models, and reuses precomputed
        design/covariance matrices when sweeping only penalty tokens.
        """
        try:
            effects_list = combo["effects_list"]
            feature_names = self.features_config_["features"] if self.features_config_ else None
            if penalty_cache is None or penalty_cache.get("needs_init", True):
                # Centres, trees, knots are set from the training tensor before the penalty is built (the thin-plate penalty needs its centres)
                initialize_effects(x_train, effects_list, feature_columns=feature_names)
            penalty_M_star_M = build_penalty_from_effects(effects_list)
            self.effects_list_ = effects_list 
            
            strategy = getattr(self, "_reweighting_strategy_", None)
            if strategy is not None:
                # A GLM loss: reweighted fit of the candidate, scored on the response scale (inverse link applied).
                self._reweighting_strategy_ = build_strategy(self.loss_, **self._loss_kwargs_)
                if penalty_cache is not None and penalty_cache.get("mode") == "glm":
                    self._solve_prepared(x_train, y_train, design_matrix=penalty_cache["design_matrix"])
                    adaptive_coeffs_batch = self.coefficients_
                    phi_val = penalty_cache["phi_val"]
                    lin_pred = torch.matmul(phi_val, adaptive_coeffs_batch.to(device=phi_val.device, dtype=phi_val.dtype))
                    offset_val = self._offset_of(x_val)
                    if offset_val is not None:
                        lin_pred = lin_pred + offset_val.to(device=lin_pred.device, dtype=lin_pred.dtype)
                    mean = self._reweighting_strategy_.inverse_link(lin_pred.cpu())
                else:
                    self._solve_prepared(x_train, y_train)
                    adaptive_coeffs_batch = self.coefficients_
                    mean = self._reweighting_strategy_.inverse_link(_linear_predictor(self, x_val, adaptive_coeffs_batch).cpu())
                rmse = torch.sqrt(torch.mean((mean - y_val.cpu().to(mean.dtype)) ** 2))
                combo["strategy"] = self._reweighting_strategy_  # with the dispersion this candidate estimated
            elif penalty_cache is not None and penalty_cache.get("mode") == "l2":
                adaptive_coeffs_batch = solve_linear_system(
                    penalty_cache["cov_x"], penalty_cache["cov_xy"], penalty_M_star_M, num_samples_train
                ).cpu()
                phi_val = penalty_cache["phi_val"]
                pred_val = torch.matmul(phi_val, adaptive_coeffs_batch.to(device=phi_val.device, dtype=phi_val.dtype))
                rmse = torch.sqrt(torch.mean((pred_val - penalty_cache["y_va_eff"]) ** 2))
            else:
                offset_train, offset_val = self._offset_of(x_train), self._offset_of(x_val)
                adaptive_coeffs_batch = smart_solve(
                    x_data=x_train,
                    y_data=y_train if offset_train is None else y_train - offset_train.to(y_train.dtype),
                    effects_list=effects_list,
                    penalty_matrix=penalty_M_star_M,
                    loss_matrix=loss_L_star_L,
                    num_samples=num_samples_train
                )

                rmse = smart_evaluate_rmse(x_val, y_val if offset_val is None else y_val - offset_val.to(y_val.dtype),
                                           adaptive_coeffs_batch, effects_list)

            return rmse, adaptive_coeffs_batch

        except Exception:
            return torch.tensor(float('inf')), None

#: <grid_search_logic>
    def grid_search_fit(
            self, 
            data_train: pd.DataFrame, 
            data_val: pd.DataFrame, 
            grid_search_config: dict
        ):
            """
            Finds optimal hyperparameters via Multi-Start Coordinate Descent.

            Args:
                data_train (pd.DataFrame): Training data.
                data_val (pd.DataFrame): Validation data for scoring.
                grid_search_config (dict): Dictionary mapping tokens to lists of values.

            Returns:
                StaticTAM: A new fitted model with optimal parameters.
            """
            print("--- Starting Grid Search (Multi-Start Coordinate Descent) ---")
            
            data_train = self._transformed_frame(data_train, estimate=True)
            data_val = self._transformed_frame(data_val)
            transformed_train = data_train
            data_train = _ensure_dummies(data_train, self.group_col_, self.date_col_)
            data_val = _ensure_dummies(data_val, self.group_col_, self.date_col_)
            
            temp_model = StaticTAM(self.formula_, self.group_col_, self.date_col_, loss=self.loss_, loss_kwargs=self._loss_kwargs_)
            temp_model.features_config_ = self.features_config_
            temp_model.target_col_ = self.target_col_
            
            required_cols_tr = self.features_config_['features'] + [self.group_col_, self.target_col_, self.date_col_]
            _check_features(dataset=data_train, required_features=required_cols_tr)
            _, balanced_data_train = _balance_groups(dataset=data_train, group_col=self.group_col_, date_col=self.date_col_, method="drop")
            
            required_cols_val = self.features_config_['features'] + [self.group_col_, self.target_col_, self.date_col_]
            _check_features(dataset=data_val, required_features=required_cols_val)
            _, balanced_data_val = _balance_groups(dataset=data_val, group_col=self.group_col_, date_col=self.date_col_, method="drop")
            
            search_axes, token_names = self._parse_grid_axes(grid_search_config)
            data_info = self._get_data_info(balanced_data_train, with_levels=True)
            if not temp_model.effects_list_:
                dummy_tokens = {t: vals[0] for t, vals in search_axes.items()}
                temp_model.effects_list_ = self._build_combo_from_tokens(dummy_tokens, data_info=data_info)["effects_list"]

            x_train, y_train, unique_groups = temp_model._prepare_data(balanced_data_train, self.target_col_, ignore_template_check=True)
            x_val, y_val, _ = temp_model._prepare_data(balanced_data_val, self.target_col_, ignore_template_check=True)
            
            num_samples_train = x_train.shape[1]
            loss_L_star_L = torch.eye(1, device=TORCH_DEVICE, dtype=torch.get_default_dtype()) 

            if not token_names:
                print("No grid tokens found. Fitting single configuration.")
                combo = self._build_combo_from_tokens({}, data_info=data_info)
                rmse, coeffs = self._evaluate_combination(
                    combo, x_train, y_train, x_val, y_val, num_samples_train, loss_L_star_L
                )
                optimal_params_combo, optimal_coeffs, min_global_rmse = combo, coeffs, rmse
            else:
                penalty_cache = self._build_penalty_grid_cache(
                    token_names, search_axes, data_info, x_train, y_train, x_val, y_val, loss_L_star_L
                )
                eval_cache: Dict[tuple, Tuple[torch.Tensor, Optional[torch.Tensor], dict]] = {}

                def _eval_cached(tokens_map: Dict[str, Any]):
                    key = tuple((k, tokens_map[k]) for k in token_names)
                    if key in eval_cache:
                        return eval_cache[key]
                    combo_local = self._build_combo_from_tokens(tokens_map, data_info=data_info)
                    rmse_local, coeffs_local = self._evaluate_combination(
                        combo_local, x_train, y_train, x_val, y_val, num_samples_train, loss_L_star_L,
                        penalty_cache=penalty_cache,
                    )
                    eval_cache[key] = (rmse_local, coeffs_local, combo_local)
                    return rmse_local, coeffs_local, combo_local

                start_points = [
                    {"name": "Conservative", "tokens": {t: max(vals) if ('ap' in t or 'lambda_p' in t) else min(vals) for t, vals in search_axes.items()}},
                    {"name": "Median", "tokens": {t: vals[len(vals)//2] for t, vals in search_axes.items()}},
                    {"name": "Aggressive", "tokens": {t: min(vals) if ('ap' in t or 'lambda_p' in t) else max(vals) for t, vals in search_axes.items()}}
                ]

                global_best_rmse = float('inf')
                global_best_combo = None
                global_best_coeffs = None

                for strategy in start_points:
                    print(f"\n=== Strategy: {strategy['name']} Start ===")
                    current_best_tokens = strategy["tokens"].copy()
                    
                    complete_token_map = {}
                    for tname, tvals in search_axes.items():
                        if tname in current_best_tokens:
                            complete_token_map[tname] = current_best_tokens[tname]
                        else:
                            complete_token_map[tname] = tvals[0]
                    
                    current_best_tokens = complete_token_map.copy()

                    current_rmse, current_coeffs, current_optimal_combo = _eval_cached(current_best_tokens)

                    if current_rmse >= float('inf'):
                        continue

                    cycle = 0
                    while True:
                        cycle += 1
                        has_improved_in_cycle = False
                        
                        for token_name in token_names:
                            best_val_for_axis = current_best_tokens[token_name]
                            original_val = best_val_for_axis
                            possible_values = search_axes[token_name]
                            
                            for value in possible_values:
                                if value == original_val: continue 
                                tokens_to_test = current_best_tokens.copy()
                                tokens_to_test[token_name] = value
                                
                                rmse, coeffs, combo = _eval_cached(tokens_to_test)

                                if rmse < current_rmse:
                                    current_rmse = rmse
                                    current_optimal_combo = combo
                                    current_coeffs = coeffs
                                    best_val_for_axis = value
                                    has_improved_in_cycle = True
                            
                            current_best_tokens[token_name] = best_val_for_axis
                        
                        print(f"  Cycle {cycle} | Current RMSE: {current_rmse:.4f}")
                        if not has_improved_in_cycle or cycle >= 5: break
                    
                    if current_rmse < global_best_rmse:
                        print(f"  >>> New Global Best found by {strategy['name']}! ({current_rmse:.4f})")
                        global_best_rmse = current_rmse
                        global_best_combo = current_optimal_combo
                        global_best_coeffs = current_coeffs

                optimal_params_combo = global_best_combo
                optimal_coeffs = global_best_coeffs
                min_global_rmse = global_best_rmse

                if optimal_params_combo is not None and penalty_cache is not None and not penalty_cache.get("needs_init", True):
                    initialize_effects(
                        x_train,
                        optimal_params_combo["effects_list"],
                        feature_columns=self.features_config_["features"] if self.features_config_ else None,
                    )

            print("-" * 30)
            print(f"Grid search complete. Optimal Validation RMSE found: {min_global_rmse:.2f}")
            
            if optimal_params_combo is None:
                raise RuntimeError("Grid search failed to find any valid configuration.")

            print(f"Best tokens: {optimal_params_combo.get('token_values', 'N/A')}")

            model = self.__class__(
                formula=self.formula_, 
                group_col=self.group_col_,
                date_col=self.date_col_,
                loss=self.loss_,
                loss_kwargs=self._loss_kwargs_,
                target_transform=self._plain_transform_ if self._transform_active() else None,
                transform_kwargs=self._plain_kwargs_,
                _internal_effects_list=optimal_params_combo['effects_list'],
                _internal_features_config=self.features_config_ 
            )
            
            model.coefficients_ = optimal_coeffs
            model.validation_rmse_ = float(min_global_rmse)
            model.token_values_ = dict(optimal_params_combo.get('token_values') or {})
            if optimal_params_combo.get("strategy") is not None:
                model._reweighting_strategy_ = optimal_params_combo["strategy"]
            model.dispersion_ = getattr(model._reweighting_strategy_, "dispersion", None)
            model.target_col_ = self.target_col_ 
            model.norm_params_ = temp_model.norm_params_
            model._vocabulary_ = getattr(temp_model, "_vocabulary_", {})
            model.unique_groups_ = unique_groups
            model._effect_states_ = model._collect_effect_states(x_train)
            model._offset_features_ = list(getattr(self, "_offset_features_", []))
            if self._transform_active():
                model._plain_params_ = self._plain_params_
                model._finish_transform_fit(transformed_train)

            return model
#: </grid_search_logic>
    
#: <auto_fit_reweighted>
    def _auto_fit_reweighted(self, x_train, y_train, loss_L, alpha_p_bounds, number_of_steps, alpha_p_list, gamma, verbose, criterion="gcv"):
        """Working-weight GCV of a GLM loss: fit, score the working system, repeat until the smoothing parameters settle.

        One pass fits the reweighted model at the current smoothing parameters, takes its working response z and Fisher
        weights w, and lets the GCV search choose the parameters of the weighted system (sqrt(w) Phi, sqrt(w) z). The final
        fit is the reweighted fit at the selected parameters, so ``coefficients_`` and ``dispersion_`` are those of ``fit()``.
        """
        from .statistics.estimation._reweighting import dense_design

        strategy = self._reweighting_strategy_
        design_matrix = dense_design(self, x_train)
        reml_basis = PenaltyBasis(self.effects_list_) if criterion == "reml" else None
        previous = np.array([c for e in self.effects_list_ for c in e.penalty_coordinates()], dtype=np.float64)
        best_lambda_ps, gcv_score = previous, float("nan")
        estimate = getattr(strategy, "estimate_dispersion", None)
        y_fit = y_train.to(torch.get_default_dtype()) if estimate is not None else None
        self._reml_pass_info_ = []
        for pass_idx in range(_GCV_REWEIGHTING_PASSES):
            self._solve_prepared(
                x_train,
                y_train,
                design_matrix=design_matrix,
                initial_theta=None if pass_idx == 0 else self.coefficients_,
                max_dispersion_refits=0,
            )
            eta = _linear_predictor(self, x_train, self.coefficients_, design_matrix)
            if estimate is not None:
                estimate(y_fit, strategy.inverse_link(eta))
                self.dispersion_ = getattr(strategy, "dispersion", None)
            working_response, weights = strategy.working_response_and_weights(
                y_train.to(device=eta.device, dtype=torch.get_default_dtype()), eta
            )
            mean_weight = float(weights.mean())
            weights = weights / weights.mean().clamp_min(_TINY)
            offset = self._offset_of(x_train)
            if offset is not None:
                working_response = working_response - offset.to(device=working_response.device, dtype=working_response.dtype)
            if criterion == "reml":
                # Poisson, binomial and negative binomial have a known scale 1: after the unit-mean normalisation of the weights it is 1 / mean(w)
                known = 1.0 / max(mean_weight, 1e-300) if getattr(strategy, "name", "") in ("poisson", "binomial", "negative_binomial") else None
                pass_info: dict = {}
                _, best_lambda_ps, gcv_score = smart_solve_reml(
                    x_data=x_train,
                    y_data=working_response,
                    effects_list=self.effects_list_,
                    loss_matrix=loss_L,
                    alpha_p_bounds=alpha_p_bounds,
                    alpha_p_list=alpha_p_list,
                    sample_weights=weights,
                    known_scale=known,
                    verbose=verbose,
                    init_rho=None if pass_idx == 0 else np.log(np.maximum(previous, 1e-300)),
                    design_matrix=design_matrix,
                    basis=reml_basis,
                    stop_info=pass_info,
                )
                self._reml_pass_info_.append(pass_info)
                moved = float(np.max(np.abs(np.log10(best_lambda_ps) - np.log10(previous))))
                previous = np.asarray(best_lambda_ps, dtype=np.float64)
                if moved < _GCV_REWEIGHTING_TOL:
                    break
                continue
            _, best_lambda_ps, gcv_score = smart_solve_gcv(
                x_data=x_train,
                y_data=working_response,
                effects_list=self.effects_list_,
                loss_matrix=loss_L,
                alpha_p_bounds=alpha_p_bounds,
                number_of_steps=number_of_steps,
                alpha_p_list=alpha_p_list,
                gamma=gamma,
                verbose=verbose,
                sample_weights=weights,
            )
            moved = float(np.max(np.abs(np.log10(best_lambda_ps) - np.log10(previous))))
            previous = np.asarray(best_lambda_ps, dtype=np.float64)
            if moved < _GCV_REWEIGHTING_TOL:
                break
        final_warm = self.coefficients_ if (criterion == "reml" and alpha_p_list is None) else None
        self._solve_prepared(x_train, y_train, design_matrix=design_matrix, initial_theta=final_warm)
        return best_lambda_ps, gcv_score
#: </auto_fit_reweighted>

#: <auto_fit>
    def auto_fit(
        self, 
        data_train: pd.DataFrame, 
        alpha_p_bounds: Tuple[float, float] = (-30.0, 6.0),
        number_of_steps: int = 10,
        alpha_p_list: Optional[List[float]] = None,
        gamma: float = 1.4,
        verbose: bool = False,
        criterion: str = "gcv",
    ) -> 'StaticTAM':
        """
        Automatically trains the model by finding the optimal regularization per effect.
        
        Uses Generalized Cross Validation (GCV) with Multiple Smoothing Parameter (MSP)
        estimation to balance model fit (bias) and complexity (variance) without 
        requiring a validation set. 
        
        It utilizes a Coordinate Descent algorithm starting from the formula's initial values.
        
        Args:
            data_train: Training DataFrame.
            alpha_p_bounds: Search range constraints for local steps (e.g., -30.0 to 6.0).
            number_of_steps: Number of subdivisions within alpha_p_bounds to define the step size.
            alpha_p_list: Explicit list of log10(lambda_p) coordinates to test. If provided,
                        alpha_p_bounds and number_of_steps are ignored.
            gamma: Inflation factor for the effective degrees of freedom. Values > 1.0 
                   (typically 1.4 to 1.5) force smoother models, preventing GCV 
                   from overfitting when data has autocorrelated errors.
            verbose: print verbose details if True
            criterion: ``"gcv"`` (default) or ``"reml"``. ``"reml"`` maximises the Laplace restricted marginal likelihood on log(lambda) by a few fixed-point steps and a safeguarded
                Newton search with the analytic gradient and Hessian: less prone than GCV to undersmooth on autocorrelated or clustered data. ``gamma`` is not used.
                The fitted model keeps ``smoothing_criterion_`` and, with ``"reml"``, ``reml_score_``, ``reml_stop_reason_`` (``newton_ok``, ``newton_bounds`` or ``newton_step_limit``, of the last pass) and ``reml_iterations_`` (per pass).

        Returns:
            self: The trained model instance with optimal lambda_ps applied.
        """
        if criterion not in ("gcv", "reml"):
            raise ValueError(f"criterion must be 'gcv' or 'reml'; got {criterion!r}")
        if getattr(self, "_mode_", "plain") == "distributional":
            return _distributional.fit(self, data_train, select=criterion)
        print(f"--- Auto-Fitting with MSP-{criterion.upper()} (Multiple Smoothing Parameters) ---")
        self.smoothing_criterion_, self.reml_score_ = criterion, None
        self.reml_stop_reason_, self.reml_iterations_ = None, None

        data_train = self._transformed_frame(data_train, estimate=True)
        transformed_train = data_train
        data_train = _ensure_dummies(data_train, self.group_col_, self.date_col_)
        
        _, balanced_data = _balance_groups(
            dataset=data_train, group_col=self.group_col_, date_col=self.date_col_, method="drop"
        )
        x_train, y_train, self.unique_groups_ = self._prepare_data(
            balanced_data, target_col=self.target_col_
        )
        
        loss_L = self._build_loss_matrix()
        
        if getattr(self, "_reweighting_strategy_", None) is not None:
            best_lambda_ps, gcv_score = self._auto_fit_reweighted(
                x_train, y_train, loss_L, alpha_p_bounds, number_of_steps, alpha_p_list, gamma, verbose, criterion
            )
        elif criterion == "reml":
            offset = self._offset_of(x_train)
            weight_column = getattr(self, "_weight_col_", None)
            sample_weights = None if weight_column is None else self._stacked_column(balanced_data, weight_column)
            stop_info: dict = {}
            self.coefficients_, best_lambda_ps, gcv_score = smart_solve_reml(
                x_data=x_train,
                y_data=y_train if offset is None else y_train - offset.to(y_train.dtype),
                effects_list=self.effects_list_,
                loss_matrix=loss_L,
                alpha_p_bounds=alpha_p_bounds,
                alpha_p_list=alpha_p_list,
                verbose=verbose,
                stop_info=stop_info,
                sample_weights=sample_weights,
            )
            self._reml_pass_info_ = [stop_info]
        else:
            offset = self._offset_of(x_train)
            weight_column = getattr(self, "_weight_col_", None)
            self.coefficients_, best_lambda_ps, gcv_score = smart_solve_gcv(
                sample_weights=None if weight_column is None else self._stacked_column(balanced_data, weight_column),
                x_data=x_train,
                y_data=y_train if offset is None else y_train - offset.to(y_train.dtype),
                effects_list=self.effects_list_,
                loss_matrix=loss_L,
                alpha_p_bounds=alpha_p_bounds,
                number_of_steps=number_of_steps,
                alpha_p_list=alpha_p_list,
                gamma=gamma,
                verbose=verbose
            )
        
        if criterion == "reml":
            self.reml_score_ = float(gcv_score)
            passes = getattr(self, "_reml_pass_info_", None) or []
            if passes:
                self.reml_stop_reason_ = passes[-1].get("reason")
                self.reml_iterations_ = [int(p.get("n_iter", 0)) for p in passes]
            print(f"\nFinal REML criterion: {gcv_score:.4f}")
        else:
            print(f"\nFinal GCV Score: {gcv_score:.4f}")
        print("Optimal lambda_ps found per effect (per margin for a tensor product):")
        position = 0
        for effect in self.effects_list_:
            count = effect.n_penalty_coordinates
            values = best_lambda_ps[position:position + count]
            position += count
            effect.set_penalty_coordinates([float(v) for v in values])
            if isinstance(effect, TensorProductEffect):
                for label, value in zip(effect.coordinate_labels(), values):
                    print(f" - te({', '.join(m.feature_name for m in effect.effects)})[{label}]: {value:.2e} (log10 = {np.log10(value):.2f})")
            else:
                for part, value in enumerate(values):
                    label = effect.feature_name if len(values) == 1 else f"{effect.feature_name}#{part + 1}"
                    print(f" - {label}: {value:.2e} (log10 = {np.log10(value):.2f})")

        self._effect_states_ = self._collect_effect_states(x_train)
        if self._transform_active():
            self._finish_transform_fit(transformed_train)
        return self
#: </auto_fit>
    
    @staticmethod
    def show_syntax():
        """
        Displays a quick reference guide for formula syntax in the console.
        """

        data = [
            {
                "Token": "l(x)", 
                "Effect": "Linear / Ridge", 
                "Syntax Example": "l(trend, scaled=3.14)",
                "Specific Params": "scaled (data scaling), raw (True: unnormalised covariate, effect exactly 0 at 0; own column)"
            },
            {
                "Token": "s(x)", 
                "Effect": "P-Spline", 
                "Syntax Example": "s(temp, k=12, deg=3, p=2)",
                "Specific Params": "k (knots), deg (degree), p (penalty order), cyclic (bool), period, placement ('uniform' default, 'quantile'), m_pen (locally adaptive penalty, m smoothing parameters); extrapolate: 'constant' under a log link, else 'linear' (cyclic: 'continue')"
            },
            {
                "Token": "f(x)", 
                "Effect": "Fourier", 
                "Syntax Example": "f(hour, m=6, s=2, cyclic=True, period='auto')",
                "Specific Params": "m (harmonics), s (smoothness), cyclic (bool), period (None: training range; 'auto': first to last value + one step; (low, high): given)"
            },
            {
                "Token": "offset(x)",
                "Effect": "Exposure offset (fixed coefficient 1)",
                "Syntax Example": "offset(log_exposure)",
                "Specific Params": "none (raw column, no parameter)",
                "Usage": "Rates: counts over a variable effort, with loss='poisson' or 'negative_binomial'"
            },
            {
                "Token": "c(x)", 
                "Effect": "Categorical", 
                "Syntax Example": "c(day, topo='ordinal', p_order=1)",
                "Specific Params": "n_cat (auto-inferred), topo ('nominal'/'ordinal'/'fourier'/'graph' with coords='x:y', k_neighbors), p_order, unseen ('edge' default, 'mean' of the levels, or 'zero')"
            },
            {
                "Token": "p(x)", 
                "Effect": "Chebyshev", 
                "Syntax Example": "p(time, deg=5, s=2)",
                "Specific Params": "deg (degree), s (smoothness, default 2), cyclic (bool), cyclic_order, period",
                "Usage": "Secular trends, stable extrapolation (Anti-Runge)"
            },
            {
                "Token": "rbf(x)", 
                "Effect": "RBF / Matérn Kernel", 
                "Syntax Example": "rbf(Lat, others='Lon', n_centers=50)",
                "Specific Params": "n_centers, gamma, nu, others (multivariate), kernel ('tps': thin-plate spline), m, ap_null"
            },
            {
                "Token": "n(x)", 
                "Effect": "Neural Network", 
                "Syntax Example": "n(Income, others='Age', n_neurons=500, seed=42)",
                "Specific Params": "n_neurons, act ('relu'/'cos'/'tanh'/'exu'), n_hidden_layers, seed, others, orthogonalize (True: only what the other terms cannot explain)"
            },
            {
                "Token": "te(a, b)", 
                "Effect": "Tensor Product", 
                "Syntax Example": "te(s(Temp), f(Hour))",
                "Specific Params": "List of functional sub-effects, mode ('shared', or 'per_level': one smoothing parameter per level of a nominal c())"
            },
            {
                "Token": "w(x)", 
                "Effect": "Wavelet (Ricker)", 
                "Syntax Example": "w(signal, n_scales=5, n_locations=20)",
                "Specific Params": "n_scales, n_locations, cyclic (bool), period, placement ('uniform' default, 'quantile'), backbone (bool)"
            },
            {
                "Token": "phys(x)", 
                "Effect": "Physics (PIKL/ODE)", 
                "Syntax Example": "phys(t, basis='spline', k=20, D2=1.0)",
                "Specific Params": "basis, k/n_coeffs, D{n} (derivative weights; a fractional order is written with an underscore: D0_5=1.0 is the order 0.5, e.g. phys(t, basis='fourier', n_coeffs=16, D0_5=1.0))"
            },
            {
                "Token": "pid(x)", 
                "Effect": "PID (Control)", 
                "Syntax Example": "pid(y_lag, w=7, d_pen=10.0)",
                "Specific Params": "w (rolling window), d_pen (derivative stiffness)"
            },
            {
                "Token": "sig(x)",
                "Effect": "Path signature / log-signature",
                "Syntax Example": "sig(temp, w=9, N=3, lag=0, log_sig=True)",
                "Specific Params": "w, N, lag, time_augment, log_sig, lead_lag, others, k"
            },
            {
                "Token": "si(x)",
                "Effect": "Single-index distributed lag",
                "Syntax Example": "si(x, lag_window=12, k=10)",
                "Specific Params": "others, k, lag_window, alpha, alpha_pen, spline_degree, penalty_order"
            },
            {
                "Token": "kan(x)",
                "Effect": "Kolmogorov-Arnold edge splines",
                "Syntax Example": "kan(x, others='z', n_nodes=8, k_outer=8)",
                "Specific Params": "others, n_nodes, k_inner, k_outer, degree, penalty_order, edge_pen, seed"
            },
            {
                "Token": "inertia(x)",
                "Effect": "Thermal inertia (causal RC smoothing + spline)",
                "Syntax Example": "inertia(temp, alphas='0.05|0.01|0.002', k=8)",
                "Specific Params": "type, alphas, k, deg, p"
            },
            {
                "Token": "dd(x)",
                "Effect": "Smooth degree-day hinges (hdd_cdd / smooth_hinge)",
                "Syntax Example": "dd(temp, heat='-0.2|0.0', cool='0.3|0.5', sharpness=10, quad=True)",
                "Specific Params": "heat_thresholds, cool_thresholds, sharpness, quad"
            },
            {
                "Token": "wcal(x)",
                "Effect": "Warped calendar harmonics",
                "Syntax Example": "wcal(tod, by='holiday', period=48, k=6)",
                "Specific Params": "by (or others, regime_feature), period, n_harmonics (or k), sobolev_order, gamma_warp, gamma_amp"
            },
            {
                "Token": "hp_trend(x)",
                "Effect": "Hodrick-Prescott macro trend",
                "Syntax Example": "hp_trend(trend, k=20, ap=-6)",
                "Specific Params": "k, extrapolate"
            },
            {
                "Token": "op_attn(x)",
                "Effect": "Temporal operator on an inner basis (op_attn / op_hippo / op_ssa)",
                "Syntax Example": "op_attn(x, inner='spline', k_base=8, decay=0.92)",
                "Specific Params": "op, inner, k_base, decay, n_random_features, window, seed, others"
            },
            {
                "Token": "patch_basis(x)",
                "Effect": "Causal RevIN patch basis",
                "Syntax Example": "patch_basis(load, patch_len=16, n_tokens=16, include_levy=True)",
                "Specific Params": "patch_len, n_tokens (k), include_levy, seed, others"
            },
            {
                "Token": "foundation(x)",
                "Effect": "Universal foundation basis (patch, quantile histogram, filterbank, structural prior)",
                "Syntax Example": "foundation(load, others='temp', patch_len=16, n_tokens=16, n_struct=16)",
                "Specific Params": "others, patch_len, n_tokens, n_bins, scales, n_struct (alias n_pfn), include_levy, seed"
            },
            {
                "Token": "koopman(x)",
                "Effect": "Koopman eigenfunctions (EDMD)",
                "Syntax Example": "koopman(temp, others='load', k=12, n_lift=64, delay_embed=4)",
                "Specific Params": "others, k, n_lift, delay_embed, reg, alpha_res, alpha_unit, seed"
            },
            {
                "Token": "pspec(x)",
                "Effect": "Bochner prior spectral features (QMC RFF)",
                "Syntax Example": "pspec(load, k=64, prior='matern', nu=1.5, length_scale=1.0)",
                "Specific Params": "k, prior, nu, length_scale, sobolev_order, qmc, seed, others"
            },
            {
                "Token": "hippo(x)",
                "Effect": "HiPPO state-space memory",
                "Syntax Example": "hippo(load, k=16, measure='legt', dt=0.05)",
                "Specific Params": "k, measure, dt, discretization, degree_pen"
            },
            {
                "Token": "attn(x)",
                "Effect": "Linearized causal attention (FAVOR+)",
                "Syntax Example": "attn(load, m_features=16, n_heads=4, causal=True)",
                "Specific Params": "others, m_features, n_heads, causal, decay, mode, orthogonal, seed, k"
            },
            {
                "Token": "bispec(x)",
                "Effect": "Bispectral phase-coupling features",
                "Syntax Example": "bispec(load, k=8, n_fft=128)",
                "Specific Params": "k, n_fft (alias window), sobolev_order, triads, bicoherences; ap defaults to -5 for this token (smooth series give nearly collinear columns)"
            },
            {
                "Token": "wst(x)",
                "Effect": "Wavelet scattering transform",
                "Syntax Example": "wst(load, J=3, Q=1, max_order=2, causal=True)",
                "Specific Params": "J, Q, max_order, causal, order_pen, xi_0"
            },
            {
                "Token": "tjepa(x)",
                "Effect": "T-JEPA latent covariate encoder",
                "Syntax Example": "tjepa(temp, others='wind|solar', latent_dim=4, window=16)",
                "Specific Params": "others, latent_dim, window, horizon, readout, k_spline, mode ('svd' or 'vicreg'), epochs (vicreg only), seed"
            },
            {
                "Token": "fno(x)",
                "Effect": "Fourier neural operator channels",
                "Syntax Example": "fno(load, modes=12, width=8, window=32, causal=True)",
                "Specific Params": "modes, width, window (W), causal, seed"
            },
            {
                "Token": "hurst(x)",
                "Effect": "Long-memory harmonic basis with a fractional-noise penalty",
                "Syntax Example": "hurst(load, k=16, H=0.75)",
                "Specific Params": "k, H, period"
            },
            {
                "Token": "ssa(x)",
                "Effect": "Singular spectrum analysis modes",
                "Syntax Example": "ssa(load, window=48, k=10)",
                "Specific Params": "window, k"
            },
            {
                "Token": "t(x)", 
                "Effect": "Tree / Random Forest", 
                "Syntax Example": "t(x, n_trees=50, sp_alpha=0.5, split_strategy='quantile')",
                "Specific Params": "n_trees, max_depth, max_leaves, sp_alpha, split_strategy, seed, others, orthogonalize"
            },
            {
                "Token": "lt(x)", 
                "Effect": "Linear Tree (VC Model)", 
                "Syntax Example": "lt(x_part, slope='x_slope', max_leaves=8, sp_alpha=0.5)",
                "Specific Params": "slope, max_depth, max_leaves, sp_alpha, split_strategy, seed, others"
            }
        ]
        
        # Using .fillna("") ensures the 'Usage' column doesn't print 'NaN' for effects without it.
        df = pd.DataFrame(data).fillna("")
        
        print("\n" + "=" * 120)
        print(" " * 45 + "TAM FORMULA SYNTAX GUIDE")
        print("=" * 120)
        print("GLOBAL ARGUMENTS (Applicable to ALL effects):")
        print("  * 'ap'          : log10(lambda_p) regularization strength (e.g., ap=-5 means lambda_p = 1e-5).")
        print("  * 'extrapolate' : OOD behavior ('continue', 'constant', 'linear', 'saturation', 'periodic').")
        print("                  Note: Defaults vary by effect (e.g., Splines default to 'linear', 'constant' under a log link,")
        print("                        Chebyshev defaults to 'saturation', Trees default to 'continue').\n")
        
        with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.width', 1200):
            print(df.to_string(index=False, justify='left'))
        print("=" * 120 + "\n")