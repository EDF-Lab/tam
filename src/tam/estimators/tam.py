# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Unified top-level TAM facade dispatching versioned presets and estimator families."""

from __future__ import annotations

import inspect
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .registry import METHOD_REGISTRY, PRESET_REGISTRY, RESERVED_METHODS


#: <tam_facade>
class TAM:
    """Unified Time Series Additive Model facade (``v1.6.3``).

    Routes ``method="static"`` (and frozen presets ``"v1"`` / ``"static_classical"``)
    to :class:`~tam.estimators.stam.sTAM`, while validating all method-specific
    keyword arguments strictly against the target estimator signature.
    """

    def __init__(
        self,
        method: str = "static",
        formula: Optional[Union[str, Dict[str, str]]] = None,
        *,
        basis: Optional[Union[str, Sequence[str]]] = None,
        strategy: Optional[str] = None,
        group_col: Optional[str] = None,
        date_col: Optional[str] = None,
        mean: bool = True,
        quantiles: Union[bool, Tuple[float, ...], List[float]] = True,
        distributional: bool = True,
        family: str = "auto",
        target_transform: str = "none",
        transform_ref: Optional[str] = None,
        scale_guard: bool = True,
        promote: Optional[str] = None,
        offset_col: Optional[str] = None,
        random_state: int = 42,
        expectiles: Optional[Sequence[float]] = None,
        **method_kwargs: Any,
    ) -> None:
        if method in RESERVED_METHODS:
            raise NotImplementedError(
                f"TAM(method={method!r}) is reserved for v2+ (online Opera streaming over s|a|k experts). "
                f"Use method='static' (or preset 'v1') or import the model/ class directly."
            )

        preset = PRESET_REGISTRY.get(method)
        if preset is not None:
            resolved_method = preset.method
            merged_kwargs: Dict[str, Any] = dict(preset.defaults)
        elif method in METHOD_REGISTRY:
            resolved_method = method
            merged_kwargs = {}
        else:
            raise ValueError(
                f"Unknown TAM method {method!r}. Expected 'static', 'v1', or 'static_classical'."
            )

        self.method = method
        self.resolved_method_ = resolved_method
        target_cls = METHOD_REGISTRY[resolved_method]

        merged_kwargs.update(method_kwargs)
        if basis is not None:
            merged_kwargs["basis"] = basis
        if strategy is not None:
            merged_kwargs["strategy"] = strategy

        universal_kwargs: Dict[str, Any] = {
            "formula": formula,
            "mean": mean,
            "quantiles": quantiles,
            "expectiles": expectiles,
            "distributional": distributional,
            "family": family,
            "group_col": group_col,
            "date_col": date_col,
            "offset_col": offset_col,
            "target_transform": target_transform,
            "transform_ref": transform_ref,
            "scale_guard": scale_guard,
            "promote": promote,
            "random_state": random_state,
        }
        all_kwargs = {**universal_kwargs, **merged_kwargs}

        sig = inspect.signature(target_cls.__init__)
        valid_params = set(sig.parameters.keys()) - {"self"}
        unknown = sorted(set(all_kwargs.keys()) - valid_params)
        if unknown:
            raise TypeError(
                f"TAM(method={method!r}) received unexpected keyword argument(s): {', '.join(unknown)}"
            )

        self.estimator_ = target_cls(**all_kwargs)

    @property
    def is_online(self) -> bool:
        """Whether the underlying estimator supports online/streaming updates."""
        return bool(getattr(self.estimator_, "is_online", False))

    def fit(
        self, X: Union[pd.DataFrame, np.ndarray, Sequence[pd.DataFrame]], y: Optional[Any] = None, **fit_kwargs: Any
    ) -> "TAM":
        """Fit the underlying estimator."""
        self.estimator_.fit(X, y, **fit_kwargs)
        return self

    def update(self, X_new: Union[pd.DataFrame, np.ndarray], y_new: Optional[Any] = None) -> "TAM":
        """Update online state (only supported for online estimators)."""
        if not self.is_online:
            raise TypeError(
                f"TAM(method={self.method!r}) is a static estimator and does not support update(). "
                f"Use method='online' (v2) or AdaptiveTAM / KalmanTAM / OperaTAM directly."
            )
        self.estimator_.update(X_new, y_new)
        return self

    def predict_and_update(self, X_new: Union[pd.DataFrame, np.ndarray], y_new: Optional[Any] = None) -> pd.DataFrame:
        """Predict then update online state (only supported for online estimators)."""
        if not self.is_online:
            raise TypeError(
                f"TAM(method={self.method!r}) is a static estimator and does not support predict_and_update(). "
                f"Use method='online' (v2) or AdaptiveTAM / KalmanTAM / OperaTAM directly."
            )
        return self.estimator_.predict_and_update(X_new, y_new)

    def predict(self, df_new: pd.DataFrame) -> pd.DataFrame:
        return self.estimator_.predict(df_new)

    def predict_mean(self, df_new: pd.DataFrame) -> np.ndarray:
        return self.estimator_.predict_mean(df_new)

    def predict_quantiles(self, df_new: pd.DataFrame, taus: Optional[Sequence[float]] = None) -> pd.DataFrame:
        return self.estimator_.predict_quantiles(df_new, taus=taus)

    def predict_quantile(self, df_new: pd.DataFrame, tau: Union[float, Sequence[float]]) -> np.ndarray:
        return self.estimator_.predict_quantile(df_new, tau)

    def predict_expectiles(self, df_new: pd.DataFrame, taus: Optional[Sequence[float]] = None) -> pd.DataFrame:
        """Conditional expectiles: the direct fits, or those of the predictive distribution."""
        return self.estimator_.predict_expectiles(df_new, taus=taus)

    def cdf(self, df_new: pd.DataFrame, y: Optional[Any] = None) -> np.ndarray:
        return self.estimator_.cdf(df_new, y)

    def crps(self, df_new: pd.DataFrame, y: Optional[Any] = None) -> np.ndarray:
        return self.estimator_.crps(df_new, y)

    def anomaly_score(self, df_new: pd.DataFrame) -> pd.DataFrame:
        return self.estimator_.anomaly_score(df_new)

    def decompose(self, df_new: pd.DataFrame, head: str = "mu") -> pd.DataFrame:
        return self.estimator_.decompose(df_new, head=head)

    def edf(self, df: Optional[pd.DataFrame] = None, *, by_term: bool = False) -> Any:
        """Effective degrees of freedom: a float, or ``{basis: {term: value}}`` with ``by_term=True``."""
        return self.estimator_.edf(df, by_term=by_term)

    def describe(self) -> str:
        """A readable report of the fitted model."""
        return self.estimator_.describe()

    def __repr__(self) -> str:
        if "estimator_" not in self.__dict__:
            return f"{type(self).__name__}()"
        return f"{type(self).__name__}({self.estimator_._repr_fields()})"

    def summary(self) -> Dict[str, Any]:
        out = dict(self.estimator_.summary())
        out["facade_method"] = self.method
        return out

    def __getattr__(self, name: str) -> Any:
        # Protocol names stay the facade's own: before Python 3.11, pickle would find the estimator's ``__getstate__``.
        if "estimator_" in self.__dict__ and not (name.startswith("__") and name.endswith("__")):
            return getattr(self.estimator_, name)
        raise AttributeError(name)
#: </tam_facade>


#: <tamv1_preset>
class TAMv1(TAM):
    """``TAM("v1", ...)``: the preset whose defaults stay fixed, so a script gives the same model in later releases.

    The ``e()`` terms of the formula are fitted with splines, Fourier, Chebyshev and wavelet bases (``basis="classic"``)
    and the models are blended as ``strategy`` says (see :class:`~tam.estimators.stam.sTAM`). A formula without ``e()``
    is one model, fitted as written: write ``e(x)`` rather than ``s(x)`` to get the blend.

    Expert options, as keyword arguments: ``criterion``, ``quantile_method``, ``val_size``, ``cv_folds``,
    ``cv_embargo``, ``select_candidates``, ``ordered``, ``min_ls_samples``, ``transform_kwargs``, ``scale_by_group``,
    ``refit_rounds``, ``weighting`` (``"trim"``, or ``"simplex"``), ``trim_ratio``, ``placement`` (``"auto"``: quantile knots for the ``e()`` splines), ``tail_family``, ``high_dim_strategy``, ``max_te_dim``, ``engine_kwargs``,
    ``auto_categorical`` and ``max_cat_cardinality``.

    With ``auto_categorical=True`` a bare column is a category when it is text, boolean or categorical, a whole-number
    column of two values, or an integer of at most ``max_cat_cardinality`` values with three rows each, unless it never
    decreases in time (``year``, a trend). ``l(x)`` and ``c(x)`` always win; ``inferred_categoricals_`` lists the numeric
    columns that became categories.
    """

    def __init__(
        self,
        formula: Optional[Union[str, Dict[str, str]]] = None,
        *,
        basis: Union[str, Sequence[str]] = "classic",
        strategy: str = "auto",
        group_col: Optional[str] = None,
        date_col: Optional[str] = None,
        mean: bool = True,
        quantiles: Union[bool, Tuple[float, ...], List[float]] = True,
        distributional: bool = True,
        family: str = "auto",
        target_transform: str = "none",
        transform_ref: Optional[str] = None,
        scale_guard: bool = True,
        promote: Optional[str] = None,
        offset_col: Optional[str] = None,
        random_state: int = 42,
        expectiles: Optional[Sequence[float]] = None,
        **method_kwargs: Any,
    ) -> None:
        super().__init__(
            "v1", formula, basis=basis, strategy=strategy, group_col=group_col, date_col=date_col, mean=mean,
            quantiles=quantiles, expectiles=expectiles, distributional=distributional, family=family, target_transform=target_transform,
            transform_ref=transform_ref, scale_guard=scale_guard, promote=promote, offset_col=offset_col,
            random_state=random_state, **method_kwargs,
        )
#: </tamv1_preset>
