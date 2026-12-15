# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Abstract lifecycle protocols for static and online TAM estimators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np
import pandas as pd


class BaseTAMEstimator(ABC):
    """Common interface shared by static and online TAM estimators."""

    is_online: bool = False

    @abstractmethod
    def predict(self, df_new: pd.DataFrame) -> pd.DataFrame:
        """Predict configured heads (mean, quantiles, scale) on ``df_new``."""

    @abstractmethod
    def predict_mean(self, df_new: pd.DataFrame) -> np.ndarray:
        """Predict the conditional mean on ``df_new``."""

    @abstractmethod
    def predict_quantiles(
        self, df_new: pd.DataFrame, taus: Optional[Sequence[float]] = None
    ) -> pd.DataFrame:
        """Predict non-crossing quantiles at ``taus`` on ``df_new``."""

    @abstractmethod
    def cdf(self, df_new: pd.DataFrame, y: Optional[Any] = None) -> np.ndarray:
        """Evaluate predictive CDF $F(y \\mid x)$ on ``df_new``."""

    @abstractmethod
    def crps(self, df_new: pd.DataFrame, y: Optional[Any] = None) -> np.ndarray:
        """Evaluate Continuous Ranked Probability Score on ``df_new``."""

    @abstractmethod
    def decompose(self, df_new: pd.DataFrame, head: str = "mu") -> pd.DataFrame:
        """Decompose additive predictions by logical formula term."""

    @abstractmethod
    def summary(self) -> Dict[str, Any]:
        """Return a structured summary dictionary of the fitted estimator."""


class BaseStaticEstimator(BaseTAMEstimator):
    """Batch/static TAM estimator lifecycle."""

    is_online: bool = False

    @abstractmethod
    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray, Sequence[pd.DataFrame]],
        y: Optional[Any] = None,
        *,
        split: Any = None,
        dev_data: Optional[pd.DataFrame] = None,
        val_data: Optional[pd.DataFrame] = None,
        refit_on_full: Optional[bool] = None,
    ) -> "BaseStaticEstimator":
        """Fit the static estimator on training data (with optional validation split)."""


class BaseOnlineEstimator(BaseTAMEstimator):
    """Streaming/online TAM estimator lifecycle (reserved for v2+)."""

    is_online: bool = True

    @abstractmethod
    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Optional[Any] = None,
    ) -> "BaseOnlineEstimator":
        """Initialize the online estimator on an initial training window."""

    @abstractmethod
    def update(
        self,
        X_new: Union[pd.DataFrame, np.ndarray],
        y_new: Optional[Any] = None,
    ) -> "BaseOnlineEstimator":
        """Update online state with newly observed targets."""

    def predict_and_update(
        self,
        X_new: Union[pd.DataFrame, np.ndarray],
        y_new: Optional[Any] = None,
    ) -> pd.DataFrame:
        """Predict strictly before updating state on ``X_new``."""
        df_new = X_new if isinstance(X_new, pd.DataFrame) else pd.DataFrame(X_new)
        preds = self.predict(df_new)
        self.update(X_new, y_new)
        return preds
