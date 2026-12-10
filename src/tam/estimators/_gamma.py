# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""The predictive law of a gamma location-scale fit: gamma, with the fitted mean and the fitted variance."""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np
import pandas as pd
from scipy import special

from ..model.statistics.estimation import _distributional

_SHAPE_RANGE = (1e-3, 1e8)


def uses_gamma_law(fitted: Any, b: str) -> bool:
    """Whether the distribution of entry ``b`` is the gamma law (a gamma family with a fitted scale, on its own units)."""
    return (
        fitted.loss_name_ == "gamma"
        and fitted.scale_mode_ == "heteroscedastic"
        and getattr(fitted.dist_models_[b], "_target_transform_", "none") == "none"
    )


#: <gamma_law>
def gamma_parameters(model: Any, data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """``(shape, scale)`` of every row: the gamma law of mean ``mu`` and standard deviation ``sigma``."""
    mu, sigma = _distributional.mu_sigma(model, data)
    mu = np.clip(np.asarray(mu, dtype=float), 1e-12, None)
    shape = np.clip((mu / np.asarray(sigma, dtype=float)) ** 2, *_SHAPE_RANGE)
    return shape, mu / shape


def gamma_crps(y: np.ndarray, shape: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Closed-form CRPS of a gamma law (Scheuerer and Moller, 2015)."""
    y = np.asarray(y, dtype=float)
    standard = np.maximum(y, 0.0) / scale
    below = special.gammainc(shape, standard)
    shifted = special.gammainc(shape + 1.0, standard)
    spread = scale * np.exp(special.gammaln(shape + 0.5) - special.gammaln(shape)) / np.sqrt(np.pi)
    return y * (2.0 * below - 1.0) - shape * scale * (2.0 * shifted - 1.0) - spread
#: </gamma_law>
