# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Expectiles of a predictive distribution given as weighted points."""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
from scipy import stats

#: Prefix of the expectile columns.
PREFIX = "e_"


def quadrature(n_points: int) -> Tuple[np.ndarray, np.ndarray]:
    """``(levels, weights)``: the trapezoid rule on a normal scale, so that the tails of a law are resolved."""
    z = np.linspace(-6.0, 6.0, n_points)
    weights = stats.norm.pdf(z)
    return stats.norm.cdf(z), weights / weights.sum()


#: <expectiles_of_points>
def expectiles_of_points(values: np.ndarray, weights: np.ndarray, taus: Sequence[float]) -> np.ndarray:
    """Expectiles of the laws that give the weight ``weights[i, j]`` to ``values[i, j]``, one law per row.

    The expectile ``e`` solves ``tau E[(Y - e)+] = (1 - tau) E[(e - Y)+]``, which is linear in ``e`` between two points.
    """
    order = np.argsort(values, axis=1, kind="stable")
    v = np.take_along_axis(values, order, axis=1)
    w = np.take_along_axis(np.broadcast_to(weights, values.shape), order, axis=1)
    mass, moment = np.cumsum(w, axis=1), np.cumsum(w * v, axis=1)
    above_mass, above_moment = mass[:, -1:] - mass, moment[:, -1:] - moment
    rows = np.arange(len(v))
    out = np.empty((len(v), len(taus)))
    for j, tau in enumerate(taus):
        gap = tau * (above_moment - v * above_mass) - (1.0 - tau) * (v * mass - moment)
        last = np.clip(np.sum(gap >= 0.0, axis=1) - 1, 0, v.shape[1] - 1)  # the last point below the expectile
        top = tau * above_moment[rows, last] + (1.0 - tau) * moment[rows, last]
        bottom = tau * above_mass[rows, last] + (1.0 - tau) * mass[rows, last]
        out[:, j] = top / bottom
    return out
#: </expectiles_of_points>


def binary_expectiles(probability: np.ndarray, taus: Sequence[float]) -> np.ndarray:
    """Expectiles of a 0/1 target: ``tau p / (tau p + (1 - tau)(1 - p))``."""
    p = np.clip(np.asarray(probability, dtype=float), 0.0, 1.0)
    return np.column_stack([tau * p / (tau * p + (1.0 - tau) * (1.0 - p)) for tau in taus])
