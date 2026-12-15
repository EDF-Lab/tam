# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Data-driven placement of knots and centres on a continuous feature.

Knots at equally spaced quantiles of the observations follow Ruppert (2002); the gap floor keeps the spline basis well
conditioned on tied or very skewed data.
"""

from __future__ import annotations

import numpy as np

PLACEMENTS = ("uniform", "quantile")
KNOT_PENALTIES = ("greville", "index")


def clean_choice(value, choices, what: str) -> str:
    """The lower-case, unquoted spelling of ``value``; raises ``ValueError`` when it is not one of ``choices``."""
    text = str(value).strip().strip("'\"").lower()
    if text not in choices:
        raise ValueError(f"{what} must be one of {choices}; got {value!r}.")
    return text


#: <quantile_grid>
def quantile_grid(values: np.ndarray, lo: float, hi: float, n_intervals: int, min_gap_share: float, min_gap_intervals: int = 0):
    """``n_intervals + 1`` increasing points from ``lo`` to ``hi`` at equally spaced quantiles of ``values``.

    Tied quantiles are recomputed on the distinct values. A gap below ``min_gap_share * (hi - lo) / min_gap_intervals``
    (``n_intervals`` when ``min_gap_intervals`` is 0) is widened by the smallest blend with the uniform grid. Returns
    ``None`` when there are not more distinct values than intervals.
    """
    values = np.asarray(values, dtype=np.float64)
    distinct = np.unique(values)
    if distinct.size <= n_intervals or not hi > lo:
        return None
    probs = np.linspace(0.0, 1.0, n_intervals + 1)[1:-1]
    grid = np.concatenate([[lo], np.quantile(values, probs), [hi]])
    if np.any(np.diff(grid) <= 0.0):
        grid = np.concatenate([[lo], np.quantile(distinct, probs), [hi]])
    gaps = np.diff(grid)
    step = (hi - lo) / n_intervals
    floor = min_gap_share * (hi - lo) / max(min_gap_intervals or n_intervals, 1)
    short = gaps < floor
    if short.any():
        blend = float(np.max((floor - gaps[short]) / (step - gaps[short])))
        blend = min(max(blend, 0.0), 1.0)
        grid = (1.0 - blend) * grid + blend * np.linspace(lo, hi, n_intervals + 1)
    grid[0], grid[-1] = lo, hi
    return grid
#: </quantile_grid>
