# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""The Tweedie family of an estimator: the string that names it and the estimate of its power."""

from __future__ import annotations

import re
from typing import Optional, Tuple

import numpy as np
from scipy import optimize, special

_NAMED = re.compile(r"^\s*tweedie\s*\((.*)\)\s*$", re.IGNORECASE)
_POWER_RANGE = (1.05, 1.95)
_MAX_ROWS = 5000
#: Beyond this many jumps at the mode of the series, a term takes its saddlepoint approximation.
_MAX_MODE = 5000.0
_CHUNK = 500


def parse_family(family: str) -> Tuple[str, Optional[float]]:
    """``"tweedie(1.3)"`` as ``("tweedie", 1.3)``; any other name as ``(family, None)``."""
    found = _NAMED.match(str(family))
    if not found:
        return family, None
    try:
        power = float(found.group(1))
    except ValueError:
        raise ValueError(f"family={family!r}: write the Tweedie power as a number, for example 'tweedie(1.5)'.") from None
    if not 1.0 < power < 2.0:
        raise ValueError(f"family={family!r}: the Tweedie power lies in (1, 2).")
    return "tweedie", power


#: <tweedie_log_density>
def _log_likelihood(y: np.ndarray, mu: np.ndarray, power: float, phi: float) -> float:
    """Log-likelihood of the compound Poisson-gamma law: the series over the number of jumps, summed around its mode."""
    p = power
    rate = mu ** (2.0 - p) / (phi * (2.0 - p))
    positive = y > 0.0
    total = -float(np.sum(rate[~positive]))
    y, mu, rate = y[positive], mu[positive], rate[positive]
    mode = y ** (2.0 - p) / (phi * (2.0 - p))
    large = mode > _MAX_MODE
    if large.any():
        v, m = y[large], mu[large]
        deviance = 2.0 * (v ** (2.0 - p) / ((1.0 - p) * (2.0 - p)) - v * m ** (1.0 - p) / (1.0 - p) + m ** (2.0 - p) / (2.0 - p))
        total += float(np.sum(-0.5 * np.log(2.0 * np.pi * phi * v ** p) - deviance / (2.0 * phi)))
    rows = np.flatnonzero(~large)
    rows = rows[np.argsort(mode[rows])]
    shape = (2.0 - p) / (p - 1.0)
    for start in range(0, len(rows), _CHUNK):
        chunk = rows[start : start + _CHUNK]
        v, lam, centre = y[chunk], rate[chunk], mode[chunk]
        scale = phi * (p - 1.0) * mu[chunk] ** (p - 1.0)
        half = np.ceil(10.0 * np.sqrt(centre) + 10.0)
        low = np.maximum(np.floor(centre - half), 1.0)
        jumps = low[:, None] + np.arange(int(2.0 * half.max()) + 2)[None, :]
        terms = (
            -lam[:, None] + jumps * np.log(lam)[:, None] - special.gammaln(jumps + 1.0)
            + (jumps * shape - 1.0) * np.log(v)[:, None] - (v / scale)[:, None]
            - jumps * shape * np.log(scale)[:, None] - special.gammaln(jumps * shape)
        )
        total += float(np.sum(special.logsumexp(terms, axis=1)))
    return total
#: </tweedie_log_density>


#: <tweedie_power>
def estimate_power(y: np.ndarray, mu: np.ndarray) -> float:
    """The power that maximises the likelihood of ``y`` at the means ``mu``, the dispersion profiled out.

    At most ``5000`` evenly spaced rows are read. 1.5 is returned when the likelihood cannot be evaluated.
    """
    y, mu = np.asarray(y, dtype=float).ravel(), np.clip(np.asarray(mu, dtype=float).ravel(), 1e-9, None)
    keep = np.isfinite(y) & np.isfinite(mu) & (y >= 0.0)
    y, mu = y[keep], mu[keep]
    if len(y) > _MAX_ROWS:
        rows = np.linspace(0, len(y) - 1, _MAX_ROWS).astype(int)
        y, mu = y[rows], mu[rows]
    if not np.any(y > 0.0):
        return 1.5

    def profile(power: float) -> float:
        pearson = np.log(max(float(np.mean((y - mu) ** 2 / mu ** power)), 1e-12))
        best = optimize.minimize_scalar(
            lambda log_phi: -_log_likelihood(y, mu, power, float(np.exp(log_phi))),
            bounds=(pearson - 3.0, pearson + 2.0), method="bounded", options={"xatol": 1e-2},
        )
        return float(best.fun) if np.isfinite(best.fun) else np.inf

    found = optimize.minimize_scalar(profile, bounds=_POWER_RANGE, method="bounded", options={"xatol": 5e-3})
    return float(found.x) if np.isfinite(found.fun) else 1.5
#: </tweedie_power>
