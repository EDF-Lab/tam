# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""
Negative binomial and Tweedie families (log link) and their quantiles.

Both are GLM families like ``poisson_family``: the P-WLS atom is reweighted with a variance function, here with a dispersion that
is estimated after each IRLS fit (negative binomial: the shape of the variance ``mu + alpha mu^2``; Tweedie: the scale ``phi`` of
``phi mu^p``). A predicted mean gives a whole law, so ``quantiles`` returns discrete quantiles for the counts (Poisson, negative
binomial) and the quantiles of the compound Poisson-gamma law for the Tweedie family, which carries a point mass at zero.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch
from scipy import optimize, special, stats
from scipy.interpolate import CubicSpline

from ._glm import GLMFamily, LogLink, poisson_family

_TINY: float = 1e-12
# The dispersion is re-estimated until it moves by less than this relative amount.
_DISPERSION_TOL: float = 1e-3
# Poisson mass beyond which the number of jumps of a compound Poisson-gamma is cut.
_JUMP_TAIL: float = 1e-10
_MAX_JUMPS: int = 2000
_BISECTION_STEPS: int = 45
_BRACKET_STEPS: int = 64
_CHUNK: int = 4000
#: Jump rate from which the Tweedie quantiles are solved at a few rates and interpolated, and the spacing of those rates
#: in ``log(rate)``. Below it the atom at zero bends the quantile function, and every row is solved.
_SMOOTH_RATE: float = 30.0
_RATE_STEP: float = 0.02


def _check_levels(taus: Sequence[float]) -> list:
    levels = [float(tau) for tau in taus]
    if any(not 0.0 < tau < 1.0 for tau in levels):
        raise ValueError(f"taus must lie in (0, 1); got {list(taus)!r}")
    return levels


def _check_non_negative(y: torch.Tensor, family: str) -> None:
    n_bad = int(torch.count_nonzero(y < 0))
    if n_bad:
        raise ValueError(f"The {family} target must be >= 0; {n_bad} negative values found.")


#: <negative_binomial>
class NegativeBinomialFamily(GLMFamily):
    """Negative binomial (NB2) with log link: variance ``mu + alpha mu^2``, ``alpha = 1 / theta`` estimated by maximum likelihood."""

    def __init__(self, dispersion: Optional[float] = None):
        if dispersion is not None and not float(dispersion) > 0.0:
            raise ValueError(f"dispersion must be > 0; got {dispersion!r}")
        self.fixed_dispersion = None if dispersion is None else float(dispersion)
        self.dispersion = self.fixed_dispersion if dispersion is not None else 0.1
        super().__init__(LogLink(), self._variance, self._unit_deviance, "negative_binomial")

    def _variance(self, mu: torch.Tensor) -> torch.Tensor:
        return mu + self.dispersion * mu * mu

    def _unit_deviance(self, y: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        alpha = self.dispersion
        y_pos, mu_pos = y.clamp_min(_TINY), mu.clamp_min(_TINY)
        return 2.0 * (y * torch.log(y_pos / mu_pos) - (y + 1.0 / alpha) * torch.log((1.0 + alpha * y) / (1.0 + alpha * mu_pos)))

    def validate_target(self, y: torch.Tensor) -> None:
        _check_non_negative(y, "negative binomial")

    def estimate_dispersion(self, y: torch.Tensor, mu: torch.Tensor) -> bool:
        """Maximum-likelihood ``alpha`` given the fitted means; returns whether it moved enough to refit the mean."""
        if self.fixed_dispersion is not None:
            return False
        observed = y.detach().cpu().numpy().ravel().astype(float)
        mean = np.clip(mu.detach().cpu().numpy().ravel().astype(float), _TINY, None)
        pos_mask = observed > 0.0
        obs_pos = observed[pos_mask]
        n_obs = float(len(observed))
        n_pos = float(len(obs_pos))
        const_y_log_mu = float(np.sum(obs_pos * np.log(mean[pos_mask]))) if n_pos > 0 else 0.0

        def negative_log_likelihood(log_theta: float) -> float:
            # Skip zero counts for gammaln because gammaln(0 + theta) - gammaln(theta) == 0 identically.
            theta = float(np.exp(log_theta))
            gamma_term = (
                float(np.sum(special.gammaln(obs_pos + theta))) - n_pos * float(special.gammaln(theta))
                if n_pos > 0 else 0.0
            )
            return -(
                gamma_term
                + n_obs * theta * log_theta
                + const_y_log_mu
                - float(np.sum((theta + observed) * np.log(theta + mean)))
            )

        best = optimize.minimize_scalar(negative_log_likelihood, bounds=(-8.0, 12.0), method="bounded", options={"xatol": 1e-6})
        updated = float(np.exp(-best.x))
        moved = abs(updated - self.dispersion) / self.dispersion > _DISPERSION_TOL
        self.dispersion = updated
        return bool(moved)

    def quantiles(self, mu: np.ndarray, taus: Sequence[float]) -> np.ndarray:
        """Discrete quantiles (smallest ``k`` with ``F(k) >= tau``), shape ``(len(mu), len(taus))``."""
        theta = 1.0 / self.dispersion
        mean = np.clip(np.asarray(mu, dtype=float), _TINY, None)
        return np.stack([stats.nbinom.ppf(tau, theta, theta / (theta + mean)) for tau in _check_levels(taus)], axis=1)
#: </negative_binomial>


#: <tweedie>
class TweedieFamily(GLMFamily):
    """Tweedie with power ``1 < p < 2`` and log link: variance ``phi mu^p``, a point mass at zero and a positive continuous part.

    It is the compound Poisson-gamma law: ``N ~ Poisson(lambda)`` jumps, each ``Gamma(a, b)``, with
    ``lambda = mu^(2-p) / (phi (2-p))``, ``a = (2-p) / (p-1)`` and ``b = phi (p-1) mu^(p-1)``. ``phi`` is estimated from the Pearson
    residuals (it does not change the weights, so no refit).
    """

    def __init__(self, power: float = 1.5):
        if not 1.0 < float(power) < 2.0:
            raise ValueError(f"The Tweedie power must lie in (1, 2) (compound Poisson-gamma); got {power!r}")
        self.power = float(power)
        self.dispersion = 1.0
        super().__init__(LogLink(), self._variance, self._unit_deviance, "tweedie")

    def _variance(self, mu: torch.Tensor) -> torch.Tensor:
        return mu.clamp_min(_TINY) ** self.power

    def _unit_deviance(self, y: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        p = self.power
        y_pos, mu_pos = y.clamp_min(0.0), mu.clamp_min(_TINY)
        return 2.0 * (y_pos ** (2.0 - p) / ((1.0 - p) * (2.0 - p)) - y * mu_pos ** (1.0 - p) / (1.0 - p) + mu_pos ** (2.0 - p) / (2.0 - p))

    def validate_target(self, y: torch.Tensor) -> None:
        _check_non_negative(y, "Tweedie")

    def estimate_dispersion(self, y: torch.Tensor, mu: torch.Tensor) -> bool:
        """Pearson estimate of ``phi``; the mean is not refitted (a constant factor of the weights)."""
        observed = y.detach().cpu().numpy().ravel().astype(float)
        mean = np.clip(mu.detach().cpu().numpy().ravel().astype(float), _TINY, None)
        self.dispersion = float(max(np.mean((observed - mean) ** 2 / mean ** self.power), _TINY))
        return False

    def _jump_parameters(self, mu: np.ndarray):
        p, phi = self.power, self.dispersion
        rate = mu ** (2.0 - p) / (phi * (2.0 - p))
        shape = (2.0 - p) / (p - 1.0)
        scale = phi * (p - 1.0) * mu ** (p - 1.0)
        return rate, shape, scale

    def probability_of_zero(self, mu: np.ndarray) -> np.ndarray:
        """``P(y = 0) = exp(-lambda)``."""
        rate, _, _ = self._jump_parameters(np.clip(np.asarray(mu, dtype=float), _TINY, None))
        return np.exp(-rate)

    def cdf(self, y: np.ndarray, mu: np.ndarray) -> np.ndarray:
        """``F(y) = P(0) + sum_n P(N = n) GammaCDF(y; n a, b)`` for ``y >= 0``, summed over the jumps that carry mass.

        A row whose jumps do not fit in the first ``_MAX_JUMPS`` terms takes the translated gamma law with the same mean,
        variance and third cumulant. A non-finite ``mu`` gives NaN.
        """
        mu, y = np.broadcast_arrays(np.clip(np.asarray(mu, dtype=float), _TINY, None), np.asarray(y, dtype=float))
        out = np.full(mu.shape, np.nan)
        rate, shape, scale = self._jump_parameters(mu)
        finite = np.isfinite(rate) & np.isfinite(scale)
        last = np.full(mu.shape, np.inf)
        last[finite] = stats.poisson.ppf(1.0 - _JUMP_TAIL, rate[finite])
        exact = finite & (last < _MAX_JUMPS)
        if exact.any():
            top = int(max(float(np.max(last[exact])), 1.0) + 1.0)
            jumps = np.arange(1, top + 1)[None, :]
            weight = stats.poisson.pmf(jumps, rate[exact][:, None])
            mass = special.gammainc(jumps * shape, np.maximum(y[exact], 0.0)[:, None] / scale[exact][:, None])
            out[exact] = np.exp(-rate[exact]) + np.sum(weight * mass, axis=1)
        large = finite & ~exact
        if large.any():
            out[large] = self._large_rate_cdf(y[large], mu[large], rate[large], shape)
        return np.where(y < 0.0, 0.0, out)

    def _large_rate_cdf(self, y: np.ndarray, mu: np.ndarray, rate: np.ndarray, shape: float) -> np.ndarray:
        """CDF of the translated gamma law matching the first three cumulants of the compound Poisson-gamma law."""
        spread = np.sqrt(self.dispersion * mu ** self.power)
        skew = (shape + 2.0) / np.sqrt(rate * shape * (shape + 1.0))
        standardized = (y - mu) / spread
        order = 4.0 / skew ** 2
        gamma = special.gammainc(order, np.maximum(order + standardized * np.sqrt(order), 0.0))
        return np.where(skew > 1e-4, gamma, special.ndtr(standardized))

    def quantiles(self, mu: np.ndarray, taus: Sequence[float]) -> np.ndarray:
        """Quantiles of the compound Poisson-gamma law by bisection on the CDF; ``0`` where ``tau <= P(y = 0)``.

        The law divided by the scale of its jumps depends on the jump rate alone. Where many rows have a large rate (a power
        close to 2, or a small dispersion), the quantiles are therefore solved at a few rates and interpolated.
        """
        mu = np.clip(np.asarray(mu, dtype=float), _TINY, None)
        levels = _check_levels(taus)
        rate, _, scale = self._jump_parameters(mu)
        smooth = np.isfinite(rate) & np.isfinite(scale) & (rate >= _SMOOTH_RATE) & (rate < _MAX_JUMPS / 2)
        if smooth.any():
            low, high = np.log(rate[smooth].min()), np.log(rate[smooth].max())
            nodes = int(np.ceil((high - low) / _RATE_STEP)) + 4
            ratios = None
            if 2 * nodes < int(smooth.sum()):
                ratios = self._interpolated_quantiles(rate[smooth], low, high, nodes, levels)
            if ratios is not None:
                out = np.empty((len(mu), len(levels)))
                out[smooth] = scale[smooth][:, None] * ratios
                if not smooth.all():
                    out[~smooth] = self._solved_quantiles(mu[~smooth], levels)
                return out
        return self._solved_quantiles(mu, levels)

    def _interpolated_quantiles(
        self, rate: np.ndarray, low: float, high: float, nodes: int, levels
    ) -> Optional[np.ndarray]:
        """``quantile / jump scale`` at each ``rate``, from a cubic spline over ``log(rate)`` through the quantiles solved at
        ``nodes`` rates. ``None`` when a node cannot be computed: close to a power of 2 the mean of a rate overflows or
        underflows."""
        p, phi = self.power, self.dispersion
        grid = np.linspace(low - _RATE_STEP, high + _RATE_STEP, nodes)
        with np.errstate(over="ignore", under="ignore"):
            at = (np.exp(grid) * phi * (2.0 - p)) ** (1.0 / (2.0 - p))  # the means that have these rates
        if not (np.all(np.isfinite(at)) and np.all(at > 0.0)):
            return None
        _, _, scale = self._jump_parameters(at)
        solved = self._solved_quantiles(at, levels)
        if not (np.all(np.isfinite(solved)) and np.all(np.isfinite(scale)) and np.all(scale > 0.0)):
            return None
        return CubicSpline(grid, solved / scale[:, None], axis=0)(np.log(rate))

    def _solved_quantiles(self, mu: np.ndarray, levels) -> np.ndarray:
        """The quantiles of every row of ``mu`` by bisection."""
        finite = np.isfinite(mu)
        zero = np.full(mu.shape, np.nan)
        zero[finite] = self.probability_of_zero(mu[finite])
        out = np.where(finite, 0.0, np.nan)[:, None].repeat(len(levels), axis=1)
        spread = np.full(mu.shape, np.nan)
        spread[finite] = np.sqrt(self.dispersion * mu[finite] ** self.power)
        for column, tau in enumerate(levels):
            rows = np.flatnonzero(finite & np.isfinite(spread) & (tau > zero))
            for start in range(0, len(rows), _CHUNK):
                chunk = rows[start:start + _CHUNK]
                low, high = np.zeros(len(chunk)), mu[chunk] + 12.0 * spread[chunk] + 1e-9
                for _ in range(_BRACKET_STEPS):
                    short = self.cdf(high, mu[chunk]) < tau
                    if not short.any():
                        break
                    high = np.where(short, high * 2.0, high)
                for _ in range(_BISECTION_STEPS):
                    middle = 0.5 * (low + high)
                    below = self.cdf(middle, mu[chunk]) < tau
                    low, high = np.where(below, middle, low), np.where(below, high, middle)
                out[chunk, column] = high
        return out
#: </tweedie>


def poisson_quantiles(mu: np.ndarray, taus: Sequence[float]) -> np.ndarray:
    """Discrete Poisson quantiles, shape ``(len(mu), len(taus))``."""
    mean = np.clip(np.asarray(mu, dtype=float), _TINY, None)
    return np.stack([stats.poisson.ppf(tau, mean) for tau in _check_levels(taus)], axis=1)


def negative_binomial_family(dispersion: Optional[float] = None) -> NegativeBinomialFamily:
    """Negative binomial family with log link; ``dispersion`` (alpha) is estimated when None."""
    return NegativeBinomialFamily(dispersion)


def tweedie_family(power: float = 1.5) -> TweedieFamily:
    """Tweedie family (``1 < power < 2``) with log link."""
    return TweedieFamily(power)


def predict_count_quantiles(model, data: pd.DataFrame, taus: Sequence[float]) -> pd.DataFrame:
    """Quantiles of a fitted Poisson, negative binomial or Tweedie ``StaticTAM`` on the rows of ``data``.

    Args:
        model: A fitted StaticTAM whose loss has a ``quantiles`` method.
        data: The rows to forecast.
        taus: Quantile levels in (0, 1).

    Returns:
        A DataFrame with one ``q<tau>`` column per level, non-negative, non-decreasing in the level.
    """
    levels = _check_levels(taus)
    predicted = model.predict(data)
    mean = predicted[f"Estimated{model.target_col_}"].to_numpy(dtype=float)
    strategy = model._reweighting_strategy_
    quantiles = strategy.quantiles(mean, levels)
    return pd.DataFrame({f"q{tau}": quantiles[:, j] for j, tau in enumerate(levels)}, index=predicted.index)


# Poisson gets its quantiles here, without changing poisson_family() in _glm.py.
def poisson_family_with_quantiles() -> GLMFamily:
    family = poisson_family()
    family.quantiles = poisson_quantiles
    return family
