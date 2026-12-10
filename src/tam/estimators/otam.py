# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Validation simplex aggregator (oTAM) for multi-basis TAM ensembles."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ..evaluation.metrics import unit_deviance
from ._splitting import make_cv_folds, split_train_val, validation_overlap_mask  # noqa: F401  (re-exported)

CRPS_TAUS_19: Tuple[float, ...] = tuple(np.round(np.linspace(0.05, 0.95, 19), 4))

# A simplex weight at or below this is rounding of the solver, not a share of the blend. It must not stay positive: the
# grid of the mixture inversion spans the quantiles of every basis it is given, however small its weight.
_WEIGHT_DUST = 1e-12

_DEVIANCE_FAMILY = {
    "l2": "gaussian",
    "binomial": "binomial",
    "poisson": "poisson",
    "gamma": "gamma",
    "negative_binomial": "negative_binomial",
    "tweedie": "tweedie",
}


def tau_col(tau: float) -> str:
    """Format quantile level ``tau`` as column name ``q_XX``, or ``q_XX.Y`` when the level is not a whole percent."""
    percent = float(tau) * 100.0
    if abs(percent - round(percent)) < 1e-9:
        return f"q_{int(round(percent)):02d}"
    whole, decimals = f"{percent:.10f}".rstrip("0").split(".")
    return f"q_{int(whole):02d}.{decimals}"


def monotone_in_levels(mat: np.ndarray, taus: Sequence[float]) -> np.ndarray:
    """Sort each row of ``mat`` so that the quantiles do not cross, keeping column ``j`` for the level ``taus[j]``."""
    order = np.argsort(np.asarray(taus, dtype=float), kind="stable")
    return np.sort(mat, axis=1)[:, np.argsort(order, kind="stable")]


def pinball_loss(y: np.ndarray, q: np.ndarray, tau: float) -> float:
    """Compute mean pinball loss at quantile level ``tau``."""
    err = y - q
    return float(np.mean(np.where(err >= 0.0, tau * err, (tau - 1.0) * err)))


def infer_family(y: np.ndarray) -> str:
    """Infer default loss family from target array values.

    In this order: ``binomial`` for a 0/1 target; ``negative_binomial`` for non-negative integers whose variance exceeds
    1.5 times their mean; ``poisson`` for the other non-negative integers; ``tweedie`` for non-negative non-integers with
    at least 5% exact zeros; ``l2`` otherwise.
    """
    yv = y[np.isfinite(y)]
    uniq = np.unique(yv)
    if len(uniq) <= 2 and set(uniq).issubset({0.0, 1.0}):
        return "binomial"
    if yv.size and np.all(yv >= 0.0):
        if np.allclose(yv, np.round(yv), atol=1e-9):
            mean = float(np.mean(yv))
            if mean > 0.0 and float(np.var(yv, ddof=1) if yv.size > 1 else 0.0) > 1.5 * mean:
                return "negative_binomial"
            return "poisson"
        if float(np.mean(yv == 0.0)) >= 0.05:
            return "tweedie"
    return "l2"


#: <trim_weights>
def trim_weights(
    keys: Sequence[str], losses: Sequence[float], ratio: float, preds: Optional[Sequence[np.ndarray]] = None
) -> Optional[Dict[str, float]]:
    """Equal weights on the entries whose loss is at most ``ratio`` times the lowest, zero on the others.

    An entry whose loss is not finite is dropped; ``None`` when none is finite. Entries with identical ``preds`` are one
    fit listed twice (``sq`` where there is nothing to place): they share one weight, so listing it twice changes nothing.
    """
    values = np.asarray(losses, dtype=float)
    finite = np.isfinite(values)
    if not finite.any():
        return None
    keep = finite & (values <= float(ratio) * values[finite].min())
    kept = [i for i in range(len(values)) if keep[i]]
    twins = {
        i: [j for j in kept if preds is not None and np.array_equal(preds[i], preds[j])] or [i] for i in kept
    }
    fits = len({tuple(group) for group in twins.values()})
    return {k: (1.0 / fits / len(twins[i]) if i in twins else 0.0) for i, k in enumerate(keys)}
#: </trim_weights>


#: <simplex_solver>
def _solve_simplex_slsqp(
    keys: Sequence[str],
    losses_each: Sequence[float],
    obj_raw: Callable[[np.ndarray], float],
) -> Dict[str, float]:
    """Scale-invariant multi-start SLSQP simplex solver with best-single fallback.

    Weights at or below ``_WEIGHT_DUST`` are returned as exact zeros and the others are rescaled to sum to one.
    """
    m = len(keys)
    best_i = int(np.argmin(losses_each))
    best_loss = float(losses_each[best_i])
    scale = max(float(np.mean(losses_each)), 1e-12)

    def scaled_obj(w: np.ndarray) -> float:
        return obj_raw(w) / scale

    w_unif = np.full(m, 1.0 / m, dtype=float)
    w_best = np.full(m, 0.1 / max(m - 1, 1), dtype=float)
    w_best[best_i] = 0.9 if m > 1 else 1.0
    bounds = [(0.0, 1.0)] * m
    constraints = {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}

    best_w: Optional[np.ndarray] = None
    best_cand_loss = best_loss
    for w0 in (w_unif, w_best):
        res = minimize(
            scaled_obj,
            w0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 200, "ftol": 1e-9},
        )
        if res.success and np.all(np.isfinite(res.x)):
            w = np.clip(res.x, 0.0, None)
            w_sum = float(np.sum(w))
            if w_sum > 1e-12:
                w /= w_sum
                cand_loss = float(obj_raw(w))
                if np.isfinite(cand_loss) and cand_loss <= best_cand_loss + 1e-12:
                    best_cand_loss = cand_loss
                    best_w = w

    if best_w is not None:
        dust = (best_w > 0.0) & (best_w <= _WEIGHT_DUST)
        if dust.any():
            best_w = np.where(dust, 0.0, best_w)
            total = float(best_w.sum())
            best_w = best_w / total if total > 0.0 else None

    if best_w is None:
        return {k: (1.0 if i == best_i else 0.0) for i, k in enumerate(keys)}
    return {k: float(best_w[i]) for i, k in enumerate(keys)}
#: </simplex_solver>


def fit_simplex_weights_deviance(
    y_val: np.ndarray,
    mu_dict: Dict[str, np.ndarray],
    loss_name: str,
    power: float = 1.5,
    dispersion: float = 1.0,
    trim_ratio: Optional[float] = None,
) -> Dict[str, float]:
    """Fit convex simplex weights minimizing validation unit deviance; with ``trim_ratio``, :func:`trim_weights` on the
    deviances instead."""
    keys = list(mu_dict.keys())
    m = len(keys)
    if m == 1:
        return {keys[0]: 1.0}

    fam = _DEVIANCE_FAMILY.get(loss_name, "gaussian")
    preds = np.stack([mu_dict[k] for k in keys], axis=0)
    devs = [float(np.mean(unit_deviance(y_val, preds[i], family=fam, power=power, dispersion=dispersion))) for i in range(m)]
    if trim_ratio is not None:
        trimmed = trim_weights(keys, devs, trim_ratio, preds)
        if trimmed is not None:
            return trimmed
    best_i = int(np.argmin(devs))
    if len(y_val) < 10:
        return {k: (1.0 if i == best_i else 0.0) for i, k in enumerate(keys)}

    def obj_raw(w: np.ndarray) -> float:
        mu_m = np.dot(w, preds)
        return float(np.mean(unit_deviance(y_val, mu_m, family=fam, power=power, dispersion=dispersion)))

    return _solve_simplex_slsqp(keys, devs, obj_raw)


def fit_simplex_weights_pinball(
    y_val: np.ndarray,
    q_dict: Dict[str, np.ndarray],
    taus: Sequence[float],
    trim_ratio: Optional[float] = None,
) -> Dict[str, float]:
    """Fit convex simplex weights minimizing mean validation pinball loss; with ``trim_ratio``, :func:`trim_weights` on the
    losses instead."""
    keys = list(q_dict.keys())
    m = len(keys)
    if m == 1:
        return {keys[0]: 1.0}

    stack = np.stack([q_dict[k] for k in keys], axis=0)
    losses = [float(np.mean([pinball_loss(y_val, stack[i, :, ti], tau) for ti, tau in enumerate(taus)])) for i in range(m)]
    if trim_ratio is not None:
        trimmed = trim_weights(keys, losses, trim_ratio, stack)
        if trimmed is not None:
            return trimmed
    best_i = int(np.argmin(losses))
    if len(y_val) < 10:
        return {k: (1.0 if i == best_i else 0.0) for i, k in enumerate(keys)}

    def obj_raw(w: np.ndarray) -> float:
        q_m = np.tensordot(w, stack, axes=(0, 0))
        return float(np.mean([pinball_loss(y_val, q_m[:, ti], tau) for ti, tau in enumerate(taus)]))

    return _solve_simplex_slsqp(keys, losses, obj_raw)


def fit_simplex_weights_expectile(
    y_val: np.ndarray,
    e_dict: Dict[str, np.ndarray],
    taus: Sequence[float],
) -> Dict[str, float]:
    """Fit convex simplex weights minimizing the mean validation asymmetric squared loss, the score of an expectile."""
    keys = list(e_dict.keys())
    m = len(keys)
    if m == 1:
        return {keys[0]: 1.0}

    stack = np.stack([e_dict[k] for k in keys], axis=0)
    levels = np.asarray(taus, dtype=float)

    def loss(pred: np.ndarray) -> float:
        residual = y_val[:, None] - pred
        return float(np.mean(np.where(residual >= 0.0, levels, 1.0 - levels) * residual**2))

    losses = [loss(stack[i]) for i in range(m)]
    best_i = int(np.argmin(losses))
    if len(y_val) < 10:
        return {k: (1.0 if i == best_i else 0.0) for i, k in enumerate(keys)}
    return _solve_simplex_slsqp(keys, losses, lambda w: loss(np.tensordot(w, stack, axes=(0, 0))))


def mixture_cdf_grid(y_arr: np.ndarray, q_dict: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Build common value grid and interpolated component CDFs for CRPS evaluation."""
    keys = list(q_dict.keys())
    n = len(y_arr)
    taus_g = CRPS_TAUS_19
    all_q = np.concatenate([q_dict[k] for k in keys], axis=1)
    u_min = np.minimum(np.min(all_q, axis=1), y_arr) - 1e-6
    u_max = np.maximum(np.max(all_q, axis=1), y_arr) + 1e-6
    span = np.maximum(u_max - u_min, 1e-6)
    u_grid = u_min[:, None] + span[:, None] * np.linspace(0.0, 1.0, 65)[None, :]
    cdfs = np.zeros((len(keys), n, 65), dtype=float)
    for bi, k in enumerate(keys):
        qk = np.sort(q_dict[k], axis=1)
        for i in range(n):
            cdfs[bi, i] = np.interp(u_grid[i], qk[i], taus_g, left=0.0, right=1.0)
    return u_grid, cdfs


def fit_simplex_weights_crps(
    y_val: np.ndarray,
    q_dict: Dict[str, np.ndarray],
    loss_name: str,
    mu_dict: Optional[Dict[str, np.ndarray]] = None,
    trim_ratio: Optional[float] = None,
) -> Dict[str, float]:
    """Fit convex simplex weights minimizing validation CRPS (Brier for binomial).

    A binomial target needs ``mu_dict``, the predicted probability of every basis: the quantiles of a 0/1 law do not hold it.

    With ``trim_ratio``, :func:`trim_weights` on the scores instead, each basis scored on a grid of its own: a basis far off
    the others does not coarsen their scores.
    """
    keys = list(q_dict.keys())
    m = len(keys)
    if m == 1:
        return {keys[0]: 1.0}

    if loss_name == "binomial":
        if mu_dict is None:
            raise ValueError("A binomial target needs mu_dict, the predicted probability of every basis.")
        probs = np.stack([np.asarray(mu_dict[k], dtype=float) for k in keys], axis=0)
        briers = [float(np.mean((y_val - probs[i]) ** 2)) for i in range(m)]
        if trim_ratio is not None:
            trimmed = trim_weights(keys, briers, trim_ratio, probs)
            if trimmed is not None:
                return trimmed
        best_i = int(np.argmin(briers))
        if len(y_val) < 10:
            return {k: (1.0 if i == best_i else 0.0) for i, k in enumerate(keys)}

        def obj_b(w: np.ndarray) -> float:
            return float(np.mean((y_val - np.dot(w, probs)) ** 2))

        return _solve_simplex_slsqp(keys, briers, obj_b)

    if trim_ratio is not None:
        trimmed = trim_weights(
            keys, [_own_grid_crps(y_val, q_dict[k]) for k in keys], trim_ratio, [q_dict[k] for k in keys]
        )
        if trimmed is not None:
            return trimmed

    u_grid, cdfs = mixture_cdf_grid(y_val, q_dict)
    ind = (u_grid >= y_val[:, None]).astype(float)
    crps_each = [float(np.mean(np.trapezoid((cdfs[i] - ind) ** 2, u_grid, axis=1))) for i in range(m)]
    best_i = int(np.argmin(crps_each))
    if len(y_val) < 10:
        return {k: (1.0 if i == best_i else 0.0) for i, k in enumerate(keys)}

    def obj_c(w: np.ndarray) -> float:
        f_mix = np.tensordot(w, cdfs, axes=(0, 0))
        return float(np.mean(np.trapezoid((f_mix - ind) ** 2, u_grid, axis=1)))

    return _solve_simplex_slsqp(keys, crps_each, obj_c)


def _own_grid_crps(y_val: np.ndarray, q: np.ndarray) -> float:
    """The mean CRPS of one set of quantiles, on the grid of that set alone; ``nan`` when a quantile is not finite."""
    if not np.all(np.isfinite(q)):
        return float("nan")
    u_grid, cdfs = mixture_cdf_grid(y_val, {"only": q})
    ind = (u_grid >= y_val[:, None]).astype(float)
    return float(np.mean(np.trapezoid((cdfs[0] - ind) ** 2, u_grid, axis=1)))


#: <invert_mixture>
def invert_mixture_cdf(
    q_dict: Dict[str, np.ndarray],
    active_w: np.ndarray,
    use_taus: Sequence[float],
) -> np.ndarray:
    """Invert linear-opinion-pool mixture CDF to obtain calibrated quantiles.

    A basis weighted at or below ``_WEIGHT_DUST`` is left out of the mixture and of the span of the value grid.
    """
    active_w = np.asarray(active_w, dtype=float)
    keep = active_w > _WEIGHT_DUST
    if not keep.all() and keep.any():
        q_dict = {b: q for (b, q), used in zip(q_dict.items(), keep) if used}
        active_w = active_w[keep] / active_w[keep].sum()
    n_rows = len(next(iter(q_dict.values())))
    all_q = np.concatenate(list(q_dict.values()), axis=1)
    u_min = np.min(all_q, axis=1) - 1e-6
    u_max = np.maximum(np.max(all_q, axis=1), u_min + 1e-6) + 1e-6
    span = np.maximum(u_max - u_min, 1e-6)
    u_grid = u_min[:, None] + span[:, None] * np.linspace(0.0, 1.0, 65)[None, :]
    f_mix = np.zeros((n_rows, 65), dtype=float)
    for wb, qk in zip(active_w, q_dict.values()):
        qk_s = np.sort(qk, axis=1)
        for i in range(n_rows):
            f_mix[i] += wb * np.interp(u_grid[i], qk_s[i], CRPS_TAUS_19, left=0.0, right=1.0)
    mat = np.zeros((n_rows, len(use_taus)), dtype=float)
    for i in range(n_rows):
        mat[i] = np.interp(use_taus, f_mix[i], u_grid[i])
    return monotone_in_levels(mat, use_taus)
#: </invert_mixture>


#: <invert_discrete_mixture>
def invert_discrete_mixture_cdf(
    cdfs: Dict[str, Callable[[np.ndarray], np.ndarray]],
    active_w: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    use_taus: Sequence[float],
) -> np.ndarray:
    """Quantiles of a linear opinion pool of integer-valued laws: the smallest integer ``k`` with ``F_mix(k) >= tau``.

    ``cdfs[b](k)`` is the exact distribution function of basis ``b`` at the integers ``k`` (one per row). The pooled quantile
    of a level lies between the smallest and the largest quantile of the bases at that level (``low`` and ``high``, shape
    ``(rows, levels)``), so each integer is found by bisection inside that bracket.
    """
    w = np.asarray(active_w, dtype=float)
    out = np.zeros(low.shape, dtype=float)
    for j, tau in enumerate(use_taus):
        lo, hi = low[:, j].copy(), high[:, j].copy()
        while True:
            open_rows = lo < hi
            if not open_rows.any():
                break
            mid = np.floor(0.5 * (lo + hi))
            pooled = sum(wb * f(mid) for wb, f in zip(w, cdfs.values()))
            reached = pooled >= tau - 1e-12
            hi = np.where(open_rows & reached, mid, hi)
            lo = np.where(open_rows & ~reached, mid + 1.0, lo)
        out[:, j] = lo
    return out
#: </invert_discrete_mixture>


class oTAM:
    """Multi-basis validation simplex aggregator across Mean, Quantile, and Distributional heads.

    ``oTAM`` is the aggregation layer of the ``TAM`` API, with two roles. In static mode (no time logic, where
    ``OperaTAM`` cannot run) it learns the validation simplex weights that ``sTAM`` uses to blend its bases. In a later
    version it will host the online Opera aggregation. It is not an alias of ``tam.model.OperaTAM``.
    """

    def __init__(
        self, loss_name: str = "l2", power: float = 1.5, dispersion: float = 1.0,
        weighting: str = "simplex", trim_ratio: float = 1.25,
    ) -> None:
        self.loss_name = loss_name
        self.trim_ratio = float(trim_ratio) if weighting == "trim" else None
        self.power = float(power)
        self.dispersion = float(dispersion)
        self.weights_mean_: Dict[str, float] = {}
        self.weights_dist_: Dict[str, float] = {}
        self.weights_quant_: Dict[str, float] = {}
        self.weights_: Dict[str, Dict[str, float]] = {}
        self.group_weights_mean_: Dict[Any, Dict[str, float]] = {}
        self.group_weights_dist_: Dict[Any, Dict[str, float]] = {}
        self.group_weights_quant_: Dict[Any, Dict[str, float]] = {}
        self.group_weights_: Dict[str, Dict[Any, Dict[str, float]]] = {}

    def fit_weights(
        self,
        y_val: np.ndarray,
        mu_val_preds: Dict[str, np.ndarray],
        *,
        q19_val_preds: Optional[Dict[str, np.ndarray]] = None,
        exp_val_preds: Optional[Dict[str, np.ndarray]] = None,
        taus: Sequence[float] = (),
        distributional: bool = True,
        quantile_method: str = "mixture",
        groups_val: Optional[np.ndarray] = None,
        expectile_val_preds: Optional[Dict[str, np.ndarray]] = None,
        expectiles: Sequence[float] = (),
    ) -> "oTAM":
        """Learn the weights of the heads strictly on validation predictions: convex SLSQP simplex weights, or with
        ``weighting="trim"`` equal weights on the bases near the best loss (:func:`trim_weights`) for the mean, the
        distribution and the quantiles. Direct expectiles keep the simplex."""
        trim = self.trim_ratio
        self.weights_mean_ = fit_simplex_weights_deviance(
            y_val, mu_val_preds, self.loss_name, power=self.power, dispersion=self.dispersion, trim_ratio=trim
        )
        if distributional and q19_val_preds:
            self.weights_dist_ = fit_simplex_weights_crps(
                y_val, q19_val_preds, self.loss_name, mu_dict=mu_val_preds, trim_ratio=trim
            )
        else:
            self.weights_dist_ = dict(self.weights_mean_)

        if taus and quantile_method == "expectile" and exp_val_preds:
            self.weights_quant_ = fit_simplex_weights_pinball(y_val, exp_val_preds, taus, trim_ratio=trim)
        else:
            self.weights_quant_ = dict(self.weights_dist_)

        self.weights_ = {
            "mean": dict(self.weights_mean_),
            "distributional": dict(self.weights_dist_),
            "quantiles": dict(self.weights_quant_),
        }
        if expectiles and expectile_val_preds:
            self.weights_["expectiles"] = fit_simplex_weights_expectile(y_val, expectile_val_preds, expectiles)

        self.group_weights_mean_ = {}
        self.group_weights_dist_ = {}
        self.group_weights_quant_ = {}
        self.group_weights_ = {}

        if groups_val is not None:
            g_arr = np.asarray(groups_val)
            for g in pd.unique(g_arr):
                mask = g_arr == g
                if int(np.sum(mask)) < 2:
                    self.group_weights_mean_[g] = dict(self.weights_mean_)
                    self.group_weights_dist_[g] = dict(self.weights_dist_)
                    self.group_weights_quant_[g] = dict(self.weights_quant_)
                    continue
                y_g = y_val[mask]
                mu_g = {b: arr[mask] for b, arr in mu_val_preds.items()}
                w_m_g = fit_simplex_weights_deviance(
                    y_g, mu_g, self.loss_name, power=self.power, dispersion=self.dispersion, trim_ratio=trim
                )
                if distributional and q19_val_preds:
                    q19_g = {b: arr[mask] for b, arr in q19_val_preds.items()}
                    w_d_g = fit_simplex_weights_crps(y_g, q19_g, self.loss_name, mu_dict=mu_g, trim_ratio=trim)
                else:
                    w_d_g = dict(w_m_g)
                if taus and quantile_method == "expectile" and exp_val_preds:
                    exp_g = {b: arr[mask] for b, arr in exp_val_preds.items()}
                    w_q_g = fit_simplex_weights_pinball(y_g, exp_g, taus, trim_ratio=trim)
                else:
                    w_q_g = dict(w_d_g)
                self.group_weights_mean_[g] = w_m_g
                self.group_weights_dist_[g] = w_d_g
                self.group_weights_quant_[g] = w_q_g

            self.group_weights_ = {
                "mean": dict(self.group_weights_mean_),
                "distributional": dict(self.group_weights_dist_),
                "quantiles": dict(self.group_weights_quant_),
            }
            if "expectiles" in self.weights_:
                per_group: Dict[Any, Dict[str, float]] = {}
                for g in pd.unique(g_arr):
                    mask = g_arr == g
                    per_group[g] = (
                        dict(self.weights_["expectiles"]) if int(np.sum(mask)) < 2 else fit_simplex_weights_expectile(
                            y_val[mask], {b: a[mask] for b, a in expectile_val_preds.items()}, expectiles
                        )
                    )
                self.group_weights_["expectiles"] = per_group
        return self

    @staticmethod
    def _rows_by_group(
        n: int, global_w: Dict[str, float], group_w: Dict[Any, Dict[str, float]], groups: Optional[np.ndarray]
    ) -> List[Tuple[np.ndarray, Dict[str, float]]]:
        """``(rows, weights)`` of every group; all the rows with the global weights without group weights."""
        if groups is None or not group_w:
            return [(np.ones(n, dtype=bool), global_w)]
        g_arr = np.asarray(groups)
        return [(g_arr == g, group_w.get(g, global_w)) for g in pd.unique(g_arr)]

    def _blend_linear_by_group(
        self,
        preds: Dict[str, np.ndarray],
        global_w: Dict[str, float],
        group_w: Dict[Any, Dict[str, float]],
        groups: Optional[np.ndarray],
    ) -> np.ndarray:
        n = len(next(iter(preds.values())))
        out = np.zeros(n, dtype=float)
        for mask, weights in self._rows_by_group(n, global_w, group_w, groups):
            for b, wb in weights.items():
                if wb > 0.0 and b in preds:
                    out[mask] += wb * preds[b][mask]
        return out

    def blend_mean(
        self, mu_preds: Dict[str, np.ndarray], groups: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Blend per-basis mean predictions using ``weights_mean_`` (or per-group weights)."""
        return self._blend_linear_by_group(
            mu_preds, self.weights_mean_, self.group_weights_mean_, groups
        )

    def blend_quantiles(
        self,
        q_provider: Callable[[str, Sequence[float]], np.ndarray],
        use_taus: Sequence[float],
        *,
        quantile_method: str,
        groups: Optional[np.ndarray] = None,
        discrete_cdf: Optional[Callable[[str, np.ndarray], np.ndarray]] = None,
    ) -> np.ndarray:
        """Blend expectile quantiles linearly or invert the linear-opinion-pool mixture CDF.

        ``discrete_cdf(b, k)``, when given, is the exact distribution function of basis ``b`` at the integers ``k`` (one per
        row) of an integer-valued target: the mixture is then inverted on the integers, so every quantile is an integer.
        """
        expectile = quantile_method == "expectile"
        global_w = self.weights_quant_ if expectile else self.weights_dist_
        group_w = self.group_weights_quant_ if expectile else self.group_weights_dist_
        n_rows = None if groups is None else len(groups)
        floor = 0.0 if expectile else _WEIGHT_DUST
        cache: Dict[Tuple[str, bool], np.ndarray] = {}

        def provide(b: str, grid: bool) -> np.ndarray:
            if (b, grid) not in cache:
                cache[(b, grid)] = q_provider(b, CRPS_TAUS_19 if grid else use_taus)
            return cache[(b, grid)]

        if n_rows is None or not group_w:
            active_g = [b for b, wb in global_w.items() if wb > floor]
            n_rows = len(provide(active_g[0], not expectile and len(active_g) > 1))
        mat = np.zeros((n_rows, len(use_taus)), dtype=float)
        for mask, weights in self._rows_by_group(n_rows, global_w, group_w, groups):
            active = [b for b, wb in weights.items() if wb > floor]
            if expectile:
                for b in active:
                    mat[mask] += weights[b] * provide(b, False)[mask]
                mat[mask] = monotone_in_levels(mat[mask], use_taus)
            elif len(active) == 1:
                mat[mask] = monotone_in_levels(provide(active[0], False)[mask], use_taus)
            else:
                w_sub = np.array([weights[b] for b in active], dtype=float)
                w_sub /= max(float(w_sub.sum()), 1e-12)
                if discrete_cdf is not None:
                    stack = np.stack([provide(b, False)[mask] for b in active])
                    rows = np.flatnonzero(mask)

                    def _on_mask(b: str) -> Callable[[np.ndarray], np.ndarray]:
                        def f(k: np.ndarray) -> np.ndarray:
                            full = np.zeros(n_rows, dtype=float)
                            full[rows] = k
                            return discrete_cdf(b, full)[rows]
                        return f

                    mat[mask] = invert_discrete_mixture_cdf(
                        {b: _on_mask(b) for b in active}, w_sub, stack.min(axis=0), stack.max(axis=0), use_taus
                    )
                else:
                    mat[mask] = invert_mixture_cdf({b: provide(b, True)[mask] for b in active}, w_sub, use_taus)
        return mat

    def blend_scale(
        self, scale_preds: Dict[str, np.ndarray], groups: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Blend per-basis scale predictions using ``weights_dist_`` (or per-group weights)."""
        return self._blend_linear_by_group(
            scale_preds, self.weights_dist_, self.group_weights_dist_, groups
        )

    def blend_crps(
        self,
        q19_preds: Dict[str, np.ndarray],
        y_arr: np.ndarray,
        groups: Optional[np.ndarray] = None,
        mu_preds: Optional[Dict[str, np.ndarray]] = None,
    ) -> np.ndarray:
        """Evaluate mixture CRPS (Brier score for binomial) across active bases.

        A binomial target needs ``mu_preds``, the predicted probability of every basis; the score is that of their mixture.
        """
        if self.loss_name == "binomial" and mu_preds is None:
            raise ValueError("A binomial target needs mu_preds, the predicted probability of every basis.")
        out = np.zeros(len(y_arr), dtype=float)
        for mask, weights in self._rows_by_group(len(y_arr), self.weights_dist_, self.group_weights_dist_, groups):
            active = [b for b, wb in weights.items() if wb > _WEIGHT_DUST and b in q19_preds]
            sub_q = {b: q19_preds[b][mask] for b in active}
            y_g = y_arr[mask]
            if self.loss_name == "binomial":
                p_mix = np.zeros(len(y_g), dtype=float)
                for b in active:
                    p_mix += weights[b] * np.asarray(mu_preds[b], dtype=float)[mask]
                out[mask] = (y_g - p_mix) ** 2
                continue
            u_grid, cdfs = mixture_cdf_grid(y_g, sub_q)
            active_w = np.array([weights[b] for b in active], dtype=float)
            active_w /= max(float(active_w.sum()), 1e-12)
            f_mix = np.tensordot(active_w, cdfs, axes=(0, 0))
            ind = (u_grid >= y_g[:, None]).astype(float)
            out[mask] = np.trapezoid((f_mix - ind) ** 2, u_grid, axis=1)
        return out
