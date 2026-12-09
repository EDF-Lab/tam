# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""The model-scale predictions of a fitted ``sTAM``: every head, blended with the fitted weights."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from ..model.statistics.estimation import _distributional
from ._fitting import param_q_grid
from .otam import CRPS_TAUS_19, monotone_in_levels, oTAM, tau_col


#: Rows per call of the Tweedie distribution function, which holds one column per jump.
_CDF_ROWS = 4000


class _ModelScalePredictions:
    """Mean, quantiles, scale, distribution function and CRPS of the fitted entries, before any target transform."""

    def _param_q_grid(self, b: str, df_eval: pd.DataFrame, taus: Sequence[float]) -> np.ndarray:
        return param_q_grid(self, b, df_eval, taus)

    def _extract_groups(self, df_new: pd.DataFrame) -> Optional[np.ndarray]:
        if self.group_col_ and self.group_col_ in df_new.columns:
            return df_new[self.group_col_].to_numpy()
        return None

    def _active_bases(self, head: str) -> List[str]:
        active = {b for b, wb in self.weights_.get(head, {}).items() if wb > 0.0}
        for w_g in self.group_weights_.get(head, {}).values():
            active.update(b for b, wb in w_g.items() if wb > 0.0)
        return [b for b in self.location_models_ if b in active]

    def _z_predict_mean(self, df_new: pd.DataFrame) -> np.ndarray:
        if self.aggregator_ is not None:
            preds = {
                b: self.location_models_[b].predict(df_new)[f"Estimated{self.target_col_}"].to_numpy(float)
                for b in self._active_bases("mean")
            }
            return self.aggregator_.blend_mean(preds, groups=self._extract_groups(df_new))
        b0 = next(b for b, wb in self.weights_["mean"].items() if wb > 0.0)
        return self.location_models_[b0].predict(df_new)[f"Estimated{self.target_col_}"].to_numpy(float)

    def _discrete_cdf(self, df_new: pd.DataFrame) -> Optional[Callable[[str, np.ndarray], np.ndarray]]:
        """The exact distribution function of a basis at integers, for a Poisson, negative binomial or binary target; else None."""
        if self.loss_name_ not in ("poisson", "negative_binomial", "binomial") or self.scale_mode_ != "parametric":
            return None
        return lambda b, k: self._basis_cdf(b, df_new, k)

    def _z_predict_quantiles(self, df_new: pd.DataFrame, taus: Optional[Sequence[float]] = None) -> pd.DataFrame:
        use_taus = tuple(taus) if taus is not None else self.taus_
        if not use_taus:
            raise ValueError("No quantile levels configured.")

        if self.aggregator_ is not None:
            def _q_provider(b: str, q_taus: Sequence[float]) -> np.ndarray:
                if self.quantile_method_ == "expectile":
                    cols = [
                        self.expectile_models_[b][t].predict(df_new)[f"Estimated{self.target_col_}"].to_numpy(float)
                        for t in q_taus
                    ]
                    return np.column_stack(cols)
                return self._param_q_grid(b, df_new, q_taus)

            mat = self.aggregator_.blend_quantiles(
                _q_provider,
                use_taus,
                quantile_method=self.quantile_method_,
                groups=self._extract_groups(df_new),
                discrete_cdf=self._discrete_cdf(df_new),
            )
        elif self.quantile_method_ == "expectile":
            b0 = next(b for b, wb in self.weights_["quantiles"].items() if wb > 0.0)
            cols = [
                self.expectile_models_[b0][t].predict(df_new)[f"Estimated{self.target_col_}"].to_numpy(float)
                for t in use_taus
            ]
            mat = monotone_in_levels(np.column_stack(cols), use_taus)
        else:
            b0 = next(b for b, wb in self.weights_["distributional"].items() if wb > 0.0)
            mat = monotone_in_levels(self._param_q_grid(b0, df_new, use_taus), use_taus)

        return pd.DataFrame({tau_col(t): mat[:, idx] for idx, t in enumerate(use_taus)}, index=df_new.index)

    def _constant_scale(self, b: str, df_new: pd.DataFrame) -> np.ndarray:
        """The standard deviation of basis ``b`` without a scale head: a gamma law has ``mean * sqrt(dispersion)``."""
        scale = float(self.homoscedastic_scale_.get(b, 1.0))
        if self.loss_name_ != "gamma":
            return np.full(len(df_new), scale, dtype=float)
        mu = self.location_models_[b].predict(df_new)[f"Estimated{self.target_col_}"].to_numpy(float)
        return np.sqrt(scale) * mu

    def _predict_scale(self, df_new: pd.DataFrame) -> np.ndarray:
        if self.aggregator_ is not None:
            preds: Dict[str, np.ndarray] = {}
            for b in self._active_bases("distributional"):
                if self.scale_mode_ == "heteroscedastic":
                    _, sb = _distributional.mu_sigma(self.dist_models_[b], df_new)
                    preds[b] = sb
                else:
                    preds[b] = self._constant_scale(b, df_new)
            return self.aggregator_.blend_scale(preds, groups=self._extract_groups(df_new))
        b0 = next(b for b, wb in self.weights_["distributional"].items() if wb > 0.0)
        if self.scale_mode_ == "heteroscedastic":
            _, sb = _distributional.mu_sigma(self.dist_models_[b0], df_new)
            return sb
        return self._constant_scale(b0, df_new)

    def _basis_cdf(self, b: str, df_new: pd.DataFrame, y_arr: np.ndarray) -> np.ndarray:
        """The distribution function of basis ``b`` at ``y_arr``, exact in the tails.

        Exact for the heteroscedastic location-scale fit, the constant-scale Gaussian, and the gamma, Poisson and binomial
        families, the negative binomial and the Tweedie family (compound Poisson-gamma).
        """
        if self.scale_mode_ == "heteroscedastic":
            frame = df_new.assign(**{self.target_col_: y_arr})
            return np.asarray(self.dist_models_[b].cdf(frame), dtype=float)
        mu = self.location_models_[b].predict(df_new)[f"Estimated{self.target_col_}"].to_numpy(float)
        if self.scale_mode_ == "constant_guard" and self.loss_name_ != "gamma":
            return stats.norm.cdf((y_arr - mu) / float(self.homoscedastic_scale_[b]))
        if self.loss_name_ == "poisson":
            return stats.poisson.cdf(np.floor(y_arr), np.clip(mu, 1e-9, None))
        if self.loss_name_ == "binomial":
            return stats.bernoulli.cdf(np.floor(y_arr), np.clip(mu, 1e-9, 1.0 - 1e-9))
        if self.loss_name_ == "negative_binomial":
            theta = 1.0 / float(self.location_models_[b]._reweighting_strategy_.dispersion)
            mean = np.clip(mu, 1e-9, None)
            return stats.nbinom.cdf(np.floor(y_arr), theta, theta / (theta + mean))
        if self.loss_name_ == "tweedie":
            law = self.location_models_[b]._reweighting_strategy_
            levels = np.broadcast_to(y_arr, mu.shape)
            return np.concatenate(
                [law.cdf(levels[i : i + _CDF_ROWS], mu[i : i + _CDF_ROWS]) for i in range(0, len(mu), _CDF_ROWS)]
            )
        if self.loss_name_ == "gamma":
            phi = float(self.homoscedastic_scale_[b])
            return stats.gamma.cdf(y_arr, a=max(1.0 / phi, 1e-3), scale=np.clip(mu, 1e-9, None) * phi)
        grid = np.sort(self._param_q_grid(b, df_new, CRPS_TAUS_19), axis=1)
        return np.array([float(np.interp(y_arr[i], grid[i], CRPS_TAUS_19, left=0.0, right=1.0)) for i in range(len(df_new))])

    def _z_cdf(self, df_new: pd.DataFrame, y: Any) -> np.ndarray:
        """Linear opinion pool of the exact per-basis distribution functions, with the weights of the distributional head."""
        y_arr = np.broadcast_to(np.asarray(y, dtype=float), (len(df_new),)).astype(float)
        active = self._active_bases("distributional")
        per_basis = {b: self._basis_cdf(b, df_new, y_arr) for b in active}
        global_w = self.weights_["distributional"]
        groups = self._extract_groups(df_new)
        group_w = self.group_weights_.get("distributional", {}) if groups is not None else {}
        out = np.zeros(len(df_new), dtype=float)
        if not group_w:
            weights = np.array([float(global_w.get(b, 0.0)) for b in active])
            weights = weights / max(float(weights.sum()), 1e-12)
            for w, b in zip(weights, active):
                out += w * per_basis[b]
            return out
        for g in pd.unique(groups):
            mask = groups == g
            wg = group_w.get(g, global_w)
            weights = np.array([float(wg.get(b, 0.0)) for b in active])
            weights = weights / max(float(weights.sum()), 1e-12)
            for w, b in zip(weights, active):
                out[mask] += w * per_basis[b][mask]
        return out

    def _z_crps(self, df_new: pd.DataFrame, y: Any) -> np.ndarray:
        y_arr = np.asarray(y, dtype=float)
        active_bases = self._active_bases("distributional")
        # The closed form of the location-scale fit is in the units of its own target: with a transform inside the scale
        # head (``dist_kwargs``) those are not the units of ``y``, and the score is taken from the quantiles instead.
        if (
            len(active_bases) == 1
            and self.scale_mode_ == "heteroscedastic"
            and getattr(self.dist_models_[active_bases[0]], "_target_transform_", "none") == "none"
        ):
            df_eval = df_new if self.target_col_ in df_new.columns else df_new.assign(**{self.target_col_: y_arr})
            if df_new is df_eval and not np.array_equal(df_new[self.target_col_].to_numpy(float), y_arr):
                df_eval = df_new.assign(**{self.target_col_: y_arr})
            return np.asarray(self.dist_models_[active_bases[0]].crps(df_eval), dtype=float)
        grids = {b: self._param_q_grid(b, df_new, CRPS_TAUS_19) for b in active_bases}
        return self._blend_crps(grids, y_arr, df_new)

    def _blend_crps(self, grids: Dict[str, np.ndarray], y_arr: np.ndarray, df_new: pd.DataFrame) -> np.ndarray:
        """CRPS of the mixture of the quantile grids of the active entries; Brier score of their probabilities for a 0/1 target."""
        probabilities = None
        if self.loss_name_ == "binomial":
            probabilities = {
                b: self.location_models_[b].predict(df_new)[f"Estimated{self.target_col_}"].to_numpy(float) for b in grids
            }
        if self.aggregator_ is not None:
            return self.aggregator_.blend_crps(grids, y_arr, groups=self._extract_groups(df_new), mu_preds=probabilities)
        only = next(iter(grids))
        return oTAM(loss_name=self.loss_name_).fit_weights(
            y_arr, probabilities or {only: y_arr}, q19_val_preds=grids, distributional=True
        ).blend_crps(grids, y_arr, mu_preds=probabilities)
