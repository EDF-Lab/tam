# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""
Simultaneous Gaussian location-scale (LSS) estimation via damped joint Newton + EFS-REML.

Parameterizes the conditional Gaussian law directly on the model scale as:
    eta_mu    = mu(x)          = X_mu @ theta_mu
    eta_sigma = log(sigma^2(x)) = X_sigma @ theta_sigma

so sigma^2(x) = exp(eta_sigma) matches StaticTAM's Gamma log-link scale submodel
without any rescaling factor.

Inner step (fixed smoothing weights lambda):
    Minimizes the penalized negative log-likelihood
        L_pen(theta) = sum_i [0.5 * eta_sigma,i + 0.5 * r_i^2 * exp(-eta_sigma,i)]
                       + 0.5 * theta^T S_lambda theta
    using exact observed-Hessian Newton steps with automatic fallback to expected Fisher
    scoring (strictly SPD) whenever the observed Hessian is locally indefinite (since
    per-row det(H_i) = -0.5 * r_i^2 * exp(-2 eta_sigma,i) <= 0), paired with Armijo
    monotone step-halving.

Outer step (smoothing selection, select == "reml"):
    Minimizes the Laplace Approximate Marginal Likelihood (LAML; Wood, Pya & Safken 2016)
        V_LAML(rho) = L_pen(theta_hat) + 0.5 * log|H_lambda| - 0.5 * log|S_lambda|_+
    via LAML-safeguarded Generalized Fellner-Schall updates (Wood & Fasiolo 2017):
        lambda_k <- lambda_k * [tr(S_lambda^+ S_k) - tr(H_lambda^-1 S_k)] / (theta^T S_k theta),
    requiring only 1st and 2nd log-likelihood derivatives (no 3rd/4th derivatives).

The same model family is treated by Cole & Green (1992) for centile curves and by the GAMLSS algorithms
(Rigby & Stasinopoulos, 2005).
"""
from __future__ import annotations

import warnings
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from tam.common.utils import _balance_groups, _ensure_dummies
from . import _distributional as _dist
from ... import _reml
from ...spectrum import OffsetEffect

_TINY: float = 1e-12
_ETA_SIGMA_CLAMP: float = 20.0  # sigma in [exp(-10), exp(10)] ~= [4.5e-5, 2.2e4]
_JITTER_LADDER: Tuple[float, ...] = (0.0, 1e-11, 1e-9, 1e-7)


def _safe_spd_factor(
    H: torch.Tensor,
) -> Tuple[Callable[[torch.Tensor], torch.Tensor], torch.Tensor, float, bool]:
    """Factorize symmetric matrix H cleanly; returns (solve_fn, H_inv, logdet_H, exact_chol).

    Uses a progressive diagonal jitter ladder before falling back to eigenvalue flooring,
    preventing float64 Cholesky failures under extreme smoothing parameters (lambda ~ 1e8).
    """
    H_sym = 0.5 * (H + H.T)
    n = H_sym.shape[0]
    diag_scale = float(torch.diagonal(H_sym).abs().max().clamp_min(1.0).item())
    eye = torch.eye(n, dtype=H_sym.dtype, device=H_sym.device)

    for jitter in _JITTER_LADDER:
        cand = H_sym if jitter == 0.0 else H_sym + (jitter * diag_scale) * eye
        L, info = torch.linalg.cholesky_ex(cand)
        if int(info.item()) == 0:
            def _solve(rhs: torch.Tensor, _L: torch.Tensor = L) -> torch.Tensor:
                return torch.cholesky_solve(rhs[:, None], _L).squeeze(-1)

            H_inv = torch.cholesky_inverse(L)
            logdet = 2.0 * float(torch.sum(torch.log(torch.diagonal(L))).item())
            return _solve, H_inv, logdet, (jitter == 0.0)

    evals, evecs = torch.linalg.eigh(H_sym)
    floor = max(float(evals.abs().max().item()) * 1e-10, 1e-10)
    safe_ev = torch.clamp(evals, min=floor)

    def _solve_eig(rhs: torch.Tensor, _ev: torch.Tensor = safe_ev, _V: torch.Tensor = evecs) -> torch.Tensor:
        return _V @ ((_V.T @ rhs) / _ev)

    H_inv = (evecs / safe_ev) @ evecs.T
    logdet = float(torch.sum(torch.log(safe_ev)).item())
    return _solve_eig, H_inv, logdet, False


def _block_pinv_logdet(S_block: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """Pseudoinverse S^+ and generalized log-determinant log|S|_+ on a single head block.

    Evaluating each head (or effect) block separately avoids cross-scale eigenvalue
    threshold pollution when lambda_mu and lambda_sigma differ by many orders of magnitude.
    """
    S_sym = 0.5 * (S_block + S_block.T)
    evals, evecs = torch.linalg.eigh(S_sym)
    mx = float(evals.max().item())
    if mx <= 1e-14:
        return torch.zeros_like(S_sym), 0.0
    thresh = 1e-10 * mx
    pos = evals > thresh
    logdet = float(torch.sum(torch.log(evals[pos])).item()) if bool(pos.any()) else 0.0
    inv = torch.where(pos, 1.0 / evals.clamp_min(thresh), torch.zeros_like(evals))
    return (evecs * inv) @ evecs.T, logdet


#: <solve_joint>
def solve_joint_gaussian_lss(
    X_mu: torch.Tensor,
    P_mu_list: Sequence[torch.Tensor],
    X_sigma: torch.Tensor,
    P_sigma_list: Sequence[torch.Tensor],
    y: torch.Tensor,
    *,
    select_reml: bool = True,
    init_lambdas: Optional[Sequence[float]] = None,
    max_efs: int = 60,
    max_newton: int = 25,
    laml_tol: float = 1e-4,
    newton_tol: float = 1e-11,
    eta_sigma_clamp: float = _ETA_SIGMA_CLAMP,
    lam_bounds: Tuple[float, float] = (1e-6, 1e8),
    ridge_scale: float = 1e-9,
    S_mu_fixed: Optional[torch.Tensor] = None,
    S_sigma_fixed: Optional[torch.Tensor] = None,
) -> Dict[str, object]:
    """Simultaneous Gaussian location-scale solver (eta_mu = mu, eta_sigma = log sigma^2).

    Args:
        X_mu: Location design matrix, shape (n, d_mu), float64.
        P_mu_list: Sequence of positive semi-definite location penalty matrices, each (d_mu, d_mu).
        X_sigma: Scale design matrix, shape (n, d_sigma), float64.
        P_sigma_list: Sequence of positive semi-definite scale penalty matrices, each (d_sigma, d_sigma).
        y: Target vector on model scale, shape (n,), float64.
        select_reml: If True, optimize smoothing parameters via safeguarded EFS-LAML;
            if False, solve the joint inner Newton problem at init_lambdas.
        init_lambdas: Optional initial smoothing weights (len == len(P_mu_list) + len(P_sigma_list)).
        max_efs: Maximum outer EFS smoothing iterations.
        max_newton: Maximum inner damped Newton iterations per EFS pass.
        laml_tol: Absolute LAML convergence tolerance (log-likelihood units are scale-invariant).
        newton_tol: Relative gradient/step convergence tolerance for the inner solve.
        eta_sigma_clamp: Clamp bound on eta_sigma = log(sigma^2) during optimization.
        lam_bounds: (lam_min, lam_max) bounds on smoothing weights.
        ridge_scale: Sample-scaled diagonal ridge floor (ridge_scale * n * I) for strict SPD.
        S_mu_fixed: Part of the location penalty that carries no smoothing weight, (d_mu, d_mu).
        S_sigma_fixed: The same for the scale, (d_sigma, d_sigma).

    Returns:
        Dict with keys: theta_mu, theta_sigma, lambdas, covariance, edf_mu, edf_sigma,
        laml, log_likelihood, n_efs_iter, converged, saturated.
    """
    device = X_mu.device
    dtype = torch.float64
    X_mu = X_mu.to(device=device, dtype=dtype)
    X_sigma = X_sigma.to(device=device, dtype=dtype)
    y_t = y.reshape(-1).to(device=device, dtype=dtype)
    P_mu = [P.to(device=device, dtype=dtype) for P in P_mu_list]
    P_sig = [P.to(device=device, dtype=dtype) for P in P_sigma_list]

    n = int(y_t.shape[0])
    d_mu = int(X_mu.shape[1])
    d_sig = int(X_sigma.shape[1])
    d_tot = d_mu + d_sig
    n_mu_pen = len(P_mu)
    n_sig_pen = len(P_sig)
    n_pen = n_mu_pen + n_sig_pen
    zero_mu = torch.zeros((d_mu, d_mu), dtype=dtype, device=device)
    zero_sig = torch.zeros((d_sig, d_sig), dtype=dtype, device=device)
    fixed_mu = zero_mu if S_mu_fixed is None else S_mu_fixed.to(device=device, dtype=dtype)
    fixed_sig = zero_sig if S_sigma_fixed is None else S_sigma_fixed.to(device=device, dtype=dtype)

    ridge_val = ridge_scale * float(n)
    ridge = ridge_val * torch.eye(d_tot, dtype=dtype, device=device)

    # Warm-start: lightly regularized OLS for mu, constant log(var(r0)) for eta_sigma.
    theta = torch.zeros(d_tot, dtype=dtype, device=device)
    S_mu0 = (ridge_val * torch.eye(d_mu, dtype=dtype, device=device))
    if n_mu_pen > 0:
        S_mu0 = S_mu0 + 1e-2 * sum(P_mu)
    solve_init, _, _, _ = _safe_spd_factor(X_mu.T @ X_mu + S_mu0)
    theta[:d_mu] = solve_init(X_mu.T @ y_t)
    r0 = y_t - X_mu @ theta[:d_mu]
    var0 = float(torch.var(r0, unbiased=False).clamp_min(1e-8).item())
    # Set intercept (column 0) of scale design to log(var0); works for standard intercept-first StaticTAM.
    theta[d_mu] = float(np.clip(np.log(var0), -eta_sigma_clamp, eta_sigma_clamp))

    # Trace-ratio initial lambdas (invariant to response scale).
    if init_lambdas is not None and len(init_lambdas) == n_pen:
        lambdas = [float(np.clip(v, lam_bounds[0], lam_bounds[1])) for v in init_lambdas]
    else:
        lambdas = []
        tr_mu = float(torch.sum(X_mu * X_mu).item()) / max(var0, _TINY)
        tr_sig = 0.5 * float(torch.sum(X_sigma * X_sigma).item())
        for P in P_mu:
            tr_p = float(torch.trace(P).item())
            val = 0.05 * tr_mu / tr_p if tr_p > _TINY else 1.0
            lambdas.append(float(np.clip(val, lam_bounds[0], lam_bounds[1])))
        for P in P_sig:
            tr_p = float(torch.trace(P).item())
            val = 0.05 * tr_sig / tr_p if tr_p > _TINY else 1.0
            lambdas.append(float(np.clip(val, lam_bounds[0], lam_bounds[1])))

    def _build_S(lams: Sequence[float]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        S_mu = fixed_mu.clone()
        for lam, P in zip(lams[:n_mu_pen], P_mu):
            S_mu = S_mu + lam * P
        S_sig = fixed_sig.clone()
        for lam, P in zip(lams[n_mu_pen:], P_sig):
            S_sig = S_sig + lam * P
        S = ridge.clone()
        S[:d_mu, :d_mu] += S_mu
        S[d_mu:, d_mu:] += S_sig
        return S, S_mu, S_sig

    def _pen_nll(th: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
        eta_mu = X_mu @ th[:d_mu]
        eta_sig = (X_sigma @ th[d_mu:]).clamp(-eta_sigma_clamp, eta_sigma_clamp)
        r = y_t - eta_mu
        inv_var = torch.exp(-eta_sig)
        nll = torch.sum(0.5 * eta_sig + 0.5 * (r * r) * inv_var)
        return nll + 0.5 * (th @ S @ th)

    def _grad_and_hess(th: torch.Tensor, S: torch.Tensor, observed: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        eta_mu = X_mu @ th[:d_mu]
        eta_sig = (X_sigma @ th[d_mu:]).clamp(-eta_sigma_clamp, eta_sigma_clamp)
        r = y_t - eta_mu
        inv_var = torch.exp(-eta_sig)
        r2_w = (r * r) * inv_var

        g_mu = -r * inv_var
        g_sig = 0.5 * (1.0 - r2_w)
        grad = torch.cat([X_mu.T @ g_mu, X_sigma.T @ g_sig]) + S @ th

        if observed:
            h11 = inv_var
            h12 = r * inv_var
            h22 = 0.5 * r2_w
        else:
            h11 = inv_var
            h12 = None
            h22 = torch.full_like(inv_var, 0.5)

        H = S.clone()
        H[:d_mu, :d_mu] += X_mu.T @ (h11[:, None] * X_mu)
        if h12 is not None:
            H12 = X_mu.T @ (h12[:, None] * X_sigma)
            H[:d_mu, d_mu:] += H12
            H[d_mu:, :d_mu] += H12.T
        H[d_mu:, d_mu:] += X_sigma.T @ (h22[:, None] * X_sigma)
        return grad, H

    def _inner_solve(th: torch.Tensor, S: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        obj = _pen_nll(th, S)
        for _ in range(max_newton):
            grad, H_obs = _grad_and_hess(th, S, observed=True)
            if float(grad.abs().max().item()) < newton_tol * max(1.0, float(obj.abs().item())):
                break
            solve_obs, _, _, exact = _safe_spd_factor(H_obs)
            step = solve_obs(grad)
            # Fall back to strictly SPD expected Fisher step if observed Hessian was indefinite or non-descent.
            if (not exact) or float(torch.dot(grad, step).item()) <= 0.0:
                _, H_f = _grad_and_hess(th, S, observed=False)
                solve_f, _, _, _ = _safe_spd_factor(H_f)
                step = solve_f(grad)

            alpha = 1.0
            improved = False
            for _ in range(20):
                th_new = th - alpha * step
                obj_new = _pen_nll(th_new, S)
                if torch.isfinite(obj_new) and obj_new <= obj + 1e-12 * abs(float(obj.item())):
                    th, obj = th_new, obj_new
                    improved = True
                    break
                alpha *= 0.5
            if (not improved) or float((alpha * step).norm().item()) < newton_tol * max(1.0, float(th.norm().item())):
                break
        return th, obj

    def _eval_laml(
        th: torch.Tensor, lams: Sequence[float]
    ) -> Tuple[float, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        S, S_mu, S_sig = _build_S(lams)
        th, obj = _inner_solve(th, S)
        _, H_obs = _grad_and_hess(th, S, observed=True)
        _, H_inv, logdet_H, exact = _safe_spd_factor(H_obs)
        if not exact:
            _, H_f = _grad_and_hess(th, S, observed=False)
            _, H_inv, logdet_H, _ = _safe_spd_factor(H_f)
        S_mu_pinv, ld_mu = _block_pinv_logdet(S_mu)
        S_sig_pinv, ld_sig = _block_pinv_logdet(S_sig)
        laml = float(obj.item()) + 0.5 * logdet_H - 0.5 * (ld_mu + ld_sig)
        return laml, th, H_inv, S_mu_pinv, S_sig_pinv, S

    state = None  # the evaluation at ``lambdas``, once a smoothing step has accepted it
    if (not select_reml) or n_pen == 0:
        laml, theta, H_inv, _, _, S = _eval_laml(theta, lambdas)
        best_laml, best_theta, best_lams = laml, theta.clone(), list(lambdas)
        n_efs_done, converged = 0, True
    else:
        prev_laml = np.inf
        best_state: Optional[Tuple[float, torch.Tensor, List[float]]] = None
        converged = False
        n_efs_done = 0

        for efs_it in range(max_efs):
            n_efs_done = efs_it + 1
            laml, theta, H_inv, S_mu_pinv, S_sig_pinv, _ = _eval_laml(theta, lambdas) if state is None else state
            if best_state is None or laml < best_state[0]:
                best_state = (laml, theta.clone(), list(lambdas))

            if efs_it > 0 and abs(prev_laml - laml) < laml_tol:
                converged = True
                break
            prev_laml = laml

            # Wood & Fasiolo (2017) Generalized Fellner-Schall update per penalty block.
            cand_lams = list(lambdas)
            for k, P_k in enumerate(P_mu):
                lam_k = lambdas[k]
                tr_S = float(torch.sum(S_mu_pinv * P_k).item()) * lam_k
                tr_H = float(torch.sum(H_inv[:d_mu, :d_mu] * P_k).item()) * lam_k
                quad = float((theta[:d_mu] @ P_k @ theta[:d_mu]).item()) * lam_k
                num = tr_S - tr_H
                if num > 1e-10:
                    log_step = float(np.clip(np.log(max(num / max(quad, 1e-16), 1e-12)), -5.0, 5.0))
                    cand_lams[k] = float(np.clip(lam_k * np.exp(log_step), lam_bounds[0], lam_bounds[1]))

            for j, P_j in enumerate(P_sig):
                idx = n_mu_pen + j
                lam_j = lambdas[idx]
                tr_S = float(torch.sum(S_sig_pinv * P_j).item()) * lam_j
                tr_H = float(torch.sum(H_inv[d_mu:, d_mu:] * P_j).item()) * lam_j
                quad = float((theta[d_mu:] @ P_j @ theta[d_mu:]).item()) * lam_j
                num = tr_S - tr_H
                if num > 1e-10:
                    log_step = float(np.clip(np.log(max(num / max(quad, 1e-16), 1e-12)), -5.0, 5.0))
                    cand_lams[idx] = float(np.clip(lam_j * np.exp(log_step), lam_bounds[0], lam_bounds[1]))

            # Safeguarded EFS step-halving on LAML.
            trial = _eval_laml(theta, cand_lams)
            if np.isfinite(trial[0]) and trial[0] <= laml + 1e-6:
                lambdas, theta, state = cand_lams, trial[1], trial
            else:
                log_old = np.log(np.asarray(lambdas, dtype=float))
                log_new = np.log(np.asarray(cand_lams, dtype=float))
                accepted = False
                for frac in (0.5, 0.25, 0.125):
                    trial_lams = np.exp(log_old + frac * (log_new - log_old)).tolist()
                    trial = _eval_laml(theta, trial_lams)
                    if np.isfinite(trial[0]) and trial[0] <= laml + 1e-6:
                        lambdas, theta, state = trial_lams, trial[1], trial
                        accepted = True
                        break
                if not accepted:
                    converged = True
                    break

        assert best_state is not None
        best_laml, best_theta, best_lams = best_state

    # Final posterior covariance (Bayesian V_theta = H_lambda^-1) and per-head EDFs.
    S_final, _, _ = _build_S(best_lams)
    _, H_f = _grad_and_hess(best_theta, S_final, observed=False)
    _, V_theta, _, _ = _safe_spd_factor(H_f)
    F_hat = V_theta @ (H_f - S_final)
    edf_mu = float(torch.trace(F_hat[:d_mu, :d_mu]).item())
    edf_sig = float(torch.trace(F_hat[d_mu:, d_mu:]).item())

    eta_mu_fit = X_mu @ best_theta[:d_mu]
    eta_sig_raw = X_sigma @ best_theta[d_mu:]
    saturated = bool((eta_sig_raw.abs() >= eta_sigma_clamp - 1e-6).any().item())
    eta_sig_fit = eta_sig_raw.clamp(-eta_sigma_clamp, eta_sigma_clamp)
    r_fit = y_t - eta_mu_fit
    log_lik = float(
        (-0.5 * n * np.log(2.0 * np.pi)
         - torch.sum(0.5 * eta_sig_fit + 0.5 * (r_fit * r_fit) * torch.exp(-eta_sig_fit))).item()
    )

    return {
        "theta_mu": best_theta[:d_mu].detach().cpu(),
        "theta_sigma": best_theta[d_mu:].detach().cpu(),
        "lambdas": best_lams,
        "covariance": V_theta.detach().cpu().numpy(),
        "edf_mu": edf_mu,
        "edf_sigma": edf_sig,
        "laml": float(best_laml),
        "log_likelihood": log_lik,
        "n_efs_iter": n_efs_done,
        "converged": converged,
        "saturated": saturated,
    }
#: </solve_joint>


def design_and_penalties(submodel, working: pd.DataFrame):
    """Design matrix, one unit penalty block per smoothing coordinate and the fixed penalty of a fitted sub-model.

    The blocks are those of the REML search of the engine (``PenaltyBasis``), in the units of ``submodel._build_penalty_matrix()``
    (without the factor ``n``). Returns ``(X, y, offset, blocks, constant, coordinates)`` where ``coordinates[i]`` is the position,
    among the smoothing coordinates of the effects, of ``blocks[i]`` (coordinates whose block is zero are left out).
    """
    dummied = _ensure_dummies(working.copy(), submodel.group_col_, submodel.date_col_)
    _, balanced = _balance_groups(dummied, submodel.group_col_, submodel.date_col_, method="drop")
    x_tensor, y_tensor, _ = submodel._prepare_data(balanced, target_col=submodel.target_col_)
    if x_tensor.shape[0] != 1:
        raise NotImplementedError("solver='joint_efs' supports a single group; fit without group_col or use solver='decoupled'.")
    X = submodel._build_design_matrix(x_tensor).squeeze(0).to(torch.float64).cpu()
    y = y_tensor.reshape(-1).to(torch.float64).cpu()
    offset = submodel._offset_of(x_tensor)
    offset = None if offset is None else offset.reshape(-1).to(torch.float64).cpu()
    basis = _reml.PenaltyBasis(submodel.effects_list_)
    widths = [effect.get_n_coeffs() for effect in submodel.effects_list_]
    intercepts = {sum(widths[:i]) for i, effect in enumerate(submodel.effects_list_) if isinstance(effect, OffsetEffect)}
    d_total = int(X.shape[1])
    blocks: List[torch.Tensor] = []
    coordinates: List[int] = []
    for position, (begin, end, q) in enumerate(basis.blocks):
        if begin in intercepts or float(q.abs().max()) <= _TINY:
            continue  # the intercepts are not penalised: the joint solve runs on the centred target
        full = torch.zeros((d_total, d_total), dtype=torch.float64)
        full[begin:end, begin:end] = q
        blocks.append(full)
        coordinates.append(position)
    return X, y, offset, blocks, basis.constant.clone(), coordinates


def _set_coordinates(submodel, values: Dict[int, float]) -> None:
    """Write smoothing weights (engine units) at the given positions among the coordinates of the effects."""
    position = 0
    for effect in submodel.effects_list_:
        current = [float(v) for v in effect.penalty_coordinates()]
        new = [values.get(position + i, v) for i, v in enumerate(current)]
        if new != current:
            effect.set_penalty_coordinates(new)
        position += len(current)


def _constant_column(X: torch.Tensor, head: str) -> Tuple[int, float]:
    spread = X.max(dim=0).values - X.min(dim=0).values
    for j in torch.nonzero(spread.abs() <= 1e-12).reshape(-1).tolist():
        if abs(float(X[0, j])) > 1e-12:
            return j, float(X[0, j])
    raise ValueError(f"solver='joint_efs' needs an intercept in the {head} formula.")


#: <fit_joint_efs>
def fit_joint_efs(model, working: pd.DataFrame, select: str = "reml"):
    """Fit a distributional StaticTAM simultaneously via damped joint Newton + EFS-REML.

    The two sub-models are first fitted as in the decoupled schedule, so that the feature normalisers and the knots are
    the same; the joint solve then replaces their coefficients. It runs on the standardised target, and its results are
    returned in the units of the target. With ``select="reml"`` the smoothing weights of the effects are updated; with
    ``select="fixed"`` those of the formulas are used, converted with the residual variance of the first location fit.
    """
    if str(model._location_loss_).lower() not in ("l2", "gaussian", "normal"):
        raise ValueError(f"solver='joint_efs' needs a Gaussian ('l2') location head; got {model._location_loss_!r}.")
    if model._scale_loss_ != "gamma":
        raise ValueError(f"solver='joint_efs' needs the Gamma scale head (loss={{'sigma': 'gamma'}}); got {model._scale_loss_!r}.")
    if select not in ("fixed", "reml"):
        raise ValueError(f"solver='joint_efs' selects the smoothing with 'reml' or keeps it ('fixed'); got {select!r}.")

    loc_alpha = model._location_alpha_p_ if model._location_alpha_p_ is not None else model.default_alpha_p_
    loc_sub = _dist._build_location_submodel(model, loc_alpha).fit(working)
    residual = working["__mu__"].to_numpy(dtype=float) - _dist._estimated(loc_sub.predict(working), "__mu__")
    working["__sigma__"] = np.clip(residual ** 2, _TINY, None)
    scale_sub = _dist._build_scale_submodel(model).fit(working)
    if getattr(scale_sub, "_offset_features_", None):
        raise NotImplementedError("solver='joint_efs' does not take an offset(...) in the scale formula.")

    X_mu, y, offset, P_mu, C_mu, coords_mu = design_and_penalties(loc_sub, working)
    X_sig, _, _, P_sig, C_sig, coords_sig = design_and_penalties(scale_sub, working)
    n = int(y.shape[0])
    if offset is not None:
        y = y - offset
    col_mu, value_mu = _constant_column(X_mu, "location")
    col_sig, value_sig = _constant_column(X_sig, "scale")
    centre, spread = float(y.mean()), float(y.std(unbiased=False))
    spread = spread if spread > 0.0 else 1.0
    y_std = (y - centre) / spread

    # the engine solves (Phi'Phi + n P) for the location and, in Fisher scoring, (Phi'Phi / 2 + n P / 2) for the Gamma scale
    first = float(np.var(residual)) / spread ** 2
    first = max(first, 1e-8)
    init = None
    if select == "fixed":
        weights_mu = [float(v) for e in loc_sub.effects_list_ for v in e.penalty_coordinates()]
        weights_sig = [float(v) for e in scale_sub.effects_list_ for v in e.penalty_coordinates()]
        init = [n * weights_mu[c] / first for c in coords_mu] + [0.5 * n * weights_sig[c] for c in coords_sig]
    # the columns of the solve are intercept first
    order_mu = [col_mu] + [j for j in range(X_mu.shape[1]) if j != col_mu]
    order_sig = [col_sig] + [j for j in range(X_sig.shape[1]) if j != col_sig]
    scaled_mu, scaled_sig = X_mu[:, order_mu].clone(), X_sig[:, order_sig].clone()
    scaled_mu[:, 0] /= value_mu
    scaled_sig[:, 0] /= value_sig

    def _reorder(P, order):
        return P[order][:, order]

    res = solve_joint_gaussian_lss(
        scaled_mu, [_reorder(P, order_mu) for P in P_mu], scaled_sig, [_reorder(P, order_sig) for P in P_sig], y_std,
        select_reml=(select == "reml"), init_lambdas=init, lam_bounds=(1e-6, 1e8) if select == "reml" else (0.0, np.inf),
        S_mu_fixed=n * _reorder(C_mu, order_mu) / first, S_sigma_fixed=0.5 * n * _reorder(C_sig, order_sig),
    )

    def _restore(values: torch.Tensor, order, constant_value: float, factor: float, shift: float) -> torch.Tensor:
        theta = torch.empty_like(values)
        theta[order] = values * factor
        theta[order[0]] = (float(values[0]) * factor + shift) / constant_value
        return theta

    theta_mu = _restore(res["theta_mu"], order_mu, value_mu, spread, centre)
    theta_sig = _restore(res["theta_sigma"], order_sig, value_sig, 1.0, 2.0 * np.log(spread))
    for sub_model, theta in ((loc_sub, theta_mu), (scale_sub, theta_sig)):
        sub_model.coefficients_ = theta.reshape(sub_model.coefficients_.shape).to(
            dtype=sub_model.coefficients_.dtype, device=sub_model.coefficients_.device
        )

    scale_sub._irls_status_ = None  # the record of the initial Gamma fit does not describe the joint coefficients
    n_mu = len(P_mu)
    lambdas = [lam / spread ** 2 for lam in res["lambdas"][:n_mu]] + list(res["lambdas"][n_mu:])
    positions = np.argsort(order_mu + [len(order_mu) + j for j in order_sig])
    scales = np.r_[np.full(len(order_mu), spread), np.ones(len(order_sig))]
    scales[col_mu] /= value_mu
    scales[len(order_mu) + col_sig] /= value_sig
    covariance = res["covariance"][np.ix_(positions, positions)] * np.outer(scales, scales)
    null_mu = len(order_mu) - int(np.linalg.matrix_rank(sum(P_mu).numpy())) if P_mu else len(order_mu)

    model._location_submodel_, model._scale_submodel_ = loc_sub, scale_sub
    shift = 2.0 * np.log(spread)  # the bound of the solve applies to log sigma^2 of the standardised target
    eta_sig = (X_sig @ theta_sig - shift).clamp(-_ETA_SIGMA_CLAMP, _ETA_SIGMA_CLAMP) + shift
    weights = _dist.InverseVarianceWeights(scale_sub, model._scale_loss_, float(torch.exp(-eta_sig).mean()))
    loc_sub._weight_col_, loc_sub._weight_function_ = "__w__", weights
    # in the units of the engine, so that the weighted fit and the leverage of the sub-models match the joint solve
    _set_coordinates(loc_sub, {c: lam / (n * weights.mean_inverse) for c, lam in zip(coords_mu, lambdas[:n_mu])})
    _set_coordinates(scale_sub, {c: 2.0 * lam / n for c, lam in zip(coords_sig, lambdas[n_mu:])})
    if select == "reml":
        loc_sub.smoothing_criterion_ = scale_sub.smoothing_criterion_ = "reml"
        for effect in (*loc_sub.effects_list_, *scale_sub.effects_list_):
            effect._reml_fitted = True  # the same slopes outside the training range as after a decoupled REML fit

    model.joint_covariance_ = covariance
    model.joint_edf_mu_ = float(res["edf_mu"])
    model.joint_edf_sigma_ = float(res["edf_sigma"])
    model.joint_lambdas_ = [float(v) for v in lambdas]
    model.joint_laml_ = float(res["laml"] + (n - null_mu) * np.log(spread))
    model.joint_n_iter_ = int(res["n_efs_iter"])
    model.converged_ = bool(res["converged"])
    model._scale_saturated_ = bool(res["saturated"])

    mu_hat = _dist._estimated(loc_sub.predict(working), "__mu__")
    residual = working["__mu__"].to_numpy(dtype=float) - mu_hat
    model._global_scale_variance_ = float(np.mean(np.clip(residual ** 2, _TINY, None)))
    model.tail_family_ = None
    _, sigma_hat = _dist.mu_sigma(model, working)
    _dist.fit_tail_family(model, residual / sigma_hat)
    model.log_likelihood_ = _dist._log_likelihood(model, working, residual)
    model.n_refits_ = 0
    model.refit_history_ = [{
        "solver": "joint_efs", "n_efs_iter": model.joint_n_iter_, "laml": model.joint_laml_, "edf_mu": model.joint_edf_mu_,
        "edf_sigma": model.joint_edf_sigma_, "converged": model.converged_, "saturated": model._scale_saturated_,
    }]
    if not model.converged_:
        warnings.warn(
            f"solver='joint_efs' did not meet its tolerance in {model.joint_n_iter_} smoothing iteration(s); "
            "the iterate with the lowest criterion is kept.",
            UserWarning, stacklevel=3,
        )
    return model
#: </fit_joint_efs>
