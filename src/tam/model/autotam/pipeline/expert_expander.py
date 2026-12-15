# SPDX-FileCopyrightText: 2025-2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-FileContributor: Amaury Durand
# SPDX-License-Identifier: LGPL-3.0-or-later

"""
Expert Expander for Automated TAM (AutoTAM).

Expands the top formulas from each evolutionary island into full 
static and dynamic state-spaces, including Kalman Filters and 
Adaptive Error Correction Models (ECMs).
"""

#: <expert_expander_imports>
import logging
import pandas as pd
import numpy as np
from tam.evaluation.metrics import deviance_metric
import datetime
import re
from tam.model.autotam.tokens import formula_columns

HIGH_SNR_R2 = 0.92   # cross-validated R2 above which a champion also gets more knots and an adaptive penalty (strong_regularization)
from tam.model.autotam.expert_ids import identifier_of
from typing import Dict, Any, Tuple, List
from .context import PipelineContext
from tam.common.utils import parse_formula_to_terms
from tam.model.autotam.parser import canonicalize_term
from tam.model.additive import StaticTAM
from tam.model.kalman import KalmanTAM
from tam.model.adaptative import AdaptiveTAM
from tam.model.autotam.failures import log_failure
from tam.model.autotam.alignment import aligned_values
from tam.model.autotam.native_quantiles import NativeQuantileExpert
from tam.model.autotam.effect_groups import HOLIDAY_FLAGS, calendar_flags, group_columns, with_effect_groups
from tam.model.autotam.quantile_loss import is_wql, parse_levels, wql
from tam.model.autotam.search_preset import FAST_ADAPTIVE_WINDOW_COUNT, FAST_KALMAN_RATE_COUNT, VARIANT_KALMAN_RATES, VARIANT_WINDOW_PERIODS

logger = logging.getLogger(__name__)
#: </expert_expander_imports>

#: <expert_expander_kalman_formula>
def kalman_formula_from_effects(target: str, effect_columns: List[str]) -> str:
    """Builds the state formula of a KalmanTAM expert from the effect columns of its base model.

    The filter tracks one coefficient per effect of the base model, so the formula holds one linear
    term ``l(effect_...)`` per column returned by the base model's ``decompose_prediction``. The
    formula grammar accepts function terms only, and an intercept is already carried by the
    ``effect_offset`` column.

    Args:
        target: Name of the target column.
        effect_columns: Names of the ``effect_`` columns of the base model.

    Returns:
        The formula string, for example ``y ~ l(effect_offset) + l(effect_x1)``.
    """
    return f"{target} ~ " + " + ".join(f"l({column})" for column in effect_columns)
#: </expert_expander_kalman_formula>

#: <expert_expander_kalman_name>
def kalman_expert_name(process_noise_var: float, prefix: str) -> str:
    """Name of the Kalman expert of one process-noise rate, safe inside a formula.

    The ensemble stage writes every expert into a formula (``y ~ l(<name>) + ...``) and reads its weight back by that name.
    A ``-`` (the exponent of ``8.9e-05``) or a ``+`` would be read as an operator and the weight of the expert would be lost,
    so every character that is not a letter or a digit becomes an underscore. A name that was already safe is unchanged.

    Args:
        process_noise_var: The process-noise variance of the expert.
        prefix: The island and rank the base formula comes from.

    Returns:
        The name, for example ``Kalman_0_001_Island_R1`` or ``Kalman_8_86e_05_Island_R1``.
    """
    return f"Kalman_{re.sub(r'[^0-9A-Za-z]', '_', str(process_noise_var))}_{prefix}"
#: </expert_expander_kalman_name>

#: <expert_expander_grid_fold>
def grid_search_fold(cv_folds: List[Tuple[pd.DataFrame, pd.DataFrame]], df_fit: pd.DataFrame, df_dev: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fold on which a grid-search expert chooses its hyperparameters.

    The folds of a time series are expanding windows: the first one is the oldest and shortest period, the last one
    the period closest to the test rows. The choice is made on the last fold; the chosen model is then scored on every fold.

    Args:
        cv_folds: Cross-validation folds, each a ``(train, validation)`` pair, oldest first.
        df_fit: Fit rows, used when there are no folds.
        df_dev: Development rows, used when there are no folds.

    Returns:
        The ``(train, validation)`` pair the grid search is fitted and scored on.
    """
    return cv_folds[-1] if cv_folds else (df_fit, df_dev)
#: </expert_expander_grid_fold>

#: <expert_expander_class>
class ExpertExpander:
    """Expands every island's top formulas into full static and dynamic state-spaces."""
    
#: <expert_expander_init>
    def __init__(self, expansions: Dict[str, bool] = None):
        self.expansions = expansions or {"prior": True, "autofit": True, "kalman": True, "adaptive": True, "grid": False}
#: </expert_expander_init>

#: <expert_expander_metric_calculator>
    def _calculate_error(self, y_true: np.ndarray, y_pred: np.ndarray, metric: str) -> float:
        """
        Calculates the error between true values and predictions based on the chosen metric.
        """
        mask = ~np.isnan(y_pred) & ~np.isnan(y_true)
        if mask.sum() == 0:
            return float('inf')
        
        y_t, y_p = y_true[mask], y_pred[mask]
        if is_wql(metric):
            return wql(y_t, y_p, parse_levels(metric))
        
        if metric.lower() == 'rmse':
            return np.sqrt(np.mean((y_t - y_p)**2))
        elif metric.lower() == 'mae':
            return np.mean(np.abs(y_t - y_p))
        elif metric.lower() == 'mape':
            denom = np.abs(y_t)
            denom[denom == 0] = 1e-9
            return np.mean(np.abs((y_t - y_p) / denom)) * 100.0
        elif deviance_metric(metric, y_t, y_p) is not None:
            return deviance_metric(metric, y_t, y_p)
        else:
            return np.sqrt(np.mean((y_t - y_p)**2))
#: </expert_expander_metric_calculator>

#: <expert_expander_helpers>
    def _evaluate_model_cv(self, model, cv_folds, target_col, metric='rmse'):
        """Helper to calculate the Mean CV Score for a static base model."""
        scores = []
        for fold_index, (fold_train, fold_val) in enumerate(cv_folds):
            try:
                preds = aligned_values(model.predict(fold_val), fold_val, f"Estimated{target_col}", getattr(model, "date_col_", None),
                                       getattr(model, "group_col_", None))
                y_true = fold_val[target_col].values
                score = self._calculate_error(y_true, preds, metric)
                scores.append(score)
            except Exception as exc:
                # The expert stays in the search with an infinite score, but the failure is reported instead of hidden.
                logger.warning(
                    "CV evaluation failed on fold %d for expert %r: %s: %s",
                    fold_index, getattr(model, "formula_", type(model).__name__), type(exc).__name__, exc,
                )
                scores.append(float('inf'))
        return np.mean(scores) if scores else float('inf')
#: </expert_expander_helpers>

#: <expert_expander_generate>
    def generate_experts(self, island_champions: Dict[str, List[str]], ctx: PipelineContext, test_log: list, reporter) -> Dict[str, Any]:
        """
        Takes the best basic formulas and expands them into a diverse pool of 
        fully configured static and online-adaptive models.
        """
        candidate_pool = {}
        
        dfs_to_concat = [ctx.df_fit, ctx.df_dev]
        if ctx.df_val is not None: 
            dfs_to_concat.append(ctx.df_val)
        df_cont_all = pd.concat(dfs_to_concat)
        
        logger.info(f"ExpertExpander: Exploding {sum(len(f) for f in island_champions.values())} Formulas into Dynamic States...")

        global_best_static = None
        global_best_cv = float('inf')
        opt_metric = getattr(ctx, 'optimization_metric', 'rmse')

        for island_name, base_formulas in island_champions.items():
            for rank, base_form in enumerate(base_formulas, 1):
                prefix = f"{island_name}_R{rank}"
                try:
                    req_cols = sorted(set(formula_columns(base_form, df_cont_all.columns)))
                    if ctx.target not in req_cols: 
                        req_cols.append(ctx.target)
                    
                    # .loc and dropna each return a new frame and the models copy their input, so a
                    # further .copy() only duplicated the fit block once per champion formula.
                    df_fit_clean = df_cont_all.loc[ctx.df_fit.index.intersection(df_cont_all.index)].dropna(subset=req_cols)
                    n_samples = len(df_fit_clean)

                    m_prior, m_auto, m_grid = None, None, None

                    if self.expansions.get("prior"):
                        try:
                            m_prior = StaticTAM(formula=base_form, group_col=ctx.group_col, date_col=ctx.date_col)
                            m_prior.fit(df_fit_clean)
                            cv_score = self._evaluate_model_cv(m_prior, ctx.cv_folds, ctx.target, metric=opt_metric)
                            comp = ctx.estimate_complexity(base_form)
                            pen_score = ctx.penalize_score(cv_score, base_form, n_samples)
                            name = f"Static_{prefix}_Prior"
                            candidate_pool[name] = {"type": "static", "model": m_prior, "island": island_name, "cv_rmse": cv_score}
                            self._log_test(test_log, name, "StaticTAM_priors", base_form, "Unpenalized_Ridge", cv_score, pen_score, comp)
                        except Exception as exc:
                            log_failure(logger, f"Prior-based expert of {prefix}", exc, base_form)

                    if self.expansions.get("autofit"):
                        try:
                            m_auto = StaticTAM(formula=base_form, group_col=ctx.group_col, date_col=ctx.date_col)
                            m_auto.auto_fit(df_fit_clean, **self._criterion(ctx))
                            cv_score = self._evaluate_model_cv(m_auto, ctx.cv_folds, ctx.target, metric=opt_metric)
                            comp = ctx.estimate_complexity(base_form)
                            pen_score = ctx.penalize_score(cv_score, base_form, n_samples)
                            name = f"Static_{prefix}_Auto"
                            candidate_pool[name] = {"type": "static", "model": m_auto, "island": island_name, "cv_rmse": cv_score}
                            self._log_test(test_log, name, "StaticTAM_gcv", base_form, "GCV_Auto_Penalized", cv_score, pen_score, comp)
                        except Exception as exc:
                            log_failure(logger, f"Auto-fit expert of {prefix}", exc, base_form)

                    if self.expansions.get("grid"):
                        try:
                            _, parsed_base = parse_formula_to_terms(base_form)
                            tokenized_terms, local_grid_config = [], {}
                            for term in parsed_base:
                                eff_type, term_feat = term['type'], term['feature']
                                if eff_type == "te" or term_feat == "interaction":
                                    tokenized_terms.append(canonicalize_term(term))
                                    continue
                                feat_space = ctx.search_space.get(term_feat, {}).get("grids", {}).get(eff_type, {})
                                term_params = []
                                for p_name, p_val in term.get('params', {}).items():
                                    if str(p_name).startswith("__"):
                                        continue
                                    if p_name in feat_space and isinstance(feat_space[p_name], list) and len(feat_space[p_name]) > 1:
                                        token_name = f"grid_{p_name}_{term_feat}_{eff_type}"
                                        term_params.append(f"{p_name}='{token_name}'")
                                        local_grid_config[token_name] = feat_space[p_name]
                                    else:
                                        term_params.append(f"{p_name}='{p_val}'" if isinstance(p_val, str) else f"{p_name}={p_val}")
                                params_str = ", ".join(term_params)
                                tokenized_terms.append(f"{eff_type}({term_feat}, {params_str})" if params_str else f"{eff_type}({term_feat})")
                            
                            if local_grid_config:
                                tokenized_form = f"{ctx.target} ~ " + " + ".join(tokenized_terms)
                                m_grid_template = StaticTAM(formula=tokenized_form, group_col=ctx.group_col, date_col=ctx.date_col)
                                
                                data_train, data_val = grid_search_fold(ctx.cv_folds, df_fit_clean, ctx.df_dev)
                                m_grid = m_grid_template.grid_search_fit(data_train, data_val, grid_search_config=local_grid_config)
                                cv_score = self._evaluate_model_cv(m_grid, ctx.cv_folds, ctx.target, metric=opt_metric)
                                comp = ctx.estimate_complexity(tokenized_form)
                                pen_score = ctx.penalize_score(cv_score, tokenized_form, n_samples)
                                
                                name = f"Static_{prefix}_Grid"
                                candidate_pool[name] = {"type": "static", "model": m_grid, "island": island_name, "cv_rmse": cv_score}
                                self._log_test(test_log, name, "StaticTAM_grid", tokenized_form, str(local_grid_config), cv_score, pen_score, comp)
                        except Exception as exc:
                            log_failure(logger, f"Grid-search expert of {prefix}", exc, base_form)

                    if ctx.strong_regularization:
                        self._high_snr_experts(candidate_pool, test_log, ctx, prefix, island_name, base_form, df_fit_clean, n_samples, opt_metric)

                    if ctx.transform_experts:
                        self._transform_experts(candidate_pool, test_log, ctx, prefix, island_name, base_form, df_fit_clean, n_samples, opt_metric)

                    best_static_model, best_static_cv, min_penalized_cv = None, float('inf'), float('inf')
                    
                    for name, c_dict in candidate_pool.items():
                        if prefix in name:
                            raw_cv = c_dict.get("cv_rmse", float('inf'))
                            current_formula = getattr(c_dict["model"], 'formula_', base_form)
                            penalized_cv = ctx.penalize_score(raw_cv, str(current_formula), n_samples)
                            if penalized_cv < min_penalized_cv:
                                min_penalized_cv = penalized_cv
                                best_static_cv = raw_cv
                                best_static_model = c_dict["model"]

                    if not best_static_model: 
                        continue

                    for loss in ctx.family_losses:
                        try:
                            m_family = StaticTAM(formula=base_form, group_col=ctx.group_col, date_col=ctx.date_col, loss=loss)
                            m_family.fit(df_fit_clean)
                            cv_score = self._evaluate_model_cv(m_family, ctx.cv_folds, ctx.target, metric=opt_metric)
                            if not np.isfinite(cv_score):
                                continue
                            name = f"Static_{prefix}_Family_{loss}"
                            candidate_pool[name] = {"type": "static", "model": m_family, "island": island_name, "cv_rmse": cv_score}
                            self._log_test(test_log, name, f"StaticTAM_{loss}", base_form, f"loss={loss}", cv_score,
                                           ctx.penalize_score(cv_score, base_form, n_samples), ctx.estimate_complexity(base_form))
                        except Exception as exc:
                            log_failure(logger, f"Family expert ({loss}) of {prefix}", exc, base_form)
                        if self.expansions.get("autofit"):
                            try:   # the smoothing parameters chosen by the working-weight GCV of the family, as the Gaussian auto_fit expert does
                                m_family_auto = StaticTAM(formula=base_form, group_col=ctx.group_col, date_col=ctx.date_col, loss=loss)
                                m_family_auto.auto_fit(df_fit_clean, **self._criterion(ctx))
                                cv_auto = self._evaluate_model_cv(m_family_auto, ctx.cv_folds, ctx.target, metric=opt_metric)
                                if np.isfinite(cv_auto):
                                    name = f"Static_{prefix}_FamilyAuto_{loss}"
                                    candidate_pool[name] = {"type": "static", "model": m_family_auto, "island": island_name, "cv_rmse": cv_auto}
                                    self._log_test(test_log, name, f"StaticTAM_{loss}_gcv", base_form, f"loss={loss}", cv_auto,
                                                   ctx.penalize_score(cv_auto, base_form, n_samples), ctx.estimate_complexity(base_form))
                            except Exception as exc:
                                log_failure(logger, f"Auto-fitted family expert ({loss}) of {prefix}", exc, base_form)
                    
                    if best_static_cv < global_best_cv:
                        global_best_cv = best_static_cv
                        global_best_static = best_static_model

                    family_base = self._best_family(candidate_pool, prefix, best_static_cv) if ctx.family_adaptive and self.expansions.get("adaptive") else None

                    if ctx.dynamic_top is not None and rank > ctx.dynamic_top:
                        continue   # the dynamic experts (Kalman, adaptive) are the cost of a fit: only the best champions of each island get them

                    try:
                        d_meta = self._prepare_meta_learning_data(df_cont_all, best_static_model, ctx)

                        if self.expansions.get("kalman"):
                            base_effects = [c for c in best_static_model.decompose_prediction(df_fit_clean).columns if c.startswith("effect_")]
                            dynamic_formula = kalman_formula_from_effects(ctx.target, base_effects)
                            combined_formula = f"{dynamic_formula} + {getattr(best_static_model, 'formula_', '')}"
                            comp = ctx.estimate_complexity(combined_formula)
                            pen_score = ctx.penalize_score(best_static_cv, combined_formula, n_samples)
                            
                            obs_noise = getattr(ctx, "kalman_priors", {}).get("observation_noise_var", 0.1)
                            p_init = getattr(ctx, "kalman_priors", {}).get("P_init_diag", 1.0)
                            offset_boost = getattr(ctx, "kalman_priors", {}).get("offset_boost", 100.0)
                            
                            dynamic_rates = [0, obs_noise * 1e-4, obs_noise * 1e-2, obs_noise, obs_noise * 10, obs_noise * 100]
                            if ctx.fast_search:
                                dynamic_rates = [0, obs_noise * 1e-2, obs_noise][:FAST_KALMAN_RATE_COUNT]
                            if ctx.online_variants:
                                known = {float(r) for r in dynamic_rates}
                                dynamic_rates = list(dynamic_rates) + [r for r in VARIANT_KALMAN_RATES if r not in known]
                            
                            for rate in dynamic_rates:
                                try:
                                    kalman = KalmanTAM(
                                        base_model=best_static_model, kalman_formula=dynamic_formula, date_col=ctx.date_col,
                                        horizon_steps=ctx.inferred_horizon, 
                                        offset_boost=offset_boost, 
                                        process_noise_var=rate, 
                                        observation_noise_var=obs_noise, 
                                        P_init_diag=p_init
                                    )
                                    params = {
                                        "offset_boost": offset_boost, 
                                        "process_noise_var": rate, 
                                        "observation_noise_var": obs_noise, 
                                        "P_init_diag": p_init
                                    }
                                    name_kalman = kalman_expert_name(rate, prefix)
                                    candidate_pool[name_kalman] = {"type": "kalman", "model": kalman, "params": params, "island": island_name, "dynamic_formula": dynamic_formula, "cv_rmse": best_static_cv}
                                    self._log_test(test_log, name_kalman, "KalmanTAM", dynamic_formula, str(params), best_static_cv, pen_score, comp)
                                except Exception as exc:
                                    log_failure(logger, f"KalmanTAM expert (process noise {rate}) of {prefix}", exc, dynamic_formula)

                        if self.expansions.get("adaptive"):
                            lag_cols = [c for c in d_meta.columns if f"Residual{ctx.target}_lag_" in c]
                            effect_cols = [c for c in d_meta.columns if c.startswith("effect_")]
                            formulas_to_test = {}
                            if lag_cols: 
                                formulas_to_test["AR_Only"] = f"Residual{ctx.target} ~ " + " + ".join([f"l({c})" for c in lag_cols])
                            if effect_cols: 
                                formulas_to_test["Effects_Only"] = f"Residual{ctx.target} ~ " + " + ".join([f"l({c})" for c in effect_cols])
                            if lag_cols and effect_cols: 
                                formulas_to_test["Full_ECM"] = f"Residual{ctx.target} ~ " + " + ".join([f"l({c})" for c in lag_cols]) + " + " + " + ".join([f"l({c})" for c in effect_cols])
                            if ctx.online_variants and lag_cols:
                                forecast_term = f"l(Estimated{ctx.target})"   # the static forecast, which the adaptive stage rescales
                                formulas_to_test["AR_Forecast"] = f"Residual{ctx.target} ~ " + " + ".join([f"l({c})" for c in lag_cols]) + f" + {forecast_term}"
                                if effect_cols:
                                    formulas_to_test["ECM_Forecast"] = f"{formulas_to_test['Full_ECM']} + {forecast_term}"
                                    flags = [c for c in calendar_flags(d_meta.columns) if d_meta[c].nunique() > 1]
                                    if flags:   # form C: the forecast and the effects, and the days the calendar marks as different
                                        formulas_to_test["ECM_Flags"] = formulas_to_test["ECM_Forecast"] + " + " + " + ".join(f"c({c}, n_cat=2, topo='nominal')" for c in flags)

                            for variant_name, dyn_form in formulas_to_test.items():
                                combined_formula = f"{dyn_form} + {getattr(best_static_model, 'formula_', '')}"
                                comp = ctx.estimate_complexity(combined_formula)
                                pen_score = ctx.penalize_score(best_static_cv, combined_formula, n_samples)
                                
                                for periods in ctx.candidate_windows:
                                    try:
                                        adapt = AdaptiveTAM(
                                            base_model=best_static_model, adaptive_formula=dyn_form, update_interval_periods=1,
                                            training_window_periods=periods, steps_per_period=ctx.steps_per_period, horizon_steps=ctx.inferred_horizon
                                        )
                                        adapt._saved_base_model = best_static_model
                                        params = {"training_window_periods": periods, "architecture": variant_name}
                                        name_adapt = f"Adaptive_{variant_name}_{periods}p_{prefix}"
                                        candidate_pool[name_adapt] = {"type": "adaptive", "model": adapt, "params": params, "island": island_name, "dynamic_formula": dyn_form, "cv_rmse": best_static_cv}
                                        self._log_test(test_log, name_adapt, f"AdaptiveTAM_{variant_name}", dyn_form, str(params), best_static_cv, pen_score, comp)
                                    except Exception as exc:
                                        log_failure(logger, f"AdaptiveTAM expert {variant_name} ({periods} periods) of {prefix}", exc, dyn_form)

                        if family_base is not None and not (ctx.dynamic_top is not None and rank > ctx.dynamic_top):
                            self._family_adaptive_experts(candidate_pool, test_log, ctx, family_base, prefix, island_name, df_cont_all, n_samples)

                        if ctx.online_variants:
                            self._grouped_effect_experts(candidate_pool, test_log, ctx, best_static_model, best_static_cv, df_fit_clean, d_meta,
                                                         prefix, island_name, n_samples)
                                    
                    except Exception as exc:
                        log_failure(logger, f"Dynamic experts of {prefix}", exc, base_form)
                        continue

                    if ctx.native_quantiles and rank == 1:
                        try:
                            native = NativeQuantileExpert(ctx.target, base_form, group_col=ctx.group_col, date_col=ctx.date_col).fit(df_fit_clean)
                            cv_score = self._evaluate_model_cv(native, ctx.cv_folds, ctx.target, metric=opt_metric)
                            if np.isfinite(cv_score):
                                name = f"Native_{prefix}"
                                candidate_pool[name] = {"type": "static", "model": native, "island": island_name, "cv_rmse": cv_score}
                                self._log_test(test_log, name, "StaticTAM_distributional", base_form, f"scale: {native.scale_formula_}", cv_score,
                                               ctx.penalize_score(cv_score, base_form, n_samples), ctx.estimate_complexity(base_form))
                        except Exception as exc:
                            log_failure(logger, f"Distributional expert of {prefix}", exc, base_form)

                except Exception as exc:
                    log_failure(logger, f"Expansion of {prefix}", exc, base_form)
                    continue

        if global_best_static and ctx.df_val is not None:
            try:
                terms_df = global_best_static.decompose_prediction(ctx.df_val)
                e_cols = [c for c in terms_df.columns if c.startswith("effect_")]
                # Calculate scale-free Importance (Var(h_j) / Var(Y_hat)) for accurate Knowledge Graph pruning and PDP reporting.
                prediction_var = float(terms_df[e_cols].sum(axis=1).var())
                pdp_stats = [{"Feature_Effect": c.replace("effect_", ""), "Mean_Contribution": float(terms_df[c].mean()), "Max_Contribution": float(terms_df[c].max()), "Variance": float(terms_df[c].var()),
                              "Importance": float(terms_df[c].var()) / prediction_var if prediction_var > 0 else float("nan")} for c in e_cols]
                reporter.export_pdp_variance(pd.DataFrame(pdp_stats).sort_values(by="Variance", ascending=False), "Global_Static_Champion")
            except Exception as exc:
                log_failure(logger, f"PDP export of the global static champion", exc)

        return self._without_duplicates(candidate_pool)

    @staticmethod
    def _without_duplicates(candidate_pool: dict) -> dict:
        """The pool without the experts that repeat another: same formula, same expansion, same dynamic formula (the identifier of
        ``expert_ids``). The experts of the guard islands (``Seed``, ``Floor``, ``Anchor``) are never dropped, the others give way to them and to
        the first of their kind."""
        guard = {"Seed", "Floor", "Anchor"}
        seen, drop = set(), []
        for name, expert in candidate_pool.items():
            if expert.get("island") in guard:
                seen.add(identifier_of({**expert, "name": name}))
        for name, expert in candidate_pool.items():
            if expert.get("island") in guard:
                continue
            key = identifier_of({**expert, "name": name})
            if key in seen:
                drop.append(name)
            seen.add(key)
        if drop:
            logger.info("ExpertExpander: %d expert(s) repeat another one (same formula and expansion) and are left out: %s", len(drop), ", ".join(drop))
        return {name: expert for name, expert in candidate_pool.items() if name not in drop}
#: </expert_expander_generate>

    @staticmethod
    def _criterion(ctx) -> Dict[str, Any]:
        """``{"criterion": "reml"}`` for the auto_fit experts when the context asks for it, nothing otherwise (the engine's default is GCV)."""
        return {"criterion": ctx.autofit_criterion} if getattr(ctx, "autofit_criterion", "gcv") != "gcv" else {}

    def _transform_experts(self, candidate_pool, test_log, ctx, prefix, island_name, base_form, df_fit, n_samples, metric) -> None:
        """Static experts on a transformed target, chosen from the profile of the target: ``log`` for a positive skewed target, ``asinh`` for a
        heavy-tailed one with both signs, ``logit`` for a proportion strictly inside (0, 1), ``log1p`` for counts and non-negative targets with
        zeros. The forecast is back on the scale of the target, so the expert competes with the others on the same error."""
        hints = (ctx.target_profile or {}).get("hints", [])
        wanted = {"log": "log", "asinh": "asinh", "bounded": "logit", "count": "log1p", "tweedie": "log1p"}
        y = df_fit[ctx.target].to_numpy(dtype=float)
        for hint in hints:
            transform = wanted.get(hint)
            if transform is None or (transform == "log" and not np.all(y > 0)) or (transform == "logit" and not (np.all(y > 0) and np.all(y < 1))):
                continue
            try:
                model = StaticTAM(formula=base_form, group_col=ctx.group_col, date_col=ctx.date_col, target_transform=transform)
                model.fit(df_fit)
                cv_score = self._evaluate_model_cv(model, ctx.cv_folds, ctx.target, metric=metric)
                if np.isfinite(cv_score):
                    name = f"Static_{prefix}_Transform_{transform}"
                    candidate_pool[name] = {"type": "static", "model": model, "island": island_name, "cv_rmse": cv_score}
                    self._log_test(test_log, name, f"StaticTAM_{transform}", base_form, f"target_transform={transform}", cv_score,
                                   ctx.penalize_score(cv_score, base_form, n_samples), ctx.estimate_complexity(base_form))
            except Exception as exc:
                log_failure(logger, f"Transform expert ({transform}) of {prefix}", exc, base_form)

    @staticmethod
    def _best_family(candidate_pool, prefix, gaussian_cv):
        """The family expert of this champion (``..._Family_<loss>`` or ``..._FamilyAuto_<loss>``) with the smallest error when it beats the best
        Gaussian static expert, as ``(model, loss, cv)``; ``None`` otherwise."""
        best = None
        for name, expert in candidate_pool.items():
            if f"{prefix}_Family" in name and np.isfinite(expert["cv_rmse"]) and expert["cv_rmse"] < gaussian_cv:
                if best is None or expert["cv_rmse"] < best[2]:
                    best = (expert["model"], name.rsplit("_", 1)[-1], expert["cv_rmse"])
        return best

    def _family_adaptive_experts(self, candidate_pool, test_log, ctx, family_base, prefix, island_name, df_cont_all, n_samples) -> None:
        """Adaptive experts on a non-Gaussian base: the windows are fitted on the link scale with the base forecast as offset, so the forecast
        keeps the support of the family. The Kalman experts stay on the Gaussian base."""
        model, loss, cv_score = family_base
        try:
            d_meta = self._prepare_meta_learning_data(df_cont_all, model, ctx)
            lag_cols = [c for c in d_meta.columns if f"Residual{ctx.target}_lag_" in c]
            if not lag_cols:
                return
            formula = f"Residual{ctx.target} ~ " + " + ".join(f"l({c})" for c in lag_cols)
            for periods in ctx.candidate_windows:
                adapt = AdaptiveTAM(base_model=model, adaptive_formula=formula, update_interval_periods=1, training_window_periods=periods,
                                    steps_per_period=ctx.steps_per_period, horizon_steps=ctx.inferred_horizon)
                adapt._saved_base_model = model
                name = f"Adaptive_AR_Only_{periods}p_{prefix}_Family_{loss}"
                params = {"training_window_periods": periods, "architecture": "AR_Only"}
                candidate_pool[name] = {"type": "adaptive", "model": adapt, "params": params, "island": island_name, "dynamic_formula": formula, "cv_rmse": cv_score}
                self._log_test(test_log, name, f"AdaptiveTAM_{loss}", formula, str(params), cv_score, ctx.penalize_score(cv_score, formula, n_samples),
                               ctx.estimate_complexity(formula))
        except Exception as exc:
            log_failure(logger, f"Adaptive experts on the {loss} base of {prefix}", exc)

    def _high_snr_experts(self, candidate_pool, test_log, ctx, prefix, island_name, base_form, df_fit, n_samples, metric) -> None:
        """More knots and ``m_pen=4`` for a champion that fits its folds almost perfectly (R2 above 0.92): the knot ceiling and the single
        penalty of a clean curve (a physical or financial law) leave a bias that a stronger basis removes."""
        if metric != "rmse" or n_samples < 60 or "s(" not in base_form:
            return
        base = candidate_pool.get(f"Static_{prefix}_Prior")
        spread = float(np.nanstd(df_fit[ctx.target].to_numpy(dtype=float)))
        if base is None or not np.isfinite(base["cv_rmse"]) or spread <= 0 or 1.0 - (base["cv_rmse"] / spread) ** 2 <= HIGH_SNR_R2:
            return
        knots = int(min(30, max(12, n_samples // 5)))

        def widen(match):
            args = re.sub(r"\bk\s*=\s*\d+", f"k={knots}", match.group(1)) if re.search(r"\bk\s*=", match.group(1)) else f"{match.group(1)}, k={knots}"
            return f"s({args}{'' if 'm_pen' in args else ', m_pen=4'})"

        wide = re.sub(r"(?<![A-Za-z_])s\(([^()]*)\)", widen, base_form)
        for suffix, fit in (("Prior", lambda m: m.fit(df_fit)), ("Auto", lambda m: m.auto_fit(df_fit))):
            if suffix == "Auto" and not self.expansions.get("autofit"):
                continue
            try:
                model = StaticTAM(formula=wide, group_col=ctx.group_col, date_col=ctx.date_col)
                fit(model)
                cv_score = self._evaluate_model_cv(model, ctx.cv_folds, ctx.target, metric=metric)
                if np.isfinite(cv_score):
                    name = f"Static_{prefix}_HighSNR_{suffix}"
                    candidate_pool[name] = {"type": "static", "model": model, "island": island_name, "cv_rmse": cv_score}
                    self._log_test(test_log, name, f"StaticTAM_highsnr_{suffix}", wide, "k and m_pen=4", cv_score,
                                   ctx.penalize_score(cv_score, wide, n_samples), ctx.estimate_complexity(wide))
            except Exception as exc:
                log_failure(logger, f"High-SNR expert ({suffix}) of {prefix}", exc, wide)

#: <expert_expander_grouped_effects>
    def _grouped_effect_experts(self, candidate_pool, test_log, ctx, base_model, base_cv, df_fit, d_meta, prefix, island_name, n_samples):
        """Adaptive and Kalman experts whose inputs are the effects of the base model summed by kind (exogenous, calendar, autoregressive).

        The adaptive stage gets the sums (``G``) and the sums with the lagged residuals and the holiday flags (``G+``); the Kalman filter gets
        the sums and the offset, over the absolute process-noise grid. Nothing is built when the effects fall in fewer than two kinds.
        """
        calendar = list(ctx.calendar.get("columns", [])) if ctx.calendar else []
        grouped = with_effect_groups(base_model, calendar)
        if grouped is None:
            return
        decomposition = grouped.decompose_prediction(df_fit)
        sums = group_columns(decomposition)
        if len(sums) < 2:
            logger.info("Grouped effects of %s: the effects fall in a single kind; no grouped expert.", prefix)
            return
        target = ctx.target
        lag_cols = [c for c in d_meta.columns if f"Residual{target}_lag_" in c]
        flags = [c for c in HOLIDAY_FLAGS if c in df_fit.columns]
        terms = " + ".join(f"l({c})" for c in sums)
        formulas = {"G": f"Residual{target} ~ {terms}"}
        if lag_cols or flags:
            extras = [f"l({c})" for c in lag_cols] + [f"c({c}, n_cat=2, topo='nominal')" for c in flags]
            formulas["G_plus"] = f"{formulas['G']} + " + " + ".join(extras)
        formula_base = getattr(base_model, "formula_", "")
        if self.expansions.get("adaptive"):
            for variant, dyn_form in formulas.items():
                pen_score = ctx.penalize_score(base_cv, f"{dyn_form} + {formula_base}", n_samples)
                comp = ctx.estimate_complexity(f"{dyn_form} + {formula_base}")
                for periods in ctx.candidate_windows:
                    try:
                        adapt = AdaptiveTAM(base_model=grouped, adaptive_formula=dyn_form, update_interval_periods=1, training_window_periods=periods,
                                            steps_per_period=ctx.steps_per_period, horizon_steps=ctx.inferred_horizon)
                        adapt._saved_base_model = grouped
                        name = f"Adaptive_{variant}_{periods}p_{prefix}"
                        params = {"training_window_periods": periods, "architecture": variant}
                        candidate_pool[name] = {"type": "adaptive", "model": adapt, "params": params, "island": island_name,
                                                "dynamic_formula": dyn_form, "cv_rmse": base_cv}
                        self._log_test(test_log, name, f"AdaptiveTAM_{variant}", dyn_form, str(params), base_cv, pen_score, comp)
                    except Exception as exc:
                        log_failure(logger, f"AdaptiveTAM expert {variant} ({periods} periods) of {prefix}", exc, dyn_form)
        if self.expansions.get("kalman"):
            offset = [c for c in ("effect_offset",) if c in decomposition.columns]
            kalman_formula = kalman_formula_from_effects(target, offset + sums)
            priors = getattr(ctx, "kalman_priors", {})
            obs_noise = priors.get("observation_noise_var", 0.1)
            pen_score = ctx.penalize_score(base_cv, f"{kalman_formula} + {formula_base}", n_samples)
            comp = ctx.estimate_complexity(f"{kalman_formula} + {formula_base}")
            for rate in VARIANT_KALMAN_RATES:
                try:
                    kalman = KalmanTAM(base_model=grouped, kalman_formula=kalman_formula, date_col=ctx.date_col, horizon_steps=ctx.inferred_horizon,
                                       offset_boost=priors.get("offset_boost", 100.0), process_noise_var=rate, observation_noise_var=obs_noise,
                                       P_init_diag=priors.get("P_init_diag", 1.0))
                    params = {"process_noise_var": rate, "observation_noise_var": obs_noise, "architecture": "G"}
                    name = kalman_expert_name(rate, f"G_{prefix}")
                    candidate_pool[name] = {"type": "kalman", "model": kalman, "params": params, "island": island_name,
                                            "dynamic_formula": kalman_formula, "cv_rmse": base_cv}
                    self._log_test(test_log, name, "KalmanTAM_G", kalman_formula, str(params), base_cv, pen_score, comp)
                except Exception as exc:
                    log_failure(logger, f"KalmanTAM expert on grouped effects (process noise {rate}) of {prefix}", exc, kalman_formula)
#: </expert_expander_grouped_effects>

#: <expert_expander_prepare_data>
    def _prepare_meta_learning_data(self, df: pd.DataFrame, base_model, ctx: PipelineContext):
        """
        Calculates the pure mathematical components of the base model on the 
        continuous validation space to support residual tracking and state-space updates.
        """
        cols_to_drop = [c for c in df.columns if c.startswith("effect_") or c.startswith(f"Residual{ctx.target}")]
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)

        terms = base_model.decompose_prediction(df)  # decompose_prediction copies its input
        e_cols = [c for c in terms.columns if c.startswith("effect_")]
        terms[f"Estimated{ctx.target}"] = terms[e_cols].sum(axis=1)
        d_meta = pd.concat([df, terms[e_cols]], axis=1)
        d_meta[f'Residual{ctx.target}_calc'] = d_meta[ctx.target] - terms[f"Estimated{ctx.target}"].values
        
        ctx.steps_per_period = 1
        daily_or_finer = False
        if ctx.date_col and ctx.date_col in d_meta.columns:
            temp_df = d_meta.sort_values(by=[ctx.group_col, ctx.date_col]) if ctx.group_col else d_meta.sort_values(by=ctx.date_col)
            deltas = temp_df.groupby(ctx.group_col)[ctx.date_col].diff().dropna() if ctx.group_col else temp_df[ctx.date_col].diff().dropna()
            if not deltas.empty:
                median_delta = deltas.median()
                daily_or_finer = bool(pd.notnull(median_delta) and 0 < median_delta.total_seconds() <= 86400)
                if pd.notnull(median_delta) and median_delta.total_seconds() > 0 and median_delta < pd.Timedelta(23, unit="h"):
                    ctx.steps_per_period = max(1, int(round(pd.Timedelta(1, unit="D") / median_delta)))

        asked = ctx.requested_horizon
        if ctx.lags:
            ctx.adaptive_lags = ctx.lags
        elif asked:
            ctx.adaptive_lags = sorted({asked, max(asked, 7 * ctx.steps_per_period)}) if daily_or_finer else [asked]
        else:
            ctx.adaptive_lags = [1 * ctx.steps_per_period, 7 * ctx.steps_per_period]
        ctx.inferred_horizon = asked or (min(ctx.adaptive_lags) if ctx.adaptive_lags else 1)

        for lag in ctx.adaptive_lags:
            col_name = f'Residual{ctx.target}_lag_{lag}'
            if ctx.group_col and ctx.group_col in d_meta.columns:
                d_meta[col_name] = d_meta.groupby(ctx.group_col)[f'Residual{ctx.target}_calc'].shift(lag)
            else:
                d_meta[col_name] = d_meta[f'Residual{ctx.target}_calc'].shift(lag)
                
        d_meta[f'Residual{ctx.target}'] = d_meta[f'Residual{ctx.target}_calc']

        rows = len(d_meta)
        if ctx.cycle_windows and ctx.group_col in d_meta.columns:
            rows = rows // max(1, d_meta[ctx.group_col].nunique())   # a window of a derived group reaches back in the cycles of that group
        est_train_len = (rows * 2) // 3
        
        scaled_windows = [
            7 * ctx.steps_per_period, 
            30 * ctx.steps_per_period, 
            90 * ctx.steps_per_period, 
            365 * ctx.steps_per_period
        ]
        base_windows = sorted(list(set([w for w in scaled_windows if w > 0])))
        
        max_allowed = max(5, est_train_len // 2)
        ctx.candidate_windows = [w for w in base_windows if w <= max_allowed] or [max_allowed]
        if ctx.cycle_windows:
            skipped = [w for w in base_windows if w > max_allowed]
            if skipped:
                logger.warning("Adaptive windows of %s cycles are skipped: a group has %d cycles of history and a window may use half of its training part.", skipped, rows)
        if ctx.fast_search:
            ctx.candidate_windows = ctx.candidate_windows[:FAST_ADAPTIVE_WINDOW_COUNT]
        if ctx.online_variants:
            long_window = VARIANT_WINDOW_PERIODS * ctx.steps_per_period
            if long_window <= max_allowed and long_window not in ctx.candidate_windows:   # the bound of the other windows: half the training rows
                ctx.candidate_windows = sorted(ctx.candidate_windows + [long_window])
            elif long_window > max_allowed:
                logger.warning("The adaptive window of %d periods (online_variants) is skipped: it needs at most %d periods of history.", long_window, max_allowed)
        return d_meta
#: </expert_expander_prepare_data>

#: <expert_expander_log>
    def _log_test(self, test_log: list, name: str, m_type: str, formula: str, params: str, cv_score: float, penalized_score: float = None, complexity: int = None):
        test_log.append({
            "Timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Phase": "Expert_Expansion", "Model_Name": name, "Model_Type": m_type, 
            "Validation_RMSE": cv_score, "Penalized_Score": penalized_score, "Complexity": complexity,
            "Formula": formula, "Hyperparameters": params
        })
#: </expert_expander_log>
#: </expert_expander_class>