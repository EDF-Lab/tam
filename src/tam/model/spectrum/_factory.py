# SPDX-FileCopyrightText: 2025-2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""
Factory functions for creating and assembling effects.

This module acts as the "Builder" pattern implementation for the model. 
It orchestrates:
1.  Instantiation of specific `BaseEffect` subclasses from parsed formula terms.
2.  Aggregation of individual feature maps into the global Design Matrix.
3.  Construction of the global block-diagonal Penalty Matrix.
"""

from typing import List, Dict, Any, Optional, Tuple
import torch
import numpy as np
import re 
from ._base_effects import BaseEffect
from ._linear import OffsetEffect, LinearEffect
from ._fourier import FourierEffect
from ._spline import SplineEffect
from ._categorical import CategoricalEffect
from ._chebyshev import ChebyshevEffect
from ._wavelet import WaveletEffect
from ._neural import NeuralEffect
from ._rbf import RBFEffect
from ._tensor import TensorProductEffect
from ._physics import UniversalPhysicsEffect
from ._tree import TreeEffect
from ._linear_tree import LinearTreeEffect
from._pid import PIDEffect
from ._signature import SignatureEffect
from ._single_index import SingleIndexEffect
from ._kan import KANEffect
from ._inertia import InertiaEffect, ThermalInertiaEffect, DegreeDayEffect, WarpedCalendarEffect, MacroTrendEffect
from ._temporal_operator import TemporalOperatorEffect
from ._patch_basis import PatchBasisEffect
from ._foundation import FoundationEffect
from ._koopman import KoopmanEffect
from ._prior_spectral import PriorSpectralEffect
from ._hippo import HiPPOEffect
from ._transformer import TransformerEffect
from ._bispectrum import BispectrumEffect
from ._scattering import ScatteringEffect
from ._tjepa import TJEPAEffect
from ._fno import OperatorEffect
from ._hurst import HurstEffect
from ._ssa import SSAEffect
from tam.common.utils import parse_formula_to_terms

#: <create_effects>
def _parse_additional_features(params_resolved: Dict[str, Any]) -> Optional[List[str]]:
    """The extra input columns of a term, from ``others=`` or ``additional_features=``: a list, or a string such as ``'a|b'`` or ``"['a', 'b']"``."""
    others_raw = params_resolved.get('others', params_resolved.get('additional_features', None))
    if not others_raw:
        return None
    if isinstance(others_raw, (list, tuple)):
        return [str(s).strip() for s in others_raw if str(s).strip()]
    if isinstance(others_raw, str):
        clean = others_raw.replace('[', '').replace(']', '').replace("'", "").replace('"', '').replace(',', '|')
        return [s.strip() for s in clean.split('|') if s.strip()]
    return None


#: Default log10 of the smoothing weight of ``bispec(...)`` when the formula gives no ``ap=`` (see the parse block).
_BISPEC_DEFAULT_AP: float = -5.0


def create_effects_from_parsed_terms(
    parsed_terms: List[Dict],
    token_values: Dict[str, Any],
    default_alpha_p: float,
    include_offset: bool = True,
    data_info: Optional[Dict[str, Any]] = None,
    spline_extrapolate: str = "linear",
) -> List[BaseEffect]:
    """
    Instantiates a list of Effect objects based on parsed formula terms.

    This function handles:
    - Token substitution for hyperparameters (Dependency Injection from Grid Search).
    - Parsing of specific arguments for each effect type (Splines, Fourier, etc.).
    - Recursive creation of sub-effects for Tensor Products.

    Args:
        parsed_terms: List of term dictionaries returned by the formula parser.
        token_values: Dictionary of concrete values for hyperparameter tokens
                      (e.g., {'gk_la': 10}).
        default_alpha_p: Default log10(lambda_p) if not specified.
        include_offset: Whether to prepend an OffsetEffect (Intercept). 
                        False for recursive calls (e.g., inside 'te()').
        spline_extrapolate: Extrapolation of a non-cyclic 's' term that gives none.

    Returns:
        List of instantiated BaseEffect objects.
    """
    effects_list = []
    
    token_name_regex = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)')

    if include_offset:
        offset_ap = token_values.get('ap_offset', default_alpha_p)
        lambda_p=10**float(offset_ap)
        effects_list.append(OffsetEffect(lambda_p, 'continue'))
    
    for term in parsed_terms:
        feature_name = term['feature']
        ttype = term['type']
        params = term['params'].copy()

        params_resolved = {}
        for key, val in params.items():
            resolved_val = val
            
            if isinstance(val, str):
                if val in token_values:
                    resolved_val = token_values[val]
            
            params_resolved[key] = resolved_val
        
        ap_val = params_resolved.get('ap', default_alpha_p)
        try:
            lambda_p = 10**float(ap_val)
        except (ValueError, TypeError):
             raise ValueError(f"Invalid value for 'ap' in term '{feature_name}': {ap_val}")

        #: <parse_linear>
        if ttype == 'l':
            scaled = float(params_resolved.get('scaled', np.pi))
            extrap_val = params_resolved.get('extrapolate', 'continue')
            raw = str(params_resolved.get('raw', 'False')).strip().lower() in ('true', '1', 't', 'y', 'yes')
            effects_list.append(LinearEffect(feature_name, scaled, lambda_p, extrap_val, raw=raw))
        #: </parse_linear>
            
        #: <parse_fourier>
        elif ttype == 'f':
            m = int(params_resolved.get('m', 10))
            s = int(params_resolved.get('s', 2))
            cyclic_raw = params_resolved.get('cyclic', 'False')
            is_cyclic = str(cyclic_raw).strip().lower() in ['true', '1', 't', 'y', 'yes']
            extrap_val = params_resolved.get('extrapolate', 'continue' if is_cyclic else 'constant')
            period = _parse_period(params_resolved.get('period'), feature_name, bounds=params_resolved.get('bounds'))
            effects_list.append(FourierEffect(feature_name, m, s, lambda_p, is_cyclic, extrap_val, period=period))
        #: </parse_fourier>
            
        #: <parse_spline>
        elif ttype == 's':
            k = int(params_resolved.get('k', 10))
            deg = int(params_resolved.get('deg', 3))
            p = int(params_resolved.get('p', 2))
            is_cyclic = _as_bool(params_resolved.get('cyclic', False))
            extrap_val = params_resolved.get('extrapolate', 'continue' if is_cyclic else spline_extrapolate)
            m_pen = int(params_resolved.get('m_pen', 1))
            period = _parse_period(params_resolved.get('period'), feature_name, bounds=params_resolved.get('bounds'))
            effects_list.append(SplineEffect(
                feature_name, k, deg, p, lambda_p, extrap_val, m_pen, cyclic=is_cyclic, period=period,
                knot_strategy=params_resolved.get('knots', params_resolved.get('placement', 'uniform')),
                knot_penalty=params_resolved.get('knot_penalty'),
            ))
        #: </parse_spline>
            
        #: <parse_categorical>
        elif ttype == 'c':
            n_cat = params_resolved.get('n_cat')
            n_cat_given = n_cat is not None
            topo = params_resolved.get('topo', 'nominal')
            vocabulary = False
            if n_cat is None:
                if data_info is not None and feature_name in data_info:
                    n_cat = data_info[feature_name]
                    # The levels are the codes of the training rows (any integers) when the model asks for it and the topology is
                    # a set of levels: one column per code, whatever the largest code.
                    levels = (data_info.get('__levels__') or {}).get(feature_name)
                    if levels is not None and str(topo).lower() in ('nominal', 'ordinal', 'graph'):
                        n_cat, vocabulary = levels, True
                else:
                    raise ValueError(f"Categorical term 'c({feature_name})' requires 'n_cat' or data context to infer it.")
            else:
                n_cat = int(n_cat)
            p_order = int(params_resolved.get('p_order', 1))
            extrap_val = params_resolved.get('extrapolate', 'continue')
            coords_raw = params_resolved.get('coords', None)
            coords = [s.strip() for s in str(coords_raw).replace('|', ':').split(':') if s.strip()] if coords_raw else None
            k_neighbors = int(params_resolved.get('k_neighbors', 6))
            unseen = str(params_resolved.get('unseen', 'edge'))
            effects_list.append(CategoricalEffect(feature_name, n_cat, topo, lambda_p, p_order, extrap_val,
                                                  coords=coords, k_neighbors=k_neighbors, unseen=unseen,
                                                  s=int(params_resolved.get('s', 2))))
            effects_list[-1].n_cat_given = n_cat_given
            effects_list[-1].vocabulary = vocabulary
        #: </parse_categorical>
            
        #: <parse_chebyshev>
        elif ttype == 'p':
            deg = int(params_resolved.get('deg', params_resolved.get('k', 5)))
            s = int(params_resolved.get('s', 2))
            is_cyclic = _as_bool(params_resolved.get('cyclic', False))
            cyclic_order = int(params_resolved.get('cyclic_order', 1))
            extrap_val = params_resolved.get('extrapolate', 'continue' if is_cyclic else 'saturation')
            period = _parse_period(params_resolved.get('period'), feature_name, bounds=params_resolved.get('bounds'))
            effects_list.append(
                ChebyshevEffect(
                    feature_name, deg, s, lambda_p, extrap_val,
                    cyclic=is_cyclic, cyclic_order=cyclic_order, period=period,
                )
            )
        #: </parse_chebyshev>
            
        #: <parse_wavelet>
        elif ttype == 'w':
            n_scales = int(params_resolved.get('n_scales', 5))
            n_locs = int(params_resolved.get('n_locations', 20))
            is_cyclic = _as_bool(params_resolved.get('cyclic', False))
            extrap_val = params_resolved.get('extrapolate', 'continue' if is_cyclic else 'constant')
            period = _parse_period(params_resolved.get('period'), feature_name, bounds=params_resolved.get('bounds'))
            effects_list.append(WaveletEffect(
                feature_name, n_scales, n_locs, lambda_p, extrap_val, cyclic=is_cyclic, period=period,
                loc_strategy=params_resolved.get('locations', params_resolved.get('placement', 'uniform')),
                backbone=_as_bool(params_resolved.get('backbone', False)),
            ))
        #: </parse_wavelet>
            
        #: <parse_neural>
        elif ttype == 'n':
            n_neurons = int(params_resolved.get('n_neurons', 500))
            act = params_resolved.get('act', 'relu')
            seed = int(params_resolved.get('seed', 42))
            n_hidden_layers = int(params_resolved.get('n_hidden_layers', 1))
            others_str = params_resolved.get('others', None)
            additional_features = None
            if others_str:
                additional_features = [s.strip() for s in others_str.split('|') if s.strip()]
            extrap_val = params_resolved.get('extrapolate', 'linear')
            effects_list.append(NeuralEffect(feature_name, n_neurons, act, lambda_p, additional_features, seed, n_hidden_layers, extrap_val))
            effects_list[-1].orthogonalize = _as_bool(params_resolved.get('orthogonalize', False))
        #: </parse_neural>
            
        #: <parse_rbf>
        elif ttype == 'rbf':
            n_centers = int(params_resolved.get('n_centers', 50))
            gamma = params_resolved.get('gamma', None)
            if gamma is not None: gamma = float(gamma)
            nu = params_resolved.get('nu', None)
            others_str = params_resolved.get('others', None)
            additional_features = None
            if others_str:
                additional_features = [s.strip() for s in others_str.split('|') if s.strip()]
            seed = int(params_resolved.get('seed', 42))
            kernel = str(params_resolved.get('kernel', 'matern'))
            extrap_val = params_resolved.get('extrapolate', 'linear' if kernel.lower() == 'tps' else 'continue')
            m_order = int(params_resolved.get('m', 2))
            ap_null = params_resolved.get('ap_null', None)
            lambda_null = None if ap_null is None else 10 ** float(ap_null)
            effects_list.append(RBFEffect(feature_name, n_centers, gamma, nu, lambda_p, additional_features, extrap_val, seed=seed,
                                          kernel=kernel, m=m_order, lambda_null=lambda_null))
        #: </parse_rbf>

        #: <parse_tree>
        elif ttype == 't':
            n_trees = int(params_resolved.get('n_trees', 50))
            max_depth = int(params_resolved.get('max_depth', 5))
            max_leaves_raw = params_resolved.get('max_leaves', None)
            max_leaves = int(max_leaves_raw) if max_leaves_raw is not None else None
            seed = int(params_resolved.get('seed', 42))
            sp_alpha = float(params_resolved.get('sp_alpha', 0))
            split_strategy = params_resolved.get('split_strategy', 'uniform').lower().strip()
            others_str = params_resolved.get('others', None)
            additional_features = None
            if others_str:
                additional_features = [s.strip() for s in others_str.split('|') if s.strip()]
            extrap_val = params_resolved.get('extrapolate', 'continue')
            effects_list.append(TreeEffect(feature_name, n_trees, max_depth, max_leaves, lambda_p, additional_features, seed, extrap_val, sp_alpha, split_strategy))
            effects_list[-1].orthogonalize = _as_bool(params_resolved.get('orthogonalize', False))
        #: </parse_tree>

        #: <parse_tensor>
        elif ttype == 'te':
            raw_arguments = list(params.keys())
            
            functional_sub_term_strings = [
                s for s in raw_arguments 
                if re.match(r'^\s*(\w+)\s*\(', s)
            ]

            dummy_formula = "DUMMY ~ " + " + ".join(functional_sub_term_strings)
            
            try:
                _, sub_parsed_terms = parse_formula_to_terms(dummy_formula)
                
                sub_effects = create_effects_from_parsed_terms(
                    sub_parsed_terms, 
                    token_values,
                    default_alpha_p,
                    include_offset=False,
                    data_info=data_info,
                    spline_extrapolate=spline_extrapolate
                )
                
                if len(sub_effects) < 2:
                     raise ValueError(f"Tensor Product requires at least two functional sub-terms. Found {len(sub_effects)}.")
                extrap_val = params_resolved.get('extrapolate', 'continue')
                effects_list.append(TensorProductEffect(sub_effects, lambda_p, extrap_val, mode=str(params_resolved.get('mode', 'shared'))))

            except ValueError as e:
                raise ValueError(f"Tensor Product failed to parse functional sub-terms {functional_sub_term_strings}: {e}")
        #: </parse_tensor>
            
        #: <parse_physics>
        elif ttype == 'phys':
            basis = params_resolved.get('basis', 'spline')
            n_coeffs = int(params_resolved.get('k', 20) if basis != 'fourier' else params_resolved.get('n_coeffs', 20))
            
            # An order is `D<integer>` or `D<integer>_<digits>` (the underscore is the decimal point: `D0_5` is the order 0.5)
            diff_weights = {}
            derivative_keys = set()
            for pk, pv in params_resolved.items():
                if re.fullmatch(r'D\d+(_\d+)?', pk):
                    diff_weights[pk.replace('_', '.')] = float(pv)
                    derivative_keys.add(pk)
            if not diff_weights: diff_weights = {'D2': 1.0}
                
            reserved_keys = ['k', 'n_coeffs', 'ap', 'basis', 'extrapolate']
            basis_kwargs = {k: v for k, v in params_resolved.items() if k not in reserved_keys and k not in derivative_keys}
            extrap_val = params_resolved.get('extrapolate', 'continue')
            effects_list.append(UniversalPhysicsEffect(
                feature_name, basis, n_coeffs, diff_weights, lambda_p, extrap_val, **basis_kwargs
            ))
        #: </parse_physics>

        #: <parse_pid>
        elif ttype == 'pid':
            w = int(params_resolved.get('w', 7))
            d_pen = float(params_resolved.get('d_pen', 10.0))
            extrap_val = params_resolved.get('extrapolate', 'continue')
            effects_list.append(PIDEffect(feature_name, w, lambda_p, d_pen, extrap_val))
        #: </parse_pid>

        #: <parse_linear_tree>
        elif ttype == 'lt':
            slope_feat = params_resolved.pop('slope', feature_name)
            extrap_val = params_resolved.pop('extrapolate', 'linear')
            
            # Guardrail: Force n_trees=1 to prevent overlapping collinearity inside a single feature
            params_resolved['n_trees'] = 1 
            n_trees = 1
            
            max_depth = int(params_resolved.get('max_depth', 5))
            max_leaves_raw = params_resolved.get('max_leaves', None)
            max_leaves = int(max_leaves_raw) if max_leaves_raw is not None else None
            seed = int(params_resolved.get('seed', 42))

            sp_alpha = float(params_resolved.get('sp_alpha', 0.0))
            split_strategy = params_resolved.get('split_strategy', 'uniform').lower().strip()

            others_str = params_resolved.get('others', None)
            additional_features = [s.strip() for s in others_str.split('|') if s.strip()] if others_str else None
            
            # Directly append the composite effect! No sub-effect macro hacks needed.
            effects_list.append(LinearTreeEffect(
                feature_name=feature_name,
                slope_feature=slope_feat,
                n_trees=n_trees,
                max_depth=max_depth,
                max_leaves=max_leaves,
                lambda_p=lambda_p,
                additional_features=additional_features,
                seed=seed,
                extrapolate=extrap_val,
                sparsity_alpha=sp_alpha,
                split_strategy=split_strategy
            ))
        #: </parse_linear_tree>

        #: <parse_signature>
        elif ttype == 'sig':
            w = int(params_resolved.get('w', 9))
            N = int(params_resolved.get('N', params_resolved.get('level', 3)))
            lag = int(params_resolved.get('lag', 0))
            time_aug_raw = params_resolved.get('time_augment', True)
            time_augment = _as_bool(time_aug_raw)
            log_sig_raw = params_resolved.get('log_sig', False)
            log_sig = _as_bool(log_sig_raw)
            lead_lag_raw = params_resolved.get('lead_lag', False)
            lead_lag = _as_bool(lead_lag_raw)
            extrap_val = params_resolved.get('extrapolate', 'continue')
            k = int(params_resolved['k']) if ('k' in params_resolved and params_resolved['k'] is not None) else None

            additional_features = _parse_additional_features(params_resolved)

            effects_list.append(SignatureEffect(
                feature_name=feature_name,
                w=w,
                N=N,
                lag=lag,
                time_augment=time_augment,
                log_sig=log_sig,
                lead_lag=lead_lag,
                lambda_p=lambda_p,
                extrapolate=extrap_val,
                additional_features=additional_features,
                k=k
            ))
        #: </parse_signature>

        #: <parse_single_index>
        elif ttype in ('si', 'single_index'):
            k = int(params_resolved.get('k', 10))
            deg = int(params_resolved.get('deg', params_resolved.get('spline_degree', 3)))
            p = int(params_resolved.get('p', params_resolved.get('penalty_order', 2)))
            lag_w_raw = params_resolved.get('lag_window', params_resolved.get('window', params_resolved.get('lags', None)))
            lag_window = int(lag_w_raw) if lag_w_raw is not None else None
            alpha_raw = params_resolved.get('alpha', None)
            alpha_pen = float(params_resolved.get('alpha_pen', 1.0))
            extrap_val = params_resolved.get('extrapolate', 'continue')

            additional_features = _parse_additional_features(params_resolved)

            effects_list.append(SingleIndexEffect(
                feature_name=feature_name,
                additional_features=additional_features,
                k=k,
                lag_window=lag_window,
                alpha=alpha_raw,
                alpha_pen=alpha_pen,
                spline_degree=deg,
                penalty_order=p,
                lambda_p=lambda_p,
                extrapolate=extrap_val,
            ))
        #: </parse_single_index>

        #: <parse_kan>
        elif ttype == 'kan':
            n_nodes = int(params_resolved.get('n_nodes', params_resolved.get('q', 8)))
            k_inner = int(params_resolved.get('k_inner', 6))
            k_outer = int(params_resolved.get('k_outer', 8))
            deg = int(params_resolved.get('degree', 3))
            p = int(params_resolved.get('penalty_order', 2))
            edge_pen = float(params_resolved.get('edge_pen', 0.1))
            seed = int(params_resolved.get('seed', 42))
            extrap_val = params_resolved.get('extrapolate', 'continue')

            additional_features = _parse_additional_features(params_resolved)

            effects_list.append(KANEffect(
                feature_name=feature_name,
                additional_features=additional_features,
                n_nodes=n_nodes,
                k_inner=k_inner,
                k_outer=k_outer,
                spline_degree=deg,
                penalty_order=p,
                edge_pen=edge_pen,
                lambda_p=lambda_p,
                seed=seed,
                extrapolate=extrap_val,
            ))
        #: </parse_kan>

        #: <parse_inertia>
        elif ttype in ('inertia', 'thermal', 'ti'):
            inertia_type = str(params_resolved.get('type', params_resolved.get('inertia_type', 'thermal'))).lower()
            k = int(params_resolved.get('k', 8))
            deg = int(params_resolved.get('deg', params_resolved.get('spline_degree', 3)))
            p = int(params_resolved.get('p', params_resolved.get('penalty_order', 2)))
            alphas_raw = params_resolved.get('alphas', params_resolved.get('alpha', (0.05, 0.01, 0.002)))
            extrap_val = params_resolved.get('extrapolate', 'continue')
            effects_list.append(InertiaEffect(
                feature_name=feature_name,
                inertia_type=inertia_type,
                alphas=alphas_raw,
                k=k,
                spline_degree=deg,
                penalty_order=p,
                lambda_p=lambda_p,
                extrapolate=extrap_val,
            ))
        #: </parse_inertia>

        #: <parse_hdd_cdd>
        elif ttype in ('hdd_cdd', 'dd', 'smooth_hinge', 'degreeday', 'degree_day'):
            heat_raw = params_resolved.get('heat_thresholds', params_resolved.get('heat', (-0.2, 0.0)))
            cool_raw = params_resolved.get('cool_thresholds', params_resolved.get('cool', (0.3, 0.5)))
            sharpness = float(params_resolved.get('sharpness', params_resolved.get('beta', 10.0)))
            quad_raw = params_resolved.get('quad', True)
            quad = _as_bool(quad_raw)
            extrap_val = params_resolved.get('extrapolate', 'continue')
            effects_list.append(DegreeDayEffect(
                feature_name=feature_name,
                heat_thresholds=heat_raw,
                cool_thresholds=cool_raw,
                sharpness=sharpness,
                quad=quad,
                lambda_p=lambda_p,
                extrapolate=extrap_val,
            ))
        #: </parse_hdd_cdd>

        #: <parse_wcal>
        elif ttype in ('wcal', 'warped_calendar', 'calendar_warp'):
            period = float(params_resolved.get('period', params_resolved.get('p', 48.0)))
            n_harmonics = int(params_resolved.get('n_harmonics', params_resolved.get('k', 6)))
            regime_feature = params_resolved.get('by', params_resolved.get('others', params_resolved.get('regime_feature', None)))
            if regime_feature is not None:
                regime_feature = str(regime_feature).strip()
                if not regime_feature or regime_feature.lower() in ('none', 'null'):
                    regime_feature = None
            sobolev_order = float(params_resolved.get('sobolev_order', params_resolved.get('s', 2.0)))
            gamma_warp = float(params_resolved.get('gamma_warp', 1.0))
            gamma_amp = float(params_resolved.get('gamma_amp', 1.0))
            extrap_val = params_resolved.get('extrapolate', 'periodic')
            effects_list.append(WarpedCalendarEffect(
                feature_name=feature_name,
                regime_feature=regime_feature,
                period=period,
                n_harmonics=n_harmonics,
                sobolev_order=sobolev_order,
                gamma_warp=gamma_warp,
                gamma_amp=gamma_amp,
                lambda_p=lambda_p,
                extrapolate=extrap_val,
            ))
        #: </parse_wcal>

        #: <parse_hp_trend>
        elif ttype in ('hp_trend', 'macro_trend', 'trend_hp'):
            k = int(params_resolved.get('k', 20))
            extrap_val = params_resolved.get('extrapolate', 'linear')
            effects_list.append(MacroTrendEffect(
                feature_name=feature_name,
                k=k,
                lambda_p=lambda_p,
                extrapolate=extrap_val,
            ))
        #: </parse_hp_trend>

        #: <parse_temporal_operator>
        elif ttype in ('temp_op', 'op_attn', 'op_hippo', 'op_ssa'):
            default_op = ttype.split('_')[1] if ttype.startswith('op_') else 'attn'
            op_type = str(params_resolved.get('op', params_resolved.get('operator_type', default_op))).lower()
            inner_basis = str(params_resolved.get('inner', params_resolved.get('inner_basis', 'spline'))).lower()
            k_base = int(params_resolved.get('k_base', params_resolved.get('k', 8)))
            decay = float(params_resolved.get('decay', 0.92))
            n_rf = int(params_resolved.get('n_random_features', params_resolved.get('m', 8)))
            window = int(params_resolved.get('window', 12))
            seed = int(params_resolved.get('seed', 42))
            extrap_val = params_resolved.get('extrapolate', 'continue')
            additional_features = _parse_additional_features(params_resolved)
            effects_list.append(TemporalOperatorEffect(
                feature_name=feature_name,
                operator_type=op_type,
                inner_basis=inner_basis,
                k_base=k_base,
                decay=decay,
                n_random_features=n_rf,
                window=window,
                lambda_p=lambda_p,
                seed=seed,
                extrapolate=extrap_val,
                additional_features=additional_features,
            ))
        #: </parse_temporal_operator>

        #: <parse_patch_basis>
        elif ttype == 'patch_basis':
            extrap_val = params_resolved.get('extrapolate', 'continue')
            seed = int(params_resolved.get('seed', 42))
            additional_features = _parse_additional_features(params_resolved)

            include_levy = _as_bool(params_resolved.get('include_levy', True))

            effects_list.append(PatchBasisEffect(
                feature_name=feature_name,
                patch_len=int(params_resolved.get('patch_len', 16)),
                n_tokens=int(params_resolved.get('n_tokens', params_resolved.get('k', 16))),
                include_levy=include_levy,
                lambda_p=lambda_p,
                seed=seed,
                extrapolate=extrap_val,
                additional_features=additional_features,
            ))
        #: </parse_patch_basis>

        #: <parse_foundation>
        elif ttype == 'foundation':
            extrap_val = params_resolved.get('extrapolate', 'continue')
            seed = int(params_resolved.get('seed', 42))
            additional_features = _parse_additional_features(params_resolved)

            scales_raw = params_resolved.get('scales', (1, 4, 16, 64))
            if isinstance(scales_raw, str):
                clean_s = scales_raw.replace('[', '').replace(']', '').replace('(', '').replace(')', '').replace('|', ',')
                scales = [int(s.strip()) for s in clean_s.split(',') if s.strip()]
            elif isinstance(scales_raw, (int, float)):
                scales = [int(scales_raw)]
            else:
                scales = [int(s) for s in scales_raw]

            include_levy = _as_bool(params_resolved.get('include_levy', True))
            n_struct_raw = params_resolved.get('n_struct', None)
            n_pfn_raw = params_resolved.get('n_pfn', None)   # alias of n_struct
            if n_struct_raw is not None and n_pfn_raw is not None and int(n_struct_raw) != int(n_pfn_raw):
                raise ValueError(f"foundation: n_struct={n_struct_raw} and n_pfn={n_pfn_raw} disagree; n_pfn is an alias of n_struct")
            n_struct = int(n_struct_raw if n_struct_raw is not None else (n_pfn_raw if n_pfn_raw is not None else 16))

            effects_list.append(FoundationEffect(
                feature_name=feature_name,
                patch_len=int(params_resolved.get('patch_len', 16)),
                n_tokens=int(params_resolved.get('n_tokens', 16)),
                n_bins=int(params_resolved.get('n_bins', 16)),
                scales=scales,
                n_struct=n_struct,
                include_levy=include_levy,
                lambda_p=lambda_p,
                seed=seed,
                extrapolate=extrap_val,
                additional_features=additional_features,
            ))
        #: </parse_foundation>

        #: <parse_koopman>
        elif ttype == 'koopman':
            k = int(params_resolved.get('k', 12))
            n_lift = int(params_resolved.get('n_lift', 64))
            delay_embed = int(params_resolved.get('delay_embed', 1))
            reg = float(params_resolved.get('reg', 1e-4))
            alpha_res = float(params_resolved.get('alpha_res', 10.0))
            alpha_unit = float(params_resolved.get('alpha_unit', 10.0))
            seed = int(params_resolved.get('seed', 42))
            extrap_val = params_resolved.get('extrapolate', 'continue')
            additional_features = _parse_additional_features(params_resolved)
            effects_list.append(KoopmanEffect(
                feature_name=feature_name,
                k=k,
                n_lift=n_lift,
                delay_embed=delay_embed,
                reg=reg,
                alpha_res=alpha_res,
                alpha_unit=alpha_unit,
                seed=seed,
                lambda_p=lambda_p,
                extrapolate=extrap_val,
                additional_features=additional_features,
            ))
        #: </parse_koopman>

        #: <parse_prior_spectral>
        elif ttype in ('pspec', 'bochner', 'prior_spectral'):
            k = int(params_resolved.get('k', params_resolved.get('m', 64)))
            prior = params_resolved.get('prior', 'matern')
            nu = float(params_resolved.get('nu', 1.5))
            length_scale = float(params_resolved.get('length_scale', params_resolved.get('ell', 1.0)))
            sobolev_order = float(params_resolved.get('sobolev_order', params_resolved.get('s', 1.0)))
            qmc = str(params_resolved.get('qmc', 'halton'))
            seed = int(params_resolved.get('seed', 42))
            extrap_val = params_resolved.get('extrapolate', 'continue')

            additional_features = _parse_additional_features(params_resolved)

            effects_list.append(PriorSpectralEffect(
                feature_name=feature_name,
                k=k,
                prior=prior,
                nu=nu,
                length_scale=length_scale,
                sobolev_order=sobolev_order,
                qmc=qmc,
                seed=seed,
                lambda_p=lambda_p,
                extrapolate=extrap_val,
                additional_features=additional_features
            ))
        #: </parse_prior_spectral>

        #: <parse_hippo>
        elif ttype == 'hippo':
            k = int(params_resolved.get('k', 16))
            measure = str(params_resolved.get('measure', 'legt')).lower().strip()
            dt = float(params_resolved.get('dt', 0.05))
            discretization = str(params_resolved.get('discretization', 'bilinear')).lower().strip()
            degree_pen = float(params_resolved.get('degree_pen', 1.0))
            extrap_val = params_resolved.get('extrapolate', 'continue')

            effects_list.append(HiPPOEffect(
                feature_name=feature_name,
                k=k,
                measure=measure,
                dt=dt,
                discretization=discretization,
                degree_pen=degree_pen,
                lambda_p=lambda_p,
                extrapolate=extrap_val
            ))
        #: </parse_hippo>

        #: <parse_transformer>
        elif ttype in ('attn', 'transformer', 'favor_plus', 'performer'):
            m_features = int(params_resolved.get('m_features', 16))
            n_heads = int(params_resolved.get('n_heads', 4))
            causal_raw = params_resolved.get('causal', True)
            causal = _as_bool(causal_raw)
            decay = params_resolved.get('decay', (1.0, 0.99, 0.95, 0.85))
            mode = str(params_resolved.get('mode', 'head')).lower().strip()
            orth_raw = params_resolved.get('orthogonal', True)
            orthogonal = _as_bool(orth_raw)
            seed = int(params_resolved.get('seed', 42))
            extrap_val = params_resolved.get('extrapolate', 'continue')
            k = int(params_resolved['k']) if ('k' in params_resolved and params_resolved['k'] is not None) else None

            additional_features = _parse_additional_features(params_resolved)

            effects_list.append(TransformerEffect(
                feature_name=feature_name,
                m_features=m_features,
                n_heads=n_heads,
                causal=causal,
                decay=decay,
                mode=mode,
                orthogonal=orthogonal,
                seed=seed,
                lambda_p=lambda_p,
                extrapolate=extrap_val,
                additional_features=additional_features,
                k=k
            ))
        #: </parse_transformer>

        #: <parse_bispectrum>
        elif ttype == 'bispec':
            if 'ap' not in params_resolved:
                # The columns of a smooth series are nearly collinear: the model default (a very small weight) lets the coefficients blow up
                # out of sample, so this effect starts from the weight the benchmarks use (log10 of the weight: minus five); an explicit `ap=` still wins.
                lambda_p = 10 ** _BISPEC_DEFAULT_AP
            k = int(params_resolved.get('k', params_resolved.get('m', 8)))
            if 'n_fft' in params_resolved and 'window' in params_resolved:
                if int(params_resolved['n_fft']) != int(params_resolved['window']):
                    raise ValueError(
                        f"Conflicting 'n_fft' ({params_resolved['n_fft']}) and 'window' "
                        f"({params_resolved['window']}) in bispec()."
                    )
            n_fft = int(params_resolved.get('n_fft', params_resolved.get('window', 128)))
            sobolev_order = float(params_resolved.get('sobolev_order', params_resolved.get('s', 1.0)))
            triads = params_resolved.get('triads', None)
            bicoherences = params_resolved.get('bicoherences', None)
            extrap_val = params_resolved.get('extrapolate', 'continue')

            additional_features = _parse_additional_features(params_resolved)

            effects_list.append(BispectrumEffect(
                feature_name=feature_name,
                k=k,
                n_fft=n_fft,
                sobolev_order=sobolev_order,
                triads=triads,
                bicoherences=bicoherences,
                lambda_p=lambda_p,
                extrapolate=extrap_val,
                additional_features=additional_features,
            ))
        #: </parse_bispectrum>

        #: <parse_scattering>
        elif ttype in ('wst', 'scattering'):
            J = int(params_resolved.get('J', 3))
            Q = int(params_resolved.get('Q', 1))
            max_order = int(params_resolved.get('max_order', 2))
            causal_raw = params_resolved.get('causal', True)
            causal = _as_bool(causal_raw)
            order_pen = float(params_resolved.get('order_pen', 4.0))
            xi_0 = float(params_resolved.get('xi_0', 0.85 * np.pi))
            extrap_val = params_resolved.get('extrapolate', 'continue')
            effects_list.append(ScatteringEffect(
                feature_name=feature_name,
                J=J,
                Q=Q,
                max_order=max_order,
                causal=causal,
                order_pen=order_pen,
                xi_0=xi_0,
                lambda_p=lambda_p,
                extrapolate=extrap_val,
            ))
        #: </parse_scattering>

        #: <parse_tjepa>
        elif ttype == 'tjepa':
            latent_dim = int(params_resolved.get('latent_dim', params_resolved.get('d', 4)))
            window = int(params_resolved.get('window', params_resolved.get('w', 16)))
            horizon = int(params_resolved.get('horizon', params_resolved.get('delta', 4)))
            readout = str(params_resolved.get('readout', 'spline')).lower()
            k_spline = int(params_resolved.get('k_spline', 8))
            epochs = int(params_resolved.get('epochs', 30))
            seed = int(params_resolved.get('seed', 42))
            tjepa_mode = str(params_resolved.get('mode', 'svd')).lower()
            extrap_val = params_resolved.get('extrapolate', 'continue')

            additional_features = _parse_additional_features(params_resolved)

            effects_list.append(TJEPAEffect(
                feature_name=feature_name,
                additional_features=additional_features,
                latent_dim=latent_dim,
                window=window,
                horizon=horizon,
                readout=readout,
                k_spline=k_spline,
                epochs=epochs,
                seed=seed,
                mode=tjepa_mode,
                lambda_p=lambda_p,
                extrapolate=extrap_val,
            ))
        #: </parse_tjepa>

        #: <parse_fno>
        elif ttype == 'fno':
            modes = int(params_resolved.get('modes', 12))
            width = int(params_resolved.get('width', 8))
            window = int(params_resolved.get('window', params_resolved.get('W', 32)))
            causal = _as_bool(params_resolved.get('causal', True))
            seed = int(params_resolved.get('seed', 42))
            extrap_val = params_resolved.get('extrapolate', 'continue')
            effects_list.append(OperatorEffect(
                feature_name=feature_name,
                modes=modes,
                width=width,
                window=window,
                causal=causal,
                seed=seed,
                lambda_p=lambda_p,
                extrapolate=extrap_val,
            ))
        #: </parse_fno>

        #: <parse_hurst>
        elif ttype == 'hurst':
            k = int(params_resolved.get('k', 16))
            H = float(params_resolved.get('H', params_resolved.get('h', 0.75)))
            period = params_resolved.get('period', None)
            period_val = float(period) if period is not None else None
            extrap_val = params_resolved.get('extrapolate', 'continue')
            effects_list.append(HurstEffect(
                feature_name=feature_name,
                k=k,
                H=H,
                period=period_val,
                lambda_p=lambda_p,
                extrapolate=extrap_val,
            ))
        #: </parse_hurst>

        #: <parse_ssa>
        elif ttype == 'ssa':
            window = int(params_resolved.get('window', params_resolved.get('L', 48)))
            k = int(params_resolved.get('k', 10))
            extrap_val = params_resolved.get('extrapolate', 'continue')
            effects_list.append(SSAEffect(
                feature_name=feature_name,
                window=window,
                k=k,
                lambda_p=lambda_p,
                extrapolate=extrap_val,
            ))
        #: </parse_ssa>

        else:
            raise ValueError(f"Unknown effect type identifier: '{ttype}'")
            
    return effects_list
#: </create_effects>

#: <infer_columns>
def _infer_feature_columns(effects_list: List[BaseEffect]) -> List[str]:
    """
    Reconstructs the ordered list of unique feature columns directly from the 
    instantiated effects list. Prevent column exhaustion when multiple effects target the same feature.
    """
    feature_columns = []
    seen = set()
    
    def _add_from_effect(eff):
        if eff.__class__.__name__ == 'OffsetEffect':
            return
        if hasattr(eff, 'effects'):
            for sub in eff.effects:
                _add_from_effect(sub)
        else:
            feats = getattr(eff, 'input_features', [getattr(eff, 'feature_name', None)])
            for f in feats:
                if f and f not in seen:
                    seen.add(f)
                    feature_columns.append(f)
                    
    for effect in effects_list:
        _add_from_effect(effect)
        
    return feature_columns
#: </infer_columns>

def categorical_ranges(effects_list: List[BaseEffect]) -> Dict[str, int]:
    """
    ``{feature: n_cat}`` for the features read only by categorical effects (see ``categorical_range`` for the range it gives).

    A categorical code is a level index, so it is normalised on the full level range and not on the levels the
    training rows happen to contain: a level absent from training keeps its own column instead of landing on an edge level.
    Only a ``n_cat`` given in the formula states the level set; an inferred one (training maximum + 1) keeps the min/max rule.
    A feature also read by another effect, or by two categorical effects with different level counts, keeps the min/max rule.
    """
    levels: Dict[str, set] = {}
    other: set = set()

    def visit(effect) -> None:
        if isinstance(effect, TensorProductEffect):
            for sub in effect.effects:
                visit(sub)
            return
        if isinstance(effect, OffsetEffect):
            return
        if isinstance(effect, CategoricalEffect):
            other.update(getattr(effect, 'input_features', [effect.feature_name])[1:])  # the coordinate columns of a graph topology are continuous
            if getattr(effect, 'n_cat_given', False) or getattr(effect, 'vocabulary', False):
                levels.setdefault(effect.feature_name, set()).add(effect.n_categories)
            else:
                other.add(effect.feature_name)     # n_cat inferred from the data: the level set is not known, min/max rule
            return
        other.update(getattr(effect, 'input_features', None) or [effect.feature_name])

    for effect in effects_list:
        visit(effect)
    return {name: int(next(iter(n))) for name, n in levels.items() if name not in other and len(n) == 1}


def resolve_vocabulary(effects_list: List[BaseEffect], data_info: Dict[str, Any]) -> List[str]:
    """
    The features whose ``c()`` levels are the codes of the training rows, once every reader of the feature is known.

    A feature qualifies when only vocabulary categorical effects read it, with one level count. A vocabulary effect on a feature that
    another effect also reads (``l(g) + c(g)``) goes back to the level range ``0 .. max code``, which keeps the raw code meaningful
    to the other effect.

    Args:
        effects_list: The effects built with ``data_info['__levels__']``.
        data_info: The data information of ``StaticTAM._get_data_info`` (``data_info[feature]`` is the largest code plus one).

    Returns:
        The names of the features to map to level indices.
    """
    vocab_effects: Dict[str, list] = {}
    other: set = set()

    def visit(effect) -> None:
        if isinstance(effect, TensorProductEffect):
            for sub in effect.effects:
                visit(sub)
            return
        if isinstance(effect, OffsetEffect):
            return
        if isinstance(effect, CategoricalEffect) and getattr(effect, 'vocabulary', False):
            vocab_effects.setdefault(effect.feature_name, []).append(effect)
            other.update(getattr(effect, 'input_features', [effect.feature_name])[1:])
            return
        if isinstance(effect, CategoricalEffect):
            other.update(getattr(effect, 'input_features', [effect.feature_name])[1:])
        other.update(getattr(effect, 'input_features', None) or [effect.feature_name])

    for effect in effects_list:
        visit(effect)
    exclusive = []
    for name, group in vocab_effects.items():
        if name not in other and len({e.n_categories for e in group}) == 1:
            exclusive.append(name)
            continue
        for effect in group:
            effect.vocabulary = False
            effect.n_categories = int(data_info[name])
    return exclusive


def _parse_period(raw, feature_name: str, bounds=None):
    """The ``period``/``bounds`` argument: None when absent, ``"auto"``, positive scalar period ``P``, or ``(low, high)``."""
    if raw is None:
        raw = bounds
    if raw is None:
        return None
    if isinstance(raw, str) and raw.strip().strip("'\"").lower() == "auto":
        return "auto"
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        p_val = float(raw)
        if p_val <= 0.0:
            raise ValueError(f"Invalid 'period' for ({feature_name}): {raw!r}; scalar period must be > 0.")
        return p_val
    if isinstance(raw, (tuple, list)):
        values = list(raw)
    else:
        values = [v for v in str(raw).strip().strip("()[]").split(",") if v.strip()]
    if len(values) == 1:
        try:
            p_val = float(values[0])
        except (TypeError, ValueError):
            raise ValueError(f"Invalid 'period' for ({feature_name}): {raw!r}; expected 'auto', positive number, or (low, high).")
        if p_val <= 0.0:
            raise ValueError(f"Invalid 'period' for ({feature_name}): {raw!r}; scalar period must be > 0.")
        return p_val
    try:
        low, high = (float(v) for v in values)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid 'period' for ({feature_name}): {raw!r}; expected 'auto', positive number, or (low, high).")
    if not low < high:
        raise ValueError(f"Invalid 'period' for ({feature_name}): {raw!r}; expected low < high.")
    return low, high


def fixed_ranges(effects_list: List[BaseEffect]) -> Dict[str, tuple]:
    """
    ``{feature: (low, high) or "auto"}`` for the features read by a Fourier effect with a ``period`` (``f(x, cyclic=True, period=(0, 1))``).

    Every feature is normalised to [-1, 1] with the minimum and maximum of its training rows, and a cyclic term takes [-1, 1] as
    one period: a history covering half a cycle (January to June of a time of year in [0, 1]) would be read as a whole cycle and
    the forecast of July would start the cycle again. A declared period is the range the feature is normalised on instead, so the
    history is read as the part of the cycle it covers. ``"auto"`` is resolved on the training rows by ``_resolve_fixed_ranges``
    (first value, last value + one step). Without ``period`` nothing changes. The declared range also applies to
    the other non-categorical effects reading the feature (an affine rescaling for them); a feature also read by a categorical
    effect keeps the categorical rule.

    Args:
        effects_list: The effects of a model, tensor products included.

    Returns:
        The features to normalise on a declared range, with that range.

    Raises:
        ValueError: If two Fourier effects declare different periods for the same feature.
    """
    periods: Dict[str, tuple] = {}
    categorical: set = set()
    raw: set = set()
    others: set = set()

    def visit(effect) -> None:
        if isinstance(effect, TensorProductEffect):
            for sub in effect.effects:
                visit(sub)
            return
        if isinstance(effect, LinearEffect) and getattr(effect, 'raw', False):
            raw.add(effect.feature_name)
            return
        if not isinstance(effect, OffsetEffect):
            others.update(getattr(effect, 'input_features', None) or [effect.feature_name])
        if isinstance(effect, CategoricalEffect):
            categorical.add(effect.feature_name)
        elif isinstance(effect, (FourierEffect, SplineEffect, ChebyshevEffect, WaveletEffect)) and getattr(effect, 'period', None) is not None:
            known = periods.setdefault(effect.feature_name, effect.period)
            if known != effect.period:
                raise ValueError(f"Two periods declared for '{effect.feature_name}': {known} and {effect.period}.")
        elif isinstance(effect, WarpedCalendarEffect):
            wcal_range = (0.0, float(effect.period))
            known = periods.setdefault(effect.feature_name, wcal_range)
            if known != wcal_range:
                raise ValueError(f"Two periods declared for '{effect.feature_name}': {known} and {wcal_range}.")

    for effect in effects_list:
        visit(effect)
    shared = sorted(raw & others)
    if shared:
        raise ValueError(f"l({shared[0]}, raw=True) reads the covariate unnormalised; another term of the formula also reads '{shared[0]}'. "
                         "Give the raw covariate its own column.")
    ranges = {name: rng for name, rng in sorted(periods.items()) if name not in categorical}
    ranges.update({name: (-1.0, 1.0) for name in sorted(raw)})  # the identity range of the normalisation: the raw value reaches the effect
    return ranges


def categorical_range(n_cat: int, low: float, high: float, integer_codes: bool = True) -> tuple:
    """
    The ``(min, max)`` a categorical code is normalised with, from the smallest and largest code of the training rows.

    Codes are level indices ``0 .. n_cat - 1``: the range is ``(0, n_cat - 1)``. Codes that do not fit there (``1 .. n_cat``,
    the other usual coding) keep their own range starting at the smallest code, ``(low, low + n_cat - 1)``, as before.
    Codes that are not integers (a month coded as a fraction of the year, read by a Fourier topology as a coordinate) are not
    level indices: they keep the min/max of the training rows.
    """
    if not integer_codes:
        return float(low), float(high)
    start = 0.0 if high <= n_cat - 1 else float(low)
    return start, start + n_cat - 1


def categorical_features(effects_list: List[BaseEffect]) -> List[str]:
    """Names of the features read by a categorical effect, in order of appearance."""
    names: List[str] = []

    def visit(effect) -> None:
        if isinstance(effect, TensorProductEffect):
            for sub in effect.effects:
                visit(sub)
        elif isinstance(effect, CategoricalEffect) and effect.feature_name not in names:
            names.append(effect.feature_name)

    for effect in effects_list:
        visit(effect)
    return names


def extrapolating_features(effects_list: List[BaseEffect]) -> set:
    """
    Features read by a non-linear effect (``s``, ``f``, ``p``, ``w``, ``rbf``, ``n``, ``t``, ``phys``, or a ``te`` margin of
    those): outside [-1, 1] after normalisation, these effects extrapolate. ``l()`` and ``c()`` are not in it, nor is a
    cyclic effect, nor any effect whose ``extrapolate`` is ``'constant'`` or ``'periodic'``.
    """
    names: set = set()

    def visit(effect) -> None:
        if isinstance(effect, TensorProductEffect):
            for sub in effect.effects:
                visit(sub)
        elif getattr(effect, 'extrapolate', None) in ('constant', 'periodic'):
            return
        elif isinstance(effect, (SplineEffect, FourierEffect, ChebyshevEffect, WaveletEffect)):
            if not getattr(effect, 'cyclic', False):
                names.update(getattr(effect, 'input_features', None) or [effect.feature_name])
        elif isinstance(effect, (RBFEffect, NeuralEffect, TreeEffect, UniversalPhysicsEffect)):
            names.update(getattr(effect, 'input_features', None) or [effect.feature_name])
        elif isinstance(effect, SignatureEffect):
            names.update(getattr(effect, 'input_features', None) or [effect.feature_name])
        elif isinstance(effect, SingleIndexEffect):
            names.update(getattr(effect, 'input_features', None) or [effect.feature_name])
        elif isinstance(effect, KANEffect):
            names.update(getattr(effect, 'input_features', None) or [effect.feature_name])
        elif isinstance(effect, InertiaEffect):
            names.update(getattr(effect, 'input_features', None) or [effect.feature_name])
        elif isinstance(effect, DegreeDayEffect):
            names.update(getattr(effect, 'input_features', None) or [effect.feature_name])
        elif isinstance(effect, WarpedCalendarEffect):
            names.update(getattr(effect, 'input_features', None) or [effect.feature_name])
        elif isinstance(effect, MacroTrendEffect):
            names.update(getattr(effect, 'input_features', None) or [effect.feature_name])
        elif isinstance(effect, TemporalOperatorEffect):
            names.update(getattr(effect, 'input_features', None) or [effect.feature_name])
        elif isinstance(effect, PatchBasisEffect):
            names.update(getattr(effect, 'input_features', None) or [effect.feature_name])
        elif isinstance(effect, FoundationEffect):
            names.update(getattr(effect, 'input_features', None) or [effect.feature_name])
        elif isinstance(effect, KoopmanEffect):
            names.update(getattr(effect, 'input_features', None) or [effect.feature_name])
        elif isinstance(effect, PriorSpectralEffect):
            names.update(getattr(effect, 'input_features', None) or [effect.feature_name])
        elif isinstance(effect, HiPPOEffect):
            names.update(getattr(effect, 'input_features', None) or [effect.feature_name])
        elif isinstance(effect, TransformerEffect):
            names.update(getattr(effect, 'input_features', None) or [effect.feature_name])
        elif isinstance(effect, BispectrumEffect):
            names.update(getattr(effect, 'input_features', None) or [effect.feature_name])
        elif isinstance(effect, ScatteringEffect):
            names.update(getattr(effect, 'input_features', None) or [effect.feature_name])
        elif isinstance(effect, TJEPAEffect):
            names.update(getattr(effect, 'input_features', None) or [effect.feature_name])
        elif isinstance(effect, OperatorEffect):
            names.update(getattr(effect, 'input_features', None) or [effect.feature_name])
        elif isinstance(effect, HurstEffect):
            names.update(getattr(effect, 'input_features', None) or [effect.feature_name])
        elif isinstance(effect, SSAEffect):
            names.update(getattr(effect, 'input_features', None) or [effect.feature_name])

    for effect in effects_list:
        visit(effect)
    return names


def _as_bool(value) -> bool:
    return str(value).strip().lower() in ('true', '1', 't', 'y', 'yes')


#: Rows used to estimate the projection of an orthogonalised block (a random subsample beyond this).
_PROJECTION_ROWS: int = 200000


def _project_blocks(effects_list: List[BaseEffect], phi_components: list) -> list:
    """Remove from every orthogonalised block its regression on the other blocks: ``Phi_deep - Phi_rest @ B`` (B fixed at training)."""
    flagged = [i for i, e in enumerate(effects_list) if getattr(e, '_projection', None) is not None]
    if not flagged:
        return phi_components
    rest = [i for i, e in enumerate(effects_list) if not getattr(e, 'orthogonalize', False)]
    base = torch.cat([phi_components[i] for i in rest], dim=-1)
    out = list(phi_components)
    for i in flagged:
        out[i] = phi_components[i] - base @ effects_list[i]._projection.to(device=base.device, dtype=base.dtype)
    return out


def _estimate_projections(x_data: torch.Tensor, effects_list: List[BaseEffect], feature_columns: Optional[List[str]]) -> None:
    """Estimate, on the training tensor, the matrix ``B`` of the least-squares regression of each orthogonalised block on the rest of the design."""
    flagged = [e for e in effects_list if getattr(e, 'orthogonalize', False)]
    if not flagged:
        return
    if len(flagged) == len(effects_list):
        raise ValueError("orthogonalize=True needs at least one other term (the intercept is one) to be orthogonal to.")
    for effect in flagged:
        effect._projection = None
    components = build_phi_from_effects(x_data, effects_list, feature_columns, return_components=True)
    rest = [i for i, e in enumerate(effects_list) if not getattr(e, 'orthogonalize', False)]
    base = torch.cat([components[i] for i in rest], dim=-1)
    base = base.reshape(-1, base.shape[-1])
    keep = None
    if base.shape[0] > _PROJECTION_ROWS:
        keep = torch.randperm(base.shape[0], generator=torch.Generator().manual_seed(0))[:_PROJECTION_ROWS]
        base = base[keep]
    base = base.to(torch.float64)
    for i, effect in enumerate(effects_list):
        if not getattr(effect, 'orthogonalize', False):
            continue
        deep = components[i].reshape(-1, components[i].shape[-1])
        deep = (deep if keep is None else deep[keep]).to(torch.float64)
        effect._projection = torch.linalg.lstsq(base.cpu(), deep.cpu(), driver='gelsd').solution.to(components[i].dtype)


#: <build_phi>
def initialize_effects(
    x_data: torch.Tensor,
    effects_list: List[BaseEffect],
    feature_columns: Optional[List[str]] = None
) -> None:
    """
    Sets the data-dependent state of every effect (spline knots, trees, RBF centres) from the full training tensor.

    Routes the columns exactly as ``build_phi_from_effects`` does. Must run before any design matrix is
    built: otherwise the dispatcher's memory probe (one row per group) or the first chunk would set it.
    Effects already initialised are left unchanged.
    """
    if feature_columns is None:
        feature_columns = _infer_feature_columns(effects_list)
    name_to_idx = {name: i for i, name in enumerate(feature_columns)} if feature_columns else None
    col_idx = 0
    for effect in effects_list:
        if isinstance(effect, OffsetEffect):
            continue
        required = effect.required_features
        if name_to_idx:
            if len(required) == 1:
                idx = name_to_idx[required[0]]
                x_cols = x_data[..., idx : idx + 1]
            else:
                x_cols = x_data[..., [name_to_idx[name] for name in required]]
        else:
            x_cols = x_data[..., col_idx : col_idx + len(required)]
            col_idx += len(required)
        effect.initialize(x_cols)  # a no-op for an effect without data-dependent state
    _estimate_projections(x_data, effects_list, feature_columns)


def _stateless_effect_cache_key(effect: BaseEffect, col_indices: Optional[Tuple[int, ...]]) -> Optional[tuple]:
    """Returns a collision-free cache key for stateless 1D effects whose transform depends only on x_data[..., col_indices]."""
    if col_indices is None or getattr(effect, "_projection", None) is not None or getattr(effect, "orthogonalize", False):
        return None
    if isinstance(effect, SplineEffect):
        knots = getattr(effect, "_cached_knots", None)
        if knots is None:
            return None
        knots_key = getattr(effect, "_knots_key", None)
        if knots_key is None:
            if knots.numel() > 256:
                return None
            knots_key = tuple(knots.detach().cpu().tolist())
            effect._knots_key = knots_key
        return ("s", col_indices, effect.spline_degree, knots_key, effect.extrapolate, effect._ood_slope_scale(), effect.cyclic)
    if isinstance(effect, FourierEffect):
        return ("f", col_indices, effect.m, effect.cyclic, effect.extrapolate)
    if isinstance(effect, ChebyshevEffect):
        return ("p", col_indices, effect.degree, effect.extrapolate, effect.cyclic, effect.cyclic_order)
    if isinstance(effect, CategoricalEffect) and effect.unseen != "mean" and effect.topology != "graph":
        if effect.topology == "fourier":
            return ("cf", col_indices, effect.n_categories, effect.m, effect.extrapolate)
        return ("c", col_indices, effect.n_categories, effect.topology, effect.unseen, effect.extrapolate)
    return None


def _eval_effect_cached(
    effect: BaseEffect,
    x_in: torch.Tensor,
    col_indices: Optional[Tuple[int, ...]],
    margin_cache: Optional[Dict] = None,
    state_in: Optional[Any] = None,
) -> torch.Tensor:
    """Evaluates an effect, reusing identical stateless transforms from `margin_cache` when state_in is None."""
    if state_in is None and margin_cache is not None:
        key = _stateless_effect_cache_key(effect, col_indices)
        if key is not None:
            key = (key, str(x_in.device), str(x_in.dtype))
            cached = margin_cache.get(key)
            if cached is not None:
                return cached
            val = effect.transform(x_in, state_in=None)
            margin_cache[key] = val
            return val
    return effect.transform(x_in, state_in=state_in)


def build_phi_from_effects(
    x_data: torch.Tensor,
    effects_list: List[BaseEffect],
    feature_columns: Optional[List[str]] = None,
    return_components: bool = False,
    state_in: Optional[Dict[int, Any]] = None
) -> torch.Tensor:
    """
    Constructs the global Design Matrix by concatenating effect feature maps.
    Optionally forwards per-effect causal continuation states `state_in[i]`.
    """
    if feature_columns is None:
        feature_columns = _infer_feature_columns(effects_list)
        
    phi_components = []
    col_idx = 0
    name_to_idx = {name: i for i, name in enumerate(feature_columns)} if feature_columns else None
    margin_cache: Optional[Dict] = {} if state_in is None else None
    
    for eff_idx, effect in enumerate(effects_list):
        eff_state = None if state_in is None else state_in.get(eff_idx, None)
        if isinstance(effect, OffsetEffect):
            phi_components.append(effect.transform(x_data))
            
        elif effect.multi_input:
            req_features = effect.required_features
            if name_to_idx:
                if len(req_features) == 1:
                    name = req_features[0]
                    if name not in name_to_idx:
                        raise ValueError(f"Multivariate sub-feature not found in data: '{name}'.")
                    idx = name_to_idx[name]
                    x_cols = x_data[..., idx : idx + 1]
                    cols_t = (idx,)
                else:
                    try:
                        indices = [name_to_idx[name] for name in req_features]
                    except KeyError as e:
                        raise ValueError(f"Multivariate sub-feature not found in data: {e}.")
                    x_cols = x_data[..., indices]
                    cols_t = tuple(indices)
            else:
                n_inputs = len(req_features)
                if col_idx + n_inputs > x_data.shape[-1]:
                     raise ValueError(f"Not enough columns for multivariate effect at index {col_idx}.")
                x_cols = x_data[..., col_idx : col_idx + n_inputs]
                cols_t = tuple(range(col_idx, col_idx + n_inputs))
                col_idx += n_inputs
            
            if (
                eff_state is None
                and margin_cache is not None
                and isinstance(effect, TensorProductEffect)
            ):
                phi_components.append(
                    effect._eval_with_cache(x_cols, col_indices=cols_t, margin_cache=margin_cache, eval_margin_fn=_eval_effect_cached)
                )
            else:
                phi_components.append(effect.transform(x_cols, state_in=eff_state))
            
        else:
            if name_to_idx:
                idx = name_to_idx.get(effect.feature_name)
                if idx is None:
                     raise ValueError(f"Feature '{effect.feature_name}' not found in data.")
                x_col = x_data[..., idx]
                cols_t = (idx,)
            else:
                if col_idx >= x_data.shape[-1]:
                     raise ValueError(f"Not enough columns for effect '{effect.feature_name}'.")
                x_col = x_data[..., col_idx]
                cols_t = (col_idx,)
                col_idx += 1
            
            phi_components.append(_eval_effect_cached(effect, x_col, cols_t, margin_cache=margin_cache, state_in=eff_state))
            
    if return_components:
        return phi_components
    phi_components = _project_blocks(effects_list, phi_components)
    return torch.cat(phi_components, dim=-1).to(x_data.device)
#: </build_phi>

#: <build_penalty>
def build_penalty_from_effects(effects_list: List[BaseEffect]) -> torch.Tensor:
    """
    Constructs the global block-diagonal Penalty Matrix.

    Aggregates individual penalty matrices into a large sparse block matrix.
    Safely handles both dense and pre-sparsified matrices (like Trees) to prevent OOM.
    """
    
    matrices = [e.build_penalty_matrix() for e in effects_list]
    if not matrices:
        return torch.zeros((0, 0), dtype=torch.get_default_dtype())
        
    total_size = sum(m.shape[0] for m in matrices)
    run_device = matrices[0].device
    
    if total_size > 5000:
        indices_list = []
        values_list = []
        current_idx = 0
        
        for m in matrices:
            k = m.shape[0]
            
            if m.is_sparse:
                m = m.coalesce()
                row_idx = m.indices()[0] + current_idx
                col_idx = m.indices()[1] + current_idx
                indices_list.append(torch.stack([row_idx, col_idx], dim=0))
                values_list.append(m.values())
            else:
                nz = m.nonzero(as_tuple=True)
                if nz[0].numel() > 0:
                    row_idx = nz[0] + current_idx
                    col_idx = nz[1] + current_idx
                    indices_list.append(torch.stack([row_idx, col_idx], dim=0))
                    values_list.append(m[nz])
                
            current_idx += k
            
        if indices_list:
            indices = torch.cat(indices_list, dim=1)
            values = torch.cat(values_list, dim=0)
            P = torch.sparse_coo_tensor(
                indices, values, size=(total_size, total_size), device=run_device
            )
        else:
            P = torch.sparse_coo_tensor(
                size=(total_size, total_size), dtype=torch.get_default_dtype(), device=run_device
            )
        return P
        
    else:
        P = torch.zeros((total_size, total_size), dtype=torch.get_default_dtype(), device=run_device)
        current_idx = 0
        for m in matrices:
            k = m.shape[0]
            if m.is_sparse:
                P[current_idx:current_idx+k, current_idx:current_idx+k] = m.to_dense()
            else:
                P[current_idx:current_idx+k, current_idx:current_idx+k] = m
            current_idx += k
        return P
#: </build_penalty>