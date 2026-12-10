# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Method, preset, and composable basis registries for the unified TAM API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Sequence, Tuple, Type, Union

from .stam import sTAM


@dataclass(frozen=True)
class PresetSpec:
    """Versioned or named preset mapping to an estimator method and frozen defaults."""

    method: str
    defaults: Dict[str, Any]
    frozen: bool = True


BASIS_PRESETS: Dict[str, Tuple[str, ...]] = {
    "classic": ("s", "f", "p", "w"),
    "auto": ("s", "f", "p", "w"),
    "classic_q": ("s", "sq", "f", "p", "w", "wq"),
    "random": ("n", "pspec", "t"),
    "ml": ("n", "pspec", "t", "lt", "rbf", "kan", "si"),
    "temporal": ("hippo", "sig", "koopman", "ssa"),
    "physics": ("phys", "pid", "inertia"),
}

METHOD_REGISTRY: Dict[str, Type[Any]] = {
    "static": sTAM,
}

#: Every expert option of the frozen presets, so that a later default of the estimator cannot move them. The options the
#: ``TAM`` facade names in its own signature (the target, the outputs, the transform, ``scale_guard``, ``promote``,
#: ``random_state``) are passed by the facade.
#:
#: Rules of the presets that have no argument: the bases are blended only for a formula with an ``e()`` term (without
#: one, the formula is fitted once, as written), and the power of ``family="tweedie"`` is estimated from the rows.
_V1_DEFAULTS: Dict[str, Any] = {
    "basis": "classic",
    "strategy": "auto",
    "criterion": "reml",
    "quantile_method": "auto",
    "val_size": None,
    "cv_folds": None,
    "cv_embargo": 0,
    "select_candidates": ("holdout_refit", "cv"),
    "ordered": None,
    "min_ls_samples": 100,
    "transform_kwargs": None,
    "scale_by_group": False,
    "refit_rounds": 0,
    "tail_family": "auto",
    "high_dim_strategy": "full",
    "max_te_dim": 2,
    "engine_kwargs": None,
    "placement": "auto",
    "auto_categorical": True,
    "max_cat_cardinality": 50,
    "weighting": "trim",
    "trim_ratio": 1.25,
}

PRESET_REGISTRY: Dict[str, PresetSpec] = {
    "v1": PresetSpec(method="static", defaults=dict(_V1_DEFAULTS), frozen=True),
    "static_classical": PresetSpec(method="static", defaults=dict(_V1_DEFAULTS), frozen=True),
}

RESERVED_METHODS = {"online", "adaptive", "kalman", "opera", "hierarchical"}


def resolve_bases(basis: Union[str, Sequence[str]]) -> Tuple[str, ...]:
    """Expand basis tokens, pipe-delimited strings, and composable presets."""
    if isinstance(basis, str):
        raw_tokens = [tok.strip() for tok in basis.replace(",", "|").split("|") if tok.strip()]
    else:
        raw_tokens = [str(tok).strip() for tok in basis if str(tok).strip()]

    if not raw_tokens:
        raise ValueError(f"Empty basis specification: {basis!r}")

    resolved: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        expanded = BASIS_PRESETS.get(tok, (tok,))
        for b in expanded:
            if b not in seen:
                seen.add(b)
                resolved.append(b)
    return tuple(resolved)
