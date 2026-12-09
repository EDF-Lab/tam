# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""A string keyword is a grid-search token unless its key is declared as a plain string option."""

from __future__ import annotations

import inspect
import re

import numpy as np
import pandas as pd
import pytest

import tam as ta
from tam.model.additive import StaticTAM
from tam.model.spectrum import _factory

# Keys whose value is a number or a flag, so a string given there really is a grid token.
_NUMERIC_KEYS = frozenset({
    "H", "J", "L", "N", "Q", "W", "ap", "ap_null", "alpha_pen", "alpha_res", "alpha_unit", "beta", "cyclic_order",
    "d", "d_pen", "decay", "deg", "degree", "degree_pen", "delay_embed", "delta", "dt", "edge_pen", "ell", "epochs",
    "gamma", "gamma_amp", "gamma_warp", "h", "horizon", "include_levy", "k", "k_base", "k_inner", "k_neighbors",
    "k_outer", "k_spline", "lag", "latent_dim", "length_scale", "level", "log_sig", "lead_lag", "m", "m_features",
    "m_pen", "max_depth", "max_leaves", "max_order", "modes", "n_bins", "n_cat", "n_centers", "n_coeffs", "n_fft",
    "n_harmonics", "n_heads", "n_hidden_layers", "n_lift", "n_locations", "n_neurons", "n_nodes", "n_pfn",
    "n_random_features", "n_scales", "n_struct", "n_tokens", "n_trees", "nu", "orthogonal", "orthogonalize", "p",
    "p_order", "patch_len", "penalty_order", "q", "quad", "raw", "reg", "s", "scaled", "seed", "sharpness",
    "sobolev_order", "order_pen", "w", "sp_alpha", "spline_degree", "time_augment", "causal", "width", "window",
})


def _keys_read_by_the_factory() -> set[str]:
    source = inspect.getsource(_factory.create_effects_from_parsed_terms)
    return set(re.findall(r"params_resolved\.get\(\s*'([A-Za-z_]+)'", source))


def test_every_key_the_factory_reads_is_classified():
    declared = set(StaticTAM._NON_TOKEN_STRING_KEYS)
    unclassified = sorted(_keys_read_by_the_factory() - declared - _NUMERIC_KEYS)
    assert not unclassified, (
        f"Keys read by the factory that are neither declared string options nor numeric keys: {unclassified}")


def test_the_two_lists_do_not_overlap():
    assert not (set(StaticTAM._NON_TOKEN_STRING_KEYS) & _NUMERIC_KEYS)


def test_the_requested_keys_are_declared():
    needed = {"unseen", "coords", "period", "kernel", "prior", "qmc", "measure", "discretization", "readout", "inner",
              "slope", "by", "regime_feature", "heat", "cool", "alphas", "scales"}
    assert needed <= set(StaticTAM._NON_TOKEN_STRING_KEYS)


@pytest.mark.parametrize("term", [
    "c(g, unseen='zero')",
    "c(g, topo='fourier', period=12)",
    "te(s(x), c(g))",
])
def test_string_options_do_not_trigger_grid_search(term):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.uniform(size=300), "g": rng.integers(0, 4, 300)})
    df["y"] = np.sin(3 * df["x"]) + 0.1 * df["g"] + 0.1 * rng.normal(size=300)
    model = StaticTAM(formula=f"y ~ {term}")
    _, parsed = ta.common.utils.parse_formula_to_terms(f"y ~ {term}")
    assert not model._has_grid_search_tokens(parsed)
