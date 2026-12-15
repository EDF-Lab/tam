# SPDX-FileCopyrightText: 2025-2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

r"""
Public API for the Spectrum Effect Library.

This module exposes the heterogeneous collection of functional bases ("Effects")
used to construct Additive TAM models. Each effect class implements
a mapping from input features to a Reproducing Kernel Hilbert Space (RKHS),
accompanied by a specific regularization operator.

Available Effects:

- Classical: Offset, Linear, Fourier (Spectral), Spline (Local).
- Discrete: Categorical (One-Hot with Nominal/Ordinal topology).
- Global Approximation: Chebyshev (Polynomials), Wavelet (Time-Frequency).
- Kernel & Neural: RBF (Gaussian/Matérn), Neural.
- Physics-Informed: UniversalPhysicsEffect (PDE-constrained).
- Interactions: TensorProductEffect (Multivariate Kronecker products).

Factory Utilities:

- create_effects_from_parsed_terms: Parsing engine transforming formula strings into objects.
- build_phi_from_effects: Assembler for the global Design Matrix (Phi).
- build_penalty_from_effects: Assembler for the global Penalty Matrix (P).
"""

from ._base_effects import BaseEffect
from ._cyclic import CyclicBoundaryProjection, wrap_periodic_tensor
from ._linear import OffsetEffect, LinearEffect
from ._fourier import FourierEffect
from ._spline import SplineEffect
from ._categorical import CategoricalEffect
from ._chebyshev import ChebyshevEffect
from ._wavelet import WaveletEffect
from ._neural import NeuralEffect
from ._rbf import RBFEffect
from ._physics import UniversalPhysicsEffect
from ._tensor import TensorProductEffect
from ._tree import TreeEffect
from ._linear_tree import LinearTreeEffect
from ._pid import PIDEffect
from ._koopman import KoopmanEffect
from ._foundation import FoundationEffect
from ._patch_basis import PatchBasisEffect
from ._temporal_operator import TemporalOperatorEffect
from ._inertia import InertiaEffect, ThermalInertiaEffect, DegreeDayEffect, WarpedCalendarEffect, MacroTrendEffect
from ._kan import KANEffect
from ._single_index import SingleIndexEffect
from ._signature import SignatureEffect
from ._prior_spectral import PriorSpectralEffect
from ._hippo import HiPPOEffect
from ._transformer import TransformerEffect
from ._bispectrum import BispectrumEffect
from ._scattering import ScatteringEffect
from ._tjepa import TJEPAEffect
from ._fno import OperatorEffect
from ._hurst import HurstEffect
from ._ssa import SSAEffect

# Utility functions exposed for the StaticTAM model
from ._factory import (
    create_effects_from_parsed_terms,
    initialize_effects,
    categorical_ranges,
    resolve_vocabulary,
    fixed_ranges,
    categorical_range,
    categorical_features,
    extrapolating_features,
    build_phi_from_effects,
    build_penalty_from_effects
)

__all__ = [
    # Abstract Base
    "BaseEffect",
    
    # Concrete Effects
    "OffsetEffect", 
    "LinearEffect",
    "FourierEffect",
    "SplineEffect",
    "CategoricalEffect",
    "ChebyshevEffect",
    "WaveletEffect",
    "NeuralEffect",
    "RBFEffect",
    "UniversalPhysicsEffect",
    "TensorProductEffect",
    "TreeEffect",
    "LinearTreeEffect",
    "PIDEffect",
    "KoopmanEffect",
    "FoundationEffect",
    "PatchBasisEffect",
    "TemporalOperatorEffect",
    "WarpedCalendarEffect",
    "MacroTrendEffect",
    "DegreeDayEffect",
    "ThermalInertiaEffect",
    "InertiaEffect",
    "KANEffect",
    "SingleIndexEffect",
    "SignatureEffect",
    "PriorSpectralEffect",
    "HiPPOEffect",
    "TransformerEffect",
    "BispectrumEffect",
    "ScatteringEffect",
    "TJEPAEffect",
    "OperatorEffect",
    "HurstEffect",
    "SSAEffect",

    # Factory / Assembly
    "create_effects_from_parsed_terms",
    "initialize_effects",
    "categorical_ranges",
    "resolve_vocabulary",
    "fixed_ranges",
    "categorical_range",
    "categorical_features",
    "extrapolating_features",
    "build_phi_from_effects",
    "build_penalty_from_effects",
]