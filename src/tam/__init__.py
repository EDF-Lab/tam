# SPDX-FileCopyrightText: 2025-2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""
Time series Additive Model (TAM)
The unified framework for interpretable, physics-informed, and high-performance time series forecasting.
"""

from .common.exceptions import TAMExtrapolationWarning, ValidationOverlapWarning
from .estimators import TAM, TAMv1, oTAM, sTAM
from .model.additive import StaticTAM
from .model.opera import OperaTAM
from .model.opera import HierarchicalOperaTAM, TwoTierOperaTAM
from .model.kalman import KalmanTAM
from .model.adaptative import AdaptiveTAM, rolling_windows
from .model.hierarchical import HierarchicalTAM
from .model.neural import NeuralTAM
from .model.safety import SafetyTAM
from .model.autotam.auto_tam import AutoTAM
from .model.statistics import (
    GaussianCopulaTAM,
    ConformalDistributionalTAM,
    GeneralizedParetoTail,
    fit_gpd_tail,
    adaptive_conformal_scores,
    adaptive_conformal_intervals,
)
from .evaluation.tracker import BenchmarkTracker
from .common.plotting import plot_component

__version__ = "1.6.2"

__all__ = [
    "TAM",
    "TAMv1",
    "sTAM",
    "oTAM",
    "StaticTAM",
    "OperaTAM",
    "HierarchicalOperaTAM",
    "TwoTierOperaTAM",
    "KalmanTAM",
    "AdaptiveTAM",
    "rolling_windows",
    "TAMExtrapolationWarning",
    "ValidationOverlapWarning",
    "HierarchicalTAM",
    "NeuralTAM",
    "SafetyTAM",
    "AutoTAM",
    "GaussianCopulaTAM",
    "ConformalDistributionalTAM",
    "GeneralizedParetoTail",
    "fit_gpd_tail",
    "adaptive_conformal_scores",
    "adaptive_conformal_intervals",
    "BenchmarkTracker",
    "plot_component",
    "__version__"
]