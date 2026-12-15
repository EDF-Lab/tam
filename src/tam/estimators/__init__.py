# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""High-level unified TAM estimator API and lifecycle protocols."""

from ._protocols import BaseOnlineEstimator, BaseStaticEstimator, BaseTAMEstimator
from .otam import oTAM
from .stam import sTAM
from .tam import TAM, TAMv1

__all__ = [
    "TAM",
    "TAMv1",
    "sTAM",
    "oTAM",
    "BaseTAMEstimator",
    "BaseStaticEstimator",
    "BaseOnlineEstimator",
]
