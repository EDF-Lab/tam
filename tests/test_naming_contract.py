# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""The orchestrators of ``tam.estimators`` are not aliases of the cores of ``tam.model``."""

from __future__ import annotations

import tam


def test_the_orchestrators_are_not_aliases_of_the_cores():
    assert tam.sTAM is not tam.StaticTAM
    assert tam.oTAM is not tam.OperaTAM


def test_the_reserved_orchestrator_names_are_not_exported():
    for name in ("aTAM", "kTAM", "hTAM", "cTAM", "autoTAM"):
        assert not hasattr(tam, name), name
        assert name not in tam.__all__
