# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""The status labels of the engine diagram are the ones ``THEORY.md`` declares."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "THEORY.md").exists(), reason="not running from a repository checkout")
STABLE_EFFECTS = {
    "Offset", "Linear", "Fourier", "Spline", "Categorical", "Chebyshev", "Wavelet", "Neural", "RBF", "TensorProduct", "Tree",
    "LinearTree", "PID",
}


@pytest.fixture(scope="module")
def diagram():
    pytest.importorskip("matplotlib")
    spec = importlib.util.spec_from_file_location("architecture_diagram", ROOT / "docs" / "generate_architecture_diagram.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def theory():
    return (ROOT / "THEORY.md").read_text(encoding="utf-8")


def test_every_effect_takes_its_tier_from_its_theory_heading(diagram, theory):
    tiers = diagram.spectrum_tiers(theory)
    assert list(tiers) == diagram.spectrum_names()
    assert {name for name, tier in tiers.items() if not tier} == STABLE_EFFECTS
    assert {tier for tier in tiers.values() if tier} == {"beta"}
    without = theory.replace("(math/spectrum/KAN.md) (BETA)", "(math/spectrum/KAN.md)")
    assert without != theory and diagram.spectrum_tiers(without)["KAN"] == ""


@pytest.mark.parametrize(
    "name, tier",
    [
        ("KalmanTAM", "beta"), ("HierarchicalTAM", "beta"), ("NeuralTAM", "exp"), ("AutoTAM", "exp"), ("SafetyTAM", "exp"),
        ("DiagnosticsTAM", "exp"), ("AdaptiveTAM", ""), ("OperaTAM", ""), ("BenchmarkTracker", ""),
    ],
)
def test_the_other_boxes_take_their_tier_from_theory(diagram, theory, name, tier):
    assert diagram.module_tier(theory, name) == tier
