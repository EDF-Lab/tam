# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Draws the engine diagram of ``THEORY.md``: data, core engine, estimators, meta-learners and output.

The spectrum dictionary is read from ``tam.model.spectrum.__all__``, so a new effect appears in the diagram when the script is run
again, once ``SPECTRUM_PAGES`` names the page of its ``THEORY.md`` heading. Every BETA and EXP label is read from ``THEORY.md``. The
layout and the other boxes are written here. The script needs no dataset file and no network.

The figure is written to ``docs/source/_static/architecture_diagram.png``. Run it from the repository root:
``python docs/generate_architecture_diagram.py``.
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import tam.model.spectrum as spectrum

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "source" / "_static" / "architecture_diagram.png"
THEORY = ROOT / "THEORY.md"

WIDTH, HEIGHT = 160.0, 100.0
INK = "#1d2a33"
LANES = {  # lane: (fill, edge, title colour)
    "data": ("#cfe3ee", "#7fa9c2", INK),
    "core": ("#cdebd9", "#6fb592", INK),
    "estimators": ("#e6dcf3", "#9b84c4", INK),
    "meta": ("#24636b", "#174248", "white"),
    "output": ("#f3b35c", "#d58a25", INK),
}
BOX = {"data": "#e8f2f8", "core": "#e5f5ec", "estimators": "#f4effb", "meta": "#dcebec", "output": "#fde6c4"}
STATUS = {"beta": "BETA", "exp": "EXP", "new": "new in 1.6.3"}
# effect class (without "Effect") -> page of math/spectrum whose heading in THEORY.md carries its tier
SPECTRUM_PAGES = {
    "Offset": "LINEAR", "Linear": "LINEAR", "Fourier": "FOURIER", "Spline": "SPLINES", "Categorical": "CATEGORICAL",
    "Chebyshev": "CHEBYSHEV", "Wavelet": "WAVELETS", "Neural": "NEURAL", "RBF": "RBF", "UniversalPhysics": "PHYSICS_PIKL",
    "TensorProduct": "CROSS_TENSOR", "Tree": "TREE", "LinearTree": "LINEAR_TREE", "PID": "PID", "Koopman": "KOOPMAN_DMD",
    "Foundation": "FOUNDATION", "PatchBasis": "PATCH_BASIS", "TemporalOperator": "TEMPORAL_OPERATOR",
    "WarpedCalendar": "WARPED_CALENDAR", "MacroTrend": "MACRO_TREND", "DegreeDay": "DEGREE_DAY",
    "ThermalInertia": "THERMAL_INERTIA", "Inertia": "THERMAL_INERTIA", "KAN": "KAN", "SingleIndex": "SINGLE_INDEX",
    "Signature": "SIGNATURE", "PriorSpectral": "PRIOR_SPECTRAL", "HiPPO": "HIPPO_SSM", "Transformer": "TRANSFORMER_FAVOR",
    "Bispectrum": "BISPECTRUM", "Scattering": "WAVELET_SCATTERING", "TJEPA": "T_JEPA", "Operator": "FNO", "Hurst": "HURST",
    "SSA": "SSA",
}


def spectrum_names() -> list[str]:
    """The public effects of the spectrum registry, in the order of the registry."""
    names = []
    for attribute in spectrum.__all__:
        member = getattr(spectrum, attribute)
        if isinstance(member, type) and issubclass(member, spectrum.BaseEffect) and member is not spectrum.BaseEffect:
            names.append(attribute.removesuffix("Effect"))
    return names


def spectrum_tiers(theory: str) -> dict[str, str]:
    """``"beta"`` or ``""`` for every effect: whether the heading of its page in ``theory`` is marked ``(BETA)``."""
    heading = r"^### .*\]\(math/spectrum/(\w+)\.md\)( \(BETA\))?[ \t\r]*$"
    marked = {page: bool(mark) for page, mark in re.findall(heading, theory, re.MULTILINE)}
    tiers = {}
    for name in spectrum_names():
        page = SPECTRUM_PAGES.get(name)
        if page not in marked:
            raise KeyError(f"{name}Effect: name in SPECTRUM_PAGES the page of its heading in THEORY.md.")
        tiers[name] = "beta" if marked[page] else ""
    return tiers


def module_tier(theory: str, name: str) -> str:
    """``"beta"``, ``"exp"`` or ``""``: the label ``theory`` writes after the class ``name``."""
    found = re.search(rf"`{name}`\*{{0,2}} \((BETA|EXP)\)", theory)
    return found.group(1).lower() if found else ""


def _box(ax, x: float, y: float, w: float, h: float, fill: str, edge: str, lw: float = 1.2) -> None:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", fc=fill, ec=edge, lw=lw))


def _text(ax, x: float, y: float, text: str, size: float = 11.0, weight: str = "normal", color: str = INK, **kwargs) -> None:
    ax.text(x, y, text, ha=kwargs.pop("ha", "center"), va="center", fontsize=size, fontweight=weight, color=color, **kwargs)


def _lane(ax, kind: str, x: float, y: float, w: float, h: float, title: str) -> None:
    fill, edge, colour = LANES[kind]
    _box(ax, x, y, w, h, fill, edge, 1.6)
    _text(ax, x + w / 2, y + h - 3.2, title, 14.0, "bold", colour)


def _card(ax, kind: str, x: float, y: float, w: float, h: float, name: str, note: str, status: str = "") -> None:
    _box(ax, x, y, w, h, BOX[kind], LANES[kind][1])
    _text(ax, x + w / 2, y + h * (0.70 if note else 0.55), name, 12.0, "bold")
    if note:
        _text(ax, x + w / 2, y + h * (0.43 if status else 0.32), note, 9.5, linespacing=1.35)
    if status:
        _text(ax, x + w / 2, y + 2.0, STATUS[status], 9.5, "bold", "#8a3b12")


def _arrow(ax, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=15, lw=1.5, color=INK, shrinkA=0, shrinkB=0))


def draw() -> plt.Figure:
    fig = plt.figure(figsize=(16.0, 10.0), dpi=120)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, HEIGHT)
    ax.axis("off")
    _text(ax, WIDTH / 2, 96.0, "Time series Additive Model", 24.0, "bold")

    # data lane
    _lane(ax, "data", 2, 28, 23, 63, "Data")
    _card(ax, "data", 4.5, 62, 18, 18, "Tables", "streaming and batch,\ngrouped series")
    _card(ax, "data", 4.5, 36, 18, 18, "Normalisation", "feature ranges and\ntarget scaling")

    # core lane
    _lane(ax, "core", 29, 28, 57, 63, "Core engine")
    _card(ax, "core", 31.5, 73, 52, 11, "StaticTAM", "primal penalised solver, batched over groups")
    _box(ax, 31.5, 46.5, 52, 24.5, BOX["core"], LANES["core"][1])
    _text(ax, 57.5, 68.4, "Spectrum dictionary", 12.0, "bold")
    _text(ax, 81.5, 68.4, "* BETA", 9.5, "bold", "#8a3b12", ha="right")
    theory = THEORY.read_text(encoding="utf-8")
    tiers = spectrum_tiers(theory)
    names = list(tiers)
    columns = 4
    rows = -(-len(names) // columns)
    for index, name in enumerate(names):
        column, row = divmod(index, rows)
        label = f"{name} *" if tiers[name] else name
        _text(ax, 33.0 + column * 12.8, 65.6 - row * (18.0 / max(1, rows - 1)), label, 8.6, ha="left")
    _box(ax, 31.5, 30.5, 52, 14, BOX["core"], LANES["core"][1])
    _text(ax, 57.5, 41.8, "Statistics layer", 12.0, "bold")
    statistics = ("REML / GCV smoothing", "PIRLS generalised linear models", "location-scale: decoupled and joint",
                  "quantiles and expectiles", "conformal calibration", "copula dependence")
    for index, entry in enumerate(statistics):
        row, column = divmod(index, 2)
        _text(ax, 33.5 + column * 26.0, 38.2 - row * 2.9, entry, 9.6, ha="left")

    # meta-learner lane
    _lane(ax, "meta", 90, 28, 40, 63, "Meta-learners")
    learners = (("AdaptiveTAM", "rolling windows"), ("KalmanTAM", "state-space tracking"),
                ("HierarchicalTAM", "reconciliation"), ("NeuralTAM", "deep additive"),
                ("OperaTAM", "online aggregation"), ("AutoTAM", "formula search"))
    for index, (name, note) in enumerate(learners):
        row, column = divmod(index, 2)
        _card(ax, "meta", 92 + column * 18.5, 65 - row * 17.3, 17.5, 15.3, name, note, module_tier(theory, name))

    # estimators lane
    _lane(ax, "estimators", 29, 3, 101, 21, "tam.estimators  (new in 1.6.3)")
    _card(ax, "estimators", 32, 5.5, 27, 11.5, "TAM / TAMv1", "one formula, one call:\nfacade and frozen preset")
    _card(ax, "estimators", 66, 5.5, 27, 11.5, "sTAM", "one additive fit\nper basis")
    _card(ax, "estimators", 100, 5.5, 27, 11.5, "oTAM", "simplex blend\nof the bases")
    _arrow(ax, (59, 11.25), (66, 11.25))
    _arrow(ax, (93, 11.25), (100, 11.25))

    # output lane
    _lane(ax, "output", 134, 3, 24, 88, "Output")
    outputs = (("BenchmarkTracker", "scores and reports"), ("DiagnosticsTAM", "model analysis"),
               ("SafetyTAM", "anomaly guards"), ("Final forecasts", "mean, quantiles,\ndistribution"))
    for index, (name, note) in enumerate(outputs):
        _card(ax, "output", 136, 66 - index * 19.6, 20, 17, name, note, module_tier(theory, name))

    # flow
    _arrow(ax, (25, 59), (29, 59))
    _arrow(ax, (86, 59), (90, 59))
    _arrow(ax, (130, 59), (134, 59))
    ax.plot([13.5, 13.5], [28, 11.25], color=INK, lw=1.5)
    _arrow(ax, (13.5, 11.25), (29, 11.25))
    _arrow(ax, (45.5, 24), (45.5, 28))
    _arrow(ax, (130, 11.25), (134, 11.25))
    _text(ax, 47.0, 26.0, "fits through the core engine", 9.5, ha="left")
    return fig


def main() -> None:
    fig = draw()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=120, metadata={"Software": None})
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
