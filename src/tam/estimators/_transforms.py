# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Target transforms of ``sTAM``: the forward map, its inverse, and the mean and scale on the response scale.

``z`` is the modelled target, ``y`` the observed one and ``ref`` a column known at the forecast origin:

=============  ====================  ==============  ================
``kind``       requires              ``z``           ``y``
=============  ====================  ==============  ================
``"none"``     nothing               ``y``           ``z``
``"log"``      ``y > 0``             ``log(y)``      ``exp(z)``
``"log1p"``    ``y > -1``            ``log1p(y)``    ``expm1(z)``
``"growth"``   ``ref > 0``           ``y / ref - 1``  ``ref (1 + z)``
``"level"``    ``ref``               ``y - ref``     ``ref + z``
``"asinh"``    nothing               ``asinh((y - c) / s)``  ``c + s sinh(z)``
``"logit"``    ``y`` inside bounds   logit of the scaled ``y``  inverse logit, scaled
``"boxcox"``   ``y + shift > 0``     Box-Cox of ``y + shift``  its inverse
=============  ====================  ==============  ================

``none``, ``log``, ``log1p``, ``asinh``, ``logit`` and ``boxcox`` are the maps of the engine module
(``tam.model.statistics.estimation._target_transform``); their parameters (``params``) are estimated on the training
target by its ``estimate_params``. ``growth`` and ``level`` live here: they need a reference column.

Every inverse is increasing in ``z`` (``ref > 0`` for ``growth``), so a quantile of ``z`` maps to the quantile of
``y`` at the same level and the conditional distribution function is ``F_y(y) = F_z(g^{-1}(y))``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..model.statistics.estimation import _target_transform as _engine

TARGET_TRANSFORMS = ("none", "log", "log1p", "growth", "level")
PARAMETRIC_TRANSFORMS = ("asinh", "logit", "boxcox")
ALL_TARGET_TRANSFORMS = TARGET_TRANSFORMS + PARAMETRIC_TRANSFORMS
REFERENCE_TRANSFORMS = ("growth", "level")
#: Transforms whose mean and scale on the response scale need the standard deviation on the model scale.
MOMENT_TRANSFORMS = ("log", "log1p") + PARAMETRIC_TRANSFORMS
_ENGINE_KINDS = ("none", "log", "log1p") + PARAMETRIC_TRANSFORMS


#: <target_maps>
def check_domain(y: np.ndarray, ref: Optional[np.ndarray], kind: str, where: str) -> None:
    """Raise ``ValueError`` when ``kind`` cannot be applied to these rows (the message counts the rows that fail).

    ``asinh``, ``logit`` and ``boxcox`` check the training target when their parameters are estimated.
    """
    y = np.asarray(y, dtype=float)
    if kind == "log":
        bad = int(np.sum(~(y > 0.0)))
        if bad:
            raise ValueError(f"target_transform='log' needs a strictly positive target; {bad} {where} row(s) are not.")
    elif kind == "log1p":
        bad = int(np.sum(~(y > -1.0)))
        if bad:
            raise ValueError(f"target_transform='log1p' needs a target above -1; {bad} {where} row(s) are not.")
    elif kind == "growth":
        bad = int(np.sum(~(np.asarray(ref, dtype=float) > 0.0)))
        if bad:
            raise ValueError(f"target_transform='growth' needs transform_ref > 0; {bad} {where} row(s) are not.")


def to_model_scale(y: np.ndarray, ref: Optional[np.ndarray], kind: str, params: Optional[dict] = None) -> np.ndarray:
    """``z = g^{-1}(y)``."""
    y = np.asarray(y, dtype=float)
    if kind in _ENGINE_KINDS:
        return _engine.forward(kind, params or {}, y)
    if kind == "growth":
        return y / np.asarray(ref, dtype=float) - 1.0
    if kind == "level":
        return y - np.asarray(ref, dtype=float)
    raise ValueError(f"Unknown target_transform {kind!r}; expected one of {ALL_TARGET_TRANSFORMS}.")


def to_response_scale(z: np.ndarray, ref: Optional[np.ndarray], kind: str, params: Optional[dict] = None) -> np.ndarray:
    """``y = g(z)``; ``ref`` broadcasts against ``z`` (use a column vector for a matrix of quantiles)."""
    z = np.asarray(z, dtype=float)
    if kind in _ENGINE_KINDS:
        return _engine.inverse(kind, params or {}, z)
    with np.errstate(over="ignore"):
        if kind == "growth":
            return np.asarray(ref, dtype=float) * (1.0 + z)
        if kind == "level":
            return np.asarray(ref, dtype=float) + z
    raise ValueError(f"Unknown target_transform {kind!r}; expected one of {ALL_TARGET_TRANSFORMS}.")


def mean_to_response(
    mu_z: np.ndarray, sigma_z: Optional[np.ndarray], ref: Optional[np.ndarray], kind: str, params: Optional[dict] = None
) -> np.ndarray:
    """Mean of ``y`` given a Gaussian ``z ~ N(mu_z, sigma_z^2)``.

    Exact for ``none``, ``growth`` and ``level`` (affine maps, no ``sigma_z`` needed). For ``log`` it is the log-normal
    mean ``exp(mu_z + sigma_z^2 / 2)`` and for ``log1p`` that value minus one; for ``asinh``, ``logit`` and ``boxcox``
    the engine's second-order correction ``g^-1(mu_z) + (1/2) (g^-1)''(mu_z) sigma_z^2``.
    """
    mu_z = np.asarray(mu_z, dtype=float)
    if kind in MOMENT_TRANSFORMS:
        var = np.zeros_like(mu_z) if sigma_z is None else np.square(np.asarray(sigma_z, dtype=float))
        return _engine.inverse_mean(kind, params or {}, mu_z, var)
    return to_response_scale(mu_z, ref, kind, params)


def scale_to_response(
    mu_z: np.ndarray, sigma_z: np.ndarray, ref: Optional[np.ndarray], kind: str, params: Optional[dict] = None
) -> np.ndarray:
    """Standard deviation of ``y`` given a Gaussian ``z ~ N(mu_z, sigma_z^2)``.

    Exact for ``level`` (``sigma_z``), ``growth`` (``ref * sigma_z``) and the log-normal for ``log`` and ``log1p``
    (``sqrt(exp(sigma_z^2) - 1) * exp(mu_z + sigma_z^2 / 2)``). For ``asinh``, ``logit`` and ``boxcox`` it is the
    delta method ``|(g^-1)'(mu_z)| sigma_z``.
    """
    sigma_z = np.asarray(sigma_z, dtype=float)
    if kind == "growth":
        return np.asarray(ref, dtype=float) * sigma_z
    if kind in ("log", "log1p"):
        var = np.square(sigma_z)
        with np.errstate(over="ignore"):
            return np.sqrt(np.expm1(var)) * np.exp(np.asarray(mu_z, dtype=float) + 0.5 * var)
    if kind in PARAMETRIC_TRANSFORMS:
        return np.abs(_engine.first_derivative(kind, params or {}, np.asarray(mu_z, dtype=float))) * sigma_z
    return sigma_z
#: </target_maps>
