# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Warning categories raised by TAM, so that callers can filter or escalate them."""


#: A feature must leave its trained range by more than this share of the half-range to be reported: any new sample can land
#: a hair outside the training minimum or maximum, and a 0.1% overshoot is not an extrapolation worth a warning.
EXTRAPOLATION_TOLERANCE = 0.01


class TAMExtrapolationWarning(UserWarning):
    r"""
    A forecast evaluates an effect outside the range it was trained on.

    Raised once per model and feature when, after normalisation, a feature read by a non-linear effect
    (``s``, ``f``, ``p``, ``w``, ``rbf``, ``n``, ``t``, ``phys``, or a ``te`` margin) leaves [-1, 1] by more than 1% of its
    half-range, and when a categorical level was not seen in training. ``l()`` never warns, nor does a cyclic term or one
    with ``extrapolate='constant'`` or ``'periodic'``: use ``'constant'`` to hold an effect at the edge of the trained range.
    Escalate the warning in tests with ``warnings.simplefilter("error", ta.TAMExtrapolationWarning)``.
    """


class ValidationOverlapWarning(UserWarning):
    r"""
    Rows of the validation set given to ``sTAM.fit(..., val_data=...)`` are also training rows.

    The base learners are then fitted on the rows their simplex weights are scored on, so the weights favour the most
    flexible basis. Use ``refit_on_full=True`` to fit the weights on a model that never saw those rows and keep the
    final models fitted on all the rows.
    """


import warnings
from contextlib import contextmanager

_collectors: list = []


def warn_extrapolation(feature: str, message: str, stacklevel: int = 3) -> None:
    r"""Raises a ``TAMExtrapolationWarning``, unless a ``collect_extrapolation()`` block is open: it then only records the feature."""
    if _collectors:
        for features in _collectors:
            features.setdefault(feature, message)
        return
    warnings.warn(message, TAMExtrapolationWarning, stacklevel=stacklevel + 1)


@contextmanager
def collect_extrapolation():
    r"""Silences ``TAMExtrapolationWarning`` and collects ``{feature: message}`` of the ones that would have been raised (AutoTAM search)."""
    features: dict = {}
    _collectors.append(features)
    try:
        yield features
    finally:
        _collectors.remove(features)
