# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""The plotting helpers: what they take, and the prefixes of the component names they read."""

import numpy as np
import pandas as pd
import pytest

from tam import sTAM
from tam.common import plotting
from tam.model._math import _TYPE_PREFIXES


def test_the_plots_say_which_model_they_take():
    frame = pd.DataFrame({"x": np.linspace(0, 1, 60), "y": np.linspace(0, 1, 60) ** 2})
    model = sTAM("y ~ e(x)", basis="s").fit(frame)
    with pytest.raises(TypeError, match="decompose"):
        plotting.plot_component(model, frame, "x")
    with pytest.raises(TypeError, match="decompose"):
        plotting.plot_effect_with_model_and_data(model, frame, "x")


def test_the_plotting_prefixes_are_those_of_the_component_names():
    assert set(_TYPE_PREFIXES.values()) - {"offset"} == set(plotting._BASIS_PREFIXES)
    for name, column in (("phys_x", "x"), ("temp_op_load", "load"), ("hp_trend_t", "t")):
        assert plotting._name_features(name, {column}) == [column]
