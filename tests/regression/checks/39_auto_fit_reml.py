# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Penalties chosen by Laplace-REML (efs_newton): spline, tensor product, categorical/linear, and location-scale."""
import tam as ta
from common import BASE, DATE, GROUP, TARGET

FORMULA = "load ~ s(temperature, k=10) + s(toy, k=10) + " + BASE


def run(res):
    res.static("spline", FORMULA, auto=True, fit_args={"criterion": "reml"})
    res.static("tensor", "load ~ te(s(temperature, k=6), s(toy, k=6)) + " + BASE, auto=True, fit_args={"criterion": "reml"})
    res.static("categorical_and_linear", "load ~ l(temperature) + c(month, n_cat=12, topo='nominal') + " + BASE, auto=True, fit_args={"criterion": "reml"})

    def distributional_reml():
        model = ta.StaticTAM(
            formula={"mu": "load ~ s(temperature, k=8) + " + BASE, "sigma": "~ s(temperature, k=6) + c(day_type_week, n_cat=7, topo='nominal')"},
            group_col=GROUP,
            date_col=DATE,
            dist_kwargs={"log_target": False},
        ).auto_fit(res.train, criterion="reml")
        res.forecast("dist_reml.median", res.test[TARGET], model.predict_median(res.test))
        res.value("dist_reml.mu_stop", getattr(model._location_submodel_, "reml_stop_reason_", "none"))
        res.value("dist_reml.sigma_stop", getattr(model._scale_submodel_, "reml_stop_reason_", "none"))

    res.attempt("dist_reml", distributional_reml)
