
# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

> Source repository: https://github.com/EDF-Lab/tam

> The first official open-source release of the TAM framework under this structure is **[1.2.3]**.

> ⚠️ Note: Versions 1.1.1–1.2.2 correspond to internal development milestones and were not publicly released.

> **[0.0.6]** corresponds to the legacy `weakl` package available on PyPI.

---
## [1.6.3] - 2026-12-10

### Added

- `s()`, `p()` and `w()` terms take `cyclic=True`, alone or as `te()` margins, with `period=` (a positive number, `(low, high)` or `"auto"`) or `bounds=`: wrapped B-splines with a circulant difference penalty, Chebyshev polynomials projected on the periodic constraints (`cyclic_order=1` or `2`) and periodised wavelets. Inputs outside the period are wrapped. Before, the option had no periodic effect on these terms.
- `StaticTAM({"mu": ..., "sigma": ...}).fit(data, select="reml")`, like `auto_fit(data, criterion="reml")`, selects the smoothing of both the location and the scale by REML; `auto_fit(data)` also works on such a model, selecting the location by GCV. Before, `select="reml"` was ignored and `auto_fit` raised `AttributeError`.
- `TAMv1(formula, ...)`, the `TAM("v1", formula, ...)` preset as a class whose defaults stay fixed.
- `strategy` says how the data is used: `"holdout"`, `"holdout_refit"`, `"cv"` (weights from out-of-fold predictions at the smoothing weights of the fit on all the rows), `"select"` (a tournament between `select_candidates`, judged on rows none of them saw) and `"auto"`, the default: `"cv"` when the validation part would hold fewer than 10 rows, else `"holdout_refit"` for a point forecast, else `"holdout"`. A point forecast and a very short series are therefore no longer fitted with a plain holdout by default. `"select"` judges a Tweedie fit with its `power`, and `summary()["refit_on_full"]` is `False` when `"holdout"` wins.
- `fit(..., split=...)` cuts the data for every strategy (shares, or a number of folds for `"cv"`), `fit([frames])` takes your own parts or cross-validation blocks, and `dev_data` gives `"select"` its weight-learning part. `val_size` and `cv_folds` are still accepted.
- `edf()` (effective degrees of freedom as a float, summed over the bases under the weights of the point forecast, or `{basis: {term: value}}` with `by_term=True`; computed on demand from the rows alone: a target is not read), `describe()` (a readable report) and a one-line `repr`.
- A non-cyclic `e(...)` term compiled to `s`, `f`, `p` or `w` now extrapolates as a constant (`extrapolate='constant'`) unless the term sets `extrapolate=` itself. A cyclic term is unchanged, and so is a term written directly as `s(...)`, `f(...)`, `p(...)` or `w(...)`.
- `ValidationOverlapWarning`: `sTAM.fit(X, val_data=V)` warns once when rows of `V` are also rows of `X`, because the simplex weights are then fitted in sample.
- `sTAM.fit(..., refit_on_full=True)` (needs `val_data`) fits the simplex weights on base learners that never saw the validation rows, then refits every base learner on all of `X` and keeps those weights. Without it a plain `holdout` fit with `val_data` is unchanged.
- `sTAM` fits a formula without any smooth term (all bases compile to the same model) once instead of once per basis; the results are identical, `summary()["short_circuit"]` reports it.
- When a base learner cannot be fitted, `sTAM` now retries with a simpler formula (smaller bases, no interactions, linear terms, intercept only) instead of raising or dropping the basis; `summary()["degradations"]` lists the steps. A fit that succeeds at the first attempt is unchanged.
- `sTAM(target_transform=...)` with `"none"` (default), `"log"`, `"log1p"`, `"growth"` and `"level"`, and `transform_ref` for the last two: the model is fitted on the transformed target and every output is mapped back to the response scale. Quantiles and the distribution function map exactly, the point forecast of `log`/`log1p` is the back-transformed fitted value (`transform_kwargs={"mean_correction": True}` gives the log-normal mean, its variance capped at 10 times the training one), and the reference column must be known at the forecast origin. `sTAM(scale_by_group=True)` divides each group's transformed target by its mean absolute value and maps the outputs back. The defaults leave every result unchanged. With per-group blend weights, the correction of the mean of a transformed target uses the weights of the group of the row.
- `sTAM(promote="continuous")` rewrites every bare numeric column of the formula (mean and scale heads) as `e(column)`, so that it is fitted as a smooth term of every basis. Categorical and binary columns, terms inside a function, interaction factors, and the target, group, date and offset columns are left as written. The default `None` is unchanged.
- `e()` takes five keys on every basis: `d` (an integer, or `'auto'`, clamped by the number of distinct values and rows), `smoothness`, `extrapolate`, `cyclic` with `period` (`'auto'` by default) and `adaptive`. A key that a basis has no use for is dropped with the ignored-keyword warning. A graph category is written `c(x, topo='graph', coords='lat:lon')`; `e()` has no `coords` key.
- Interactions in a `TAM` formula: `a:b`, `te(a, b)` and `e(a, b)` are equivalent and can be nested and mixed. A factor of `te()` or of a colon may be an `e()` feature, a bare column (`te(e(x), y)` is `e(x):y`) or a term as written (`te(e(x), c(g))`). A formula that cannot be read raises, and a fit that has to leave terms out warns.
- A formula can end with `| g` to set `group_col`, and `y ~ .` and `y ~ . | g` are written from the dtypes of the training columns. `sTAM` accepts string, `Categorical` and `bool` columns (kept in a reversible integer codec), and `summary()` reports the router rule of each inferred term, each clamped `d` and the group routing.
- `sTAM(scale_guard=True)` (default) holds the scale of a heteroscedastic fit inside the range its linear predictor took on the training rows, so a forecast row whose regressors leave that range no longer gets an exponentially extrapolated scale. Rows inside the range are unchanged. Training rows at the numerical limit of the link (`|eta| >= 30 - 1e-5`) take no part in the range, and the tail family is selected at the guarded scale. A scale model with more than 5% of such rows (`clamp_share`), a failed fit (`pirls_failed`) or a variance of the other rows above 1e6 times the residual variance (`var_ratio`) is replaced by a constant scale for that basis, listed in `summary()["degradations"]`. `scale_guard=False` restores the unbounded scale. `summary()["scale_guard"]` reports the range and the share of clipped rows.
- `compile_tam_formula` raises one `UserWarning` per call that names the keyword arguments a basis ignores (for example `m_pen` on a Chebyshev term). Keywords that set the basis size are translated between bases and are not reported.
- `sTAM(target_transform=...)` also takes `asinh`, `logit` and `boxcox`, with `transform_kwargs` for the parameters of the `log`, `asinh`, `logit` and `boxcox` maps (stored in `transform_params_`), a delta-method scale on the response scale, and a `cdf` of 0 or 1 at the bounds of `logit` and `boxcox`.
- `sTAM` and `TAM` have `predict_quantile` and `anomaly_score` (exact normal score of the probability integral transform); `cdf` and `crps` take `y=None` (the target column); for a 0/1 target `crps` is the Brier score of the predicted probability, which the blend weights of the distribution minimise. They work with `ConformalDistributionalTAM`, `fit_gpd_tail` and `GaussianCopulaTAM`.
- `date_col="auto"` and `group_col="auto"` in `sTAM`, with the reason reported in `summary()["auto_detection"]`.
- Quantile knots: `s(x, placement='quantile')` (or `knots=`) puts the internal knots at quantiles of the training values, with a divided-difference penalty at the Greville abscissae (`knot_penalty='greville'`, or `'index'` for plain differences). `w(x, placement='quantile')` (or `locations=`) does the same for the centres, each with a width following the local spacing. The default of `s()` and `w()` stays `'uniform'`.
- `sTAM(placement=...)` (also through `TAM` and `TAMv1`) says where knots and centres go. `"auto"`, the default, puts the knots of the non-cyclic `e()` splines at quantiles and leaves the other bases evenly spaced; `"quantile"` places every non-cyclic smooth term written with `e()` at quantiles, and in a formula without `e()` its non-cyclic `s()` and `w()` terms; `"uniform"` spaces everything evenly. Cyclic terms stay uniform, and a term that asks for both `cyclic=True` and quantile placement raises.
- `w(x, ..., backbone=True)` adds one unpenalised linear column to a non-cyclic wavelet: the feature held at the edges of its training range (so it follows `extrapolate`) and centred on its training mean. It is part of the one wavelet term. A cyclic wavelet refuses it.
- Basis tokens `sq` and `wq`: the spline and wavelet bases with quantile placement of the same terms, to blend next to `s` and `w` (`basis="s|sq|f|p|w|wq"`, or the preset `"classic_q"`). A formula with nothing to place gives them the fit of `s` or `w`; with the default `placement="auto"` the spline `s` already has quantile knots, so `sq` differs from it only with `placement="uniform"`.
- Documentation: the user guide `TAM.md`, and the pages `math/estimators/` and `architecture/estimators/` on the multi-basis estimators, the scale guard and the simplex aggregation.
- `StaticTAM({"mu": ..., "sigma": ...}, dist_kwargs={"solver": "joint_efs"})` estimates the mean and the log-variance together (Newton steps with Fisher fallback, generalised Fellner-Schall updates of the smoothing weights), for a Gaussian location, a Gamma scale head and one group; with selected and with fixed smoothing the location keeps the weights of the joint solve, so its leverages are those of that solve. The default `solver="decoupled"` is unchanged.
- Quantiles of count and binary targets in `sTAM` and `TAM` are integers: for a blend, the smallest integer `y` with `sum_b w_b F_b(y) >= tau`, `F_b` the exact distribution functions (negative binomial and Tweedie included). Continuous targets keep the grid inversion. Columns of levels such as 0.005 are named `q_00.5`, and quantile columns keep the order of the levels asked.
- The options of the `TAMv1` preset are pinned one by one and checked by a test, so a later change of an `sTAM` default does not move them.
- `TAMv1(expectiles=...)` fits direct asymmetric-L2 expectiles, blended on their own score, and `predict_expectiles()` returns them; with `distributional=True` it also derives expectiles from the predictive distribution at any level.
- `family="tweedie(1.3)"` sets the Tweedie power; `family="tweedie"`, and a Tweedie family found by `family="auto"`, estimate it from the training rows by maximum likelihood (`summary()["tweedie_power"]`). A power given in `engine_kwargs` is still used.
- The blend of several bases comes from `e()` terms only: a `TAM` formula without one is fitted once, as written, with no loop over the bases and no blend (write `e(x)` rather than `s(x)` to get it). A single `basis` still rewrites `s()` terms into it.
- With `family="gamma"` and a modelled scale, quantiles, distribution function, CRPS and anomaly scores come from the gamma law of the fitted mean and variance, so they stay positive.
- A Gaussian `TAM` target whose training variance is below `1e-4` is fitted standardised and reported in its own units (`summary()["target_units"]`), so the fit does not depend on those units.
- `TAM(distributional=False)` with levels in `quantiles` warns that it fits expectiles.

### Changed

- Documentation: the defaults of the effect cheatsheet in `THEORY.md` and the Chebyshev penalty `1 + n^{2s}` are stated as the code applies them, and the quantile placement is derived in `math/spectrum/SPLINES.md` and `WAVELETS.md`.
- Documentation: the simultaneous location-scale estimation and the bounded reweighting with rollback are derived in `math/statistics/02_distributional.md`, with the matching `architecture/` pages.
- Documentation: every spectrum page shows the design columns and the penalty of its effect, drawn by `docs/generate_spectrum_math_figures.py`, the seven classical bases included; the engine diagram is drawn by `docs/generate_architecture_diagram.py`, with the BETA and EXP labels of `THEORY.md` (the research spectrum bases and `phys()` are BETA); the presentation slides are corrected and share one theme.
- The front page (`README.md`) presents `TAMv1` and `TAM(method=...)` first, with a new overview graphic; the engine overview, its diagram and the status flags are in `THEORY.md`, and the user guide `TAM.md` is part of the built documentation.
- `p(x, k=n)` sets the degree to `n` when `deg` is not given. `k` used to be ignored and the degree stayed 5, so a formula that writes `k` on `p()` now gives other results.
- `grid_search_fit()` over penalty tokens only (`ap`, `lambda_p`) builds the design and the covariances once and reuses them, also for tokens written inside `te()` margins; effects whose penalty is set from the training rows, alone or as margins, are initialised for every candidate, and the results are the same.
- Fourier `f()` and Chebyshev `p()` terms now default to Sobolev order `s=2` (they were `s=1` and `s=0`). A non-cyclic wavelet `w()` term now defaults to `extrapolate='constant'`: beyond the training range it holds its value at the edge instead of continuing. A cyclic `w()` keeps `'continue'`. This applies to every model that fits these terms without writing `s=` or `extrapolate=`; pass them to keep the previous behaviour.
- A non-cyclic Fourier `f()` term now defaults to `extrapolate='constant'` (it was `'continue'`, a periodic continuation that oscillates beyond the training range). A cyclic term keeps `'continue'`, and an explicit `extrapolate=` is kept.
- A non-cyclic spline `s()` term of a head with a log link now defaults to `extrapolate='constant'` (it was `'linear'`, which grows exponentially on the response scale beyond the training range): `StaticTAM` with `loss='poisson'`, `'negative_binomial'`, `'gamma'` or `'tweedie'`, margins of `te()` included, and the scale model of a location-scale `StaticTAM`. Identity and logit links keep `'linear'`, a cyclic term keeps `'continue'`, and an explicit `extrapolate=` is kept.
- Circular categories, `c(g, topo='fourier')`, now take a Sobolev order `s` (default 2) in their penalty, so neighbouring levels are tied together; they used to be penalised as `s=0`. Pass `s=0` for the previous behaviour.
- `e(a, b, c)` is one tensor product of the three features, like `te(e(a), e(b), e(c))` and `e(a):e(b):e(c)`. `high_dim_strategy="pairwise"` writes all the pairs instead, every margin capped at 6 coefficients in all four bases. A categorical feature (text, categorical, boolean or binary) is detected the same way in all these writings, and `e(g, h)` of two categories is their interaction.
- A bare numeric column of a formula is routed by dtype and geometry: a binary column (`bool`, or the values 0 and 1) and an integer that never decreases with `date_col` (such as `year`) become linear terms, and a string, unordered Categorical or non-monotonic integer with 3 to 12 values becomes a nominal category. An integer with 2 values other than 0 and 1 is no longer a category.
- `sTAM`, `TAM` and `TAMv1` take `auto_categorical=True` and `max_cat_cardinality=50`: a bare column that is boolean, a whole-number flag, or an integer with at most 50 values and three rows each (unless it never decreases with `date_col`) is a nominal category, so `month`, `day_type_week` or a holiday flag need no `c()`. The routes are fixed on the training rows and `inferred_categoricals_` lists the numeric columns concerned. `l()` and `c()` always win. The line above is the routing with `auto_categorical=False`, which `compile_tam_formula` on its own also follows.
- The categorical terms the compiler writes carry `unseen='mean'`: a level never seen in training takes the average effect of the levels. An explicit `c(...)` is unchanged.
- `sTAM`, `TAM` and `TAMv1` with `distributional=False` fit no quantile or expectile level unless asked: the default `quantiles=True` used to add five asymmetric least squares fits per basis, returned as `q_XX`. `predict` then gives `y_pred` only; give the levels (`quantiles=(...)` or `expectiles=...`) or use `distributional=True`. A model without a validation frame is then refitted on all the rows (`strategy="auto"`), and `strategy="select"` judges its mean by deviance. `predict_quantiles` now raises a `ValueError` for a level that was not fitted, and does not return the fits of `expectiles=` as quantiles.
- An `e()` factor of an interaction (`te()`, `a:b`) over a numeric column of more than two values is a smooth, as `e()` on its own, with or without `d`. It used to become a category when the column held 3 to 12 whole values: the `d` was dropped, the interaction was shrunk as one penalised category by category effect, and codes such as years gave a matrix of thousands of columns that did not fit in memory, after which the fit left the interaction out. Write `c(x)`, or the bare column, for a category: with integer codes, `e(temperature, day_type_week)` is now a smooth surface, and `e(temperature):day_type_week` one curve per day.
- A formula holding `e()` only as a factor of a colon interaction no longer rewrites its explicit `s()`, `f()`, `p()` and `w()` terms, alone or as factors of a colon interaction, to the basis being compiled.
- `cyclic=True` in `e()` now adds `period='auto'` when neither `period` nor `bounds` is given.
- `family="auto"` also infers `negative_binomial` (non-negative integers with variance above 1.5 times the mean) and `tweedie` (non-negative non-integers with at least 5% zeros); it used to give `poisson` for every non-negative integer target and `l2` for the rest.
- `sTAM.cdf` is a linear pool of the exact distribution functions of the bases (it interpolated the 19-quantile grid and jumped to 0 and 1 beyond the 5% and 95% quantiles).
- `sTAM.summary()["weighted_edf"]` is `None`.
- When the automatic smoothing selection of a location or scale sub-model of a location-scale `StaticTAM` fails, a `UserWarning` reports the error before the sub-model is fitted without it (the fallback was silent).
- The summary of a cyclic `f()` term says `cyclic`.
- The wavelet curve of an `e()` term has two scales of `d` locations and, when it is not cyclic, the linear column of `backbone=True`: `2d + 1` columns (`2d` when cyclic). In an interaction there is no linear column, and a factor of a tensor product with a category or a second curve has at most 5 locations.
- `sTAM`, `TAM` and `TAMv1` weight the bases by trimming (`weighting="trim"`, the new default): the mean, the distribution and the quantiles each keep the bases whose validation loss is at most 1.25 times the best (`trim_ratio=1.25`), with equal weights, and a basis whose loss is not finite is dropped. `weighting="simplex"` keeps the convex weights of before. Direct expectiles are unchanged.
- The Fourier and Chebyshev terms written with `e()` have Sobolev order `s=1` unless the term gives `s=` or `smoothness=`.
- The degree of a Chebyshev term written with `e()` is at most 12 for a curve or a varying slope (`e(x):z` with numeric `z`), and at most 10 in a tensor with a category or a second curve.
- An `e()` term that gives no size takes at most one less than the number of distinct values of its column (at least 2), like a written `d`; wavelet locations in a tensor product are limited by that number too. `summary()["clamped_d"]` lists the terms concerned.
- The spline knots of a non-cyclic `e()` term follow the quantiles of the training values (`placement="auto"`). With `extrapolate='linear'` or `'saturation'` this also changes the slope beyond the data: it is the slope of the fitted curve at its edge. The default of `e()`, a constant, is not concerned.
- Terms written directly as `s()`, `f()`, `p()` and `w()` keep the defaults of their basis.

### Fixed

- A formula with grid-search tokens after a `c()` term, or inside a `te()` margin, is recognised as a grid-search template.
- Simplex weights of `1e-12` or less, which are rounding of the solver, no longer take part in a multi-basis forecast: the solver returns weights below `1e-12` as exact zeros (the others are rescaled), and mixture quantiles and CRPS leave out any basis weighted at or below `1e-12`. Such numerical-zero weights could stretch the value grid of the mixture and so move quantiles and CRPS from one environment (Python and PyTorch version, thread count) to another.
- The weighted refit of the location (`refit_rounds > 0`) selects the smoothing with the observation weights, bounds the inverse-variance weights (`dist_kwargs={"weight_range": 25}`) and keeps the previous round when the log-likelihood drops (`rolled_back` in `refit_history_`). `leverage()` of a refitted location no longer needs the weight column, and `sTAM` predicts with the refitted location.
- A string option such as `unseen='zero'`, `kernel='tps'` or `coords='x:y'`, alone or inside a `te()` margin, was read as a grid-search token, so the model asked for `grid_search_fit()` and raised "Model has grid tokens". The declared list of plain string options is completed, and a test keeps it in step with the options the effect factory reads.
- A fitted model with a scale head or a GLM family can be pickled (`pickle.dumps` / `loads`): the GLM variance functions are named module-level functions, and `TAM(method="v1")` no longer recurses when it is loaded.
- `sTAM.summary()["total_params"]` counted nothing (it read an attribute the base learners do not have); it now sums their coefficients, counting a learner shared by several bases once.
- `sTAM(family="huber")` and `family="student_t"` with `distributional=True` no longer raise `KeyError`.
- `GaussianCopulaTAM.fit` no longer refits a margin that is an already fitted `TAM`.
- The extrapolation warning no longer fires for any effect whose `extrapolate` is already `'constant'` or `'periodic'`, `s`/`f`/`p`/`w` or not, so it stops asking the user to set what is set. This includes `wcal()`, periodic by default, whose regime column is then wrapped without a warning.
- The Tweedie distribution function and quantiles are bounded in time and memory for large rates (a translated gamma law with the first three cumulants takes over), give NaN for a non-finite mean, and a Tweedie model can be pickled.
- The out-of-memory handler of the solver reduces the batch of the device that failed, also when it is not the default one.
- `SafetyTAM` returns its quantile columns in the order of the levels given, sorted or not.
- Mixture models and `posterior_prediction` return rows in the order of the input frame (they came back in date order), work with the model on a GPU, follow the default precision, and `posterior_prediction` includes the offset.
- Predicting an empty frame raises a `ValueError` that says so.
- `deviance_metric()` takes the Tweedie `power` and the negative binomial `dispersion`.
- A REML fit with no more rows than unpenalised coefficients no longer returns a criterion of `-1e300`.
- A tensor-product margin that reads several columns is initialised with all of them.
- The Box-Cox power estimated from the data stays within [-5, 5], and a constant target is left as it is.
- `grid_search_fit()` keeps the reweighting state (dispersion) of the winning candidate and sees categorical levels like `fit()`; GCV forwards the observation weights.
- Tree effects: the summary works with `max_leaves`, and their tensors follow the default precision (devices without float64).
- Chebyshev terms refuse `deg < 1` and `s < 0`, and a high Sobolev order no longer overflows the integer degrees.
- `plot_component` and `plot_effect_with_model_and_data` raise a `TypeError` that points to `decompose()` for an estimator they cannot read, and recognise the component names of every effect type.
- A `+` inside the parentheses of a term no longer splits a formula, and `StaticTAM.show_syntax()` shows the current defaults.
- The Tweedie quantiles of rows with many jumps (power close to 2) are interpolated between rates solved exactly, instead of a bisection of every row that could take minutes; they agree with it to about 1e-5 in relative value.
- `sTAM`, `TAM` and `TAMv1` refuse an unknown `family` name when they are built, with the list of the supported ones; `"expectile"` and `"quantile"` point to `expectiles=` and `quantiles=`.
- Every other name of a family is read, whatever its case, spaces or hyphens: `"negative-binomial"`, `"student"`, `"studentt"` and `"compound_poisson"` used to fail in every basis during the fit.

---

## [1.6.2] - 2026-11-23

### Added
- `reml_objective(..., compute_hess=True, hess_out=...)` returns the analytic Hessian of the REML criterion in `log(lambda)` (exact for the working system held fixed, known and unknown scale, any number of groups). `auto_fit(criterion="reml")` records `reml_stop_reason_` (`newton_ok`, `newton_bounds` or `newton_step_limit`) and `reml_iterations_` (one entry per reweighting pass for a GLM loss).

### Changed
- `auto_fit(criterion="reml")` is much faster: the search on `log(lambda)` is a few clamped fixed-point steps followed by a safeguarded Newton search with the analytic Hessian (flat and bound coordinates are set aside, the step is a modified Newton step, the search stops on the exact Newton decrement) in place of L-BFGS-B; block-wise penalty determinants, shifted trace-ratio starting points screened in one batched float64 Cholesky, reuse of the design and of the penalty basis across reweighting passes, joint refit of the dispersion for GLM losses, a unit-mean penalised-deviance line search and a safeguarded Anderson window of 3 in the warm-started reweighted passes. Fixed-penalty fits (cold start) are unchanged. Reweighted GLM fits, and the distributional and conformal quantiles built on them, can move by up to about 6e-6 of the standard deviation of the target (within the iteration tolerance); held-out errors are unchanged.
- On a one-year hourly load extract, `auto_fit(criterion="reml")` fits five models in 0.59 s instead of 2.37 s (4.0 times faster, with the same REML criterion to 0.001 and the same smoothing parameters), and 5.4 times faster on a grid of 106 synthetic cells and 5.2 times faster on 103 published models (206 fits) than in 1.6.1; fixed-penalty `fit()` is 4.5 times faster and `predict()` takes about 0.01 s instead of 0.08 s, with predictions equal to the printed precision. The scaling of the outward slope in `linear` and `saturation` extrapolation by `2 / degree` for REML-fitted splines is the only change that moves accuracy, and lowers the held-out error of spline-based models (RMSE 1541 to 1276 for a spline model, Poisson deviance 1.52 to 0.96).
- The Newton search ends at a stationary point of the criterion, which is not always the one L-BFGS-B reaches: on weakly identified coordinates the criterion has several. Against the converged L-BFGS-B search of the same release, 41 of the 211 REML fits of the published-model run end more than 0.5 unit apart (25 of them lower), and 8 of the 206 lose more than 0.01 of held-out D2 (worst 3.45, one count model; against 1.6.1: 8 fits, worst 0.17). No fit ends on an abnormal line-search termination (30 of 211 did with L-BFGS-B), 3 of 211 end on `newton_step_limit`.
- Covariances are formed from a structured design (one-hot and `te(smooth, cat)` blocks), once for group-invariant effects, and in row tiles for stateless designs too large for memory; categorical and tensor margins are cached across `te()` terms; data ingestion reads columns of NumPy arrays or Polars-like frames without copying (Polars stays optional).
- `AdaptiveTAM.simulation()` solves the windows of a Gaussian corrector made of an intercept, linear and categorical effects from prefix sums of outer products in `O(D^2)` per window instead of `O(W D^2)`. Forecasts can differ from 1.6.1 by about 1e-9 of the standard deviation of the target, from the summation order.
- The forward maps of the HiPPO, Signature, Scattering, Attention, Temporal Operator, Bispectrum, Patch Basis, Foundation, Koopman, T-JEPA, KAN, inertia, Tree and Categorical effects are vectorised (no Python loop over time, channels or heads); their columns and penalties are unchanged.
- `SplineEffect` evaluates its B-spline basis on the active knot span only (`O(T k^2)`, independent of the number of knots), caches knot tables per device, and contracts coefficients without building the `(G, T, K)` design (`contract_coefficients`, `contract_batched_splines`); fixed-penalty fits are unchanged. Predictions can differ from 1.6.1 by about 1e-9 of the standard deviation of the target, from the summation order.
- REML-fitted splines scale the outward slope of `linear` and `saturation` extrapolation by `2 / degree` (Greville boundary spacing of clamped knots); in-range predictions and fixed-penalty models are unchanged.

### Fixed
- `HierarchicalOperaTAM.predict()` of a single series (no group column) now uses the same dummy group key as the fit, so the frozen forecast uses the learnt weights instead of the initial ones (`DUMMY_GROUP_COL` and `DUMMY_GROUP_VALUE` in `tam.common.utils` are the one source of the key).

---
## [1.6.1] - 2026-11-18

### Added
- Added Bochner QMC RFF spectrum effect (`pspec`, `PriorSpectralEffect`).
- Added HiPPO state-space memory spectrum effect (`hippo`, `HiPPOEffect`).
- Added Performer FAVOR+ causal attention spectrum effect (`attn`, `TransformerEffect`).
- Added Bispectrum quadratic phase-coupling spectrum effect (`bispec`, `BispectrumEffect`) and `hinich_bispectrum_test`.
- Added Wavelet Scattering spectrum effect (`wst`, `ScatteringEffect`).
- Added T-JEPA exogenous latent spectrum effect (`tjepa`, `TJEPAEffect`) with a closed-form encoder (`mode="svd"`, default) and a self-supervised gradient encoder (`mode="vicreg"`).
- Added Fourier Neural Operator spectrum effect (`fno`, `OperatorEffect`).
- Added Hurst fractional Brownian motion spectrum effect (`hurst`, `HurstEffect`).
- Added Caputo fractional derivative orders to `UniversalPhysicsEffect` (integer `phys()` unchanged).
- Added Exp-Centered Unit (`activation='exu'`) mode to `NeuralEffect`.
- Added Singular Spectrum Analysis spectrum effect (`ssa`, `SSAEffect`).

## [1.6.0] - 2026-11-18

### Added
- Added opt-in causal state continuation (`state_in` / `continue_state=True`) in `BaseTAM`, `StaticTAM`, and `build_phi_from_effects`.
- Added opt-in Preconditioned CG, Block-QR, Hutchinson Rademacher trace, Wood analytical GCV gradient, Square-Root Group LASSO, and scale-stability penalty.
- Added opt-in Sinkhorn entropic OT temporal coherence (`coherence_loss='sinkhorn'`) in `HierarchicalTAM` and Conformal Risk Control (`calibrate_crc()` / `predict_crc_intervals()`).
- Added Bernstein Online Aggregation (`algorithm='BOA'`) and `HierarchicalOperaTAM`.
- Added `TwoTierOperaTAM`, another name for `HierarchicalOperaTAM`.
- Added causal path signature spectrum effect (`sig`, `SignatureEffect`).
- Added penalized single-index distributed lag spectrum effect (`si`, `SingleIndexEffect`).
- Added Kolmogorov-Arnold Network edge spline spectrum effect (`kan`, `KANEffect`).
- Added physical RC thermal inertia spectrum effect (`inertia` / `thermal`).
- Added smooth softplus degree-day spectrum effect (`dd` / `hdd_cdd`, `DegreeDayEffect`).
- Added diffeomorphic warped calendar spectrum effect (`wcal`, `WarpedCalendarEffect`).
- Added Hodrick-Prescott macro-trend spectrum effect (`hp_trend`, `MacroTrendEffect`).
- Added Form B `TemporalOperatorEffect` (`op_attn`, `op_hippo`, `op_ssa`).
- Added `PatchBasisEffect` (`patch_basis`) with Causal RevIN and Level-2 Lévy Area hysteresis.
- Added `FoundationEffect` (`foundation`) universal closed-form basis.
- Added Koopman EDMD spectrum effect (`koopman`, `KoopmanEffect`).

## [1.5.1] - 2026-11-09

Patch release, tagged on the repository (no package upload). It carries the hierarchical group axis merged after 1.5.0, a fix of the Kalman filter on missing targets and of the memory budget of the group chunks, and a wider CI. A series without missing targets, and a panel that fits in memory, give the same forecasts as 1.5.0.

### Added
- **`HierarchicalTAM` with a `group_col`**: one hierarchical system per group (for instance per half-hour of the day). Every node keeps its group axis, all nodes must hold the same groups and the same number of rows per group, the global system is `(G, D, D)` and solved in one batched call; the dense CG and the matrix-free CG loop over the groups. The memory check counts the `G * D^2 * 8` bytes. A fit on G groups equals G separate fits, and a single group gives the same coefficients as before.
- **`HierarchicalTAM(align='strict' | 'inner')`**: the nodes are matched on `(group, date)` instead of on row position, and each node is sorted by `(group, date)`. `'strict'` (the default) raises when the nodes do not hold the same keys and lists the first missing keys per node; `'inner'` keeps the keys every node has and warns with the rows dropped per node. Without a `date_col` the nodes are matched by row position and must have the same number of rows.
- **`HierarchicalTAM.additivity_gap_`**: after `fit`, per parent `max |Y_parent - sum Y_children| / mean |Y_parent|`. A parent further than 0.1 % from the sum of its children is reported once by a warning.

### Changed
- `HierarchicalTAM.fit` assembles the joint system in `_assemble_system` and solves it in `_solve` (no change of the results).
- `HierarchicalTAM` with nodes that do not share the same dates now raises instead of silently comparing different dates (`align='inner'` keeps the previous convenience, restricted to the common dates).
- **CI covers more numpy / pandas pairs and the built wheel**: `tests.yml` has a `compat` job (numpy 2.0 + pandas 2.2.2, the oldest declared pair, must pass; pandas 2.3.3 and the newest numpy + pandas run with the pandas `FutureWarning`s and the numpy "generic unit" `DeprecationWarning` turned into errors, allowed to fail while their warnings are cleared) and a `wheel` job that installs the built wheel and runs the suite from a copy of `tests/`. The "generic unit" warning comes from `pd.Timedelta(days=...)` itself with numpy >= 2.5 and pandas 2.x (pandas 3 is clean); no call of this package is at fault. `requirements.txt` has the same lower bounds as `pyproject.toml` (numpy 2.0, pandas 2.2.2, scipy 1.14, matplotlib 3.9); the dependencies stay lower-bounded only.
- **Which arguments change the forecast is written down and tested** (`tests/test_parameters_with_effect.py`, effect pages of `architecture/core/06_the_spectrum_api.md`): the operator weights of `phys()`, the `scaled` factor of `l()` and the difference order of an ordinal `c()` are hidden by the default penalty (`ap=-9`) and act with an explicit one; `f()` has no `scaled` argument (a value given is ignored); a spline gives the same forecast with `extrapolate='continue'` and `'constant'`, a linear term with `'continue'` and `'linear'`. No result changes.

### Fixed
- **`StaticTAM` on a panel of many groups and many features ran out of memory** (`group_col` with, for instance, 4 000 groups of 80 rows and 4 000 features, a request of about 490 GB): the group chunk of the direct solver was sized on the design matrix `N x D` only and held every group at once, although the `D x D` covariance of each group is the larger tensor on a short series. The covariance is now part of the budget of a chunk (`get_safe_group_batch_size`), so the groups are solved in chunks that fit. A panel that fits in memory is solved in one chunk and gives the same coefficients as before; a panel that had to be split gives the same coefficients up to rounding (about 1e-11 relative).
- **`KalmanTAM` no longer becomes more confident on a missing target**: a row without a target left the state mean unchanged but still shrank the state covariance as if it had been observed, so after a run of missing days the filter was too sure of itself and reacted late when the truth came back. The regressors of the rows without a target are now zeroed in the gain and the covariance update (the block update equals the exact update on the observed rows), the process noise is still added at every step, and the forecast and its variance keep the full regressors. Series without missing targets give the same forecasts as before.

## [1.5.0] - 2026-10-20

Minor release for the non-Gaussian losses and for richer effects. New arguments and options are appended after the existing ones and their defaults keep the previous behaviour, so existing calls give the same forecasts. The exceptions are fixes: `auto_fit()` and `grid_search_fit()` on a non-Gaussian loss now use that loss (they used to score the raw response with an identity link), and `phys(x, basis='neural')` no longer crashes at fit.

### Added
- **`auto_fit(criterion='reml')`**: the smoothing parameters maximise the Laplace restricted marginal likelihood (analytic gradient, L-BFGS on `log(lambda)`) instead of the GCV score, for the Gaussian and the GLM losses and for every smoothing coordinate (`m_pen`, `te()` margins, `mode='per_level'`). On a sine with AR(1) noise (300 rows, 25 knots, 12 seeds) the error against the true curve is 0.131 against 0.157 with GCV. The fitted model keeps `smoothing_criterion_` and `reml_score_`. The default stays `'gcv'`, unchanged.
- **`n(..., orthogonalize=True)` and `t(..., orthogonalize=True)`**: the neural or tree block is projected on the orthogonal complement of the rest of the design (intercept, splines, linear terms), estimated once on the training rows, so that it explains only what the interpretable terms cannot. On `y = sin(x1) + x2^2 + 1.5 x1 x2`, the spline of `x1` is 0.81 off the true main effect without the projection and 0.06 with it, at the same total error. Default `False`: unchanged.
- **`te(s(x), c(group), mode='per_level')`** (factor-smooth with one smoothing parameter per level, plus the ridge of the factor, for `auto_fit`) **and `l(z, raw=True)`** (varying-coefficient slope on the raw covariate: the interaction `te(s(x), l(z, raw=True))` is exactly zero where `z = 0`). `mode='shared'` (the default) and `l(z)` are unchanged.
- **`c(..., unseen='edge' | 'mean' | 'zero')`**: what a code that is none of the levels takes. `'edge'` (the default, the behaviour so far) is the effect of the nearest edge level; `'mean'` is the mean of the level effects weighted by their training rows, the proxy of an average level; `'zero'` is no categorical effect (intercept and other terms only). Such a code never raises.
- **Distributional `StaticTAM`: weighted refit of the location, debiased scale, and a record of the fit** (`dist_kwargs`): `refit_rounds` refits the location with the inverse-variance weights of the scale model and alternates until the fitted location moves by less than `refit_tol` (the efficient estimator under a heteroscedastic noise; a line over a noise whose spread varies five times loses about 40% of its error, a 25-knot spline gains almost nothing); `scale_correction="leverage"` (or `"edf"`) divides the squared residuals of the scale model by `1 - h` (the leverage of the location), which removes the downward bias of the scale and the too-narrow intervals of a flexible location on a small sample (the variance of the scale was 17% too low at 150 rows, within 2% with the correction). `StaticTAM.leverage(data)` returns the leverage of each row. The fit records `refit_history_`, `n_refits_`, `converged_` and `log_likelihood_`. The defaults (`refit_rounds=0`, `scale_correction="none"`) are the previous fit, bit for bit.
- **`c(region, topo='graph', coords='x:y', k_neighbors=6)` spatial levels**: a Markov random field over the levels, with the k nearest centroids (mean of the coordinates of the rows of each level) as neighbours and the graph Laplacian as penalty, so a region with few observations borrows strength from the regions around it. A region without any training row has no centroid and keeps the zero effect.
- **`rbf(x1, others='x2', kernel='tps')` thin-plate spline**: parameter-free radial basis on data-driven centres, bending-energy penalty $Z^\top E Z$ on the radial part, polynomial part of degree below `m` (default `m=2`, `2m > d`), isotropic, with the optional `ap_null` as a second smoothing parameter for `auto_fit`. The default extrapolation of this kernel is `linear`. The Gaussian and Matérn kernels are unchanged.
- **`s(x, m_pen=m)` locally adaptive penalty**: the roughness penalty of a P-spline is split in `m` locally weighted parts (smooth B-spline weights that add up to one), each with its own smoothing parameter for `auto_fit`, so a curve that is flat over most of its range and sharply curved in a narrow window is not oversmoothed there. `m_pen=1` (the default) is the ordinary penalty, unchanged; equal parameters give it back exactly; `te(...)` margins with several coordinates are supported.
- **`AdaptiveTAM` on the base of a non-Gaussian loss** (`poisson`, `negative_binomial`, `tweedie`, `gamma`, `binomial`): the windows are fitted as GLMs on the linear predictor, with the link of the base forecast as an offset, so the adapted forecast keeps the support of the family (no negative counts after a stretch of zeros) and a multiplicative drift is tracked on the log scale. `Estimated<target>` is still the correction and `AdaptedEstimated<target>` the adapted mean. `predict_quantiles` returns the quantiles of the family at the adapted mean for the count and Tweedie bases. `clip_to_train_range` is refused for such a base. The Gaussian base is unchanged.
- **`offset(col)` in a formula**: an exposure term with the raw column and a fixed coefficient 1 (no parameter, no extra column in the design matrix), `eta = offset + Phi theta`, for the Gaussian fit, the reweighted fit of the GLM losses, `auto_fit`, `grid_search_fit`, `predict` and `decompose_prediction` (column `effect_offset_<col>`). A rate model is `y ~ offset(log_E) + s(x)` with `loss="poisson"`; doubling the exposure of a row doubles its predicted mean exactly. Another term may not read the same column; `AdaptiveTAM`, `KalmanTAM` and the mixture mode do not read offsets.
- **`c(col)` without `n_cat` takes the distinct integer codes of the training rows as its levels** (`nominal` and `ordinal` topologies): a code set such as `{10, 50, 1000}` gives three columns instead of 1001, and the order of the rows or the gaps between codes change nothing. A feature that another effect also reads (`l(g) + c(g)`) and `grid_search_fit` keep the previous level range `0 .. max code`.
- **`target_transform` on a plain `StaticTAM`** (`"log"`, `"log1p"`, `"asinh"`, `"logit"`, `"boxcox"`, with `transform_kwargs` for the shift, the Box-Cox exponent, the centre and scale, the bounds, and `mean_correction=True`): the model is fitted on $g(y)$, `predict` returns the response scale and `predict_quantiles` inverts the quantiles of the model-scale residuals, so the quantiles are exact and a `"logit"` target stays inside its bounds. `log1p` and `boxcox` are also available in `dist_kwargs={"target_transform": ...}` of the distributional mode. A GLM loss, a dict formula and a mixture refuse the argument.
- **Proper scores for the non-Gaussian families**: `tam.evaluation.unit_deviance`, `deviance_explained` (the proportion of deviance explained $D^2$, equal to $R^2$ for the Gaussian family) and `deviance_metric`; `calculate_regression_metrics(..., family=...)` adds `Deviance` and `D2` (its keys are unchanged without a family). `DragTAM`, `ExpertExpander` and `EnsembleSelector` accept the metric names `poisson_deviance`, `gamma_deviance`, `binomial_deviance` / `logloss`, `negative_binomial_deviance` and `tweedie_deviance`.

### Changed
- **A term `c()` with a single level** (a flag that is constant in the training rows) keeps that level for every row, as before.
- **Faster fits for the non-Gaussian losses** (`poisson`, `gamma`, `binomial`, `negative_binomial`, `tweedie`): the iteratively reweighted loop builds the design matrix once per fit instead of once per pass and per step-halving, and the dispersion refits of the negative binomial and Tweedie losses share it. Same coefficients to $10^{-10}$; about seven times faster on 30 000 rows. When the matrix does not fit in memory the loop builds it by blocks as before.

### Fixed
- **`phys(x, basis='neural')` crashed at fit** (`'NoneType' object has no attribute 'flatten'`: the penalty read the network weights before they existed). The neural weights, the wavelet grid and the basis of a `phys()` term are now set from the whole training tensor before the penalty is built; `grid_search_fit` (static and adaptive) does the same for its candidate effects, so a thin-plate, graph or orthogonalised candidate is no longer built on an identity penalty. A graph term with a missing level only warns.
- **`auto_fit()` and `grid_search_fit()` on the non-Gaussian losses** (`poisson`, `gamma`, `binomial`, `negative_binomial`, `tweedie`): both ignored the loss. `auto_fit()` scored the raw response with an identity link, so the coefficients were least-squares ones that `predict()` then passed through the inverse link, which could explode; `grid_search_fit()` scored the validation set without the inverse link and returned a model without the loss. `auto_fit()` now runs a working-weight GCV (the search scores the working response and Fisher weights of the reweighted fit, and the final fit is the reweighted fit at the selected parameters), and `grid_search_fit()` fits each candidate by the reweighted loop, scores it on the response scale, keeps the loss on the returned model and stores the winning score in `validation_rmse_`. The Gaussian path is unchanged.
- **Two display equations of the theory pages were shown as raw text** (the section on counts and zero-inflated targets of `math/statistics/01_reweighted_estimation.md`, and the list of conformal steps of `math/statistics/04_risk_conformal_evt.md`): a display equation needs a blank line before and after it, also inside a list item. `tests/test_docs_math_blocks.py` checks it on every page of `math/` and `architecture/`.

## [1.4.1] - 2026-10-08

Patch release for probabilistic forecasting: new methods and options only, plus one fix. Existing calls give the same forecasts; the only change of behaviour is that a distributional or mixture `StaticTAM` with the default log target now raises on a training target with values `<= 0` instead of returning a meaningless model (see "Fixed").

- The `DCO` sign-off is required on every commit of a pull request (`DCO`, `CONTRIBUTING.md`, `docs/contributing/dco_howto.md`); a `REUSE` workflow runs `reuse lint` on each push and pull request.
- The `pid()` page of `architecture/core/06_the_spectrum_api.md` says when `d_pen` acts and that the derivative is computed along the frame given to `predict()`; three tests pin `pid` behaviour.

### Added
- **Limiting the CPU threads is documented and tested** (`architecture/core/04_hardware_memory.md`, README): set `OMP_NUM_THREADS` and `MKL_NUM_THREADS` before starting Python. The page also describes a hang of `torch.set_num_threads(n)` seen on one PyTorch / oneMKL build, which reproduces without `tam`; the results of `tam` are unchanged.
- **`loss="negative_binomial"` and `loss="tweedie"`** on `StaticTAM` (log link): overdispersed counts, and positive targets with exact zeros (sparse retail, rain, night-time solar). The negative binomial dispersion is estimated by maximum likelihood after the IRLS fit (or fixed with `loss_kwargs={"dispersion": alpha}`); the Tweedie power is `loss_kwargs={"power": p}` with `1 < p < 2` (1.5 by default) and its dispersion is the Pearson estimate. The estimate is `model.dispersion_`. A negative target raises a `ValueError`.
- **`StaticTAM.predict_quantiles(data, taus)` for `poisson`, `negative_binomial` and `tweedie`**: discrete quantiles for the counts and the quantiles of the compound Poisson-gamma law for Tweedie, which are `0` where the probability of zero exceeds the level; non-negative and non-decreasing in the level by construction. The Poisson loss is otherwise unchanged.
- **`KalmanTAM.predict_quantiles(data, taus)`**: Gaussian quantiles of the online forecast from the predictive variance of the filter, `x' P x + R` in the target scale (for `horizon_steps > 1`, the covariance of the delayed state grown by the process noise of the delay). Returns a DataFrame with `q<tau>` columns, like the distributional `StaticTAM`; like `predict_online`, `data` holds the target. The constructor, `predict_online`, `predict` and `fit` are unchanged. The intervals are as calibrated as `observation_noise_var` and `process_noise_var` are.
- **`AdaptiveTAM.predict_quantiles(data, taus)`**: online quantile forecasts when the `base_model` is a distributional `StaticTAM` (a dict formula). The adaptive correction moves the location; the scale of the base is rescaled at each update by the root mean square of the standardized residuals of the last `training_window_periods` rows that are at least `horizon_steps` old (past residuals only), and the quantiles go back through the target transform of the base. Returns a DataFrame with `q<tau>` columns, like the distributional `StaticTAM`; like `predict_online`, `data` holds the target. A plain base raises a `ValueError`. `predict_online`, `predict` and `fit` give the same results as before for a plain base, and now also accept a distributional one.
- **`dist_kwargs={"target_transform": "asinh" | "logit"}`** on a distributional `StaticTAM`: the location-scale law sits on `arsinh((y - c) / s)` (centre and robust scale estimated on the training target; a skewed, heavy-tailed target with negative values, such as electricity prices) or on the logit of `(y - a) / (b - a)` (a target bounded in `bounds=(a, b)`, estimated from the training range when not given). `predict_median`, `predict_quantile(s)`, `cdf`, `crps`, `anomaly_score` and the conformal intervals work through the transform, and quantiles stay inside the bounds for the logit. `target_transform="log"` is the default and the same as `log_target=True`; `"none"` the same as `log_target=False`. A mixture accepts `"none"` and `"log"` only.
- **`f(x, ..., period=...)`**: the range of one cycle of a Fourier input, on which the feature is normalised in `StaticTAM` and in each rolling window of `AdaptiveTAM`. `period=None` (default): the minimum and maximum of the training rows, as before. `period='auto'`: first value to last value plus one step, the step read from the training rows (hours 0 to 23 give (0, 24), months 1 to 12 give (1, 13)). `period=(low, high)`: given, for a history covering only part of the cycle (`(0, 1)` for a time of year trained on half a year). Without it the training range is still taken as one period, which glues the last value of an integer-coded position onto the first (`f(hour, cyclic=True)` with hours 0 to 23 forces 23:00 = 0:00; Sunday = Monday for 0 to 6; December = January for 1 to 12) and reads a history covering half a year (or a 60-day adaptive window) as a whole year: use `'auto'` for the first case and a given range for the second. Results without `period` are unchanged.
- **`OperaTAM(..., loss_type='pinball', tau=0.9)`**: online aggregation of quantile forecasts with the pinball loss of level `tau` (MLpol and EWA). `tam.model.opera.aggregate_quantiles(df, target_col, expert_cols_by_level)` aggregates every level and sorts them on each row. The square and absolute losses are unchanged.
- **`SafetyTAM.predict_quantiles(y_pred, levels, scale=None, signed=False)`**: conformal quantiles at several levels in one call (`q<level>` columns, sorted on each row). By default the symmetric bands of `predict_intervals`; `signed=True` calibrates each tail on the signed residuals kept by `calibrate()` (one-sided split conformal), for skewed errors. `calibrate(..., verbose=False)` silences the sample-count line, printed by default as before.

### Fixed
- **A distributional or mixture `StaticTAM` with the default log target rejects a training target with values `<= 0`** (`ValueError` naming the count and `dist_kwargs={"log_target": False}`). They were clipped to a tiny constant before the log, i.e. silently turned into huge negative outliers, and the fitted location, scale and quantiles were meaningless. Positive targets are unchanged.

## [1.4.0] - 2026-10-06

First release on PyPI and Zenodo since 1.3.1; it also carries everything of 1.3.2 to 1.3.4, which were tags only. **`AdaptiveTAM`, `KalmanTAM` and `NeuralTAM` [EXP] forecasts change** (see 1.3.3, 1.3.4 and the sections below); `StaticTAM` changes only for `te()` with GCV (-2%), a mixture mean (-0.6%) and a prediction without the group column. To get the 1.3.1 behaviour: `pip install tam-ml==1.3.1`.

### Changed
- **A formula with an empty argument is rejected** (`s(x,,k=5)`, `s(x, k=5,)`, `te(s(x),, s(z))`): `split_args_respecting_parentheses` now raises a `ValueError` on a leading, trailing or doubled delimiter and on unbalanced parentheses (it used to ignore a trailing empty argument silently). Contributed by Amaury Durand.
- **`te()` has one smoothing parameter per margin** (mgcv semantics): `auto_fit` (GCV) tunes the weight of each margin separately, so a tensor product can be smooth along one axis and rough along another (before, the margins were multiplied by one weight GCV could barely move: on a plane `z = x + y` the surface used 76 effective degrees of freedom, now 4). A weight given to the tensor product itself (`te(..., ap=)` or the default) is folded into each margin once; **with fixed weights the penalty is unchanged** (forecasts are bit-identical), but `auto_fit` results with a `te()` change, because the search can now move the penalty: a larger `gamma` (2.0) can now select an over-smoothed surface, `gamma=1.4` (the default, kept) selects the same fit as before in the cases measured. `auto_fit` reports and `summary()` show one value per margin. New effect API: `penalty_coordinates()`, `set_penalty_coordinates()`, `n_penalty_coordinates` (one coordinate for every effect but a tensor product).
- **`auto_fit` default `gamma=1.4` kept after re-tuning** on the fixed engine: no other value improves the validation RMSE by more than 0.5% on most cases, and 1.0 can be much worse (see the v1.4.0 Pull Request description on GitHub for the full benchmark and engine diagnosis).
- **`NeuralTAM` is reproducible** (`NeuralTAM(..., seed=42)`): the validation split, the epoch shuffling and the network initialisation use their own generators, so a fit depends on `seed` and not on the random draws made before it, and it neither reads nor advances the global torch generator. **Neural results change once** (the draws are not the same as before); they are then stable.
- **`NeuralTAM(guard=True)`** keeps a network only where it beats, on the validation rows, the closed-form effect it replaces; `network_used_` says where, a `UserWarning` is raised when no network is kept (the model then equals its `StaticTAM`), and `guard=False` keeps every network as before.

### Added
- **API contract tests** (`tests/test_api_contracts.py`): the signatures of the main models and of the formula parser, the `decompose_prediction` column names and the `summary()` keys are pinned; adding a keyword argument with a default passes, changing an existing parameter fails.
- **`KalmanTAM(process_noise_var={term: q, "offset": q, "default": q})`**: one process noise per formula term (a diagonal `Q`); every design column of a term gets the term's `q`, the terms not named use `"default"` (1e-4). A float works as before, bit for bit. `KalmanTAM.term_columns()` lists the terms and their columns; `tune_hyperparameters` accepts one candidate dict per grid entry.
- **A use-case workflow in CI** (`.github/workflows/use_cases.yml`): every script of `use_cases/` runs headless on each push and pull request of `main`, `automl`, `feat/**` and `release/**`, one job per script, and one `Use cases` check fails when any of them does.
- **Regression checks, one script per functionality** (`tests/regression/`): 38 scripts (every family of effects, every argument of every effect, mixed formulas and their decomposition, interactions, fixed and GCV fits, losses, distributional and conformal, the prediction API, `AdaptiveTAM`, `KalmanTAM`, `OperaTAM`, `HierarchicalTAM`, `NeuralTAM`, the errors and warnings a user meets, hyper-parameter search, a small `AutoTAM`, plots, the extrapolation of splines) run on one frozen year of the FORCE dataset and write `tests/regression/RESULTS.txt` (stable modules) and `RESULTS_EXP.txt` (beta and experimental ones), text files that are committed. A `Regression` workflow reruns them on every pull request and fails when `RESULTS.txt` changes: the diff is what the maintainer reviews; a change of the experimental file is only a warning. They need only tam, take about two minutes, and do not depend on the datasets shipped with the package.
- **One license header in every source and test file**: `SPDX-FileCopyrightText` lines, one `SPDX-FileContributor` line per author (the free-text `# Author(s) :` lines became contributor lines, nothing was lost), then `SPDX-License-Identifier`; `REUSE.toml` covers the files that carry no header and `LICENSES/LGPL-3.0-or-later.txt` holds the license text (REUSE layout). `tests/test_spdx_headers.py` checks the shape.
- **Contributor files**: `.github/CODEOWNERS` (every path reviewed by the maintainer), a pull request template (one checklist row per CHANGELOG line, plus the pre-push verdict), issue templates (bug, feature, research), and `CONTRIBUTING.md` sections on shared feature branches (fork, pull request into `feat/*`, two review slots a week with a three-working-day turnaround) and on `print()` in new code. The README, `AUTHORS.md` and the citation file no longer mention a journal evaluation: the citation file has no placeholder identifier.
- **`AdaptiveTAM` warns when a forecast level was not in the training rows of its window** (`TAMExtrapolationWarning`, once per categorical feature and model): a holiday seen for the first time, or a weekday missing from a short window, gets a penalised near-zero column silently; the message gives the level(s) and in how many windows it happens. Silent without a categorical term; `collect_extrapolation()` collects it like the range warning.
- **`compact()`** on `StaticTAM`, `AdaptiveTAM`, `KalmanTAM` and `OperaTAM`: drops what grows with the data (`predictions_`, the state and weight histories except their last row) and returns the model; `predict()` is unchanged to the last bit. See "Model size and persistence" in the architecture notes.

### Fixed
- **`AdaptiveTAM` frees its simulation cache** when `predict_online()`, `fit()` or `grid_search_fit()` ends. Previously, every overlapping window was kept stacked in memory, accounting for the vast majority of the model's pickled size. The model footprint is now drastically reduced, and `compact()` makes the size of a fitted `AdaptiveTAM`, `KalmanTAM` or `OperaTAM` independent of the data. `prepare_simulation()` alone still fills `simulation_data_`.
- **`OperaTAM` and `NeuralTAM` accept a frame whose columns are stored in another order than the formula lists them**: with pandas 3, selecting the expert (or network input) columns in the reverse of their storage order gave a view with negative strides that torch refuses (`ValueError: At least one stride in the given numpy array is negative`); the tensors are now built from a contiguous copy, and the forecasts do not depend on the column order.
- **`NeuralTAM.decompose_prediction` names a network's effect like the other models** (`effect_n_x` when `x` also has a `s()` or `l()` term, as `StaticTAM` does): it added a stray `effect_x` column next to the `effect_n_x` one, so the effects no longer summed to the forecast and an `AdaptiveTAM` behind a `NeuralTAM` saw a different set of columns than behind a `StaticTAM`. Formulas where the network is the only term on its feature are unchanged.
- **`NeuralTAM` backfitting started from zero for a network on a feature shared with another effect** (`l(x) + n(x)`): it looked for the closed-form contribution under the wrong column name, so the network learned the residual left after that effect and then replaced it; a network on a shared feature was several times worse than the closed-form model. It now starts from the closed-form contribution.
- **`NeuralTAM` networks no longer stall at the start of the training**: a plateau scheduler halved the learning rate while the validation loss was still flat (the last layer starts at zero), so a network with the default training ended up worse than the closed-form effect it replaces (on a line, three times worse). The rate now stays at `lr` and early stopping alone ends the training.
- **Predictions on a frame with duplicate index labels** (`pd.concat` without `ignore_index`), interleaved groups or rows not in date order: every prediction and every `decompose_prediction` effect is placed on its own row (by position, in date order inside each group); the engine used to fail on repeated labels, and `decompose_prediction` put the effects of a group in frame order, wrong when the rows were not in date order.

---

## [1.3.4] - 2026-10-02

Patch release (tag on `main`; the latest release on PyPI and Zenodo stays 1.3.1): `AdaptiveTAM` now gives what an operational refit would, and `StaticTAM` says when a forecast leaves the trained range. **`AdaptiveTAM` forecasts change**; `StaticTAM` changes only for a categorical level absent from training. To get the 1.3.3 behaviour, use the tag `v1.3.3`.

### Changed
- **`AdaptiveTAM` equals a rolling `StaticTAM`** (`fit` on the training rows of a window, `predict` on the next rows, to numerical precision): each window is normalised with its own training rows (it used the whole period), forecasts are no longer clipped to the whole-period range (`clip_to_train_range=True` clips each window to its own), windows are anchored on the start of the data, features and targets are `float64`, and the rows added to balance groups are never trained on. Rows before the first window are `NaN` in `Estimated...` (they were 0); `AdaptedEstimated...` keeps the base model forecast there when there is a base model.
- **`AdaptiveTAM.fit()` then `predict()`** uses the window a refit holds after the last row, with its own normalisation: `fit(history up to day t).predict(day t+1)` equals the simulation's forecast for day t+1.
- **Categorical codes** (`c()` with an `n_cat` given in the formula) are normalised on the full level range `0 .. n_cat - 1`, so a level absent from training keeps its own column instead of landing on an edge level. Codes `1 .. n_cat`, non-integer codes and an inferred `n_cat` keep the min/max rule.

### Fixed
- **Spline knots** (`s()`): set from the full training tensor, no longer from the solver's memory probe, which could cache degenerate knots when the first row of every group sat on the upper edge of its range.

### Added
- **`ta.TAMExtrapolationWarning`**: once per model and feature, when a feature read by a non-linear effect (`s`, `f`, `p`, `w`, `rbf`, `n`, `t`, `phys`, `te` margin) leaves its trained range by more than 1% of its half-range, or a categorical level was not seen in training (`AdaptiveTAM`: one warning for all windows; `AutoTAM` lists them in `summary()`). `l()` never warns; the default extrapolation does not change.
- **`TAM [Info]` at training**: a `c()` term with a given `n_cat` says which levels the training rows lack.
- **`ta.rolling_windows(...)`** yields the `(train_rows, forecast_rows)` of each `AdaptiveTAM` window, to write the reference loop.
- **`AdaptiveTAM(clip_to_train_range=False)`** clips each window's forecast to the range of its own training rows when `True`.

## [1.3.3] - 2026-10-01

Patch release (tag on `main`; the latest release on PyPI and Zenodo stays 1.3.1): `KalmanTAM` no longer looks ahead and updates its state at every step.

**`KalmanTAM` forecasts change**; the only other change is the fix of `s()` on one-row frames and on a single out-of-range value below. Everything else is identical to 1.3.2. To get the 1.3.2 behaviour, use the tag `v1.3.2` (or `block_size=128` for the update rule alone).

### Changed
- **Causal scaling** (`KalmanTAM`): the feature normalisation and the target scale (`y_max - y_min`) were computed on the whole online period, so every forecast depended on observations after it, and the scale set the effective observation and process noise. They now come from a reference period: the first `calibration_steps` rows of each group, or a separate `calibration_data`. A forecast at or before row r no longer changes when later rows change. With data whose range never changes after the reference rows, the forecasts are identical to 1.3.2 (checked to the last bit, with and without a base model).
- **Update at every step** (`KalmanTAM`): with `horizon_steps=1` the default `block_size` was 128, so the state moved only every 128 steps (every 128 days with `group_col="tod"`) while the docstring promised standard online filtering. The default is now the exact sequential filter (`block_size=None`, i.e. 1), which tracks the load more closely on the FORCE national load.
- **`fit()` then `predict()`** (`KalmanTAM`): the frozen state was the one the last row was forecast with, i.e. before that row's update, so forecasting the next day from `fit(history)` ignored the last observation. `fit()` now stores the state after the last update: with `block_size=1`, `fit(history up to day t).predict(day t+1)` equals the online simulation's forecast for day t+1 (checked on the FORCE national load, to numerical precision).

### Fixed
- **`s()` predicted wrongly in two situations** (`StaticTAM`, `AdaptiveTAM`, `KalmanTAM` base features): a spline treated any one-element input as the solver's one-row memory probe and rebuilt its knots from that single point instead of using the trained ones. It happened (1) on a frame with one row per group (tomorrow's forecast for every half-hour with `group_col="tod"`), and (2) with the default linear extrapolation when **exactly one value** of a frame was outside the training range, because the slope of the out-of-range values is computed on a tensor holding only those values (one element for one value). On the FORCE national load test year, a single half-hour just above its group's training maximum was predicted orders of magnitude off. Splines now always use their trained knots. Frames with no out-of-range value, or with several, and frames with several rows per group are unchanged; the other effects (`l()`, `c()`, `f()`, `w()`, `rbf()`, `t()`) were already row-wise.

### Added
- **`KalmanTAM(calibration_steps=None, calibration_data=None)`**: `calibration_steps` is the number of rows per group, at the start of the data, that set the scaling (default `min(365, half the rows)`). A message says those rows are not causal and should not be scored. `calibration_data` takes the scaling from a separate historical DataFrame (for example the training set), so every online row can be scored. A `calibration_steps` that leaves no row to track raises a `ValueError`. The scaling is stored at `fit` and reused by `predict()`.
- **`KalmanTAM.tune_hyperparameters(..., calibration_steps=None, calibration_mask=None)`**: the RMSE is computed on the time steps you choose (a slice, a list of positions or a boolean mask), not on the end of the data.

### Deprecated
- **`tune_hyperparameters(lookback_days=...)`** scored the last `lookback_days * 24` steps of the data you passed, which is look-ahead when that is the period you report (and assumes hourly steps). It still works with a `FutureWarning`, as does calling it with no period; it is removed in 1.5.0.
- An explicit **`block_size > 1`** now warns that the state is updated only every `block_size` steps.

---

## [1.3.2] - 2026-10-01

Patch release (tag on `main`; the latest release on PyPI and Zenodo stays 1.3.1): two crashes fixed. **No prediction changes**: every model that worked in 1.3.1 gives the same numbers.

### Fixed
- **Grouped models predict a frame holding only some of their groups** (`StaticTAM` with `group_col`): `predict` raised `ValueError: Length of values (n) does not match length of index (0)` and `decompose_prediction` returned NaN. The groups stacked from the frame were paired with the fitted group list by position, and the per-group coefficients were sliced by position in the stacked tensor, so a one-group frame would have used the first group's coefficients. Prediction and decomposition now use the groups actually present: rows keep the input order and index, and a group never seen in training raises a `ValueError` naming it. `plot_component` no longer replicates its grid over every group.
- **Silent overflow in log-target quantiles** (`predict_quantile`, `predict_quantiles`, `predict_median`, `anomaly_score`, mixture `component_means` and `predict_mean`): a scale prediction far outside the training range gave `exp(...) = inf` and a silent numpy `RuntimeWarning: overflow encountered in exp`. The value is still `inf` (it is beyond float64, and the columns stay ordered) but it comes with an explicit `UserWarning` naming the quantity and the first rows.

---

## [1.3.1] - 2026-09-30

Patch release: fixes that made some models wrong (formulas with `te()` or several features in one term) or not reproducible (`rbf()`, trees).

**Predictions change** for the models below; everything else is identical to 1.3.0. To get the 1.3.0 behaviour: `pip install tam-ml==1.3.0`.

### Changed
- **Formulas with `te()` or several features in one term**: they were fitted with mislabelled terms and now fit the formula as written; their errors drop sharply, and the ensembles built on them follow. The THEORY benchmark and its figures are regenerated with 1.3.1.
- **`auto_fit` (GCV)**: now fits exactly the model GCV selected. GCV minimises an in-sample criterion, not the holdout error, so holdout results move in both directions.
- **`rbf()`**: centres are seeded and drawn from the whole training set; RBF models change once and are then reproducible.
- **Trees on grouped data** (`t()`, `lt()` with `group_col`): splits and leaf counts come from the whole training set; results change, mostly for the better. Ungrouped trees do not change.
- **NeuralTAM** (experimental): may change slightly in scripts that fit `rbf()` models before it, because both used to share the global torch random generator. A NeuralTAM fitted on its own after the same `torch.manual_seed` is unchanged.
- Fixed-penalty models without these terms are identical to 1.3.0.

### Added
- **`tam.plot_component(model, data, component, kind="auto")`**: plots one additive component with a view chosen from its dimension: a curve for one feature, one curve per level for `te(x, c)`, a 3D surface (or `kind="heatmap"` with the observed points overlaid) for `te(x1, x2)`, evaluated on a regular grid for one group (`group=`, default the most frequent), a 3D scatter coloured by the contribution for `te(x1, x2, x3)`. Rows with a non-finite contribution are skipped.
- **`tam.common.plotting.resolve_component(model, feature, component=None, color_by=None)`**: the component a feature maps to under the new decomposition names.
- **`rbf(x, ..., seed=42)`**: seed of the centre sampling (default 42, like `n()` and `t()`).

### Fixed
- **Terms renamed by position** (`StaticTAM._prepare_data`): each effect's `feature_name` was overwritten from the deduplicated feature list by position, so with a `te()` or several features in one term, the effects after it were relabelled (e.g. `c(day_type_week)` became `toy`) and **the fitted model changed**, not only the labels (e.g. a national-load model with `te(temperature, toy)`: test RMSE 3254 → 2432). The renaming is removed. `decompose_prediction` names components with the new `decomposition_names()`: unique feature names are kept, collisions get a basis prefix (`s_x`, `l_x`), and a collision that remains (two `te()` over the same features) gets an occurrence suffix, so no contribution overwrites another.
- **Plotting helpers after the renaming fix**: `plot_effect_with_model_and_data` and `plot_effect_with_data_decomposed` raised `KeyError: 'effect_x1'` for a feature inside a `te()` or used by several effects. They now resolve the feature to its component: the only one using it, the tensor product whose other margin is `color_by`, or the new `component=` argument; a still-ambiguous feature raises a `ValueError` listing the candidates. Single-component features plot exactly as before.
- **`add_base_effects` in AdaptiveTAM and KalmanTAM**: the base model's components were added as `l(effect_<feature>)`, a name that does not exist when two effects share a feature (`s(x) + l(x)` gives `effect_s_x`, `effect_l_x`), so the model crashed with a `KeyError`; and with a `te()`, the renaming bug above fed mislabelled components. The components are now added under their `decomposition_names()` columns.
- **GCV scored a different penalty from the one it stored** (`auto_fit`, `smart_solve_gcv`): each trial rescaled a block that already carried the formula's own weight, so the search scored λ_formula × λ_GCV but stored λ_GCV alone; a later `fit()` on the selected weights returned a different model, and with the default `ap=-9` the nine highest decades of the search range were unreachable. Each trial block is now rebuilt by the effect at λ = 10^α, exactly as `fit()` assembles it; the trial weight is restored even if the search raises, and the initial alphas are clipped to the bounds. **Models selected by `auto_fit` change**.
- **GCV scored a slightly different system from the one fitted** (`auto_fit`): the solver adds a ridge floor `1e-6·n·I`, GCV added `1e-6·I`. Both now use one helper (`_ridge_floor`), so the selected penalties are scored on the model `fit()` returns; a negative residual sum of squares from rounding is clamped at 0 instead of folded with `abs()`. Penalties below `ap = -6` are dominated by that floor (documented). **Models selected by `auto_fit` can change**; fixed-penalty fits do not.
- **Trees and RBF centres were initialised on a memory probe, not on the training data** (`t()`, `lt()`, `rbf()`): their data-dependent state was set by the first design matrix built, which is the solver's size probe (one row per group). With 48 half-hourly groups, quantile splits came from 48 points and the `sp_alpha` leaf counts summed to 48 × n_trees instead of every training row; `rbf()` centres were drawn from those 48 points. `StaticTAM` now calls `initialize_effects()` on the full training tensor before any design matrix; a probe or a later chunk never changes that state. **Tree, linear-tree and RBF predictions change for grouped models**; ungrouped trees were already initialised on the full data and do not change (ungrouped `rbf()` changes through its new seed only).
- **`rbf()` centres were not reproducible**: they were drawn from the global torch generator, so an RBF model changed with whatever code ran before it (two identical fits could differ). `rbf(x, ..., seed=42)` now seeds a local generator, and fitting no longer touches the global random state. **RBF predictions change once** (new, fixed centres).
- **Sparsity-adaptive tree penalty** (`t(..., sp_alpha>0)`): `empirical_counts` summed only the first batch axis, so the leaf-density penalty was built from the wrong counts and could not be formed. It now counts every sample and group, one value per leaf in design-matrix order.
- **Linear tree weight** (`lt()`): assigning `lambda_p` (as GCV does on every candidate) did not reach the intercept tree and the slope surface, so GCV could not tune `lt()`. The weight now propagates to both sub-blocks.
- **Dummy date overflow**: without `date_col`, the internal dummy date was spaced one day apart and ran past the year 2262 after ~95,000 rows, which overflows pandas 2.x nanosecond datetimes (pandas 3 tolerates it). It is now spaced one second apart.
- **CI**: the test workflow runs on every push and pull request (any branch) and on demand, and checks `import tam` first on every Python version (3.10-3.14).

---

## [1.3.0] - 2026-09-06

### Added
- **Statistics layer** (`tam.model.statistics`) : a modular "how" beside the structural spectrum "what", built on the single P-WLS atom (`BaseTAM._solve_pwls_step`), so the default `loss="l2"` path stays bit-identical to ordinary least squares.
  - **Reweighting & estimation** (`estimation/`): GLM families (Gamma, Poisson, Binomial), asymmetric expectiles, and robust M-estimators (Huber, Student-t) via `StaticTAM(loss=...)`, driven by an IRLS schedule over the atom.
  - **Distributional** location-scale fits via a dict formula/loss (`{"mu": ..., "sigma": ...}`), with automatic Normal/Student-t tail selection, `predict_quantiles`, `cdf`, `anomaly_score` and `crps`.
  - **Mixture** of TAM regressions (`mixture_components=K`) fitted by EM whose M-step is the responsibility-weighted atom.
  - **Gaussian copula** (`GaussianCopulaTAM`) binding several distributional margins.
  - **Conformal & ACI** (`statistics.risk`): distribution-free CQR intervals, conformal p-values, Mondrian (stratified) calibration (`ConformalDistributionalTAM`) and streaming Adaptive Conformal Inference, on the static `SafetyTAM` engine.
  - **EVT & epistemic uncertainty**: Generalized-Pareto tail scoring (`GeneralizedParetoTail`, `fit_gpd_tail`) and Bayesian posterior parameter uncertainty (`posterior_prediction`).

## [1.2.6] - 2026-07-17

### Added
- Added SPDX license identifiers (`LGPL-3.0-or-later`) and standardized file headers with proper authorship and copyright attribution across the entire codebase (2026-07-01).

### Changed
- **Major Data Upgrade:** Replaced the legacy `dataset_national.csv` with the new **FORCE** (French Open Research Catalogue of Energy) dataset. The library now defaults to this high-performance, harmonized dataset for baseline benchmarking and examples.

### Fixed
- **Critical Tensor Alignment Bug (`group_col`):** Fixed an order-sensitivity vulnerability in the tensor stacking and DataFrame reassembly layers. The framework now enforces strict chronological sorting (via `date_col`) before building 3D tensors, preventing penalty matrix corruption on non-sequential data. Additionally, it now safely maps chronological PyTorch predictions back to shuffled Pandas indices, guaranteeing row-to-row integrity.

## [1.2.5] - 2026-06-24

### Added
- **Topological Split Strategies (`TreeEffect`):** Formalized the `split_strategy` parameter. Users can now explicitly toggle between `'uniform'` (creating mathematically orthogonal, shift-invariant Cartesian grids) and `'quantile'` (applying the empirical Probability Integral Transform to create density-adaptive partitions that perfectly balance sample distributions across all leaves).

### Changed
- **Empirical Sparsity-Adaptive Penalty (Anisotropic Ridge):** Upgraded the structural penalty of the Random Forest (`t(...)`) and Linear Tree (`lt(...)`) modules. By setting `sp_alpha > 0`, the initialization pass now accurately records the empirical data density of each terminal leaf ($C_i$). 
- **Drift & Singularity Prevention:** Starved or empty edge-boundary leaves now receive geometrically massive penalties. This guarantees global matrix rank, eliminates the catastrophic test drift associated with hard Cartesian grids, and theoretically resolves the OLS singularities traditionally found in Model-Based Recursive Partitioning (MOB).

## [1.2.4] - 2026-06-22

### Added
- **API Standardization:** Introduced explicit `fit()` and `predict()` methods across all meta-models (`AdaptiveTAM`, `OperaTAM`, `KalmanTAM`). This establishes a unified, scikit-learn-like operational workflow (train on historical data, freeze state, predict out-of-sample) regardless of the underlying algorithm.
- **AdaptiveTAM:** Added `fit()` and `predict()` methods for production deployment. The `fit()` method efficiently extracts and solves the linear system strictly for the final available training window. The `predict()` method then applies this frozen state (`last_state_dict_`) to new data in $O(1)$ time with strict safety clipping, ensuring instant, deterministic inference without target leakage.
- **KalmanTAM:** Added `fit()` and `predict()` methods alongside end-of-training state extraction (`last_state_dict_` and `scale_dict_`). This allows users to project the finalized Kalman drift weights forward as a stable, static rule on new data, with the internal normalization math handled automatically.
- **OperaTAM:** Added `fit()` and `predict()` methods to transition from continuous dynamic simulation to frozen-weight inference. `fit()` runs the historical simulation, while `predict()` cleanly extracts and applies the final expert aggregation weights to new out-of-sample data.

### Fixed
- **StaticTAM:** Removed the `target_col` requirement from the required features check in `decompose_prediction`. This resolves a critical blocker for operational inference pipelines where the target variable is naturally unavailable.
- **KalmanTAM:** Patched `_prepare_kalman_features` to securely bypass target column extraction during out-of-sample inference, preventing crashes when the target variable is absent.

## [1.2.3] - 2026-06-08
> The DOI was generated via Zenodo on release : https://doi.org/10.5281/zenodo.20543272.

### Added

* **Universal Extrapolation Wrapper**: Introduced native Out-Of-Distribution (OOD) extrapolation for all base effects via the `extrapolate` parameter. It safely bounds the feature map to the $[-1, 1]^F$ hypercube and utilizes multidimensional directional derivatives (stepping strictly backward into the safe zone) for OOD inputs. Supported modes include `continue` (native topology), `constant` (plateau/clamping), `linear` (first-order Taylor expansion), and `saturation` (smooth asymptotic clamping).
* **Linear Tree (`lt(...)`)**: Added a native effect that generates piecewise linear models. It utilizes a dedicated `LinearTreeEffect` class to encapsulate a standard `TreeEffect` (acting as the local intercept/level) crossed with a `TensorProductEffect` (acting as the local linear slope). This provides a single, cohesive model for varying-coefficient trees, seamlessly handling multi-dimensional spatial data without requiring formula macro workarounds.
* **Flat N-ary Histograms (`TreeEffect`)**: Added the `max_leaves` parameter to bypass binary depth and force flat 1D N-ary splits. This includes an Anti-Starvation Protocol (evenly spaced bins) for single trees to guarantee full matrix rank and prevent over-complete matrix singularities in piecewise regressions.
* **Academic Reproductions**: Added official benchmark scripts reproducing foundational load forecasting architectures using the TAM framework:
    * `2011_pierrot_goude.py`: Benchmarks native grouping vs. PyGAM manual loops using local B-splines.
    * `2025_doumeche_et_al.py`: Benchmarks the transition from local splines to global Fourier bases with Sobolev regularization.
* **Theory, Cheatsheets and Documentation**: Added comprehensive TAM documentation:
    * [THEORY](THEORY.md) as the central mathematical reference and `cheatsheet.py` to showcase the entire TAM spectrum (Static bases, Neural Networks, Physics operators) wrapped in Meta-Learners.
    * **The StaticTAM**
        * **The Primal Model:** [Theory](math/core/01_primal_model.md) | [Architecture](architecture/core/01_additive_api.md)
        * **Tensorization & Data:** [Theory](math/core/02_tensorization.md) | [Architecture](architecture/core/02_data_pipeline.md)
        * **Linear Systems:** [Theory](math/core/03_linear_system.md) | [Architecture](architecture/core/03_math_dispatcher.md)
        * **Complexity & Hardware:** [Theory](math/core/04_complexity.md) | [Architecture](architecture/core/04_hardware_memory.md)
        * **GCV & Auto-ML:** [Theory](math/core/05_gcv_theory.md) | [Architecture](architecture/core/05_gcv_implementation.md)
        * **The base effects** : [Linear](math/spectrum/LINEAR.md) / [Fourier](math/spectrum/FOURIER.md) / [Spline](math/spectrum/SPLINES.md) / [Chebyshev](math/spectrum/CHEBYSHEV.md) / [Categorical](math/spectrum/CATEGORICAL.md) / [Interaction](math/spectrum/CROSS_TENSOR.md) / [RBF](math/spectrum/RBF.md) / [Neural](math/spectrum/NEURAL.md) / [Tree](math/spectrum/TREE.md) / [Linear Tree](math/spectrum/LINEAR_TREE.md) / [Wavelet](math/spectrum/WAVELETS.md) / [PID](math/spectrum/PID.md) / [Physics](math/spectrum/PHYSICS_PIKL.md)
    * **The AdaptiveTAM**  
        * **Adaptive Online Learning:** [Theory](math/meta/01_adaptive_online.md) | [Architecture](architecture/meta/01_adaptive_code.md)
    * **The OperaTAM**  
        * **Expert Aggregation (Opera):** [Theory](math/meta/05_opera_aggregation.md) | [Architecture](architecture/meta/05_opera_gpu.md)

### Changed

* **OPERA Dual API Support (`OperaTAM`)**: Added a standard array-based initialization (`target_col="y"`, `expert_cols=["E1", "E2"]`) alongside the existing R-like formula API (`formula="y ~ l(E1) + l(E2)"`), allowing for simpler dynamic aggregation.
* **Architectural Shape Normalization**: Overhauled `build_feature_map` across `TreeEffect`, `NeuralEffect`, and `RBFEffect`. Added a dynamic dimensional router to natively resolve tensor broadcasting ambiguities across 1D (OOD wrappers), 2D (Kronecker `te(...)` interactions), and 3D+ (Primal Solver Factory) inputs.
* **Formula Parser Robustness**: Upgraded `parse_formula_to_terms` to explicitly track and uniquely index nested sub-arguments using positional indices (`i`, `j`). Resolves parameter collision and overwriting issues when parsing nested interaction terms containing identical effect types.
* **Memory Probe Safeguards (Dummy Pass)**: Improved robustness of the VRAM footprint estimation during the dummy pass across all base effects. This prevents premature initialization of randomized partition geometries, NEPT weights, or RBF centers during the framework's memory estimation phase.
* **Categorical Effect Automation**: The Categorical effect (`c(...)`) now automatically parses the dataset to count `n_cat` if the parameter is omitted by the user.
* **MLOps Dashboard (`plotting_dashboard`)**: 
    * Enhanced chronological forecast plots with a `forecast_smoothing` parameter (supports rolling averages and date-based resampling).
    * Implemented dynamic evaluation metrics for the Test Set Vulnerability heatmap (automatically scaling for RMSE, MAE, MAPE, etc.).
    * Unified color mapping across all subplots ensuring consistent model identification using Matplotlib's `tab10` colormap.

---

## [Internal] 1.2.2 - 2026-03-26 (Not publicly released)

### Added

* **Evolutionary Orchestrator (`AutoTAM`)**: A multi-fidelity AutoML engine for automated GAM discovery. It utilizes a Hub-and-Spoke evolutionary architecture, strict topological sanitization, and bi-level optimization (GPU MSP-GCV) to solve the combinatorial explosion of adaptive models, ultimately deploying orthogonal experts into a Dual OPERA arena.

* **OPERA (`OperaTAM`)**: A new expert aggregation meta-learner featuring a fast GPU implementation natively optimized via `@torch.jit.script`.
* **Kalman Filter (`KalmanTAM`)**: Dynamically tracks coefficient drift over time via a Fast Dynamic Extended Kalman Filter (EKF), highly optimized using the Woodbury matrix identity (reducing inversion complexity to $\mathcal{O}(T_{block}^3)$) and compiled with `TorchScript`.
* **DeepGAM (`NeuralTAM`)**: A new Deep-GAM hybrid model (Additive + Deep Learning) implementing Group-wise Orthogonal Backfitting.
* **Tree Effect (`TreeEffect`)**: Added the Tree / Random Forest effect (`t(...)`) designed for GPU, based on Oblivious Random Trees and Random Binning Features approximation.
* **Hardware Manager (`HardwareManager`)**: Centralized hardware abstraction layer to dynamically manage the capabilities of different compute backends.
* **`_dispatcher.py` (Mathematical Solver Dispatcher)**: Created an intelligent routing layer between statistical modeling abstractions and PyTorch linear algebra engines. It dynamically routes resolution to either a chunked direct solver or a Matrix-Free Sparse Conjugate Gradient (CG) solver based on topological complexity and available VRAM.
* **`_memory.py` (Hardware Memory Management and Estimation)**: Completely isolated low-level hardware interactions into a dedicated module. It estimates the byte footprint of massive matrices and calculates safe algorithmic chunk sizes.

### Changed

* **Neural Effect Improvements (`NeuralEffect`)**: Added support for multiple hidden layers to project variables into higher dimensions.
* **Native GPU Acceleration**: Complete migration of intensive CPU to GPU calculation for Splines (`s(...)`), Wavelets (`w(...)`), and RBF (`rbf(...)`) effects, improving performance of design matrix construction.
* **Memory Management (Safeguards & Smart Chunking)**: 
    * Overhauled memory safety to prevent and correct CUDA Out of Memory bugs via a smart chunking system.
    * Implemented a memory safeguard for CPU / group-chunking by independent series.
    * Established strict dynamic RAM & VRAM safety margins to guarantee the stability of large matrix inversion operations.

---

## [Internal] 1.2.1 - 2025-12-18 (Not publicly released)

This version represents a complete architectural overhaul, introducing advanced functional bases (Spectrum), Conformal Prediction, and a full benchmark suite.

### Added

* **Auto-ML (GCV):** Added `StaticTAM.auto_fit()` using **Generalized Cross Validation (GCV)** for automatic global regularization parameter selection, eliminating the need for a validation set.
* **Safety Module (Conformal Prediction):** Added `SafetyTAM` implementing **Split Conformal** (static) and **Adaptive Conformal Inference (ACI)** (dynamic) to guarantee valid confidence intervals under distribution shift.
* **Hierarchical Reconciliation:** Added `HierarchicalTAM` to solve global constraints (e.g., National = Sum of Regions) via joint optimization on the primal system.
* **Model Introspection:** Added `StaticTAM.summary()` to display the model's structure, complexity, and regularization parameters.
* **Core Effects Library (`spectrum`):** Implemented a complete modular library of advanced functional bases:
    * `ChebyshevEffect` (`p(...)`): Global polynomials for stable trend approximation.
    * `WaveletEffect` (`w(...)`): Ricker wavelets for local anomaly and transient feature detection.
    * `NeuralEffect` (`n(...)`): Neural projection for high-dimensional non-linearity.
    * `RBFEffect` (`rbf(...)`): Support for both **Gaussian** and **Matérn** (physics-informed) kernels.
    * `TensorProductEffect` (`te(...)`): **Multivariate interactions** (Kronecker product) for surface modeling.
    * `UniversalPhysicsEffect` (`phys(...)`): **PIKL** (Physics-Informed Kernel Learning) for constraining models with differential operators (ODEs/PDEs).

### Changed

* **Math Engine (Primal Solver):** Formally validated the exact **Primal Ridge Solver** utilizing block-diagonal covariance accumulation. Corrected performance tracking to accurately reflect the framework's time complexity of $\mathcal{O}(G \times T \times D^2 + G \times D^3)$, ensuring isolated mathematical resolution per group $G$.
* **Effect Architecture:** Refactored the core around `BaseEffect`, establishing the `List[BaseEffect]` as the standard configuration.
* **Modularization:** Monolithic `_effects.py` was entirely split into the `spectrum` package, improving modularity.
* **Normalization Domain:** Changed global feature normalization from the Fourier-centric $[-\pi, \pi]$ to the strictly orthogonal **$[-1, 1]$** domain in `_data.py`. Basis functions now apply internal scaling (e.g., Fourier rescales to $[-\pi, \pi]$).
* **Decomposition Robustness:** Implemented **collision detection** in `_math.py` to automatically prefix feature effects (e.g., `l_time`, `s_time`) when multiple bases share the same input variable.

### Fixed

* **Recursive Parsing:** Implemented an architectural fix in `parse_formula_to_terms` to correctly **identify and preserve string tokens** (like `ga_te` or `grid_k`) during the recursive parsing of `te(...)` terms.
* **Syntax Stability:** Converted all docstrings containing LaTeX math commands to **raw strings** (`r"""..."""`) to eliminate Python `SyntaxWarning`s.

---

## [Internal] 1.1.1 - 2025-11-21 (Not publicly released)

This version introduced the Formula API and the first object-oriented refactoring.

### Breaking Changes
- Removed legacy dictionary-based API (`m_orders`, `s_orders`, `alpha_list`)
- Introduced formula-based API as the primary interface

### Added

* **Formula-based API (`model/additive.py`):** Implemented a new, intuitive R-like formula API (e.g., `Load ~ s(temp, k=10) + l(day_type)`) as the new standard for model initialization.
* **Spline Effects (`model/_effects.py`):** Added `SplineEffect` (P-splines) as a new core effect type, available via `s(...)`.
* **Formula Parser (`common/utils.py`):** Added a `parse_formula_to_terms` function to support the new API.
* **`StaticTAM` & `AdaptiveTAM`:** Implemented the full object-oriented API (`.fit()`, `.predict()`) and the online error correction model.
* **Multi-Start Grid Search:** The `grid_search_fit` method now uses a **Multi-Start Coordinate Descent** strategy (Conservative, Median, Aggressive) to avoid local minima.
* **`diagnostics` Module:** Added a module for model analysis, including t-tests and feature importance visualization.

### Changed

* **Legacy API Removed:** Removed the old `m_orders`, `s_orders`, `alpha_list` dictionary-based configuration from `v0.0.6`.
* **Package Structure:** The codebase was refactored into a modular package structure (`common`, `model`).
* **Internal Math:** Math functions (`_math.py`) were cleaned of all effect-specific logic and made robust to 2D/3D tensor inputs.
* **Hardcoded Names Removed:** Removed dependencies on specific column names (`tod`, `timestamp`, `Load`).

---

## [0.0.6] - 2025-05-27

### Added
* Initial project setup based on the original `weakl` v0.0.6 package.

[1.6.2]: https://github.com/EDF-Lab/tam/releases/tag/v1.6.2
[1.6.1]: https://github.com/EDF-Lab/tam/releases/tag/v1.6.1
[1.6.0]: https://github.com/EDF-Lab/tam/releases/tag/v1.6.0
[1.5.1]: https://github.com/EDF-Lab/tam/releases/tag/v1.5.1
[1.5.0]: https://github.com/EDF-Lab/tam/releases/tag/v1.5.0
[1.4.1]: https://github.com/EDF-Lab/tam/releases/tag/v1.4.1
[1.4.0]: https://github.com/EDF-Lab/tam/releases/tag/v1.4.0
[1.3.4]: https://github.com/EDF-Lab/tam/releases/tag/v1.3.4
[1.3.3]: https://github.com/EDF-Lab/tam/releases/tag/v1.3.3
[1.3.2]: https://github.com/EDF-Lab/tam/releases/tag/v1.3.2
[1.3.1]: https://github.com/EDF-Lab/tam/releases/tag/v1.3.1
[1.3.0]: https://github.com/EDF-Lab/tam/releases/tag/v1.3.0
[1.2.6]: https://github.com/EDF-Lab/tam/releases/tag/v1.2.6
[1.2.5]: https://github.com/EDF-Lab/tam/releases/tag/v1.2.5
[1.2.4]: https://github.com/EDF-Lab/tam/releases/tag/v1.2.4
[1.2.3]: https://github.com/EDF-Lab/tam/releases/tag/v1.2.3
[0.0.6]: https://pypi.org/project/weakl/0.0.6/