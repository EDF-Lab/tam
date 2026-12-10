# Multi-Basis Static Estimators (`src/tam/estimators/`)

**Navigation:**
  * **Theory introduction:** [See the Intro](../../THEORY.md)
  * **Related mathematical theory:** [Multi-basis static estimation](../../math/estimators/01_multibasis_static.md)
  * **Next:** [Simplex aggregation (architecture)](02_simplex_aggregation_code.md)

The user guide, with runnable examples, is [`TAM.md`](../../TAM.md). This page describes the implementation.

The library is organized into three cleanly decoupled layers:

1. **`src/tam/common/` — Shared Utilities:** Formula token splitting (`split_args_respecting_parentheses`), device/hardware detection, exceptions (`TAMExtrapolationWarning`), and plotting helpers.
2. **`src/tam/model/` — PyTorch Mathematical Cores & Experimental Engines:**
   - `StaticTAM` (`additive.py`): PIRLS/Cholesky/`efs_newton` REML solver, analytical/random basis projections (`spectrum/`), and distributional location-scale estimation (`statistics/`).
   - Specialized online/state-space engines (`AdaptiveTAM`, `KalmanTAM`, `OperaTAM`, `HierarchicalTAM`, `NeuralTAM`) and experimental `autotam/`.
3. **`src/tam/estimators/` — Unified User-Facing Estimator API:**
   - `_protocols.py`: `BaseTAMEstimator`, `BaseStaticEstimator` (`fit(X, y, split=..., dev_data=..., val_data=..., refit_on_full=...)`), and `BaseOnlineEstimator` (`update()`, `predict_and_update()`).
   - `formula_compiler.py`: Trait-based `e(...)` / bare-column / `{"mu", "sigma"}` compiler with bounded separable basis translation and native multivariate `te()` collapsing for Tier 2 bases.
   - `otam.py`: `oTAM` validation simplex aggregator (SLSQP deviance, pinball and CRPS simplex fits, single-best fallback, linear-opinion-pool mixture-CDF inversion, one loop for pooled and per-group weights; a weight at or below `1e-12` (`_WEIGHT_DUST`) is solver rounding: the SLSQP fit returns weights below it as exact zeros and rescales the others, and the mixture inversion, the quantile blend and the CRPS leave such a basis out and renormalise, because its quantiles would otherwise stretch the value grid and make the result depend on the rounding of the environment), `infer_family`; re-exports the splitting functions.
   - `_splitting.py`: the validation split, the cross-validation folds, the overlap mask, the parsing of `split=` and of frame lists.
   - `_preprocessing.py`: the codec of string, categorical and bool columns, `date_col` / `group_col="auto"`, and the target transforms with `scale_by_group`.
   - `_fitting.py`: the base learners. A read-only `_FitContext` goes in and a new `_FitResult` comes out; the degradation ladder, the scale head and its guard, and the out-of-fold weights live here. A quantile twin (`QUANTILE_TWINS` of the compiler) that compiles to the formula of its basis is not fitted again: it takes that fit.
   - `_prediction.py`: the model-scale predictions of every head, blended with the fitted weights.
   - `registry.py`: `BASIS_PRESETS` (`"classic": ("s", "f", "p", "w")`, `"classic_q"` (adds the quantile twins `"sq"`, `"wq"`), `"random"`, `"ml"`, `"temporal"`, `"physics"`), `resolve_bases()`, `METHOD_REGISTRY`, `PRESET_REGISTRY` (`"v1"`, `"static_classical"`), and `RESERVED_METHODS` (`"online"`, `"adaptive"`, `"kalman"`, `"opera"`, `"hierarchical"`).
   - `stam.py`: `sTAM` (`BaseStaticEstimator`), the orchestrator: arguments, one dispatch per `strategy`, the public predictions, `decompose`, `edf`, `describe` and `summary`.
   - `tam.py`: the `TAM` facade validating `**method_kwargs` against `inspect.signature` and guarding the static and online lifecycle calls, and `TAMv1`, the frozen `v1` preset.

## The `TAM` facade and the `TAMv1` preset

```{literalinclude} ../../../../src/tam/estimators/tam.py
:language: python
:start-after: "#: <tam_facade>"
:end-before: "#: </tam_facade>"
:caption: src/tam/estimators/tam.py (facade)
```

```{literalinclude} ../../../../src/tam/estimators/tam.py
:language: python
:start-after: "#: <tamv1_preset>"
:end-before: "#: </tamv1_preset>"
:caption: src/tam/estimators/tam.py (frozen preset)
```

## Formula compiler: defaults of `e(...)` and ignored keywords

- **Constant extrapolation.** A non-cyclic `e(...)` term compiled to `s`, `f`, `p` or `w` is written with
  `extrapolate='constant'` unless the term gives its own `extrapolate=`: outside the training range the effect holds its
  value at the edge instead of extending a spline slope or a wave. A cyclic term gets no `extrapolate` argument. The default
  covers a single feature, a tensor `te(...)` of several features, the pairwise `te()` expansion, the continuous margin of
  a mixed continuous and categorical `e(...)`, and the factors of a colon interaction. Terms written directly as `s(...)`,
  `f(...)`, `p(...)` or `w(...)` keep the defaults of their basis, and the multivariate bases keep their own
  extrapolation.
- **Ignored keywords.** `compile_tam_formula` raises one `UserWarning` per call that names the term, the target basis and
  every keyword the basis ignores (for example `m_pen` on `p`, `cyclic_order` on `s`, or `cyclic` on a linear basis).
  Keywords that set the basis size (`d`, `k`, `m`, `deg`, `n_scales`, `n_locations`) are translated between bases and are
  never reported.

## Formula compiler: bare terms, keys of `e()`, `| g` and the codec

**Bare terms** (`x`, and the factor of a colon interaction such as `e(z):x`) are routed by dtype and geometry. The first
rule that matches wins, and `summary()["inferred_terms"]` lists each inferred term with the rule that produced it.

| Rule | Column | Compiles to |
|---|---|---|
| 1 | `bool`, or numeric with exactly the values 0 and 1 | `l(x)` |
| 2 | integer with at least 3 values, non-decreasing once the rows are sorted by `date_col` (for example `year`) | `l(x)` |
| 3 | ordered `pandas.Categorical` | `c(x, topo='ordinal', unseen='mean')` |
| 4 | string, unordered Categorical, or an integer with 3 to 12 distinct values that repeats | `c(x, topo='nominal', unseen='mean')` |
| 5 | anything else numeric | `l(x)`; `e(x)` when the formula is `None` or `promote="continuous"` |

Rule 2 needs `date_col`; without it an integer follows rule 4 or 5. A float column whose values are all whole numbers
counts as an integer. `unseen='mean'` is the default of the terms the compiler writes: a level never seen in training takes
the average effect of the levels, weighted by their share of the training rows. An explicit `c(...)` in a formula is passed
through unchanged, and the engine default of `c()` stays `unseen='edge'`. The formula `None`, `promote="continuous"` and the
formula `y ~ .` use the same router, so they never disagree. `y ~ .` and `y ~ . | g` are written from the dtypes of the
training columns, leaving out the target, `date_col`, `group_col` and `offset_col`.

**Wider categories (`auto_categorical`).** `sTAM`, and so `TAM` and `TAMv1`, route bare columns with
`auto_categorical=True` by default; `compile_tam_formula` on its own follows the table above. Rules 2, 3 and 5 are
unchanged, and these replace rules 1 and 4:

| Column | Compiles to |
|---|---|
| `bool`, string, unordered Categorical | `c(x, topo='nominal', unseen='mean')` |
| whole numbers with at most two values (0/1 flags) | `c(x, topo='nominal', unseen='mean')` |
| integer with at most `max_cat_cardinality` (50) values and at least 3 rows per value, not caught by rule 2 | `c(x, topo='nominal', unseen='mean')` |

- A column of two values that are not whole numbers stays linear: the levels of a category are whole-number codes.
- The routes are fixed once per `fit`, on all the training rows, and used by every fold, candidate and refit; the
  compiled formulas then serve every prediction. `val_data` does not enter them.
- They apply to bare columns, including the bare factors of `a:b` and `te()`, to `y ~ .` and to `promote="continuous"`.
  Neither table applies to an `e()` feature, and `l(x)` and `c(x)` are taken as written.
- An `e()` feature is a category only when its column is text, categorical or boolean, or, in an interaction, binary. A
  numeric column of more than two values is a smooth, alone, in `te()` and in `a:b`.
- `inferred_categoricals_` lists the numeric bare columns that entered as categories.
- A rounded measurement (whole degrees, whole percents) with few enough values is a category: write `l(x)` or `e(x)`,
  or set `auto_categorical=False`.
- A column of codes below zero that is read by `c()` and also by another term loses the categorical effect of those
  levels (the engine then takes the levels to be `0 .. max`); shift the codes, or use the column once.

```{literalinclude} ../../../../src/tam/estimators/stam.py
:language: python
:start-after: "#: <fixed_routes>"
:end-before: "#: </fixed_routes>"
:caption: src/tam/estimators/stam.py (routes fixed at fit)
```

**Keys of `e()`.** A key with no target on a basis is dropped, and the dropped-keyword warning names it.

| Key | `s` | `f` | `p` | `w` | `c` (categorical) |
|---|---|---|---|---|---|
| `d` (an integer, or `'auto'`) | `k` | `m` | `deg` | `n_scales` and `n_locations` (and `backbone` on a non-cyclic curve) | ignored, no warning |
| `smoothness` | penalty order `p` | `s` (1 when not given) | `s` (1 when not given) | dropped | `s`, on `topo='fourier'` only |
| `extrapolate` | forwarded | forwarded | forwarded | forwarded | `unseen`, when `'mean'`, `'zero'` or `'edge'` |
| `cyclic`, `period` | forwarded; `period='auto'` when none is given | same | same | same | n/a |
| `adaptive=True` | `m_pen = min(4, k - p)` (`k` when cyclic), only when `k - p >= 2` | dropped | dropped | one more scale | dropped |

`d` given as an integer or as `'auto'` is clamped to `min(d, n_unique - 1, max(4, n_train // 8))`, at least 2, where
`n_unique` is the number of distinct training values of the feature, margin by margin in an interaction. `'auto'`
is the clamp of the default 10. A term that gives no size takes 10, clamped by the number of distinct values only. `summary()["clamped_d"]` gives the given and the
used value of each. With `high_dim_strategy="pairwise"`, every margin of the expansion of `e(a, b, c)` has at most 6 coefficients (`get_n_coeffs()`): a
spline of 3, a Fourier term of `m = 3`, a Chebyshev term of degree 6, a wavelet of 2 scales of 3 locations.

The sizes and orders of the four classical bases depend on where the term stands: alone, a slope (`e(x):number`) or a
factor of a tensor product.

```{literalinclude} ../../../../src/tam/estimators/formula_compiler.py
:language: python
:start-after: "#: <e_basis_sizes>"
:end-before: "#: </e_basis_sizes>"
:caption: src/tam/estimators/formula_compiler.py (sizes of the e() terms)
```

**Interactions.** `a:b`, `te(a, b)` with an `e()` or a bare factor, and `e(a, b)` go through one function. It opens nested
`te()` and colons, gives `e(a, b)` one factor per feature, and compiles each factor on its own: an `e()` feature to a margin
of the basis, or to `c()` when its column is text, categorical, boolean or binary; a bare column
through that router; a term as written, rewritten to the basis in a formula without `e()` fitted with a single basis. The margin keys of a `te()`
(sizes, `smoothness`, `cyclic`, `extrapolate`, placement) go to its `e()` factors that do not set them, the other keys stay on
the tensor product. The factors give one `te()`; a linear basis writes them one by one, and a multivariate basis writes
continuous `e()` features with the same keys as one joint term. A `te()` of terms as written only is left to the rules of the
explicit terms. `high_dim_strategy` is `"full"` by default; `"pairwise"` writes the pairs of more than `max_te_dim`
continuous `e()` factors.

```{literalinclude} ../../../../src/tam/estimators/formula_compiler.py
:language: python
:start-after: "#: <interaction_terms>"
:end-before: "#: </interaction_terms>"
:caption: src/tam/estimators/formula_compiler.py (interactions)
```

**`e()` next to explicit terms.** A formula that holds an `e()` term, alone or as a factor of a colon interaction or of `te()`, leaves
its explicit `s()`, `f()`, `p()` and `w()` terms as written.

**`| g`.** A top-level `| g` at the end of a formula (or of each head of a dict formula) sets `group_col="g"`. The bar is read
only outside parentheses and quotes, so `others='a|b'` is untouched. An explicit `group_col` that
names another column raises `ValueError`. A `UserWarning` is raised when balancing the groups to the shortest one drops more
than 10% of the training rows. `summary()["group_routing"]` records where the group column came from.

**Codec.** `sTAM` maps string, `Categorical` and `bool` columns to integer codes before the engine sees them, fitted on the
training rows. An ordered Categorical keeps the order of its categories. A level the training rows never held, and a missing
value, take the code `-1`, so `unseen='mean'` works end to end. The codec is kept on the fitted estimator (`codec_`), so
pickling keeps it, and the compiler reads the original dtypes.

The router of the bare terms:

```{literalinclude} ../../../../src/tam/estimators/formula_compiler.py
:language: python
:start-after: "#: <bare_router>"
:end-before: "#: </bare_router>"
:caption: src/tam/estimators/formula_compiler.py (bare-term router)
```

## `strategy` and `split`

`strategy` says how the rows of `fit` are used, `split` how they are cut (shares are normalised; time-ordered rows are cut
on the sorted dates, the same dates for every group).

| `strategy` | learners fitted on | blending weights learned on | default `split` |
| --- | --- | --- | --- |
| `holdout` | the first part | the last part | `(80, 20)` |
| `holdout_refit` | all the rows | the last part, from learners fitted on the first | `(80, 20)` |
| `cv` | all the rows | out-of-fold predictions at the smoothing weights of that fit | `5` folds |
| `select` | the winner, refitted | as the winner does | `(70, 15, 15)`, or `(80, 20)` |
| `auto` (default) | `cv` when the validation part would hold fewer than 10 rows, else `holdout_refit` for a point forecast, else `holdout` | | |

- **`select`.** Rows of the validation part are removed from the earlier parts. The candidates (`select_candidates`, by
  default `holdout_refit` and `cv`; `holdout` can be added) see the same rows before it, with the columns of `date_col="auto"` and
  `group_col="auto"` resolved once, on the frame given to `fit`. With a `dev` part the holdout candidates learn their
  weights on it. The judge is the mean CRPS (Brier for a 0/1 target) of a distributional model, else the mean pinball
  loss of the quantiles, else the mean unit deviance (a Tweedie one with the `power` of
  `loss_kwargs`). A `dev` part under 10 rows is folded into the fit part; under 10
  validation rows `cv` is used, refitted as `refit_on_full` says; a candidate that fails is skipped and reported. One
  frame is cut and the winner refitted; frames passed by the caller are refitted only with `refit_on_full=True`. The
  refit of a `holdout` winner keeps its learners on the rows before `val` and learns their weights on `val`, and
  `refit_on_full_` is then `False`.
- **Panels under `cv`.** The folds share the date blocks. When a group starts too late, or is too short, to be in every
  training fold, every group is cut into blocks of its own dates. If no out-of-fold prediction is usable, a `UserWarning`
  is raised and one basis takes all the weight.
- **Frame lists.** `fit([fit, val])`, `fit([fit, dev, val])` (`select`), or the consecutive blocks of `cv`, which must
  follow each other in time.
- **`edf()`** sums the leverages of each learner and averages over the groups; the float is the sum of the learners under the weights of
  the mean head, and `by_term=True` splits each learner by blocks of columns (`StaticTAM._effect_leverage`). A frame passed to it needs no
  target, and a target it holds is not read. The training rows are kept in memory only and are not pickled.

```{literalinclude} ../../../../src/tam/estimators/stam.py
:language: python
:start-after: "#: <edf>"
:end-before: "#: </edf>"
:caption: src/tam/estimators/stam.py (effective degrees of freedom)
```

`sTAM.fit` and the dispatch on the strategy:

```{literalinclude} ../../../../src/tam/estimators/stam.py
:language: python
:start-after: "#: <stam_fit>"
:end-before: "#: </stam_fit>"
:caption: src/tam/estimators/stam.py (fit)
```

```{literalinclude} ../../../../src/tam/estimators/stam.py
:language: python
:start-after: "#: <stam_strategies>"
:end-before: "#: </stam_strategies>"
:caption: src/tam/estimators/stam.py (strategies)
```

The cross-validation folds:

```{literalinclude} ../../../../src/tam/estimators/_splitting.py
:language: python
:start-after: "#: <cv_folds>"
:end-before: "#: </cv_folds>"
:caption: src/tam/estimators/_splitting.py (folds)
```

## Fit-time behaviour of `sTAM`: validation rows, shortcut, short histories

- **Validation overlap.** `fit(X, val_data=V)` fits the simplex weights on `V`. When rows of `V` are also rows of `X`
  (the usual way to give the last rows of a history as validation), the base learners have seen the rows their weights
  are scored on and the weights favour the most flexible basis. `fit` then raises `ValidationOverlapWarning` once, with the
  number of shared rows. A row is identified by `(date_col, group_col)` when both are set, by `date_col` alone when only it
  is set, and otherwise by its values, so identical rows inside the data also count.
- **`refit_on_full=True`.** Needs `val_data` (it is the default there for `strategy="holdout_refit"`). The base learners are first fitted on `X` without the shared rows and the
  weights are fitted on `V`; every base learner is then refitted on all of `X` and keeps those weights. The weights never saw
  the rows they are scored on, and the final models keep all the rows. If `X` and `V` share no row there is nothing to
  restore and the fit is the plain one. `summary()` gives `refit_on_full`, `weights_fitted_on`
  (`validation`, `validation_in_sample`, `validation_out_of_sample`, `internal_split` or `none`) and `n_val_overlap`.
- **Shortcut for formulas without smooth terms.** When every basis compiles to the same formula (for example
  `y ~ x1 + x2 + c(g)`), the four bases are one model: it is fitted once and shared under every basis name, and the simplex
  runs on identical predictions as before. `summary()["short_circuit"]` is `True`. The results are those of four identical
  fits.
- **Reading the formula.** Before any fit the written formula is compiled and read by the engine, so a mistake raises. It is
  never replaced by a simpler model.
- **Short histories.** Only when a base learner cannot be fitted, `sTAM` makes its formula simpler and refits, one step at
  a time and each step on the result of the previous one: `halve_dimensions` (basis sizes halved down to a floor, an
  `e(...)` without a size gets `d=5`), `drop_interactions` (`te(...)`, colon interactions and multi-feature `e(...)`),
  `linearize_smooths` (every remaining `e`, `s`, `f`, `p`, `w` term written as `l(...)`), `intercept_only` (the intercept
  and the `offset(...)` terms). A step that changes nothing is skipped. A basis that fails at every step is skipped in a
  multi-basis fit, as before; with one basis the first error is raised. A step that leaves terms out (every step but the
  first) raises a `UserWarning` with the formula fitted. `summary()["degradations"]` lists, for each step
  applied, the basis, the step and the head of the error that led to it. A fit that succeeds at the first attempt is never
  changed.

The ladder that simplifies a formula which cannot be fitted:

```{literalinclude} ../../../../src/tam/estimators/_fitting.py
:language: python
:start-after: "#: <degradation_ladder>"
:end-before: "#: </degradation_ladder>"
:caption: src/tam/estimators/_fitting.py (degradation ladder)
```

## Target transforms and panel scaling in `sTAM`

The maps and their domains are listed in the [theory](../../math/estimators/01_multibasis_static.md).

`sTAM(target_transform=..., transform_ref=..., scale_by_group=...)` transforms the target before the model sees it,
fits every head (mean, quantiles, scale, simplex weights) on the transformed target, and maps every output back. The
defaults (`"none"`, `None`, `False`) change nothing. Implementation: `_transforms.py` holds the maps; `sTAM` keeps its
prediction code on the transformed scale (`_z_*` methods) and the public methods wrap it.

- **Causality.** `transform_ref` names a column of the frame given to `predict`: it must be known at the forecast origin
  (the target lagged by at least the horizon is the usual choice). A missing column, or `ref <= 0` for `growth`, raises
  `ValueError` and counts the rows. The transform is checked on the training and validation rows at fit time.
- **Quantiles and the distribution function map exactly.** Each inverse is increasing in `z` (for `growth` because
  `ref > 0`), so `q_y(tau) = g(q_z(tau))`, the quantile columns stay non-crossing, and `F_y(y) = F_z(g^{-1}(y))`.
  `cdf` returns 0 for a `y` outside the support of `log` or `log1p`. `crps` is computed from the mapped 19-level quantile
  grid.
- **Mean.** Exact for `growth` and `level` (affine maps). For `log` and `log1p` the point forecast is the back-transform
  `g(mu)`, the median of `y`, which is the `q_50` column. `transform_kwargs={"mean_correction": True}` gives the
  log-normal mean `exp(mu + sigma^2 / 2)` (minus one for `log1p`), with `sigma^2` at most ten times the training residual
  variance; without a scale head the training residual scale is used.
- **Scale.** `predict()["sigma"]` is the standard deviation of `y`: `sigma` for `level`, `ref * sigma` for `growth`, and
  `sqrt(exp(sigma^2) - 1) exp(mu + sigma^2 / 2)` for `log` and `log1p`.
- **`family` and `decompose`** apply to the transformed target; `decompose` stays on that scale.
- **`scale_by_group=True`** (needs `group_col`) divides the transformed target of each group by the mean absolute value of
  that group's transformed training target (the global value if a group's mean is 0) and multiplies every output back,
  so that groups of very different size are modelled on one scale. A group never seen in training would get the global
  factor with a warning; the engine already refuses such a group at prediction time. A grouped `StaticTAM` fits each
  group on its own, so on such a model the scaling changes the units of the fit and not the predictions.
- **Relation to the engine's own `target_transform`** (`engine_kwargs["dist_kwargs"]`): the two are independent. The
  native option is applied first, to every head, and the engine option then acts on the transformed target.

```{literalinclude} ../../../../src/tam/estimators/_transforms.py
:language: python
:start-after: "#: <target_maps>"
:end-before: "#: </target_maps>"
:caption: src/tam/estimators/_transforms.py (target maps)
```

## Transforms, family inference and automatic columns in `sTAM`

- **Eight transforms.** `target_transform` is one of `none`, `log`, `log1p`, `growth`, `level`, `asinh`, `logit`, `boxcox`.
  The six that need no reference (`none`, `log`, `log1p`, `asinh`, `logit` and `boxcox`) use the engine module
  (`tam.model.statistics.estimation._target_transform`): `transform_kwargs` goes to its `estimate_params` and the fitted
  parameters are in `transform_params_` and `summary()["transform_params"]`. The standard deviation on the response scale is exact
  for `level`, `growth`, `log` and `log1p` and the delta method `|(g^-1)'(mu)| sigma` for the three engine transforms. `cdf` is 0
  or 1 at and beyond the bounds of `logit` and `boxcox`.
- **Family inference** (`family="auto"`): binomial for a 0/1 target; negative binomial for non-negative integers with variance
  above 1.5 times the mean; Poisson for the other non-negative integers; Tweedie for non-negative non-integers with at least 5%
  exact zeros; Gaussian otherwise. `family="huber"` and `"student_t"` are fitted like the Gaussian, with a scale head.
- **`date_col="auto"` and `group_col="auto"`.** `date_col` is the single `datetime64` column (an error names the candidates
  when there is none or several). `group_col` is searched only when the dates repeat: it is the string, category or integer
  column that makes `(g, date)` unique, accepted when the shortest group holds at least 80% of the longest and at least
  `max(100, 5 D)` rows (`D` is the number of feature columns); otherwise the model stays pooled and `g` enters as
  `c(g, unseen='mean')`. Several candidates raise. The resolved columns are `date_col_` and `group_col_`, and `summary()["auto_detection"]`
  gives the reason.
- **`summary()`.** `total_params` is the sum of the coefficients of the fitted base learners (a learner shared by several bases counts once); `weighted_edf` is
  `None` (effective degrees of freedom and inference will come from the `StaticTAM` diagnostics).

## Scale head: `scale_guard`

- **What it bounds.** `sTAM` fits the scale head of a heteroscedastic fit as a Gamma model with a log link, on the same
  right-hand side as the location head unless a `{"mu": ..., "sigma": ...}` formula is given. A linear term of that
  formula carries its slope beyond the training range, and the exponential of it can reach any size. With
  `scale_guard=True` (default) each basis keeps the minimum and maximum of its scale prediction on the training rows
  (`exp` of the linear predictor, so the same as bounding the predictor itself) and clips every later prediction to
  that range. Quantiles, `cdf`, `crps`, `predict()["sigma"]` and the mixture all read the clipped scale.
- **Training rows at the limit of the link.** A row is at the limit when `|eta| >= 30 - 1e-5`. Those rows take no part in
  the minimum and maximum. When a basis has such rows or falls back to a constant, its tail family and log-likelihood are
  computed again at the guarded scale.
- **Constant fallback.** A basis uses the constant residual variance when more than 5% of its training rows are at the
  limit (`clamp_share`), when its reweighted fit failed (`pirls_failed`), or when a training variance of the other rows
  exceeds `1e6` times the residual variance (`var_ratio`), in that order of precedence. Both variances are on the scale the
  model was fitted on (after `target_transform` and `scale_by_group`). Each such basis adds one entry to
  `summary()["degradations"]`, and `summary()["scale_guard"]` gives `train_clamp_row_share`, `train_clamp_cap_hit`,
  `constant_fallback` and `fallback_reason`.
- **What it leaves alone.** Rows inside the training range are unchanged to the last digit. The copied location
  formula, an explicit sigma formula, `min_ls_samples=100`, the constant scale below it and the parametric families are
  not modified. `scale_guard=False` gives the unbounded scale of the previous behaviour.
- **Reading it.** `summary()["scale_guard"]` gives, per basis, the range of the predictor (`eta_range`) and the share of
  rows clipped in the last prediction (`clipped_share_last_predict`). `decompose(head="sigma")` shows the raw terms of
  the scale formula, before the bound.

The constants are `_CLAMP_SHARE` (0.05) and `_RUNAWAY_FACTOR` (1e6) in `_fitting.py`, the link limit and its tolerance in `_glm.py`, and `_CORRECTION_VARIANCE_CAP` (10) in `stam.py`.

```{literalinclude} ../../../../src/tam/estimators/_fitting.py
:language: python
:start-after: "#: <scale_guard>"
:end-before: "#: </scale_guard>"
:caption: src/tam/estimators/_fitting.py (guarded scale model)
```

```{literalinclude} ../../../../src/tam/estimators/_fitting.py
:language: python
:start-after: "#: <guard_scale_head>"
:end-before: "#: </guard_scale_head>"
:caption: src/tam/estimators/_fitting.py (guard of the scale head)
```

## Weighted refit, joint solver and placement

- **`refit_rounds`** (default 0, on `sTAM`). Each round refits the location with the inverse-variance weights of the scale
  head, selecting its smoothing with those weights, then refits the scale. The weights stay within `weight_range` times
  their median (`engine_kwargs={"dist_kwargs": {"weight_range": 25}}`), a round that lowers the log-likelihood is rolled
  back, and `sTAM` predicts the mean with the refitted location.
- **`solver="joint_efs"`** (`engine_kwargs["dist_kwargs"]`, default `"decoupled"`). Mean and log-variance are estimated
  together (`_joint_lss.py`); real-valued targets, a Gamma scale head and one group. See [the distributional pages](../statistics/02_distributional_code.md).
- **`placement`** (default `"auto"`) and the bases `sq` / `wq`: `_placement.py` builds the grids. With `"auto"` the
  compiler writes `placement='quantile'` on the non-cyclic `e()` splines; with `"quantile"`, `sq` or `wq` on the
  non-cyclic `e()` terms, or on the non-cyclic `s` and `w` terms of a formula without `e()`.

## `promote="continuous"`

A formula such as `y ~ t + y_lag + hol_day` fits `t` and `y_lag` as straight lines, so every basis gives the same model.
`sTAM(promote="continuous")` rewrites each such bare column as `e(column)` before the formula is compiled, which makes
it a smooth term of every basis (with the `e()` defaults: size `d=10`, constant extrapolation). The default `None` leaves
the formula as written.

- **Promoted:** a bare column name that the bare-term router sends to a smooth term (rule 5: numeric, not binary, not
  categorical, not a date-ordered integer), takes more than two distinct values, and is not the target, `group_col`,
  `date_col` or `offset_col`.
- **Not promoted:** categoricals and binaries, terms inside a function (`l(x)` is an explicit choice of a linear term, and
  `c()`, `s()`, `offset()` are left as written), the factors of a colon interaction, and the intercept.
- **Both heads.** With a `{"mu": ..., "sigma": ...}` formula the rewrite applies to the mean and the scale formula.
  `summary()["promoted_terms"]` lists the columns that were rewritten, and `summary()["formula"]` stays the formula as
  given.

## Naming architecture (`tam.model` cores vs. `tam.estimators` orchestrators)

| Layer | Package | Names | Role |
|---|---|---|---|
| Engine cores | `tam.model` | full CamelCase: `StaticTAM`, `OperaTAM`, `AdaptiveTAM`, `KalmanTAM`, `HierarchicalTAM`, `ConformalDistributionalTAM`, `AutoTAM` | low-level models, one basis each |
| Orchestrators | `tam.estimators` | lowercase prefix: `sTAM`, `oTAM` (and `TAM`) | high-level, multi-basis blends built for the unified `TAM` API |
| Reserved | `tam.estimators` (later versions) | `aTAM`, `kTAM`, `hTAM`, `cTAM`, `autoTAM` | future orchestrators of the `TAM` API; no alias to a `tam.model` class |

- `sTAM` is the multi-basis static estimator, which blends its bases through `oTAM`. It is **not** an alias of `StaticTAM`.
- `oTAM` is the aggregation layer of the `TAM` API. It is **not** an alias of `OperaTAM`. In static mode it learns the
  validation simplex weights; in a later online mode it will host the online Opera aggregation.

## Limits of the out-of-sample estimates

- **Folds of `cv`.** The holdout strategies fit the category codes and the target maps on the training part alone. The
  cross-validation folds share the codes and the target preprocessing fitted on the whole frame.
- **Fixed smoothing of the scale head.** The fixed smoothing weights given for the scale head apply to the plain schedule.
  With `refit_rounds > 0` or the joint solver, the folds select them again.

## Columns, single fits, families and units

- **Columns.** The codec above makes text, categorical and bool columns usable as they are; integer columns of categories
  follow the wider categories above, or are written `c(col)`.
- **No `e()` term.** The blend of several bases is triggered by `e()` terms only (write `e(x)` rather than `s(x)` to get it). When neither head holds one and several bases are asked, one learner
  is fitted under the key `"s"`, which leaves written terms as they are; there is no blend
  and `summary()["short_circuit"]` is `True`. A single basis still rewrites `s()` terms into it (`basis="sq"` places their knots).

```{literalinclude} ../../../../src/tam/estimators/stam.py
:language: python
:start-after: "#: <single_fit_formula>"
:end-before: "#: </single_fit_formula>"
:caption: src/tam/estimators/stam.py (single fit)
```

- **Tweedie power.** `"tweedie(p)"` is parsed by `parse_family` into `loss_kwargs`. Without a power, `fit_learners` fits the first basis
  at 1.5, estimates the power from its means (at most 5000 rows, `p` in `(1.05, 1.95)`, 1.5 if the search fails) and passes it to every learner;
  `power_` is reused by the cross-validation folds.

```{literalinclude} ../../../../src/tam/estimators/_tweedie.py
:language: python
:start-after: "#: <tweedie_log_density>"
:end-before: "#: </tweedie_log_density>"
:caption: src/tam/estimators/_tweedie.py (log density)
```

```{literalinclude} ../../../../src/tam/estimators/_tweedie.py
:language: python
:start-after: "#: <tweedie_power>"
:end-before: "#: </tweedie_power>"
:caption: src/tam/estimators/_tweedie.py (power)
```

- **Gamma law.** A gamma loss with a modelled scale (`scale_mode_ == "heteroscedastic"`, no distributional target transform) takes
  its quantiles, distribution function, scores and CRPS from the gamma law of the two moments.

```{literalinclude} ../../../../src/tam/estimators/_gamma.py
:language: python
:start-after: "#: <gamma_law>"
:end-before: "#: </gamma_law>"
:caption: src/tam/estimators/_gamma.py (gamma law)
```

- **Tiny variance.** Squared loss, no offset, no transform and a training variance below `_SMALL_VARIANCE` (`1e-4`): the target is
  standardised before the learners and every output of `sTAM` is mapped back through `units_`.

```{literalinclude} ../../../../src/tam/estimators/stam.py
:language: python
:start-after: "#: <small_target_units>"
:end-before: "#: </small_target_units>"
:caption: src/tam/estimators/stam.py (target units)
```
