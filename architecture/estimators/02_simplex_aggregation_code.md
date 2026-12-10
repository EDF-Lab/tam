# Simplex Aggregation (`src/tam/estimators/otam.py`)

**Navigation:**
  * **Theory introduction:** [See the Intro](../../THEORY.md)
  * **Related mathematical theory:** [Simplex aggregation](../../math/estimators/02_simplex_aggregation.md)
  * **Previous:** [Multi-basis static estimators (architecture)](01_multibasis_static_code.md)

`oTAM` learns the blending weights of `sTAM` on validation predictions and applies them to the mean, the scale, the quantiles, the
distribution function and the scores. `fit_weights` calls three solvers: `fit_simplex_weights_deviance` (mean),
`fit_simplex_weights_crps` (distribution; for a binary target the Brier score of the probabilities `mu_dict`, which `blend_crps` takes as `mu_preds`) and `fit_simplex_weights_pinball` (quantiles fitted by expectile regression).
The direct expectiles of `expectiles=` get weights of their own from `fit_simplex_weights_expectile`, under the key `"expectiles"`.
With a group column it repeats them in every group of at least two validation rows. `CRPS_TAUS_19` holds the 19 levels and the value
grid has 65 points.

## Trimmed weights

`sTAM(weighting="trim")`, the default, gives each of the three fits the ratio `trim_ratio`: the losses of the bases are
computed as before and the weights come from them without a solver. When no loss is finite, the fit falls back to the
simplex. `weighting="simplex"` and the direct expectiles use the solver below. `oTAM` used on its own defaults to the
simplex.

```{literalinclude} ../../../../src/tam/estimators/otam.py
:language: python
:start-after: "#: <trim_weights>"
:end-before: "#: </trim_weights>"
```

## The solver

`_solve_simplex_slsqp` runs SLSQP from the uniform weights and from a start concentrated on the best basis, keeps the best result
that does not exceed the loss of the best single basis, and returns that basis alone when none does. Weights below `_WEIGHT_DUST`
(`1e-12`) come back as exact zeros; the mixture inversion, the quantile blend and the CRPS leave such a basis out.

```{literalinclude} ../../../../src/tam/estimators/otam.py
:language: python
:start-after: "#: <simplex_solver>"
:end-before: "#: </simplex_solver>"
:caption: src/tam/estimators/otam.py (simplex solver)
```

## Inversion of the mixture

```{literalinclude} ../../../../src/tam/estimators/otam.py
:language: python
:start-after: "#: <invert_mixture>"
:end-before: "#: </invert_mixture>"
:caption: src/tam/estimators/otam.py (quantiles of the mixture)
```

## Family inference

`sTAM` and `TAM` with `family="auto"` call `infer_family` on the training target; the rules are listed in the
[theory](../../math/statistics/01_reweighted_estimation.md).

## `sTAM` as a model of the risk and distribution tools

- **Methods of `StaticTAM`.** `sTAM` and `TAM` have `predict_quantile(df, tau)` (shape `(n,)` for a level, `(n, k)` for `k`
  levels) and `anomaly_score(df)` (`predicted_median`, `z_score`, `tail_pvalue`, `anomaly_score`, `side`). `z_score` is the exact
  normal score of the probability integral transform, `norm.ppf(clip(F(y), 1e-12, 1 - 1e-12))`. `cdf` and `crps` take `y=None`,
  which means the target column of the frame.
- **Exact distribution function.** `cdf` is a linear pool of the distribution functions of the bases, with the weights of the
  distributional head (per group when the weights are per group). Each basis is exact in the tails for the heteroscedastic
  location-scale fit, the constant-scale Gaussian and the gamma, Poisson and binomial families; the negative binomial and
  Tweedie families use their 19-quantile grid, which is flat outside it.
- **Conformal, tail and copula tools.** `ConformalDistributionalTAM`, `fit_gpd_tail` and `GaussianCopulaTAM` accept a `TAM`.
  The conformal hooks `_mu_sigma`, `_to_model_scale` and `_from_model_scale` work on the response scale (the conversions are the
  identity), and the copula does not refit a margin that is already fitted.

## Quantiles of count and binary targets

For Poisson, negative binomial and binomial targets `sTAM` and `TAM` return integers, found by bisection on the integer support
from the exact distribution functions of the bases. Tweedie targets are continuous above zero and keep the inversion on the grid,
with their exact distribution function (a translated gamma law matching three cumulants for the large rates).
Levels such as 0.005 give columns named `q_00.5`, and the columns keep the order of the levels asked.

## Expectiles

`predict_expectiles` blends the direct fits when every level asked was fitted, and sorts them. Otherwise, with `distributional=True`,
it reads the expectiles of the mixture: each learner's quantile function on a grid in the normal scale (161 points, 1601 for counts) gives
weighted points, and the expectile of the pooled points is solved exactly. A binary target has a closed form.

```{literalinclude} ../../../../src/tam/estimators/_expectiles.py
:language: python
:start-after: "#: <expectiles_of_points>"
:end-before: "#: </expectiles_of_points>"
:caption: src/tam/estimators/_expectiles.py (expectiles of weighted points)
```

```{literalinclude} ../../../../src/tam/estimators/_prediction.py
:language: python
:start-after: "#: <derived_expectiles>"
:end-before: "#: </derived_expectiles>"
:caption: src/tam/estimators/_prediction.py (expectiles of the mixture)
```
