# Reweighted Estimation: Strategy Pattern & IRLS Driver

**Navigation:**
  * **Theory introduction:** [See the Intro](../../THEORY.md)
  * **Related mathematical theory:** [Reweighted estimation](../../math/statistics/01_reweighted_estimation.md)

> Implementation only, for the working-response/weight formulas see the [math theory](../../math/statistics/01_reweighted_estimation.md).

The `estimation/` package mirrors `spectrum/`: a base contract, one file per loss family, and a registry.

## The GLM families

```{literalinclude} ../../../../src/tam/model/statistics/estimation/_glm.py
:language: python
:start-after: "#: <glm_family>"
:end-before: "#: </glm_family>"
```

## Negative binomial and Tweedie

`negative_binomial` and `tweedie` are `GLMFamily` subclasses in `_count_families.py`, registered in `build_strategy` (`StaticTAM(..., loss="negative_binomial", loss_kwargs={"dispersion": 0.5})` fixes the dispersion, `loss_kwargs={"power": 1.3}` sets the Tweedie power). The negative binomial variance reads the current `dispersion`, so the same IRLS loop serves any value of it:

```{literalinclude} ../../../../src/tam/model/statistics/estimation/_count_families.py
:language: python
:start-after: "#: <negative_binomial>"
:end-before: "#: </negative_binomial>"
```

After the first fit, `BaseTAM.fit` asks a family that has `estimate_dispersion` for the dispersion at the fitted means and, if it moved by more than 0.1%, refits the means with the new variance (at most ten rounds). The Tweedie dispersion does not enter the weights, so its estimate returns without a refit. `validate_target` rejects a negative target before the fit. The estimate is exposed as `StaticTAM.dispersion_` (None for the other losses).

The Tweedie family computes the compound Poisson-gamma distribution function with the Poisson jump probabilities up to a tail of 1e-10, and its quantiles by bisection on that function (cost proportional to rows times jumps times 45 steps; a quantile below the mass at zero is exactly 0). For rows with a jump rate of 30 or more, where that cost is high, the ratio of the quantile to the jump scale depends on the rate only: it is solved on a grid of rates and interpolated by a cubic spline:

```{literalinclude} ../../../../src/tam/model/statistics/estimation/_count_families.py
:language: python
:start-after: "#: <tweedie>"
:end-before: "#: </tweedie>"
```

`StaticTAM.predict_quantiles(data, taus)` on a plain model whose loss has a `quantiles` method (`poisson`, `negative_binomial`, `tweedie`) returns the `q<tau>` columns of `predict_count_quantiles`; on any other plain loss it raises as before.

**Family inference (1.6.3).** `sTAM` and `TAM` with `family="auto"` (their default) call `infer_family` (`estimators/otam.py`) on the training target: `binomial`, `negative_binomial`, `poisson`, `tweedie` or `l2`, with the [rules of the theory](../../math/statistics/01_reweighted_estimation.md). `StaticTAM` does not infer a family: it takes `loss=`.

The inverse links clamp the linear predictor; the rows held at that limit are recognised by one function:

```{literalinclude} ../../../../src/tam/model/statistics/estimation/_glm.py
:language: python
:start-after: "#: <eta_clamp>"
:end-before: "#: </eta_clamp>"
:caption: src/tam/model/statistics/estimation/_glm.py (link limit)
```

## Robust M-estimators and expectiles

```{literalinclude} ../../../../src/tam/model/statistics/estimation/_robust.py
:language: python
:pyobject: HuberLoss
```

```{literalinclude} ../../../../src/tam/model/statistics/estimation/_expectile.py
:language: python
:pyobject: ExpectileLoss
```

## The IRLS schedule

`reweighted_penalized_fit` normalises the weights to unit mean (preserving the `nS` penalty scale), solves one atom, and, for GLMs, step-halves on the penalized objective. For the Gaussian identity it converges in a single step.

The design matrix depends on neither the coefficients nor the weights, so when it fits in memory (`dense_design`) it is built once per fit and shared by every pass, every step-halving and every dispersion refit; the covariances and the solve then run on that matrix. When it does not fit, the loop goes back to the chunked solver of the dispatcher, which builds it block by block.

```{literalinclude} ../../../../src/tam/model/statistics/estimation/_reweighting.py
:language: python
:start-after: "#: <reweighting_loop>"
:end-before: "#: </reweighting_loop>"
```

## The smoothing-parameter loop of a GLM

`StaticTAM.auto_fit` hands a model that has a reweighting strategy to `_auto_fit_reweighted`. Each pass fits the model at the current weights (`_solve_prepared`, warm-started after the first pass), asks the strategy for the working response and Fisher weights at the fitted linear predictor, normalises the weights to unit mean and passes them to `smart_solve_gcv` (`criterion="gcv"`) or to `smart_solve_reml` (`criterion="reml"`, with the known scale `1 / mean(w)` for Poisson, binomial and negative binomial, the penalty basis and the previous optimum reused through `basis=` and `init_rho=`). The design matrix is built once (`dense_design`) and shared by all passes; the loop ends when `log10(lambda)` moves by less than 0.25, at most four passes, and a last reweighted fit sets `coefficients_` and `dispersion_`. For REML the per-pass stop reason and iteration count are kept as `reml_stop_reason_` and `reml_iterations_`. Since 1.6.2 each REML pass runs a few Fellner-Schall steps followed by a safeguarded Newton search with the analytic Hessian (`_solve_reml_efs_newton` in `model/_reml.py`), and a family with an `estimate_dispersion` method has its dispersion re-estimated inside the loop, before the working weights are formed. See [the REML section of the theory](../../math/statistics/01_reweighted_estimation.md).

```{literalinclude} ../../../../src/tam/model/additive.py
:language: python
:start-after: "#: <auto_fit_reweighted>"
:end-before: "#: </auto_fit_reweighted>"
```
