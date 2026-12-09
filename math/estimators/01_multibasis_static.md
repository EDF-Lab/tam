# Multi-Basis Static Estimation

**Navigation:**
  * **Theory introduction:** [See the Intro](../../THEORY.md)
  * **Next:** [Simplex aggregation](02_simplex_aggregation.md)
  * **Related implementation:** [Multi-basis static estimation (architecture)](../../architecture/estimators/01_multibasis_static_code.md)

One formula describes an additive predictor. It is written once in each of several bases, each version is fitted by the penalised
solver, and the fitted models are blended with weights learned on rows they were not fitted on.

## One formula, several bases

The predictor is a sum of terms, $f(x) = \beta_0 + \sum_j f_j(x_j)$. For a basis $b$ of a finite set $\mathcal B$ (B-splines, Fourier,
Chebyshev, wavelets), every smooth term $f_j$ is expanded in the dictionary of $b$, which gives a design $\Phi^{(b)}$ and a penalty
$P^{(b)}(\lambda)$. Terms that name their own basis, linear terms and categorical terms are common to all versions. Each version solves
its own penalised problem,

$$\hat\theta^{(b)} = \arg\min_\theta\ \mathcal L\big(y, \Phi^{(b)}\theta\big) + \theta^\top P^{(b)}(\hat\lambda^{(b)})\,\theta,$$

with $\hat\lambda^{(b)}$ chosen by restricted maximum likelihood (see [the REML section](../core/05_gcv_theory.md)).

### Equivalent sizes

A term states one size $d$, which each basis reads as its own: number of knots, of harmonics, maximal degree, or number of scales and
centres. The size is limited by what the data can support,

$$d' = \max\Big(2,\ \min\big(d,\ n_{\mathrm{uniq}} - 1,\ \max(4, \lfloor n_{\mathrm{train}}/8 \rfloor)\big)\Big),$$

where $n_{\mathrm{uniq}}$ counts the distinct training values of the feature and $n_{\mathrm{train}}$ the training rows. A joint term of
several features is the tensor product of one margin per feature, so its number of coefficients is the product of their sizes. When
it is replaced by the tensor products of all its pairs, which drops the interactions of order three and more, every margin keeps
at most $6$ coefficients.

## Validation strategies as estimators of the risk

Let $L$ be the loss of the forecast and $\hat f^{(b)}_{I}$ the model of basis $b$ fitted on the rows $I$. The weights $w$ of the blend are
chosen by minimising an estimate $\hat R(w)$ of its out-of-sample risk. The strategies differ in that estimate.

**Holdout.** With a split into a fitting part $F$ and a later validation part $V$,

$$\hat R(w) = \frac{1}{|V|}\sum_{i\in V} L\Big(y_i,\ \sum_b w_b\, \hat f^{(b)}_{F}(x_i)\Big).$$

The weights may be kept with the models $\hat f^{(b)}_F$, or with models refitted on all the rows, which use the most recent data at the
price of weights learned for slightly different models.

**Cross-validation.** With blocks $V_1, \dots, V_K$ that cover the rows once, each block is predicted by models fitted on the other
blocks, at the smoothing weights $\hat\lambda^{(b)}$ of the fit on all the rows,

$$\hat R(w) = \frac{1}{n}\sum_{k=1}^K\sum_{i\in V_k} L\Big(y_i,\ \sum_b w_b\, \hat f^{(b)}_{-V_k,\ \hat\lambda^{(b)}}(x_i)\Big).$$

For time-ordered rows the blocks are intervals of consecutive dates, shared by all groups; rows next to a block can be left out of its
fitting part. For unordered rows the blocks are drawn at random, inside each group.

**Selection of a strategy.** With three consecutive parts, each candidate strategy is fitted on the rows before the last part and scored
on it: by the continuous ranked probability score of a predictive distribution (the Brier score for a binary target), otherwise by the
pinball loss of the quantiles, otherwise by the unit deviance. The winner is then refitted.

**Rows seen twice.** An estimate computed on rows that the models were fitted on favours the most flexible basis. The remedy is to fit
the models without those rows, learn the weights on them, refit the models on all rows and keep the weights.

## A gamma target with a modelled scale

The location model gives the mean $\mu(x)$ and the scale model the variance $\sigma^2(x)$. The predictive law is the gamma law with these
two moments, of shape $k(x) = \mu^2/\sigma^2$ and scale $\theta(x) = \sigma^2/\mu$, supported on the positive half line. Its continuous ranked
probability score has a closed form (Scheuerer and Möller, 2015),

$$\mathrm{CRPS}(F_{k,\theta}, y) = y\,\{2F_{k,\theta}(y) - 1\} - k\theta\,\{2F_{k+1,\theta}(y) - 1\} - \frac{\theta}{B(1/2,\, k)} .$$

## The power of a Tweedie target

For $1 < p < 2$ the Tweedie law is a Poisson number $N$ of independent gamma jumps, so that $P(Y=0) = e^{-\lambda}$ and, for $y > 0$,
$f(y) = \sum_{n \ge 1} P(N = n)\, f_{\Gamma}(y;\, n a,\, b)$ with $\lambda = \mu^{2-p}/\{\phi(2-p)\}$, $a = (2-p)/(p-1)$ and
$b = \phi(p-1)\mu^{p-1}$. The terms of the series are concentrated around $n^\star = y^{2-p}/\{\phi(2-p)\}$ (Dunn and Smyth, 2005). The
power is the maximiser of the likelihood at the means of a first fit, the dispersion $\phi$ being profiled out.

## Targets of tiny variance

Penalised least squares commutes with a rescaling of the target only up to the numerical ridge on the system, and a penalised
intercept of a log-variance model does not commute with it at all. A real-valued target whose variance is below $10^{-4}$ is therefore
fitted as $z = (y - \bar y)/s_y$; means, quantiles and expectiles are mapped back by $\bar y + s_y z$, and scales and scores by $s_y$.

## Target transforms

The model may be fitted to $z = g^{-1}(y)$, where $g$ is increasing. Every head is estimated on $z$ and mapped back. Quantiles map
exactly, $q_y(\tau) = g(q_z(\tau))$, and so does the distribution function, $F_y(y) = F_z(g^{-1}(y))$.

| modelled target $z$ | domain | $y = g(z)$ | standard deviation of $y$ |
|---|---|---|---|
| $\log y$ | $y > 0$ | $e^{z}$ | $\sqrt{e^{\sigma^2} - 1}\; e^{\mu + \sigma^2/2}$ |
| $\log(1 + y)$ | $y > -1$ | $e^{z} - 1$ | $\sqrt{e^{\sigma^2} - 1}\; e^{\mu + \sigma^2/2}$ |
| $y / y^{\mathrm{ref}} - 1$ | $y^{\mathrm{ref}} > 0$ | $y^{\mathrm{ref}}(1 + z)$ | $y^{\mathrm{ref}}\sigma$ |
| $y - y^{\mathrm{ref}}$ | any | $y^{\mathrm{ref}} + z$ | $\sigma$ |

For the inverse hyperbolic sine, the logit of a bounded target and the Box-Cox transform the standard deviation is taken from the delta
method, $|g'(\mu)|\,\sigma$.

**Panels of unequal size.** The transformed target of each group may first be divided by its mean absolute training value, and every
output multiplied back, so that groups of very different size are expressed on one scale.

## Out-of-distribution scale guarding and transformed targets

### Variance guard

A scale head with a log link predicts $s(x) = \exp\eta(x)$, a variance on the scale the model is fitted on, and its linear predictor is limited to $|\eta| \le 30$. An extrapolated $\eta$ can reach variances that no training row showed. Let $s_i$ be the prediction on the $n$ training rows, $C = \{i : |\log s_i| \ge 30 - 10^{-5}\}$ the rows at the limit (the tolerance covers a single-precision prediction), $F$ the other rows, and $v_0$ the mean squared training residual of the location on the same scale, corrected for the leverage when that correction is applied.

* **(a) Range bound.** The prediction is $\min\big(\max(s(x), \min_{i \in F} s_i), \max_{i \in F} s_i\big)$. When $C$ is empty this is the range of all the training rows, and no training prediction changes.
* **(b) Constant fallback.** The prediction is the constant $v_0$ when, tested in this order, $|C|/n > 0.05$, or the reweighted fit of the head failed or a training variance is not finite, or $\max_{i \in F} s_i > 10^6\,v_0$.
* **(c) Tail law at the guarded scale.** The rows of $C$ take no part in the range of (a) nor in the ratio test. When $C$ is not empty, or after a fallback, the law of the standardised residuals $r_i / \hat\sigma_i$ (Normal or Student-t, from their kurtosis) and the log-likelihood are computed again with the guarded $\hat\sigma$, so that a variance near zero does not decide the tail.

### Point forecast of a logarithmic target

For $z = \log y$ or $z = \log(1 + y)$, with location $\mu(x)$ and standard deviation $\sigma(x)$ on that scale, quantiles map exactly, $q_y(\tau) = g(q_z(\tau))$ with $g = \exp$ or $\exp - 1$, and the point forecast $g(\mu)$ is the median of $y$ under a Normal $z$. The log-normal mean is taken with a capped variance,

$$g\big(\mu(x) + \tfrac12 \min(\sigma^2(x),\, 10\,\bar s^2)\big),$$

where $\bar s^2$ is the training residual variance, averaged over the models of a mixture with their weights in the mean, those of the group of $x$ when the weights differ between groups. The cap matters because the correction grows exponentially in $\sigma^2$: an extrapolated scale would otherwise set the forecast. When the target is first divided by a scale factor of its group, $\mu$, $\sigma$ and $\bar s$ are multiplied by that factor.

### Relative growth and level transforms

With a reference $y^{\text{ref}}$ known at the forecast origin, the modelled target can be the relative growth $z = y / y^{\text{ref}} - 1$, for $y^{\text{ref}} > 0$, or the change in level $z = y - y^{\text{ref}}$. Both maps are affine and increasing, so the mean and the quantiles map exactly, $y = y^{\text{ref}}(1 + z)$ or $y = y^{\text{ref}} + z$, and the standard deviation is $y^{\text{ref}}\sigma$ or $\sigma$.
