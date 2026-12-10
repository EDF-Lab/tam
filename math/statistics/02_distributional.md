# Distributional (Location-Scale) Models

**Navigation:**
  * **Theory introduction:** [See the Intro](../../THEORY.md)
  * **Synthesis:** [One Atom, Many Statistics](../core/07_the_statistics_api.md)
  * **Related implementation:** [Distributional (architecture)](../../architecture/statistics/02_distributional_code.md)

A `{ "mu": ..., "sigma": ... }` formula fits a 2-parameter location-scale distribution (a GAMLSS {cite:p}`rigby2005generalized`) as a schedule that **composes two sub-atoms**, no new solver.

## The two-stage schedule

1. **Location.** Fit $\mu(x)$ with an L2 atom on the (log-)target $t=\log y$. The log scale requires $y>0$: $\log y$ is undefined at and
   below zero, so a target taking such values is modelled on its own scale, $t=y$.
2. **Scale.** Read the squared residuals $r^2=(t-\hat\mu)^2$ and fit $\sigma(x)$ as a **Gamma-GLM** atom on $r^2$ (or an L2 atom on $\log r^2$ with a $\log\chi^2_1$ bias correction).

## Efficient location and unbiased scale

The two-stage schedule is exact for the scale given the location, but two things are left on the table.

**Efficiency of the location.** Given the scale, the minimum-variance estimator of $\theta$ in $\mu=\Phi\theta$ is the weighted penalized least-squares solution with weights $w_i=1/\sigma_i^2$,

$$ \hat\theta=\big(\Phi^\top W\Phi+T_{\text{eff}}P\big)^{-1}\Phi^\top W t, $$

while the first stage uses $W=I$: it is unbiased, but its variance exceeds that of the weighted one when the noise is heteroscedastic. For a symmetric law the expected information is block-diagonal in $(\mu,\sigma)$ (the parameters are orthogonal), so at fixed smoothing weights, and without the bounds on the weights described below, alternating the two steps, location with the weights of the last scale and scale on the residuals of the last location, is a block-coordinate descent of the penalised likelihood that usually settles in a few rounds. It is not a joint Newton step: the observed Hessian couples the two heads, and a smoothing weight chosen head by head is chosen on the working problem of that head. The simultaneous estimation below treats both heads at once. The gain depends on how local the location is: the variance of a flexible smoother at a point is governed by the noise at that point only, so the weights change it little; a parsimonious location (a line, a few knots) over a noise whose spread varies several times gains a third of its error or more.

**Bias of the scale.** The scale is fitted to squared residuals, which the fit has shrunk: with the hat matrix $H$ of the location, $\mathbb E[r_i^2]=\sigma_i^2(1-2h_{ii})+\sum_jH_{ij}^2\sigma_j^2\approx\sigma_i^2(1-h_{ii})$ when $\sigma$ varies slowly compared to the width of the smoother, since $\sum_jH_{ij}^2=h_{ii}$. The variance is therefore underestimated by the fraction $h_{ii}$, which is large when the location is flexible and the sample small, and the intervals are too narrow. Dividing by the leverage gives an unbiased target,

$$ \tilde r_i^2=\frac{r_i^2}{1-h_{ii}},\qquad h_{ii}=w_i\,\phi_i^\top\big(\Phi^\top W\Phi+T_{\text{eff}}P\big)^{-1}\phi_i, $$

the per-row form of the degrees-of-freedom correction of restricted maximum likelihood {cite:p}`patterson1971recovery`, whose aggregate version replaces $n$ by $n-\operatorname{edf}$ with $\operatorname{edf}=\sum_ih_{ii}$ the trace of the hat matrix {cite:p}`wood2017generalized`. The leverage is clamped below $0.9$ because a row that the location nearly interpolates would make $\tilde r_i^2$ explode.

## Simultaneous Gaussian location-scale estimation

Both heads can be estimated at once {cite:p}`rigby2005generalized,wood2016smoothing`.

### Model

$$\eta_{\mu,i} = \mu(x_i) = (X_\mu\theta_\mu)_i, \qquad \eta_{\sigma,i} = \log\sigma^2(x_i) = (X_\sigma\theta_\sigma)_i,$$

with $\theta = (\theta_\mu, \theta_\sigma)$ and $S_\lambda = \operatorname{blkdiag}\big(\sum_k \lambda_{\mu,k}P_{\mu,k},\ \sum_j \lambda_{\sigma,j}P_{\sigma,j}\big)$ plus the part of the penalties that carries no smoothing weight and a small ridge. The intercepts are not penalised and the target is standardised. Up to a constant, the penalised negative log-likelihood is

$$\mathcal{L}(\theta;\lambda) = \sum_{i=1}^n \left[\tfrac12\eta_{\sigma,i} + \tfrac12 r_i^2 e^{-\eta_{\sigma,i}}\right] + \tfrac12\theta^\top S_\lambda\theta, \qquad r_i = y_i - \eta_{\mu,i}.$$

### Inner solve

With $w_i = e^{-\eta_{\sigma,i}}$, the score of observation $i$ is $\big(-r_iw_i,\ \tfrac12(1 - r_i^2w_i)\big)$ and its observed and expected Hessians are

$$H_i^{obs} = w_i\begin{pmatrix}1 & r_i\\ r_i & \tfrac12 r_i^2\end{pmatrix}, \qquad \det H_i^{obs} = -\tfrac12 r_i^2 w_i^2 \le 0, \qquad H_i^{F} = \begin{pmatrix}w_i & 0\\ 0 & \tfrac12\end{pmatrix}.$$

The observed Hessian is therefore not positive definite in general. At fixed $\lambda$ a Newton step uses it when the penalised matrix has a Cholesky factor and gives a descent direction, and otherwise falls back to Fisher scoring. The step is halved until $\mathcal{L}$ does not increase, and the log-variance stays within fixed bounds during the iterations.

### Smoothing weights

The Laplace approximate marginal likelihood {cite:p}`wood2016smoothing`, with known dispersion since the scale is modelled, is

$$\mathcal{V}(\lambda) = \mathcal{L}(\hat\theta_\lambda;\lambda) + \tfrac12\log|H_\lambda| - \tfrac12\log|S_{\lambda,\mu}|_+ - \tfrac12\log|S_{\lambda,\sigma}|_+,$$

the pseudo-determinants being taken head by head, and $H_\lambda$ the penalised observed Hessian, replaced by the expected one when it is not positive definite. All weights are updated together by the generalised Fellner-Schall step {cite:p}`wood2017fellner`,

$$\lambda_c \leftarrow \lambda_c\,\frac{\operatorname{tr}\big(S_\lambda^+\lambda_cP_c\big) - \operatorname{tr}\big(H_\lambda^{-1}\lambda_cP_c\big)}{\hat\theta^\top\lambda_cP_c\hat\theta},$$

with bounded steps in $\log\lambda_c$, shortened when $\mathcal{V}$ would increase.

### Covariance and effective degrees of freedom

At convergence $V_\theta = (H_\lambda^{F})^{-1}$, $F = V_\theta(H_\lambda^{F} - S_\lambda)$, and the effective degrees of freedom of each head are the traces of the corresponding diagonal blocks of $F$.

The same model family is treated by the GAMLSS algorithms {cite:p}`rigby2005generalized,stasinopoulos2007gamlss` and, for centile curves, by penalised likelihood {cite:p}`cole1992lms`.

## Bounded reweighting and monotone rollback

Alternating weighted refits is enough when the smoothing weights are held fixed and the bounds below are inactive: the two blocks then descend one criterion. When the smoothing of both heads has to be chosen on one marginal likelihood, or when the coupling of the heads matters, the simultaneous estimation above applies.

**Bounded weights.** The weights $w_i=1/\hat\sigma_i^2$ are normalised to unit mean, so that the penalty keeps its scale, then bounded symmetrically around their median $\tilde w$,

$$ w_i \leftarrow \min\big(\max(w_i,\ \tilde w/c),\ c\,\tilde w\big), \qquad c = 25 \text{ by default}, $$

and normalised again. A few rows with a very small estimated variance cannot then decide the location.

**Rollback.** After each round the log-likelihood of the training rows is computed at the new location and scale. A round is kept only if that value is finite and does not fall by more than a relative $10^{-8}$; otherwise the location and scale of the previous round are restored and the rounds stop. The kept values are therefore non-decreasing up to that tolerance. When the smoothing is selected by restricted maximum likelihood, it is selected again for both heads at every round.

The bounds put on the scale head of a multi-basis forecast, and the capped mean of a logarithmic target, are derived in
[Multi-basis static estimation](../estimators/01_multibasis_static.md).

## The tail law and quantiles

The standardized residual law $F$ (Normal or Student-t) is selected from the residual excess kurtosis. Conditional quantiles are then, by construction non-crossing:

$$ Q_\tau(x) = \exp\!\Big(\hat\mu(x) + \hat\sigma(x)\,F^{-1}(\tau)\Big). $$

## Monotone target transforms

The location-scale law can sit on a transformed target $t=g(y)$ instead of the logarithm, for any strictly increasing $g$. Quantiles of $y$ follow exactly, since a monotone map preserves order:

$$ Q_\tau^{(y)}(x) = g^{-1}\Big(\hat\mu(x) + \hat\sigma(x)\,F^{-1}(\tau)\Big). $$

Two maps cover the targets that the logarithm cannot take. The shifted logarithm $\log(y+c)$, $\log(1+y)$ and the Box-Cox map $g(y)=\big((y+c)^{\lambda}-1\big)/\lambda$ ($\log(y+c)$ at $\lambda=0$, $\lambda$ by maximum likelihood unless given) {cite:p}`box1964analysis` are available for positive targets whose spread grows less than proportionally to the level.

- **Real-valued, skewed, heavy-tailed targets with negative values** (electricity prices, spikes and returns): the area hyperbolic sine $g(y)=\operatorname{arsinh}\big((y-c)/s\big)$, with the centre $c$ the median and the scale $s$ a robust spread of the training target. It behaves like the identity near $c$ and like a logarithm in both tails, and it is the standard variance-stabilizing choice for electricity prices {cite:p}`uniejewski2018variance`. With a Normal law on $t$, $y$ follows the Johnson $S_U$ family {cite:p}`johnson1949systems`: skewed, with heavier tails than a Normal.
- **Targets bounded in an interval $(a,b)$** (shares, humidity, capacity-capped power): the logit $g(y)=\log\big(u/(1-u)\big)$ with $u=(y-a)/(b-a)$. Every quantile lies strictly inside $(a,b)$, which a Normal law on the response scale cannot guarantee. A value exactly on a bound has an infinite logit and is moved inside by a tiny fraction of the interval.

### The same maps on a plain model

A model without a scale law can sit on $t=g(y)$ too. The fit is the ordinary penalized fit of $t$, and the quantiles are those of the empirical law of its residuals $e_i=t_i-\hat t_i$, shifted to the fitted value and mapped back:

$$ \hat Q_\tau^{(y)}(x) = g^{-1}\big(\hat t(x) + \hat F_e^{-1}(\tau)\big), $$

which is exact for the quantiles of $y$ whatever the monotone $g$, with a residual spread that does not depend on $x$ (a location-scale model with a scale law relaxes this). The point forecast $g^{-1}(\hat t)$ is a median-type value. A mean forecast needs the second-order correction of Jensen's inequality, with $v$ the variance of the residuals:

$$ \mathbb E[y\mid x]\approx g^{-1}(\hat t)+\tfrac12\,(g^{-1})''(\hat t)\,v, $$

which is $\exp(\hat t+v/2)$ for the logarithm, where it is the mean of the log-normal law.

An optional convex shrinkage $\lambda\in[0,1]$ blends the conditional variance toward the global one. The probability integral transform $F\big((t-\hat\mu)/\hat\sigma\big)$ gives the CDF, a two-sided anomaly score, and the CRPS (closed form for the Normal, else a Gauss-Legendre quantile integral).
