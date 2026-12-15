# Simplex Aggregation of the Bases

**Navigation:**
  * **Theory introduction:** [See the Intro](../../THEORY.md)
  * **Previous:** [Multi-basis static estimation](01_multibasis_static.md)
  * **Related implementation:** [Simplex aggregation (architecture)](../../architecture/estimators/02_simplex_aggregation_code.md)

The fitted bases are blended with one weight vector in the simplex
$\Delta = \{w \in \mathbb R^{B} : w_b \ge 0,\ \sum_b w_b = 1\}$, learned on validation rows. Each forecast quantity has the loss that
is proper for it.

## The three weight fits

**Mean.** The weights minimise the unit deviance $d$ of the family of the target for the blended mean,

$$\hat w^{\mathrm{mean}} = \arg\min_{w\in\Delta}\ \frac1n\sum_i d\Big(y_i,\ \sum_b w_b\,\hat\mu_b(x_i)\Big).$$

**Distribution.** The blend is the linear opinion pool $F_w(u \mid x) = \sum_b w_b F_b(u \mid x)$, and the weights minimise its
continuous ranked probability score,

$$\hat w^{\mathrm{dist}} = \arg\min_{w\in\Delta}\ \frac1n\sum_i \int \big(F_w(u\mid x_i) - \mathbb 1\{u \ge y_i\}\big)^2\,du .$$

Each $F_b(\cdot \mid x_i)$ is interpolated from the quantiles at the levels $0.05, 0.10, \dots, 0.95$, and the integral is computed by
the trapezoidal rule on $65$ points spanning the quantiles of all bases and the observation. For a binary target the score is the Brier
score of the blended probability $p_w(x) = \sum_b w_b\, p_b(x)$, where $p_b(x)$ is the probability predicted by basis $b$, and the
weights minimise it.

**Quantiles estimated directly.** When each basis estimates the requested quantiles itself, the weights minimise the mean pinball loss
of the blended quantiles over the levels $\tau$, with $\rho_\tau(e) = e\,(\tau - \mathbb 1\{e < 0\})$,

$$\hat w^{\mathrm{q}} = \arg\min_{w\in\Delta}\ \frac{1}{n\,|T|}\sum_{\tau\in T}\sum_i \rho_\tau\Big(y_i - \sum_b w_b\, \hat q_b(\tau\mid x_i)\Big).$$

Such quantiles are blended linearly and sorted.

**Expectiles estimated directly.** The expectile $e_\tau$ of a law is the minimiser of $\mathbb E\,\ell_\tau(Y - e)$ with the asymmetric
squared loss $\ell_\tau(r) = |\tau - \mathbb 1\{r < 0\}|\, r^2$ (Newey and Powell, 1987). It is not the quantile of level $\tau$: for a Gaussian law it
lies closer to the centre. Expectile estimates are blended linearly, with weights that minimise their own score,

$$\hat w^{\mathrm{e}} = \arg\min_{w\in\Delta}\ \frac{1}{n\,|T|}\sum_{\tau\in T}\sum_i \ell_\tau\Big(y_i - \sum_b w_b\, \hat e_b(\tau\mid x_i)\Big),$$

and sorted over the levels.

The problems are convex in $w$ and are solved by sequential quadratic programming from two starting points. The best single basis is
kept when no blend improves on it, or when there are fewer than ten validation rows. With grouped data the same three fits are made in
every group that has at least two validation rows; the other groups take the pooled weights.

## Trimmed weights

The weights above minimise the loss of the blend on the validation rows, and may put weight on a basis that is poor on its
own. A simpler rule only looks at the losses of the bases taken alone, $L_b$: with a ratio $r \ge 1$,

$$K = \{ b : L_b \le r \min_c L_c \}, \qquad w_b = \begin{cases} 1/|K| & b \in K, \\ 0 & \text{otherwise.} \end{cases}$$

A basis whose loss is not finite is not in $K$. For the distribution, each $L_b$ is computed on a value grid of its own, so
that a basis far from the others does not change their scores. The rule has no optimisation step and one constant,
$r = 1.25$; it depends on the zero of the loss, which is meaningful for the deviance, the CRPS and the pinball loss since
all three are non-negative.

## Quantiles of the mixture

The quantiles of the pool are not the blend of the quantiles. They are obtained by inverting $F_w(\cdot\mid x)$: the distribution
functions are evaluated on $65$ points spanning the quantiles of the bases in the blend, mixed, and inverted by linear interpolation at
the requested levels. A mixture with a single basis returns its quantiles unchanged. The mean and the scale of the blend are linear in
the weights.

## Weights of the size of rounding errors

A numerical solver of a simplex problem can return a weight of the order of $10^{-17}$ for a basis that takes no part in the optimum.
Such a weight changes no probability, but the basis would still stretch the interval on which the mixture is inverted, so that the result
would depend on rounding. A weight $w_b \le 10^{-12}$ is therefore set to zero: the remaining weights are renormalised, and the basis
enters neither the span of the grid, nor the mixture quantiles, nor the score.

## Expectiles of the mixture

The expectile of level $\tau$ of the pooled law is the root of

$$\tau\, \mathbb E_w (Y - e)_+ = (1-\tau)\, \mathbb E_w (e - Y)_+ ,$$

whose two sides are linear in the weights: $\mathbb E_w = \sum_b w_b\, \mathbb E_b$. Writing $\mathbb E_b g(Y) = \int g\big(Q_b(\Phi(z))\big)\varphi(z)\,dz$ and
applying the trapezoidal rule in $z$ replaces each law by weighted points, between which the equation is linear in $e$. For a binary
target of probability $p$, $e_\tau = \tau p / \{\tau p + (1-\tau)(1-p)\}$.

## Quantiles of a discrete target

For a count or binary target the quantile of the blend is the generalised inverse of the pooled distribution function,

$$Q_w(\tau \mid x_i) = \min \Big\{ y \in \mathbb N : \sum_b w_b\, F_b(y \mid x_i) \ge \tau \Big\}.$$

It lies between the smallest and the largest of the single-basis quantiles at the level $\tau$, so it is found by bisection on the
integers between them. The blend of the quantile functions is not the quantile function of the blend.
