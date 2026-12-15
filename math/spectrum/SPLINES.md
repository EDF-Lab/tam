# The Spline Effect (P-Splines)

**Navigation:**
  * **Theory introduction:** [See the Intro](../../THEORY.md)
  * **Related code architecture:** [See the Code Architecture](../../architecture/core/06_the_spectrum_api.md)
  
## Foundational Theory: Continuous vs. Discrete Splines

In the original formulation of Generalized Additive Models (GAMs) {cite:p}`hastie2017generalized`, non-linear relationships are estimated using flexible smoothing functions. The mathematically optimal solution to this problem is the continuous Smoothing Spline, which operates within a Reproducing Kernel Hilbert Space (RKHS) by penalizing the continuous integral of squared second derivatives {cite:p}`wahba1990spline`. 

However, exact continuous Smoothing Splines theoretically require placing a knot at every single unique data point. This results in a dense Dual $\mathcal{O}(N_{total}^3)$ Gram matrix inversion that is intractable for large samples.

To resolve this computational bottleneck, the TAM framework abandons the continuous integral approach and instead utilizes the discrete **P-spline (Penalized B-spline)** formulation pioneered by {cite:p}`eilers1996flexible, wood2017generalized`. P-splines entirely decouple the knot dimension $K$ from the sample size $N_{total}$ ($K \ll N_{total}$), explicitly truncating the continuous problem into a highly efficient, finite-dimensional Primal space $\mathcal{O}(N_{total} K^2)$.

## Formula Definition: B-Spline Basis ($\Phi$)

To construct the finite-dimensional feature map, the continuous domain $\mathcal{X}$ is partitioned by a sequence of $K$ fixed knots $\tau$. The input data is then projected into the Primal space using a basis of strictly local B-splines. 

The basis is evaluated with the classical **Cox-de Boor recursion formula** {cite:p}`de1978practical`. A B-spline of degree zero (order $m=1$) is defined as a simple step function over the knot interval:

$$B_{i,1}(x) = \begin{cases} 1 & \text{if } \tau_i \le x < \tau_{i+1} \\ 0 & \text{otherwise} \end{cases}$$

Higher-order B-splines (e.g., cubic splines where $m=4$) are constructed recursively via strictly positive, linearly interpolated divided differences:

$$B_{i,m}(x) = \frac{x - \tau_i}{\tau_{i+m-1} - \tau_i} B_{i,m-1}(x) + \frac{\tau_{i+m} - x}{\tau_{i+m} - \tau_{i+1}} B_{i+1,m-1}(x)$$

The final mapping matrix extracted for the Primal matrix $\Phi$ is the horizontally concatenated matrix of these recursive polynomial evaluations:

$$\phi_{spline}(x) = [B_{1,m}(x), \dots, B_{K,m}(x)]^\top$$

## The Discrete Difference Penalty ($P$)

Because the B-spline basis is strictly local, evaluating the continuous derivative integrals required by Wahba's formulation {cite:p}`wahba1990spline` is computationally wasteful. Eilers and Marx proved that applying a discrete difference operator directly to adjacent B-spline coefficients serves as a perfect algebraic proxy for the continuous derivative penalty {cite:p}`eilers1996flexible`.

The order $d$ of the difference sets what is penalised: with $d=2$ the penalty is a proxy for the second derivative (abrupt changes of slope).

Let $\Delta_d$ represent the discrete difference operator matrix of order $d$. The strictly convex, block-diagonal structural penalty matrix $P_{spline}$ is explicitly constructed as:

$$P_{spline} = \lambda (\Delta_d^\top \Delta_d)$$

This formulation rigorously conserves the fundamental moments of the data (mean and variance) without the boundary bias typical of standard neural networks {cite:p}`eilers1996flexible`, and is a cornerstone of modern GAM theory {cite:p}`wood2017generalized`.

![Cubic B-spline columns on uniform knots along a cold wave, and the second-difference penalty](assets/spline_geometry.png)

## Quantile Knots and the Penalty on Non-Uniform Knots

The internal knots sit at equally spaced quantiles of the training values, so each knot interval holds a similar number of observations {cite:p}`ruppert2002selecting`. Tied quantiles are recomputed on the distinct values, a gap below 5% of the uniform spacing is widened by blending with the uniform grid, and a feature with too few distinct values keeps uniform knots. A cyclic spline keeps uniform knots.

With $g_j = \frac{1}{k}\sum_{i=1}^{k} t_{j+i}$ the Greville abscissae of a spline of degree $k$, plain coefficient differences are replaced by divided differences $(D_r c)_j = \left[(D_{r-1}c)_{j+1} - (D_{r-1}c)_j\right] / (g_{j+r} - g_j)$, $D_0 c = c$, so that $P_{spline} = \lambda\, \tilde D_p^T \tilde D_p$ with $\tilde D_p = D_p \, p!\, \overline{\Delta g}^{\,p}$ {cite:p}`li2022general, wand2008osullivan`. For $p = 2$ a straight line is unpenalised whatever the knot spacing, and equally spaced abscissae give back $\Delta_p$. The plain differences $\Delta_p$ remain an alternative. The recursion that defines the B-splines {cite:p}`deboor1978practical` holds on any increasing knot sequence.

![Cubic B-spline columns on quantile knots, and the penalty weighted by the knot geometry](assets/spline_quantile_geometry.png)

## Locally Adaptive Smoothing

A single $\lambda$ gives the same stiffness to the whole curve: a function that is flat over most of its range and sharply curved in a narrow window (a demand trough at the end of the year, an impact) is either oversmoothed in the window or wiggly elsewhere. The adaptive P-spline {cite:p}`ruppert2000spatially` lets the smoothing parameter vary along the curve by writing the penalty with a weight on every difference:

$$P_{spline}(\lambda_1,\dots,\lambda_m)=\sum_{r=1}^{m}\lambda_r\,\Delta_d^\top\operatorname{diag}(W_r)\,\Delta_d,\qquad W_r\ge 0,\quad \sum_{r=1}^{m}W_r=\mathbf 1,$$

where $W_r\in\mathbb R^{K-d}$ holds the values of the $r$-th of $m$ smooth B-spline basis functions (over the position of the difference in the coefficient sequence). Each part has its own smoothing parameter, chosen by the same generalized cross-validation as the others. Because the weights add up to one, equal parameters give back $\lambda\,\Delta_d^\top\Delta_d$ exactly, and $m=1$ is the ordinary penalty. The penalty stays a positive semi-definite quadratic form in the coefficients, so the fit is still one linear system.

## Boundary Extrapolation & Operational Safety

A known pathology of unconstrained polynomial basis expansions is Runge's phenomenon, catastrophic oscillatory explosions when evaluating data points outside the training domain (Out-of-Distribution). 

Original GAM frameworks mitigated this using Natural Cubic Splines, which enforce linearity beyond the outermost boundary knots {cite:p}`hastie2017generalized`. The linear extrapolation of a P-spline follows the same principle: beyond a boundary knot the curve is continued by its first-order Taylor expansion at that knot. When the predictor $\eta$ is the logarithm of the mean, $\mu=\exp(\eta)$, that straight continuation grows exponentially on the response scale, $\mu(x_{\max}+\delta)=\mu(x_{\max})\,e^{\delta\,\eta'(x_{\max}^-)}$ for a unit edge-slope scale, whereas holding the edge value keeps $\mu$ bounded.

### The edge slope of a clamped spline

Take a clamped B-spline of degree $k\ge 2$ with uniform interior spacing $h$ and coefficients $\theta_1,\dots,\theta_K$. By Marsden's identity the spline reproduces a straight line $a+bx$ when $\theta_j=a+b\,\xi_j$, where $\xi_j$ is the Greville abscissa (the mean of $k$ consecutive knots) of the $j$-th function {cite:p}`de1978practical`. With clamped end knots the last abscissae are

$$\xi_K=x_{\max},\qquad \xi_{K-1}=x_{\max}-\frac{h}{k},\qquad \xi_{K-2}=x_{\max}-\frac{2h}{3}\ \ (k=3),$$

so the coefficients of a linear trend are spaced by $b\,h/k$ at the edge. The derivative at the edge is

$$f'(x_{\max}^-)=\frac{k}{h}\,\bigl(\theta_K-\theta_{K-1}\bigr).$$

The coefficient differences next to the edge are thus a fraction $1/k$ of what the interior spacing would give, while a second-order difference penalty $\Delta_2^\top\Delta_2$ {cite:p}`eilers1996flexible` treats all differences alike and, with a free end, leaves the last one larger than a straight line would. The edge derivative $f'(x_{\max}^-)$ then exceeds the secant slope of the curve over the last knot span, by a factor of order $k/2$ on the fits we measured, and an extrapolation that continues this derivative outward overshoots on a trending input.

For a fit whose smoothing parameters come from the REML criterion the outward slope used by the linear and saturating extrapolations is therefore multiplied by

$$s_k=\frac{2}{k}\quad(k\ge 2,\ d\ge 2),\qquad s=1\ \text{otherwise},$$

with $d$ the penalty order. Inside the range nothing changes, and a model with fixed penalty weights keeps $s=1$. A margin of a tensor product keeps $s=1$: the Kronecker penalty already bounds the edge magnitude of each margin.

## Cyclic P-Splines

For a periodic variable the basis is a periodic P-spline of degree $d$ on $[a, a + P)$ {cite:p}`eilers1996flexible, wood2017generalized`. Inputs are wrapped onto $[a, a + P)$ via $u = a + ((x - a) \bmod P)$ over a uniform knot grid $t_i = a + (i - d)h$ ($h = P/K$, $i = 0, \dots, K + 2d$), and the last $d$ B-splines are wrap-folded onto the first $d$ columns so the basis has exact dimension $K$, exact partition of unity, and $C^{d-1}$ seam continuity:

$$B^{\mathrm{cyc}}_{:, j} = B_{:, j} + B_{:, j + K}, \quad j = 0, \dots, d - 1.$$

Smoothness is enforced by the $K \times K$ circulant forward-difference matrix $(D_1^{\mathrm{cyc}})_{i, i} = -1$, $(D_1^{\mathrm{cyc}})_{i, (i+1) \bmod K} = 1$, giving $S^{\mathrm{cyc}} = (D_p^{\mathrm{cyc}})^\top D_p^{\mathrm{cyc}}$ with $\operatorname{rank}(S^{\mathrm{cyc}}) = K - 1$ and $\ker(S^{\mathrm{cyc}}) = \operatorname{span}(\mathbf{1})$. Because $\mathbb{S}^1$ has no clamped endpoints, clamped Greville edge-slope scaling is disabled.

![Periodic cubic B-spline columns, and the circular difference penalty](assets/spline_cyclic_geometry.png)
