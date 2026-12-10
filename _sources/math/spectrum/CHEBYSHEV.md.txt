# The Chebyshev Effect (Polynomial Minimax Basis)

**Navigation:**
  * **Theory introduction:** [See the Intro](../../THEORY.md)
  * **Related code architecture:** [See the Code Architecture](../../architecture/core/06_the_spectrum_api.md)
  
## Foundational Theory: Runge's Phenomenon & Minimax Approximation

To model smooth, long-term secular trends and continuous macro-phenomena, classical statistical models often rely on standard polynomial regression using a monomial basis ($1, x, x^2, \dots, x^n$). 

However, modern approximation theory dictates that evaluating high-degree monomials yields highly ill-conditioned Vandermonde matrices. More critically, uniformly spaced polynomial interpolation systematically triggers **Runge's phenomenon**, catastrophic, unbounded oscillations at the boundaries of the interval {cite:p}`trefethen2019approximation`. 

To mathematically resolve this, the TAM framework abandons the monomial basis and instead projects the continuous input space onto a basis of orthogonal **Chebyshev polynomials of the first kind**, $T_n(x)$. Chebyshev polynomials are mathematically proven to achieve near-optimal **minimax approximation** (minimizing the maximum absolute error across the domain), guaranteeing that the interpolation error is distributed evenly without explosive boundary oscillations {cite:p}`trefethen2019approximation`.

## Topological Constraints & Formula Definition ($\Phi$)

As established in the data preparation pipeline, the input variable $x$ is strictly normalized to the domain $[-1, 1]$ via an affine transformation. This is not merely a scaling heuristic; it is a fundamental topological requirement. Chebyshev polynomials only maintain their minimax approximation properties and their strict orthogonality (with respect to the singular weight function $(1-x^2)^{-1/2}$) within this specific bounded interval {cite:p}`rivlin1990chebyshev`.

The explicit finite-dimensional feature map $\phi(x)$ evaluates these polynomials up to a maximum degree $D$. However, evaluating Chebyshev polynomials via direct trigonometric definitions ($T_n(x) = \cos(n \arccos x)$) is computationally expensive, and expanding them into standard algebraic powers induces severe numerical instability.

Instead, the framework utilizes the mathematically exact **three-term recurrence relation** {cite:p}`rivlin1990chebyshev`:

$$T_0(x) = 1$$
$$T_1(x) = x$$
$$T_n(x) = 2x T_{n-1}(x) - T_{n-2}(x) \quad \text{for } n \ge 2$$

The Primal mapping matrix is the horizontal concatenation of these recursive evaluations:

$$\phi_{chebyshev}(x) = \left[ T_n(x) \right]_{n=1}^D$$

## Numerical Stability

Higham proved that evaluating polynomial bases via direct exponentiation leads to catastrophic floating-point cancellation and massive roundoff errors {cite:p}`higham2002accuracy`. The three-term recurrence avoids both: each $T_n$ depends only on $T_{n-1}$ and $T_{n-2}$ and never forms a power of $x$, so the evaluation stays stable at high degrees.

## The Spectral Sobolev Penalty ($P$)

Even with the optimal minimax basis, high-degree polynomials can overfit empirical noise. To prevent this, the framework equips the Chebyshev basis with a degree-dependent **Sobolev structural penalty**. 

The structural penalty sub-matrix $P_{chebyshev}$ is defined as a purely diagonal matrix where the penalty applied to each polynomial term scales geometrically with its degree $n$, governed by a user-defined smoothness parameter $s$:

$$P_{chebyshev} = \lambda \cdot \text{diag}\left( 1 + n^{2s} \right)_{n=1}^D$$

Where $\lambda$ acts as the global regularization strength. Operationally, this acts as a mathematically exact low-pass filter {cite:p}`boyd2001chebyshev`. As the polynomial degree $n$ increases, the penalty scales aggressively, forcing the global solver to heavily penalize high-degree, high-frequency "wiggles" in favor of smooth, low-degree structural trends.

The default order is $s = 2$; $s = 0$ gives an isotropic ridge, $2\,I$.

![Chebyshev columns along a cold wave, and the diagonal Sobolev penalty](assets/chebyshev_geometry.png)

## RKHS Eligibility

By equipping the orthogonal polynomial basis with this strictly positive, degree-dependent diagonal penalty, the functional space is formally bounded within a valid Reproducing Kernel Hilbert Space (RKHS). Because $1 + n^{2s} > 0$ strictly for all evaluated degrees $n \ge 1$, the penalty matrix is strictly positive definite.

This formulation perfectly isolates the null space (the unpenalized constant $T_0$ is intentionally excluded from the effect and handled by the global intercept). This satisfies Aronszajn's conditions for RKHS invertibility {cite:p}`aronszajn1950theory`, guaranteeing that the global macro-trend can be resolved exactly and simultaneously alongside complex local transients (wavelets) and deep neural features without mathematically corrupting the global convexity of the Ridge solver.

## Cyclic Boundary-Projected Chebyshev

For a periodic variable the input is wrapped onto $[-1, 1)$ and $C^r$ continuity at the seam ($r \in \{0, 1, 2\}$, by default $r = 1$) is imposed by a null-space boundary projection {cite:p}`boyd2001chebyshev`. The closed-form boundary differences of $T_n$ at $\pm 1$, for the active degrees $n = 1, \dots, D$, form a constraint matrix $C \in \mathbb{R}^{(r+1) \times D}$. With $Z \in \mathbb{R}^{D \times (D - r - 1)}$ an orthonormal basis of $\ker(C)$, obtained by a singular value decomposition, the feature map and the penalty $S$ become

$$\tilde{\Phi}(u) = \Phi(u) Z, \qquad \tilde{S} = Z^\top S Z.$$

The projected basis spans a periodic polynomial subspace with a symmetric positive definite penalty $\tilde{S}$.

![Boundary-projected periodic Chebyshev columns, and the projected penalty](assets/chebyshev_cyclic_geometry.png)
