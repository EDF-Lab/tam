
# The Spectral Dictionary: PyTorch Implementations & Factory Assembly

**Navigation:**
  * **Theory introduction:** [See the Intro](../../THEORY.md)
  * **Related mathematical theory:** [See the Mathematical Theory](../../math/core/01_primal_model.md)
  
**Core Interface:** `_base_effects.py`
**Factory Builder:** `_factory.py`

This document details the complete software engineering pipeline behind the TAM mathematical dictionary. For each effect, it exposes:
1. **The Factory Mapping**: How the text formula is parsed and instantiated.
2. **The Feature Map**: How the mathematical projection $\Phi(X)$ is computed.
3. **The Penalty Matrix**: How the structural constraint $P$ is built.

## The Base Contract and Factory Assembly

Every mathematical basis inherits from the abstract `BaseEffect` class. This ensures the core solver remains agnostic to the underlying topology, rigorously satisfying Aronszajn's conditions for a valid Reproducing Kernel Hilbert Space (RKHS) {cite:p}`aronszajn1950theory`.

```{literalinclude} ../../../../src/tam/model/spectrum/_base_effects.py
:language: python
:start-after: "#: <abstract_methods>"
:end-before: "#: </abstract_methods>"
```

The factory merges all distinct penalty matrices into a global block-diagonal system. To prevent memory exhaustion, it automatically coalesces dense blocks into a sparse coordinate tensor to safely bypass GPU VRAM limits.



```{literalinclude} ../../../../src/tam/model/spectrum/_factory.py
:language: python
:start-after: "#: <build_penalty>"
:end-before: "#: </build_penalty>"
```

Some effects hold data-dependent state: the knots of a spline, the splits of a tree or a linear tree, the centres of an RBF, and the same state inside the margins of a tensor product. `initialize_effects()` sets it from the full training tensor, routing the columns exactly as `build_phi_from_effects()` does (each effect exposes `initialize(x_cols)`). It runs before any design matrix is built, so that neither the dispatcher's memory probe (one row per group) nor the first chunk of a memory-bounded solve decides the knots or the splits from a subset of the data. An effect already initialised is left unchanged.

---

## Linear 

**1. Factory Parsing**
```{literalinclude} ../../../../src/tam/model/spectrum/_factory.py
:language: python
:start-after: "#: <parse_linear>"
:end-before: "#: </parse_linear>"
```

**2. Feature Map & 3. Penalty Matrix**
The linear effect applies direct spatial scaling, and its penalty is a standard Ridge ($L_2$) scalar to stabilize the coefficients {cite:p}`hoerl1970ridge`.
```{literalinclude} ../../../../src/tam/model/spectrum/_linear.py
:language: python
:start-after: "#: <linear_effect>"
:end-before: "#: </linear_effect>"
```

**Reading the parameters (verified by `tests/test_parameters_with_effect.py`).** `scaled` (default $\pi$) multiplies the column before the ridge, so it only rescales the coefficient: with the default penalty (`ap=-9`) the forecast does not depend on it beyond the solver tolerance (about $10^{-6}$); with an explicit penalty (`l(z, ap=-2)`) the ridge acts on the scaled column and `scaled` changes the amount of shrinkage. `raw=True` removes the scaling. With `extrapolate='continue'` (default) the line goes on beyond the training range, which is also what `'linear'` gives; `'constant'` holds the edge value.

---

## Fourier

**1. Factory Parsing**
```{literalinclude} ../../../../src/tam/model/spectrum/_factory.py
:language: python
:start-after: "#: <parse_fourier>"
:end-before: "#: </parse_fourier>"
```

**Declared period.** `f(x, ..., period=...)` makes the feature normalised on the range of one cycle instead of the minimum and
maximum of the training rows: `None` (default) keeps the training range, `'auto'` uses (first value, last value + one step), the
step being the smallest gap between the distinct training values (resolved once on all training rows by `_resolve_fixed_ranges`,
so every group and adaptive window shares it), and `(low, high)` is used as given (a history covering part of the cycle). This applies in `StaticTAM` and in every rolling window
of `AdaptiveTAM` (`KalmanTAM` fits through a `StaticTAM`). Without it the training range is the period, as before: an integer-coded position
has its last value glued onto its first (hours 0 to 23 give 23:00 = 0:00; use `period='auto'` or `(0, 24)`), and a history covering half a cycle is read as a whole cycle. `fixed_ranges` collects the declared periods (tensor products included) and
`_fit_normalization_params` / `_transform_data_adaptive` apply them; two different periods for one feature raise.
A non-cyclic `f()` term, with or without a declared period, defaults to `extrapolate='constant'`: beyond the range it holds the value at the edge. A cyclic term keeps `'continue'`, which lets an input beyond the period wrap around the cycle, and an explicit `extrapolate=` is always respected.
```{literalinclude} ../../../../src/tam/model/spectrum/_factory.py
:language: python
:pyobject: fixed_ranges
```

**2. Feature Map**
Evaluates batched trigonometric functions, dynamically scaling angular frequencies based on the `cyclic` boundary flag to prevent endpoint distortions.
```{literalinclude} ../../../../src/tam/model/spectrum/_fourier.py
:language: python
:start-after: "#: <feature_map>"
:end-before: "#: </feature_map>"
```

**3. Penalty Matrix**
Builds the purely diagonal Sobolev norm penalty scaled by $k^{2s}$, acting as an exact analytical low-pass filter {cite:p}`doumeche2025forecasting`. The default order is `s=2`, which matches the curvature order of a cubic spline; pass `s=1` for the previous behaviour.
```{literalinclude} ../../../../src/tam/model/spectrum/_fourier.py
:language: python
:start-after: "#: <penalty_matrix>"
:end-before: "#: </penalty_matrix>"
```

**Reading the parameters (verified by `tests/test_parameters_with_effect.py`).** `f()` has no `scaled` argument (the effect maps the feature to $[-\pi, \pi]$ itself): a `scaled=` written in the formula is ignored. Beyond the training range a non-cyclic term holds the edge value (`extrapolate='constant'`, its default) while `'continue'` lets the waves go on, so the two forecasts differ; `cyclic=True` (default `'continue'`) is the way to make the wave periodic on purpose.

---

## P-Splines

**1. Factory Parsing**
```{literalinclude} ../../../../src/tam/model/spectrum/_factory.py
:language: python
:start-after: "#: <parse_spline>"
:end-before: "#: </parse_spline>"
```

**2. Feature Map**
`SplineEffect` (`_spline.py`) runs the recursive Cox-de Boor algorithm as batched PyTorch tensor operations on the active device, with no Python loop over the rows. The `'linear'` extrapolation is applied by the wrapper of `_base_effects.py`, which takes a finite difference of the basis just inside each boundary.

```{literalinclude} ../../../../src/tam/model/spectrum/_spline.py
:language: python
:start-after: "#: <feature_map>"
:end-before: "#: </feature_map>"
```

**3. Penalty Matrix**
Constructs the structural penalty natively using consecutive finite difference matrices `torch.diff(I)`. With `m_pen=m` in the formula (`s(x, k=30, m_pen=5)`), `_part_weights` evaluates `m` B-splines (degree `min(3, m - 1)`) at the position of each difference, the penalty is the sum of `m` weighted difference penalties, and the effect exposes `m` penalty coordinates (`penalty_coordinates`, `set_penalty_coordinates`) that `auto_fit` tunes one by one; inside `te(...)` the coordinates of the margin are listed in order, margin after margin. `m_pen=1` (the default) is the ordinary penalty, bit for bit.
```{literalinclude} ../../../../src/tam/model/spectrum/_spline.py
:language: python
:start-after: "#: <penalty_matrix>"
:end-before: "#: </penalty_matrix>"
```

**Matrix-free evaluation.** When the grid is large (`n_panels >= 4` and `T * len(knots) >= 4096`) the basis is evaluated on the active knot span only, with the `degree + 1` non-zero functions per row (`O(T k^2)`, independent of the number of knots); the knot tables are cached per device and dtype, and repeated inputs are evaluated once (`eval_1d_dedup`). `contract_coefficients` multiplies these `degree + 1` weights directly with the matching coefficients, so a prediction never allocates the `(G, T, K)` design; `contract_batched_splines` does the same for several splines of the same degree and size in one pass. Fixed-penalty fits give the same numbers as the dense evaluation (checked to `1e-12` in `tests/spectrum/test_spline.py`).
```{literalinclude} ../../../../src/tam/model/spectrum/_spline.py
:language: python
:start-after: "#: <contract_coefficients>"
:end-before: "#: </contract_coefficients>"
```

**REML edge slope.** For a spline fitted with `auto_fit(criterion="reml")` the outward slope of `'linear'` and `'saturation'` extrapolation is multiplied by `2 / spline_degree` (degree 2 or more, penalty order 2 or more, not inside `te(...)`); the scale is read through `BaseEffect._ood_slope_scale` (1 for every other effect) by the extrapolation wrapper and by the contraction above. See [the edge slope of a clamped spline](../../math/spectrum/SPLINES.md).
```{literalinclude} ../../../../src/tam/model/spectrum/_spline.py
:language: python
:start-after: "#: <ood_slope_scale>"
:end-before: "#: </ood_slope_scale>"
```

**Extrapolation (verified by `tests/test_parameters_with_effect.py`).** The B-spline basis is held at its edge value outside the knot range, so `extrapolate='continue'` and `'constant'` give the same forecast for a spline; `'linear'` extends the edge slope and can be far from both on a trending input, and `'saturation'` is a damped version of it.

**Default of a non-cyclic `s()`.** It follows the link of the head: `StaticTAM` hands it to the effect factory when it builds its terms, margins of `te()` included. A log link (the Gamma, Poisson, negative binomial and Tweedie losses, and the scale model of a location-scale fit) gives `'constant'`; the identity and logit links give `'linear'`. A written `extrapolate=` is kept, and a cyclic term takes `'continue'`.

```{literalinclude} ../../../../src/tam/model/additive.py
:language: python
:start-after: "#: <spline_extrapolation_default>"
:end-before: "#: </spline_extrapolation_default>"
```

**Cyclic mode (`cyclic=True`).** Setting `cyclic=True` (with optional `period` or `bounds`) makes `SplineEffect` construct a uniform wrapped B-spline basis of width `k`, folds the trailing `degree` splines onto the leading `degree` columns, replaces the difference penalty with a circulant difference matrix of nullity `1`, disables clamped edge-slope scaling, and wraps inputs onto `[a, a + P)` in both dense and matrix-free active-span prediction (`contract_coefficients`, `contract_batched_splines`).

Inputs are wrapped onto the period by one function, shared by the cyclic bases:

```{literalinclude} ../../../../src/tam/model/spectrum/_cyclic.py
:language: python
:start-after: "#: <cyclic_wrap>"
:end-before: "#: </cyclic_wrap>"
:caption: src/tam/model/spectrum/_cyclic.py (periodic wrapping)
```

**Quantile placement (`placement='quantile'` or `knots=` on `s()`, `placement=` or `locations=` on `w()`).** `quantile_grid` (`_placement.py`) builds the internal knots, or the centres, from the training values; `SplineEffect` and `WaveletEffect` call it with a minimum gap of 5% of the uniform spacing and keep the uniform grid when it returns `None`. A cyclic wavelet refuses quantile centres.

```{literalinclude} ../../../../src/tam/model/spectrum/_placement.py
:language: python
:start-after: "#: <quantile_grid>"
:end-before: "#: </quantile_grid>"
:caption: src/tam/model/spectrum/_placement.py
```

On quantile knots `s()` takes divided differences at the Greville abscissae (`knot_penalty='greville'`, the default; `'index'` keeps the plain differences):

```{literalinclude} ../../../../src/tam/model/spectrum/_spline.py
:language: python
:pyobject: SplineEffect._greville_differences
```

On quantile centres each wavelet width follows the local spacing:

```{literalinclude} ../../../../src/tam/model/spectrum/_wavelet.py
:language: python
:pyobject: WaveletEffect._local_widths
```

---

## Chebyshev

**1. Factory Parsing**
```{literalinclude} ../../../../src/tam/model/spectrum/_factory.py
:language: python
:start-after: "#: <parse_chebyshev>"
:end-before: "#: </parse_chebyshev>"
```

**2. Feature Map**
`ChebyshevEffect` (`_chebyshev.py`) evaluates the stable Chebyshev recurrence relation iteratively, writing each degree into a preallocated tensor from the two previous ones. This bounds the global polynomial interpolation and explicitly mitigates Runge's phenomenon {cite:p}`rivlin1990chebyshev`.
```{literalinclude} ../../../../src/tam/model/spectrum/_chebyshev.py
:language: python
:start-after: "#: <feature_map>"
:end-before: "#: </feature_map>"
```

**3. Penalty Matrix**
Applies a diagonal smoothness penalty mirroring the Fourier Sobolev norm. The default order is `s=2` (it was `s=0`, an isotropic ridge); pass `s=0` to keep a plain ridge. When `cyclic=True` (with optional `cyclic_order=1` or `2`, and `period`/`bounds`), `CyclicBoundaryProjection.chebyshev` (`src/tam/model/spectrum/_cyclic.py`) computes an orthonormal null-space basis `Z` for the boundary-matching constraints (a `float64` SVD on the CPU, cached per device and dtype) and projects both the wrapped Chebyshev design and the diagonal penalty into the periodic subspace.

The projection onto the periodic subspace:

```{literalinclude} ../../../../src/tam/model/spectrum/_cyclic.py
:language: python
:start-after: "#: <cyclic_projection>"
:end-before: "#: </cyclic_projection>"
:caption: src/tam/model/spectrum/_cyclic.py (boundary projection)
```

```{literalinclude} ../../../../src/tam/model/spectrum/_chebyshev.py
:language: python
:start-after: "#: <penalty_matrix>"
:end-before: "#: </penalty_matrix>"
```

---

## The contract of an effect with the routers

The routers (`initialize_effects`, `build_phi_from_effects`, the tensor product, the extrapolation wrapper) do not test class names. An effect declares what it reads with `required_features` (its `input_features`, else its feature name; a tensor product concatenates those of its margins), whether it keeps the trailing feature dimension with `keeps_feature_dim` (kernels, trees, networks, tensor products, and the physics effect through its basis), and `multi_input` follows from both. `initialize(x_cols)` is called on every effect with the columns it reads (a no-op by default) before any penalty or design is built; `summary_details()` and `summary_type()` give the row of `StaticTAM.summary()`. A new effect or topology plugs in by setting these, without touching the routers.

## Exposure offset

`offset(col)` is a term of the formula that is **not an effect**: `StaticTAM` takes it out of `parsed_terms_`, keeps the column in `features_config_['features']` after every column an effect reads (the solvers route the columns to the effects by position), and normalises it on the range (-1, 1), which leaves the raw value in the feature tensor. `_offset_of(x_data)` sums the offset columns; it is subtracted from the working response in `_solve_pwls_step` and in the cached solve of the reweighted loop, and added to the linear predictor in `_linear_predictor`, in the chunked predictions of `BaseTAM`, in the diagnostics, in the `auto_fit` and `grid_search_fit` scoring, and as the column `effect_offset_<col>` of `decompose_prediction` (the intercept stays `effect_offset`). The design matrix has no extra column. Another term of the formula may not read the same column; `AdaptiveTAM`, `KalmanTAM` (their own formula) and the mixture mode refuse an offset; a base model with an offset can feed them, but `add_base_effects=True` lists the effects of the base (`effects_list_`) and the offset is not one of them.

---

## Categorical

**1. Factory Parsing**
```{literalinclude} ../../../../src/tam/model/spectrum/_factory.py
:language: python
:start-after: "#: <parse_categorical>"
:end-before: "#: </parse_categorical>"
```

**2. Feature Map**
Utilizes native one-hot embedding routing. `topo='graph'` (with `coords='x:y'`, `k_neighbors=6`) is a categorical effect that reads several columns, like `rbf(x, others=...)`: its `input_features` are the level column followed by the coordinate columns (the formula parser adds them to the model features, the routing of `build_phi_from_effects` and `initialize_effects` treats it as a multi-input effect), the feature map is the one-hot of the first column, and `initialize` computes the centroid of every level from the training tensor (coordinates are min-max normalised like any feature), the symmetrised k-nearest-neighbour adjacency and the Laplacian that `build_penalty_matrix` scales by `lambda` and regularises with `1e-4 I`. A level with no training row has no neighbour and keeps the zero effect. A code outside `0 .. n_cat - 1` once normalised never raises. With `unseen='edge'` (default) it is clamped to the nearest edge level; with `unseen='mean'` its row is the vector of the shares of training rows of the levels (`_level_weights`, computed by `initialize`), so its effect is the frequency-weighted mean of the level effects; `unseen='zero'` gives the zero row. When `n_cat` is omitted and the topology is `nominal` or `ordinal`, the levels are the distinct integer codes of the training rows: `StaticTAM._get_data_info(..., with_levels=True)` counts them, the factory sets `n_cat` to that count and flags the effect `vocabulary`, `resolve_vocabulary` keeps the flag only when no other effect reads the feature (otherwise the term goes back to the level range `0 .. max code`), and `StaticTAM._apply_vocabulary` replaces the codes by their level index before the normalisation (a code not in the training vocabulary gets the index past the last level, which is the zero row). `grid_search_fit` keeps the level range `0 .. max code` for an omitted `n_cat`. String levels are encoded as integers by the caller before the model.
```{literalinclude} ../../../../src/tam/model/spectrum/_categorical.py
:language: python
:start-after: "#: <feature_map>"
:end-before: "#: </feature_map>"
```

**3. Penalty Matrix**
Routes structurally: isotropic Ridge for `nominal`, and finite difference $D^\top D$ for `ordinal` features to enforce sequential class transitions. For `topo='fourier'` (circular levels, such as months or hours) the harmonic $j$ is penalised by $1 + j^{2s}$ with `s=2` by default, which ties neighbouring levels together; `s=0` penalises every harmonic alike, as before.
```{literalinclude} ../../../../src/tam/model/spectrum/_categorical.py
:language: python
:start-after: "#: <penalty_matrix>"
:end-before: "#: </penalty_matrix>"
```

**Reading the parameters (verified by `tests/test_parameters_with_effect.py`).** `topo='ordinal'` penalises the differences of order `p_order` between consecutive levels, but next to the default ridge (`ap=-9`) that penalty is negligible: `p_order=1`, `p_order=2` and `nominal` give the same forecast to about $10^{-8}$. With an explicit penalty (`c(g, topo='ordinal', p_order=2, ap=-2)`) the order acts.

---

## Radial Basis Function (RBF)

**1. Factory Parsing**
```{literalinclude} ../../../../src/tam/model/spectrum/_factory.py
:language: python
:start-after: "#: <parse_rbf>"
:end-before: "#: </parse_rbf>"
```

**2. Feature Map**
Computes pairwise Euclidean distances to centroids natively via `torch.cdist` before applying the Gaussian or Matérn kernel {cite:p}`williams2006gaussian`.
```{literalinclude} ../../../../src/tam/model/spectrum/_rbf.py
:language: python
:start-after: "#: <feature_map>"
:end-before: "#: </feature_map>"
```

**3. Penalty Matrix**
Applies an isotropic identity penalty over the spatial prototypes. With `kernel='tps'` the effect is the thin-plate spline instead: `_init_tps` picks distinct centres from the training tensor (every distinct point when there are fewer than `n_centers`), `_prepare_basis` builds the constraint basis `Z` (QR of the monomials at the centres) and the bending energy `Z' E Z` (negative round-off eigenvalues set to zero), `build_feature_map` returns `[eta(|x - c|) Z, polynomials of degree 1 .. m-1]` (`n_centers - 1` columns: the constant is the model intercept), and the penalty is `blockdiag(lambda Z'EZ, lambda_null I)`. `ap_null=...` in the formula makes `lambda_null` a second penalty coordinate for `auto_fit` (otherwise a fixed ridge of 1e-9); `m` is the order (default 2, with `2m > d`); the default extrapolation is `linear`. The coordinates are min-max normalised feature by feature before the effect, so the isotropy holds in the normalised coordinates: give both coordinates a common unit (or the same range) when the aspect of the map matters.
```{literalinclude} ../../../../src/tam/model/spectrum/_rbf.py
:language: python
:start-after: "#: <penalty_matrix>"
:end-before: "#: </penalty_matrix>"
```

---

## Wavelets

**1. Factory Parsing**
```{literalinclude} ../../../../src/tam/model/spectrum/_factory.py
:language: python
:start-after: "#: <parse_wavelet>"
:end-before: "#: </parse_wavelet>"
```

**2. Feature Map**
`WaveletEffect` (`_wavelet.py`) leverages `.unsqueeze()` tensor broadcasting to compute the entire time-scale grid for the Ricker wavelet in a single pass {cite:p}`torrence1998practical`.
```{literalinclude} ../../../../src/tam/model/spectrum/_wavelet.py
:language: python
:start-after: "#: <feature_map>"
:end-before: "#: </feature_map>"
```

**3. Penalty Matrix**
Enforces the sparsity prior via a scale-dependent diagonal "whitening" penalty to isolate transient shocks {cite:p}`donoho1994ideal`. A non-cyclic wavelet term extrapolates as a constant by default (`extrapolate='constant'`, the value at the edge of the training range); a cyclic term keeps `'continue'`, and an explicit `extrapolate=` is always respected. When `cyclic=True` (with optional `period`/`bounds`), centers are placed uniformly on `[a, a + P)` and Ricker atoms are periodized over image shifts `m in [-M, M]` with inputs wrapped onto `[a, a + P)`.

`backbone=True` (non-cyclic only) appends one unpenalised linear column. Its training range and mean are stored when the grid is initialised, the input is clamped to that range, and the penalty entry of the column is zero.
```{literalinclude} ../../../../src/tam/model/spectrum/_wavelet.py
:language: python
:start-after: "#: <backbone>"
:end-before: "#: </backbone>"
```

```{literalinclude} ../../../../src/tam/model/spectrum/_wavelet.py
:language: python
:start-after: "#: <penalty_matrix>"
:end-before: "#: </penalty_matrix>"
```

---

## Neural

`orthogonalize=True` on `n()` or `t()` (flag read by the factory, stored on the effect as `orthogonalize`): after every effect is initialised, `initialize_effects` builds the training design block by block (`build_phi_from_effects(..., return_components=True)`), regresses each flagged block on the concatenation of the unflagged blocks (`torch.linalg.lstsq`, SVD driver, on at most 200 000 rows) and stores the matrix `B` as the private attribute `_projection`; `build_phi_from_effects` then returns `block - rest @ B` for these blocks. Because `B` is fixed, the chunked solvers, the prediction in batches or row by row, and the adaptive windows all see the same projection. The penalty of the block is unchanged.

**1. Factory Parsing**
```{literalinclude} ../../../../src/tam/model/spectrum/_factory.py
:language: python
:start-after: "#: <parse_neural>"
:end-before: "#: </parse_neural>"
```

**2. Feature Map**
Projects features through a frozen Neural Network.



```{literalinclude} ../../../../src/tam/model/spectrum/_neural.py
:language: python
:start-after: "#: <feature_map>"
:end-before: "#: </feature_map>"
```

**3. Penalty Matrix**
Applies an isotropic Ridge penalty ($L_2$) to the final linear readout coefficients.
```{literalinclude} ../../../../src/tam/model/spectrum/_neural.py
:language: python
:start-after: "#: <penalty_matrix>"
:end-before: "#: </penalty_matrix>"
```

---

## Tree / Random Forest

**1. Factory Parsing**
```{literalinclude} ../../../../src/tam/model/spectrum/_factory.py
:language: python
:start-after: "#: <parse_tree>"
:end-before: "#: </parse_tree>"
```

**2. Feature Map**
Converts Oblivious Trees into sparse Euclidean bit-strings, modeling Random Binning Features {cite:p}`wu2016revisiting`. Scales the output destructively in-place using `.mul_()` to safely bypass memory limits.



```{literalinclude} ../../../../src/tam/model/spectrum/_tree.py
:language: python
:start-after: "#: <feature_map>"
:end-before: "#: </feature_map>"
```

**3. Penalty Matrix**
Safely instantiates the Anisotropic Sparsity-Adaptive Ridge penalty over the terminal leaves strictly as a sparse COO tensor. It dynamically scales the $L_2$ shrinkage inversely to the empirical data density ($C_i$) captured during initialization, heavily penalizing starved edge leaves to guarantee global matrix rank. The counts are pooled over every group and sample (`one_hot_bins.reshape(-1, total_leaves).sum(0)`), one value per leaf.
```{literalinclude} ../../../../src/tam/model/spectrum/_tree.py
:language: python
:start-after: "#: <penalty_matrix>"
:end-before: "#: </penalty_matrix>"
```

---

## Tensor Product

**1. Factory Parsing**
Parses the `te()` token recursively to instantiate the nested sub-effects.
```{literalinclude} ../../../../src/tam/model/spectrum/_factory.py
:language: python
:start-after: "#: <parse_tensor>"
:end-before: "#: </parse_tensor>"
```

**2. Feature Map**
Generates the interaction surface using row-wise Kronecker products via `torch.einsum`.



```{literalinclude} ../../../../src/tam/model/spectrum/_tensor.py
:language: python
:start-after: "#: <feature_map>"
:end-before: "#: </feature_map>"
```

**3. Penalty Matrix**
Preserves marginal regularization independence via the Kronecker sum. With `mode='per_level'` (`te(s(x), c(group), mode='per_level')`: exactly one smooth margin with a single smoothing parameter and one nominal categorical margin) the penalty is `kron(P_smooth_at_1, diag(lambda_g)) + kron(I, ridge)`; the effect exposes `n_cat + 1` penalty coordinates (one per level, then the ridge of the factor), `coordinate_labels()` names them, and `auto_fit` tunes them one by one (a finer `number_of_steps` helps to separate levels). `l(z, raw=True)` makes the linear effect read the covariate unnormalised and unscaled: `fixed_ranges` gives such a feature the identity range (-1, 1), like the offset, and refuses a raw covariate that another term also reads.
```{literalinclude} ../../../../src/tam/model/spectrum/_tensor.py
:language: python
:start-after: "#: <penalty_matrix>"
:end-before: "#: </penalty_matrix>"
```

---

## Universal Physics (PIKL)

**1. Factory Parsing**
```{literalinclude} ../../../../src/tam/model/spectrum/_factory.py
:language: python
:start-after: "#: <parse_physics>"
:end-before: "#: </parse_physics>"
```

**2. Feature Map**
Delegates the feature extraction entirely to the underlying differentiable topology (Spline, Fourier, Neural).
```{literalinclude} ../../../../src/tam/model/spectrum/_physics.py
:language: python
:start-after: "#: <init_physics>"
:end-before: "#: </init_physics>"
```

**3. Penalty Matrix**
Enforces the explicit linear differential operator by constructing the analytic stiffness matrix $P$, circumventing the instability of PINNs via exact Physics-Informed Kernel Learning {cite:p}`doumeche2025physics`.
```{literalinclude} ../../../../src/tam/model/spectrum/_physics.py
:language: python
:start-after: "#: <penalty_matrix>"
:end-before: "#: </penalty_matrix>"
```

**Reading the parameters (verified by `tests/test_parameters_with_effect.py`).** The operator weights `D0` to `D3` build the stiffness matrix $P$ that the penalty multiplies. With the default penalty (`ap=-9`) the term is almost unpenalised and `D1`, `D2`, `D1`+`D2` and an added `D0` weight give the same forecast to about $10^{-6}$; with an explicit penalty (`phys(x, D2=1, ap=-2)`) each weight changes the fit, and `auto_fit` finds a penalty at which they matter.

## PID (Autoregressive Control)

### The PID effect code

**1. Factory Parsing**
Parses the `pid()` token to extract the target lag feature, the look-back window for the rolling integral, and the artificial stiffness multiplier for the derivative action.
```{literalinclude} ../../../../src/tam/model/spectrum/_factory.py
:language: python
:start-after: "#: <parse_pid>"
:end-before: "#: </parse_pid>"
```

**2. Feature Map**
Projects endogenous target lags into a discrete Proportional-Integral-Derivative control space. It executes strictly via in-place, vectorized tensor operations (using `torch.diff` for the derivative and a padded `cumsum` for the integral rolling mean) to prevent VRAM-heavy matrix cloning.
```{literalinclude} ../../../../src/tam/model/spectrum/_pid.py
:language: python
:start-after: "#: <feature_map>"
:end-before: "#: </feature_map>"
```

**3. Penalty Matrix**
Constructs a $3 \times 3$ diagonal stiffness matrix. Uniquely applies an artificial structural boost (`d_penalty_multiplier`) to the derivative term to rigorously enforce low-pass filtering and prevent the amplification of high-frequency stochastic noise {cite:p}`aastrom2021feedback`.
```{literalinclude} ../../../../src/tam/model/spectrum/_pid.py
:language: python
:start-after: "#: <penalty_matrix>"
:end-before: "#: </penalty_matrix>"
```

**Reading the parameters.** `d_pen` multiplies the ridge penalty of the derivative term only, relative to the penalty `ap` of the effect. With the default penalty (1e-9) that ridge is already negligible, so `d_pen` changes nothing; it acts with an explicit penalty (`ap=-2`), where a large `d_pen` penalises the derivative out. `auto_fit` tunes that penalty, and on a formula that already holds the lag's difference it often shrinks the whole effect, which leaves `d_pen` nothing to scale. The tests `test_d_pen_*` in `tests/spectrum/test_pid.py` pin this behaviour.

**Frame dependence.** The derivative and the rolling mean are computed along the rows of the frame given to `predict()`: the first row of each group of a frame gets a derivative of its own value and the first `w-1` rows get a rolling mean that is partly zero padding, values that training never saw (a frame shorter than `w` also shortens the window). The lag is an input the caller already holds, so put at least `w` rows of it in front of the new rows (the training rows, then the new rows) and slice the result; a short frame alone gives different PID features and a different forecast for the same day. `test_pid_features_depend_on_the_frame_for_the_first_window_rows_only` pins this. With a trending lag that leaves the trained range, the P and I terms extrapolate the raw lag, and `extrapolate='linear'` can be much worse than the default.

### Control Diagnostics (Bode Stability)

**Core Interface:** `bode.py`

Because the `pid()` effect introduces an endogenous closed-loop dynamical system, the framework provides a native Control Diagnostics suite. This module extracts the learned structural weights and maps them to the frequency domain via the Z-transform, explicitly generating Bode plots and proving Bounded-Input Bounded-Output (BIBO) stability. 

**1. Public API**
Exposes the `plot_bode` method, which dynamically routes requests for both static PID constraints and localized Gain-Scheduled (Tensor Product) controllers.
```{literalinclude} ../../../../src/tam/model/bode.py
:language: python
:start-after: "#: <plot_bode_api>"
:end-before: "#: </plot_bode_api>"
```

**2. Physical Unscaling**
Reverses the Primal feature map normalization (the "Normalization Illusion") to extract the exact physical control weights ($K_p, K_i, K_d$). It rigorously slices the multi-dimensional tensor product space if conditioned on exogenous variables (like temperature).
```{literalinclude} ../../../../src/tam/model/bode.py
:language: python
:start-after: "#: <helpers_extraction>"
:end-before: "#: </helpers_extraction>"
```

**3. Digital Filter Construction & Rendering**
Builds the discrete transfer function polynomial, dynamically distributing the integral term over the rolling window. It renders the Bode phase and gain margins and automatically verifies that all complex poles remain strictly inside the unit circle.
```{literalinclude} ../../../../src/tam/model/bode.py
:language: python
:start-after: "#: <render_bode>"
:end-before: "#: </render_bode>"
```


## Linear Tree (Varying-Coefficient Trees)

**Related Theory:** [See the Mathematical Definition](../../math/spectrum/LINEAR_TREE.md)

**1. Factory Parsing**
The parser explicitly extracts the local slope feature and enforces `n_trees=1` to mathematically prevent overlapping collinearity during the Primal resolution. It then directly instantiates the native composite effect.
```{literalinclude} ../../../../src/tam/model/spectrum/_factory.py
:language: python
:start-after: "#: <parse_linear_tree>"
:end-before: "#: </parse_linear_tree>"
```

**2. Feature Map**
Natively encapsulates the base `TreeEffect` (local intercept) and computes the Kronecker product of the slope tree with the `LinearEffect` to generate the localized gradients.

```{literalinclude} ../../../../src/tam/model/spectrum/_linear_tree.py
:language: python
:start-after: "#: <feature_map>"
:end-before: "#: </feature_map>"

```

**3. Penalty Matrix**
Constructs the block-diagonal encapsulation of the anisotropic sparsity-adaptive tree penalty (local intercepts) and the Kronecker tensor penalty (local slopes), safely coalescing them into a single sparse COO tensor. Both blocks share the term's single weight: the `lambda_p` property forwards every assignment (for instance each GCV candidate) to the intercept tree and to the slope surface.

```{literalinclude} ../../../../src/tam/model/spectrum/_linear_tree.py
:language: python
:start-after: "#: <penalty_matrix>"
:end-before: "#: </penalty_matrix>"

```

---

## Vectorised Forward Maps

The feature maps of the temporal and learned effects are written as batched tensor operations over `(B, T, ...)`, with no Python loop over time steps, channels or heads. The columns they return are the ones of the earlier implementations (the tests compare them), and the penalties are unchanged; only the way the columns are computed differs.

* **HiPPO** (`hippo`): the impulse response of the discretised state-space system is built by doubling (`O(log T)` matrix products) and applied as a causal FFT convolution; the spectrum and the matrix powers are cached per length and device.
* **Signature** (`sig`): the truncated exponential and the Chen product are written for levels up to 4 without `einsum`, and the sliding-window signature uses block prefix and suffix products, so a window costs a constant number of products.
* **Scattering** (`wst`): the wavelet filters are packed once and applied as one batched convolution.
* **Attention** (`attn`) and **temporal operator** (`temporal_operator`): all heads share one projection product, and the causal running sums and the normaliser are carried by one recurrence.
* **Bispectrum** (`bispec`), **patch basis** (`patch_basis`), **foundation** (`foundation`), **Koopman** (`koopman`), **T-JEPA** (`tjepa`), **KAN** (`kan`) and the inertia family (`inertia`): the per-triad, per-channel, per-patch and per-alpha loops are batched, Koopman subsamples the snapshots that fit the dictionary above 20 000 rows, and T-JEPA takes the thin QR before the singular value decomposition.
* **Tree** (`tree`) and **categorical** (`cat`): the design is written into a preallocated buffer by indexing instead of materialising a one-hot matrix.

```{literalinclude} ../../../../src/tam/model/spectrum/_hippo.py
:language: python
:pyobject: HiPPOEffect._impulse_fft_and_powers
:caption: src/tam/model/spectrum/_hippo.py (impulse response by doubling)
```
