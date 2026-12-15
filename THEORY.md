# 📚 Theory Introduction of TAM and Cheatsheet

[⬅️ `README`](README.md) | [🧪 `EXAMPLES`](EXAMPLES.md) | [👥 `AUTHORS`](AUTHORS.md) | [📝 `ACKNOWLEDGEMENTS`](ACKNOWLEDGEMENTS.md)

This document serves as the central mathematical reference and directory for the Time series Additive Model (TAM) framework.

---

## System Architecture: Core Engine & Research Lab

For standard mean, quantile, and distributional forecasting, start with the high-level [**`TAMv1` API**](TAM.md). Below that facade, TAM's low-level engine is organized into four tiers: Data Ingestion & Preprocessing, the `StaticTAM` Primal Core, Meta-Learner Orchestrators, and Output/Evaluation Management.

<div align="center">
  <img src="docs/source/_static/architecture_diagram.png" width="960" alt="Low-Level TAM Engine Architecture Diagram">
</div>

* **Stable Core (`tam.estimators` & `tam.model`):** `TAMv1`, `StaticTAM` (primal P-WLS/IRLS with REML/GCV, group-chunking, and matrix-free Sparse CG), `AdaptiveTAM`, `OperaTAM`, `BenchmarkTracker`, and the `statistics` ecosystem (GLMs, Location-Scale, EM Mixtures, Gaussian Copulas, Conformal/ACI, and EVT).
* **Experimental Research Lab (`BETA` / `EXP`):** `UniversalPhysicsEffect` (`phys()`, BETA), `KalmanTAM` (BETA), `HierarchicalTAM` (BETA), `AutoTAM` (EXP), `NeuralTAM` (EXP), `DiagnosticsTAM` (EXP), `SafetyTAM` (EXP), and the research spectrum bases marked `(BETA)` below.

**Status flags.** **(BETA)**: active research module, mostly functional but not fully validated. **(EXP)**: experimental or incomplete, may not work reliably.

---

## The Core Primal Equation

At the heart of TAM's exact resolution is a global convex optimization problem. Rather than relying on black-box gradient descent or scaling-limited dual kernel matrices, the framework projects all functional bases explicitly into a finite Reproducing Kernel Hilbert Space (RKHS). 

The entire framework scales around this single, exact analytical resolution:

$$\hat{\theta} = \left( \Phi^\top \Lambda^\top \Lambda \Phi + T \cdot P \right)^{-1} \Phi^\top \Lambda^\top \Lambda Y$$


* **$\Phi$:** The finite-dimensional Design Matrix (Feature Map).
* **$\Lambda$:** The observation weighting/masking diagonal matrix.
* **$P$:** The structural penalty matrix (controlling the bias-variance tradeoff).
* **$Y$:** The target vector.
* **$T$ (Time Steps):** The temporal sequence length per group. In the codebase, this corresponds to `num_samples`.

*(Note: This exact resolution is computed independently for each group $g \in G$ to preserve local time-series dynamics).*

> **Beyond the Gaussian mean (v1.3.0).** For non-Gaussian targets, GLMs (Poisson, Gamma, Binomial), robust M-estimators (Huber, Student-t) and asymmetric expectiles, this *exact same* resolution is the inner atom of an **Iteratively Reweighted Least Squares (IRLS)** loop. At each iteration the diagonal $\Lambda$ and the response $Y$ are replaced by the statistically-derived **working weights** $W$ and **working response** $z$; the linear algebra never changes, only the schedule that feeds it. The default `loss="l2"` calls the atom once and is bit-identical to the equation above. See [The Statistics Dictionary](math/core/07_the_statistics_api.md).

---

## The Core and Meta Models

### The Core Model
You build the baseline model by mapping features into different mathematical bases (e.g., splines `s()`, Fourier `f()`, linear `l()`, physics `phys()`) using an R-style formula. See the spectrum effect cheatsheet below.

```python
import tam as ta

# Define baseline components (Continuous and Categorical with specific topologies)
base_cats = "+ c(x3, n_cat=7, topo='nominal') + c(x4, n_cat=12, topo='fourier') + c(x7, n_cat=2, topo='ordinal') + c(x10, n_cat=31, topo='nominal')"
base_lin = "l(x1) + l(x2) + l(x5) + l(x6) + l(x8)"

# Example 1: Physics-Informed Model (Explicit PDE injection)
f_physics = f"y ~ phys(x5, basis='spline', k=20, D1=0.5, D2=1.0) + s(x1, k=10) + s(x6, k=10) + s(Lag_y, k=15) {base_cats}"
model_phys = ta.StaticTAM(formula=f_physics, date_col="date").fit(train_df)

# Example 2: Spatial Tensor Interaction & Wavelets
f_tensor = f"y ~ te(s(x1, k=15), f(x8, m=10), ap=-30) + te(s(x2, k=10), s(x6, k=10)) + w(Lag_y, n_scales=4, n_locations=10) {base_cats}"
model_tensor = ta.StaticTAM(formula=f_tensor, date_col="date").fit(train_df)

# Predictions are generated instantly
predictions = model_phys.predict(test_df)
```

> **Opt-in Large-Scale Solvers & Trace Estimators (v1.6.0-dev):** `solve_sparse_cg(..., preconditioner='diag'|'block')`, `solve_block_qr`, `compute_gcv_score(..., trace_method='hutchinson')`, `compute_gcv_score_and_grad`, `solve_sqrt_group_lasso`, and `compute_scale_stability_penalty`. Defaults remain exact.

### The Meta-Models Cheatsheet
Real-world data is chaotic. Rather than polluting the exactness of the core engine, TAM uses specialized "Meta-Learners" that wrap around the base model to handle specific industrial constraints.

> 💡 **Universal Operational API:** All TAM Meta-Learners (`AdaptiveTAM`, `KalmanTAM`, `OperaTAM`) support a unified `scikit-learn` style workflow for production pipelines:
> 1. **Historical Simulation:** Call `model.fit(train_df)` to run the dynamic online simulation and learn the optimal drift/aggregation weights.
> 2. **Frozen Inference:** Call `model.predict(test_df)` to apply the *last known state* as a stable, static rule on new out-of-sample data, strictly preventing target leakage.
> 
> *(Note: You can still call `predict_online(df)` if you wish to run a continuous dynamic simulation over an entire backtest dataset).*

* **Sudden Concept Drift (Sliding Window)** $\rightarrow$ **`AdaptiveTAM`**
    * *Use case:* A sudden crisis changes how your features behave. If the target of your base model is `y`, you can target `Residualy` for pure error correction, or `y` for dynamic ensemble recalibration. You can also use a base-model component `effect_<name>`, with the names `decompose_prediction` gives (`effect_temperature` for a feature used once, `effect_s_temperature` / `effect_l_temperature` when two effects share it, `effect_te_x_x_y` for a tensor product); `add_base_effects=True` adds them all.
    * **Option 1: Residual Tracking**
        * *Code:*
            ```python
            ta.AdaptiveTAM(base_model=m, adaptive_formula="Residualy ~ l(Lag_Residual)", update_interval_periods=1, training_window_periods=28, steps_per_period=1, horizon_steps=1)
            ```
        * *Mathematics:* $\hat{y}_t - \hat{y}_{\text{base}, t} =  \beta_0(t) + \beta_1(t) \cdot \text{Lag\_Residual}_t$
    * **Option 2: Dynamic Recalibration (Targeting `y`)**
        * *Code:*
            ```python
            ta.AdaptiveTAM(base_model=m, adaptive_formula="y ~ l(Lag_Residual)", update_interval_periods=1, training_window_periods=28, steps_per_period=1, horizon_steps=1, add_base_effects=True)
            ```
        * *Mathematics:* $\hat{y}_t =  \beta_0(t) + \beta_1(t) \cdot \text{Lag\_Residual}_t + \sum_{k} \beta_k(t) \cdot \text{Base\_Effect}_{k, t}$

* **Continuous Parameter Drift (State-Space)** $\rightarrow$ **`KalmanTAM`** (BETA)
    * *Use case:* You need to continuously track evolving coefficients step-by-step using an Extended Kalman Filter. The formula target MUST match the target of your base model if you use `add_base_effects=True` to automatically track the drift of the original physics. 
    * *Code:*
        ```python
        ta.KalmanTAM(base_model=m, kalman_formula="y ~ l(Lag_Residual)", date_col="date", horizon_steps=1, process_noise_var=0.5, observation_noise_var=1.0, use_decomposition=True)
        ```
    * *Mathematics:* $\hat{y}_t =  \beta_0(t) + \beta_1(t) \cdot \text{Lag\_Residual}_t + \sum_{k} \beta_k(t) \cdot \text{Base\_Effect}_{k, t}$
    * *Causal scaling:* scaling comes from a reference period (`calibration_data`, e.g. your training set, or the first `calibration_steps` rows), never from the whole online period; the state is updated at every step, and `fit(history).predict(tomorrow)` equals the online simulation. Details: [theory](math/meta/02_kalman_filter.md), [code](architecture/meta/02_kalman_torchscript.md).

* **Standalone Mode (Without StaticTAM)**
    * *Use case:* You want to use the Kalman or Adaptive engines to track the residuals of an external model. You must compute the residual manually and add the tracker's output back to your base forecast.
    * *AdaptiveTAM:* `ta.AdaptiveTAM(base_model=None, adaptive_formula="Residual ~ l(Lag_Residual)", group_col="group", date_col="date", ...)`
    * *KalmanTAM:* `ta.KalmanTAM(base_model=None, kalman_formula="Residual ~ l(Lag_Residual)", group_col="group", date_col="date", ...)`

* 🚧 **Hierarchical Coherence** $\rightarrow$ **`HierarchicalTAM`** (BETA)
    * *Use case:* Ensuring aggregate forecasts exactly equal the sum of sub-forecasts via joint optimization.
    * *Code:* `ta.HierarchicalTAM(structure={"y": ['yA','yB']}, formulas=node_formulas, node_col="Node", date_col="date")`

* **Model Ensembling (Aggregation)** $\rightarrow$ **`OperaTAM`**
    * *Use case:* You have multiple competing models and want to dynamically aggregate them based on real-time regret.
    * *Code (Formula):* `ta.OperaTAM(formula="y ~ l(E_PhysicsTAM) + l(E_HierarchicalTAM)", algorithm='MLpol', date_col='date', loss_type='square', horizon_steps=1)`
    * *Code (Columns):* `ta.OperaTAM(target_col="y", expert_cols=["E_PhysicsTAM", "E_HierarchicalTAM"], algorithm='MLpol', date_col='date', loss_type='square', horizon_steps=1)`

* 🚧 **Extreme Non-Linearities** $\rightarrow$ **`NeuralTAM`** (EXP)
    * *Use case:* You want to embed a Deep Neural Network to capture complex residuals that standard physics missed. Calling `.fit()` automatically trains the parametric base model first, and then iteratively trains the neural effects.
    * *Code:* `ta.NeuralTAM(formula="y ~ n(x1, n_neurons=100, act='relu', n_hidden_layers=3) + s(x2)", date_col="date", epochs=1500, lr=0.001, batch_size=128)`

* 🚧 **Automated Discovery (AutoML)** $\rightarrow$ **`AutoTAM`** (EXP)
    * *Use case:* You want an Evolutionary Engine to automatically discover the best formula topologies and hyperparameters for you.
    * *Code:* `AutoTAM(formula="y ~ AutoPipe(x1, x2, Lag_y)", n_experts=10, pop_size=50, use_opera=True)`

* **Hierarchical Multi-Basis Ensembling (`HierarchicalOperaTAM` & BOA)**
    * *Use case:* Two-level online aggregation (intra-family `MLpol` + cross-family `BOA` Bernstein Online Aggregation) across separated basis families.
    * *Code:* `ta.HierarchicalOperaTAM(families={'splines': [...], 'neural': [...]}, target_col='y', date_col='date')`

### The Statistical & Risk Ecosystem (v1.3.0)

The `statistics` layer reuses the single P-WLS atom for every non-Gaussian target, the structural "what" (the Spectrum) stays fixed while the statistical "how" (the schedule) changes. See [The Statistics Dictionary](math/core/07_the_statistics_api.md).

* **Reweighting / GLMs & Robust** $\rightarrow$ a scalar `loss`
    * *Use case:* A non-Gaussian mean (Poisson/Gamma/Binomial counts and rates) or a robust/asymmetric fit.
    * *Code:* `ta.StaticTAM("y ~ s(x)", loss="poisson")`, or `loss="huber"` / `loss="expectile", loss_kwargs={"tau": 0.9}`.
* **Distributional (Location-Scale)** $\rightarrow$ a `{param: formula}` dict
    * *Use case:* A sharp, heteroscedastic conditional distribution with non-crossing quantiles.
    * *Code:* `ta.StaticTAM({"mu": "y~x", "sigma": "~x"}, dist_kwargs={"tail_family": "student_t"})`
* **EM Mixtures** $\rightarrow$ `mixture_components`
    * *Use case:* Multi-modal / regime-mixture responses.
    * *Code:* `ta.StaticTAM("y~x", mixture_components=2)`
* **Gaussian Copula** $\rightarrow$ **`GaussianCopulaTAM`**
    * *Use case:* Bind several distributional margins and score joint (multivariate) anomalies.
    * *Code:* `ta.GaussianCopulaTAM({"m1": model1, "m2": model2})`
* **Conformal Risk (CQR + Mondrian + ACI)** $\rightarrow$ **`ConformalDistributionalTAM`**
    * *Use case:* Distribution-free, finite-sample coverage around a distributional model, adapting online under drift.
    * *Code:* `ta.ConformalDistributionalTAM(model, alpha=0.1)`
* **EVT & Epistemic** $\rightarrow$ **`fit_gpd_tail`** / **`posterior_prediction`**
    * *Use case:* Asymptotically-justified extreme-tail scores, and parameter (epistemic) uncertainty bands.
    * *Code:* `ta.fit_gpd_tail(model, data)` · `ta.model.posterior_prediction(model, train, new)`

* **Conformal Risk Control (`SafetyTAM` / `StaticTAM`)** $\rightarrow$ **`calibrate_crc()` / `predict_crc_intervals()`**
    * *Use case:* Distribution-free finite-sample risk control on asymmetric losses and Sinkhorn OT temporal coherence (`coherence_loss='sinkhorn'`) in `HierarchicalTAM`.
    * *Code:* `model.calibrate_crc(cal_df, alpha=0.1, w_under=2.0, w_over=1.0)`

## The "Spectrum" of Effects Cheatsheet

Different physical phenomena require different mathematical topologies. TAM flattens these diverse fields into a unified "Spectrum". Below is a quick reference for the PyTorch API syntax, the hyperparameters, the mapping function ($\Phi$), and the applied structural penalty ($P$) for each base effect.

> 💡 **Mathematical Note:** The individual mapping functions ($\Phi$) and penalty matrices ($P_l$) defined below are the exact building blocks of the framework. When you sum effects in your formula, TAM concatenates these individual $\Phi$ matrices and block-diagonally stacks the $P_l$ matrices to form the global penalty $P$. Note that each individual penalty $P_l$ intrinsically encapsulates its specific regularization multiplier $\lambda$. These are plugged directly into the **Core Primal Equation** at the top of this page to solve for the global optimal weights.

> 💡 **Universal Extrapolation (`extrapolate`):** All effects natively support Out-Of-Distribution bounds via the `extrapolate` parameter. You can securely bound outputs outside the `[-1, 1]^F` hypercube using `'continue'` (raw evaluation), `'constant'` (plateau), `'linear'` (1st-order Taylor extension), or `'saturation'` (asymptotic curve).

### [Linear (`l`)](math/spectrum/LINEAR.md)

  * **Syntax:** `l(x, scaled=3.14, ap=-30)` (extrapolation: `'continue'` by default)
  * **Hyperparameters:** `scaled`: Optional scaling factor applied to the input (defaults to $\pi$ as a weakl legacy). `ap`: The penalty power defining the regularization strength.
  * **Mapping function:** $\phi_{lin}(x) = s \cdot x$
  * **Penalty Matrix:** $P_{lin} = \lambda I$ with $\lambda = 10^{ap}$

### [Fourier (`f`)](math/spectrum/FOURIER.md)

  * **Syntax:** `f(x, m=10, s=2, cyclic=False)`, `f(hour, m=4, cyclic=True, period='auto')` (extrapolation: `'constant'` by default, `'continue'` when cyclic)
  * **Hyperparameters:** `m`: Number of harmonic frequencies. `s`: Smoothness parameter that dictates the algebraic decay rate. `cyclic`: Strict periodic boundary (`True`) or relaxed boundary (`False`).
  * **Mapping function:** $\phi_{fourier}(x) = \left[ \cos(k \pi x), \sin(k \pi x) \right]_{k=1}^m \text{ if cyclic } \left[ \cos\left(\frac{k \pi x}{2}\right), \sin\left(\frac{k \pi x}{2}\right) \right]_{k=1}^m$
  * **Penalty Matrix:** $P_{fourier} = \lambda \cdot \text{diag}\left( [1 + k^{2s}]_{k=1}^m \oplus [1 + k^{2s}]_{k=1}^m \right)$

### [Spline (`s`)](math/spectrum/SPLINES.md)

  * **Syntax:** `s(x, k=10, deg=3, p=2)`, `s(x, k=10, placement='quantile', knot_penalty='greville')` (extrapolation: `'linear'` by default, `'constant'` by default with a log link, `'continue'` when cyclic)
  * **Hyperparameters:** `k`: Number of fixed knots. `deg`: Degree of the B-spline polynomial. `p`: Order of the discrete difference operator used for penalization. `placement` (or `knots`): `'uniform'` (default) or `'quantile'` internal knots. `knot_penalty`: `'greville'` (default) or `'index'`, used with quantile knots.
  * **Mapping function:** $\phi_{spline}(x) = [B_{1,m}(x), \dots, B_{K,m}(x)]^T$, the B-splines of the Cox-de Boor recursion (de Boor, 1978), penalised by differences of adjacent coefficients (the P-splines of Eilers and Marx, 1996).
  * **Penalty Matrix:** $P_{spline} = \lambda (\Delta_d^T \Delta_d)$
  * **Quantile knots:** the internal knots sit at quantiles of the training values and the penalty takes divided differences at the Greville abscissae: [Splines](math/spectrum/SPLINES.md).

### [Chebyshev (`p`)](math/spectrum/CHEBYSHEV.md)

  * **Syntax:** `p(x, deg=5, s=2)`, `p(x, k=8)`, `p(x, cyclic=True)` (extrapolation: `'saturation'` by default, `'continue'` when cyclic)
  * **Hyperparameters:** `deg`: Maximum evaluated polynomial degree (`k` sets it when `deg` is omitted). `s`: Smoothness parameter acting as a low-pass filter. `cyclic`: periodic seam.
  * **Mapping function:** $\phi_{chebyshev}(x) = \left[ T_n(x) \right]_{n=1}^D$
  * **Penalty Matrix:** $P_{chebyshev} = \lambda \cdot \text{diag}\left( 1 + n^{2s} \right)_{n=1}^D$

### [Categorical (`c`)](math/spectrum/CATEGORICAL.md)

  * **Syntax:** `c(x)`, `c(x, topo='ordinal', p_order=1)`, `c(x, topo='fourier', s=2)`, `c(x, topo='graph', coords='lon:lat', k_neighbors=6)` (the number of levels is read from the data unless `n_cat` is given)
  * **Hyperparameters:** `topo`: Topological mapping (`nominal`, the default, `ordinal`, `fourier`, or `graph`). `p_order`: The penalty order applied (default 1). `s`: Sobolev order of the `fourier` topology (default 2). `unseen`: value of an unseen level (`'edge'` by default).
  * **Mapping function:** **Nominal/Ordinal:** $\phi_{cat}(x) = \left[ I(x=c_1), \dots, I(x=c_K) \right]^\top$ | **Fourier:** $\phi_{cat}(x) = \left[ \cos\left(\frac{k \pi x}{2}\right), \sin\left(\frac{k \pi x}{2}\right) \right]_{k=1}^m$
  * **Penalty Matrix:** **Nominal:** $P_{cat} = \lambda I$ | **Ordinal:** $P_{cat} = \lambda D^\top D$ | **Fourier:** $P_{cat} = \lambda \cdot \text{diag}\left( 1 + k^{2s} \right)$ | **Graph:** $P_{cat} = \lambda (D - A)$, the Laplacian of the nearest-neighbour graph of the levels

### [Interaction (`te`)](math/spectrum/CROSS_TENSOR.md)

  * **Syntax:** `te(s(x, k=10), f(t, m=5), ap=-30)`
  * **Mapping function:** $\phi_{cross}(x_1, \dots, x_{K_{te}}) = \phi_1(x_1) \otimes \dots \otimes \phi_{K_{te}}(x_{K_{te}})$ 
  * 2D Mapping function: $\phi_{cross}(x_1, x_2) = \left[ h_{1,i}(x_1) h_{2,j}(x_2) \right]_{i=1, \dots, D_1}^{j=1, \dots, D_2}$
  * **Penalty Matrix:** $P_{cross} = \lambda \sum_{i=1}^{K_{te}} \left( I_1 \otimes \dots \otimes P_i \otimes \dots \otimes I_{K_{te}} \right)$
  * 2D Penalty Matrix: $P_{cross} = \lambda (P_1 \otimes I_2 + I_1 \otimes P_2)$

### [RBF (`rbf`)](math/spectrum/RBF.md)

  * **Syntax:** `rbf(x, n_centers=50, gamma=None, nu=None, seed=42)`
  * **Hyperparameters:** `n_centers`: Fixed set of strategically chosen prototypes or centroids, sampled from the training points with `seed` (default 42). `gamma`: Bandwidth parameter (inverse squared length-scale), set by the median heuristic when omitted. `nu`: Smoothness parameter for the Matérn kernel that strictly controls fractional differentiability.
  * **Mapping function:** $\phi_{rbf}(x) = \left[ K(x, c_1), \dots, K(x, c_M) \right]^\top$
  * **Penalty Matrix:** $P_{rbf} = \lambda I$

### [Neural (`n`)](math/spectrum/NEURAL.md)

  * **Syntax:** `n(x, n_neurons=500, act='relu', n_hidden_layers=1)`
  * **Hyperparameters:** `n_neurons`: Width of the neural layer. `act`: Non-linear activation function (`relu`, `cos`, `tanh`). `n_hidden_layers`: Number of stochastic hidden layers.
  * **Mapping function:** $\phi_{neural}(x) = \frac{1}{\sqrt{N_L}} z^{(L)}$ *(where $z^{(L)}$ represents the stochastic output of the final frozen hidden layer)*
  * **Penalty Matrix:** $P_{neural} = \lambda I$

### [Tree (`t`)](math/spectrum/TREE.md)

* **Syntax:** `t(x, n_trees=50, max_depth=5, max_leaves=None, seed=42, sp_alpha=0.0, split_strategy='uniform')`
* **Hyperparameters:**
  * `n_trees` ($B$): Number of independent trees in the ensemble.
  * `max_depth` ($d$): Triggers the Oblivious Binary architecture (creates $M=2^d$ symmetric leaves per tree). Ideal for multi-dimensional spatial interactions.
  * `max_leaves` ($M$): Overrides max_depth to trigger the Flat N-ary Histogram architecture (creates $M$ leaves per tree). Ideal for 1D Piecewise Linear Regressions.
  * `sp_alpha` ($\alpha_{sp}$): Controls the Anisotropic Sparsity-Adaptive Penalty. Scales the penalty inversely to the empirical data density of each leaf.
  * `split_strategy`: Defines the threshold sampling distribution (`uniform` for shift-invariant Cartesian grids, `quantile` for density-adaptive copulas).
* **Mapping function:** $\phi_{tree}(x) = \frac{1}{\sqrt{B}} \left[ I(x \in R_{1,1}), \dots, I(x \in R_{B,M}) \right]^\top$
* **Penalty Matrix:** $P_{tree} = \text{diag}\left( \lambda_p \cdot \left( \frac{C_i + \epsilon}{\bar{C}} \right)^{-\alpha_{sp}} \right)$ *(Anisotropic Ridge actively tracking empirical leaf density $C_i$)*

### [Wavelet (`w`)](math/spectrum/WAVELETS.md)

  * **Syntax:** `w(x, n_scales=5, n_locations=20)`, `w(x, placement='quantile')` (extrapolation: `'constant'` by default, `'continue'` when cyclic).
  * **Hyperparameters:** `n_scales`: Number of logarithmically spaced dilations. `n_locations`: Number of centers. `placement` (or `locations`): `'uniform'` (default) or `'quantile'`; not available for a cyclic wavelet. `backbone`: one unpenalised linear column, off by default and not available for a cyclic wavelet.
  * **Atoms:** $\psi$ is the Ricker ("Mexican hat") wavelet (Ricker, 1951).
  * **Quantile centers:** the centers follow the quantiles of the training values and each width follows the local spacing: [Wavelets](math/spectrum/WAVELETS.md).
  * **Mapping function:** $\phi_{wavelet}(x) = \left[ \frac{1}{\sqrt{a_i}} \psi\left(\frac{x - b_j}{a_i}\right) \right]_{i=1, \dots, n_{scales}}^{j=1, \dots, n_{locations}}$
  * **Penalty Matrix:** $P_{wavelet} = \lambda \cdot \text{diag}\left( \frac{1}{a_i^2} \right)$

### [Physics (`phys`)](math/spectrum/PHYSICS_PIKL.md) (BETA)

  * **Syntax:** `phys(x, basis='spline', k=20, D1=0.5, D2=1.0)`
  * **Hyperparameters:** `basis`: The underlying feature map utilized (`spline`, `fourier`, or `neural`). `D0/D1/D2`: Explicit weights for the differential equation operator.
  * **Mapping function:** $\Phi_{phys}(x) = \Phi_{base}(x)$
  * **Penalty Matrix:** $P_{phys} = \lambda L_{op}^\top L_{op}$

### [PID (`pid`)](math/spectrum/PID.md)

  * **Syntax:** `pid(x, w=7, d_pen=10.0)`
  * **Hyperparameters:** `w`: Predefined window for the sliding rolling mean. `d_pen`: Artificial stiffness multiplier applied strictly to the derivative term.
  * **Mapping function:** $\phi_{pid}(y_{t-1}) = \left[ y_{t-1}, \quad \frac{1}{w} \sum_{k=1}^w y_{t-k}, \quad y_{t-1} - y_{t-2} \right]^T$
  * **Penalty Matrix:** $P_{pid} = \lambda \cdot \text{diag}(1, 1, d_{mult})$

### [Linear Tree (`lt`)](math/spectrum/LINEAR_TREE.md)

  * **Syntax:** `lt(x1, slope='x2', max_depth=4, sp_alpha=0.0, split_strategy='uniform')`
  * **Hyperparameters:** Inherits standard Tree partitioning parameters (`max_depth`, `max_leaves`, `sp_alpha`, `split_strategy`). `slope`: explicitly defines the linear interaction variable (defaults to the partition variable if omitted).
  * **Mapping function:** $\phi_{lt}(x_{part}, x_{slope}) = \left[ \phi_{tree_{base}}(x_{part}), \quad \phi_{tree_{slope}}(x_{part}) \otimes \phi_{lin}(x_{slope}) \right]^\top$
  * **Penalty Matrix:** Block diagonal encapsulation: $P_{lt} = \text{diag}(P_{tree}, P_{cross})$
  * 📖 *Note: This effect natively encapsulates the piecewise logic to fully support multi-dimensional spatial interactions without requiring formula macro expansions.*
---

### [Causal Path Signature (`sig`)](math/spectrum/SIGNATURE.md) (BETA)

  * **Syntax:** `sig(x1, others=x2, depth=3, window=16, log_sig=False)`
  * **Mapping & Penalty:** Causal sliding-window iterated Chen path signatures (or Lyndon log-signatures) with factorial degree-scaled Ridge penalty; [Architecture](architecture/spectrum/SIGNATURE.md).

---

### [Single-Index Distributed Lag (`si`)](math/spectrum/SINGLE_INDEX.md) (BETA)

  * **Syntax:** `si(x, lag_window=24, k=8)`
  * **Mapping & Penalty:** Causal lag-trajectory projection onto unit index direction composed with penalized outer B-spline; [Architecture](architecture/spectrum/SINGLE_INDEX.md).

---

### [Kolmogorov-Arnold Edge Splines (`kan`)](math/spectrum/KAN.md) (BETA)

  * **Syntax:** `kan(x1, others=x2, k=5, n_hidden=8)`
  * **Mapping & Penalty:** Per-feature standardized inner SiLU+B-spline edges, pre-tanh scale stability, and edge-roughness weighted outer B-spline penalty; [Architecture](architecture/spectrum/KAN.md).

---

### [Thermal Inertia (`inertia` / `thermal`)](math/spectrum/THERMAL_INERTIA.md) (BETA)

  * **Syntax:** `inertia(temperature, type='thermal', alphas='0.05|0.01', k=4)`
  * **Mapping & Penalty:** Causal RC low-pass filtered covariates with cached domain normalization, linear boundary extrapolation, and state continuation; [Architecture](architecture/spectrum/THERMAL_INERTIA.md).

---

### [Smooth Degree Days (`dd` / `hdd_cdd`)](math/spectrum/DEGREE_DAY.md) (BETA)

  * **Syntax:** `dd(temperature, t_heat=15.0, t_cool=22.0, sharpness=5.0, quad=False)`
  * **Mapping & Penalty:** Smooth $C^\infty$ softplus heating/cooling degree-day ramps with optional quadratic cold saturation; [Architecture](architecture/spectrum/DEGREE_DAY.md).

---

### [Warped Calendar (`wcal`)](math/spectrum/WARPED_CALENDAR.md) (BETA)

  * **Syntax:** `wcal(time, regime, k=4, period=365.25)`
  * **Mapping & Penalty:** Full-rank $6K$ diffeomorphic calendar phase-modulation harmonics; [Architecture](architecture/spectrum/WARPED_CALENDAR.md).

---

### [Macro Trend (`hp_trend`)](math/spectrum/MACRO_TREND.md) (BETA)

  * **Syntax:** `hp_trend(time, k=20)`
  * **Mapping & Penalty:** Natural cubic B-spline trend with the Hodrick-Prescott second-difference penalty and linear extrapolation; [Architecture](architecture/spectrum/MACRO_TREND.md).

---

### [Form B Temporal Operators (`op_attn` / `op_hippo` / `op_ssa`)](math/spectrum/TEMPORAL_OPERATOR.md) (BETA)

  * **Syntax:** `op_attn(x, inner='spline', k_base=8, decay=0.9)`
  * **Mapping & Penalty:** Causal temporal mixing operators applied over an evaluated inner basis matrix with exact state continuation; [Architecture](architecture/spectrum/TEMPORAL_OPERATOR.md).

---

### [Causal RevIN Patch Basis (`patch_basis`)](math/spectrum/PATCH_BASIS.md) (BETA)

  * **Syntax:** `patch_basis(x, others=x2, patch_len=16, n_tokens=16)`
  * **Mapping & Penalty:** Causal rolling RevIN patch projection with optional Level-2 antisymmetric Lévy Area hysteresis; [Architecture](architecture/spectrum/PATCH_BASIS.md).

---

### [Universal Foundation Basis (`foundation`)](math/spectrum/FOUNDATION.md) (BETA)

  * **Syntax:** `foundation(x, others=x2, patch_len=16, n_tokens=16, n_bins=16, n_pfn=16)`
  * **Mapping & Penalty:** Closed-form penalized universal basis combining Causal RevIN Patches, Quantile Histogram embeddings, Multi-Rate Filterbanks, and PFN Ridge features; [Architecture](architecture/spectrum/FOUNDATION.md).

---

### [Koopman EDMD (`koopman`)](math/spectrum/KOOPMAN_DMD.md) (BETA)

  * **Syntax:** `koopman(x, k=12, n_lift=64, delay_embed=1)`
  * **Mapping & Penalty:** Extended Dynamic Mode Decomposition eigenfunctions with residual stability penalty; [Architecture](architecture/spectrum/KOOPMAN_DMD.md).

---

### [Bochner QMC RFF (`pspec`)](math/spectrum/PRIOR_SPECTRAL.md) (BETA)

  * **Syntax:** `pspec(x, n_features=32, lengthscale=1.0, nu=1.5)`
  * **Mapping & Penalty:** Quasi-Monte Carlo Random Fourier Features sampling Matérn spectral densities; [Architecture](architecture/spectrum/PRIOR_SPECTRAL.md).

---

### [HiPPO State-Space Memory (`hippo`)](math/spectrum/HIPPO_SSM.md) (BETA)

  * **Syntax:** `hippo(x, order=8, dt=0.05, measure='legs')`
  * **Mapping & Penalty:** Continuous-time Legendre polynomial projection state-space memory; [Architecture](architecture/spectrum/HIPPO_SSM.md).

---

### [Performer FAVOR+ Attention (`attn`)](math/spectrum/TRANSFORMER_FAVOR.md) (BETA)

  * **Syntax:** `attn(x, d_model=16, n_features=32, decay=0.95)`
  * **Mapping & Penalty:** Linearized positive orthogonal random feature causal attention; [Architecture](architecture/spectrum/TRANSFORMER_FAVOR.md).

---

### [Higher-Order Bispectrum (`bispec`)](math/spectrum/BISPECTRUM.md) (BETA)

  * **Syntax:** `bispec(x, k=8, n_fft=64)`
  * **Mapping & Penalty:** Quadratic phase-coupling triad features with Hinich Gaussianity diagnostics; [Architecture](architecture/spectrum/BISPECTRUM.md).

---

### [Wavelet Scattering (`wst`)](math/spectrum/WAVELET_SCATTERING.md) (BETA)

  * **Syntax:** `wst(x, J=3, Q=1, max_order=2)`
  * **Mapping & Penalty:** Translation-invariant multi-scale Morlet wavelet scattering cascade; [Architecture](architecture/spectrum/WAVELET_SCATTERING.md).

---

### [T-JEPA Latent Predictor (`tjepa`)](math/spectrum/T_JEPA.md) (BETA)

  * **Syntax:** `tjepa(x, others=x2, latent_dim=16, window=24, horizon=6)`
  * **Mapping & Penalty:** Self-supervised VICReg joint-embedding predictive encoder (AdamW) with linear/spline readout; [Architecture](architecture/spectrum/T_JEPA.md).

---

### [Fourier Neural Operator (`fno`)](math/spectrum/FNO.md) (BETA)

  * **Syntax:** `fno(x, modes=12, width=8)`
  * **Mapping & Penalty:** Resolution-invariant spectral convolution operator with Sobolev frequency penalty; [Architecture](architecture/spectrum/FNO.md).

---

### [Hurst Fractional Noise (`hurst`)](math/spectrum/HURST.md) (BETA)

  * **Syntax:** `hurst(x, k=16, H=0.75)`
  * **Mapping & Penalty:** Harmonic basis weighted by fractional Gaussian noise inverse power spectrum $|\omega|^{2H-1}$; [Architecture](architecture/spectrum/HURST.md).

---

### [Caputo Fractional Physics (`phys` fractional orders)](math/spectrum/FRACTIONAL_PHYSICS.md) (BETA)

  * **Syntax:** `phys(x, D0.5=1.0)`
  * **Mapping & Penalty:** Grünwald-Letnikov Caputo fractional differential operator penalties ($\alpha \in (0,2)$); integer orders remain bit-identical to v1.5.1; [Architecture](architecture/spectrum/FRACTIONAL_PHYSICS.md).

---

### [Exp-Centered Units (`n(..., activation='exu')`)](math/spectrum/EXU.md) (BETA)

  * **Syntax:** `n(x, activation='exu', k=64)`
  * **Mapping & Penalty:** Log-space weight parameterization for sharp step-function regimes without Gibbs oscillation; [Architecture](architecture/spectrum/EXU.md).

---

### [Singular Spectrum Analysis (`ssa`)](math/spectrum/SSA.md) (BETA)

  * **Syntax:** `ssa(x, window=24, k=8)`
  * **Mapping & Penalty:** Hankel trajectory EOF projection with inverse-singular-value spectral penalty; [Architecture](architecture/spectrum/SSA.md).

---

## Simultaneous Gaussian Location-Scale Estimation

`StaticTAM({"mu": ..., "sigma": ...}, dist_kwargs={"solver": "joint_efs"})` estimates both heads at once, by damped Newton steps on the penalised Gaussian likelihood and Fellner-Schall updates of the smoothing weights on its Laplace approximate marginal likelihood. The default, `solver="decoupled"`, fits the location, then the scale on its squared residuals.
Equations: [Distributional (math)](math/statistics/02_distributional.md). Implementation: [Distributional (architecture)](architecture/statistics/02_distributional_code.md).

---

## The Scale Head and the Transformed Targets of `sTAM`

**Variance guard.** With `scale_guard=True`, the scale head of each basis is held to the range it showed on the training rows, and replaced by the constant residual variance when its fit is unusable. With `target_transform="log"` or `"log1p"`, `transform_kwargs={"mean_correction": True}` gives the log-normal mean with a capped variance; `"growth"` and `"level"` model the target relative to a reference column.
Rules and equations: [Multi-basis static estimation (math)](math/estimators/01_multibasis_static.md). Implementation: [Multi-basis static estimators (architecture)](architecture/estimators/01_multibasis_static_code.md).

---

## 📊 Benchmark Proof: The Power of Topology & Meta-Learning

*(To reproduce these results, execute `python use_cases/cheatsheet.py` located in the repository, note: results of BETA/EXP modules may differ, timing depends on the hardware configuration).*

To demonstrate the framework's mathematical guarantees, we ran a comprehensive benchmark (`cheatsheet.py`) simulating a complex Data Generation Process (DGP). The DGP contained a mix of linear trends, periodic seasonality, a hidden physical Damped Harmonic Oscillator, complex tensor interactions, and high-frequency non-linear noise. 

We deployed the entire TAM spectrum (Static bases, Neural Networks, Physics operators) and wrapped them in all available Meta-Learners. Here is the final Test Set performance (ranked by **RMSE**):

* 🥇 **`OE_NeuralTAM`** (Test RMSE: **3.44**): The Deep Learning Hybrid. The Neural Networks (ReLU, Cos, Tanh, and a neural interaction term) map the high-frequency non-linear noise and the interaction surface; aggregated by `OperaTAM`, they give the best sub-ensemble.
* 🥈 **`OOE_GlobalTAM`** (Test RMSE: **3.44**): The ultimate meta-learner. By using the `OperaTAM` algorithm to dynamically aggregate all sub-ensembles based on real-time regret, it mutes the failing ones and matches the best sub-ensemble (3.443 vs 3.437) without knowing in advance which one it is.
* 🥉 **`OE_AdaptiveTAM`** (Test RMSE: **3.86**): Sliding-window online learning. Mapping base model residuals to a short-term adaptive memory corrects sudden concept drift.
* 🏅 **`OE_KalmanTAM`** (Test RMSE: **4.14**): The Extended Kalman Filter. By continuously tracking the parameter drift of the base models in a state-space formulation, it stabilizes predictions across the non-stationary test set.
* 🏅 **`OE_StaticTAM`** (Test RMSE: **4.84**): The pure Mathematical bases. Explicit continuous dictionaries (Fourier, Splines, Tensors) provide a fast, exact, and highly interpretable analytical baseline. The tensor-product experts (`te()`) capture the interaction of the DGP since v1.3.1 (6.78 with v1.3.0, whose `te()` handling mislabelled the terms that followed it).
* 🏅 **`OE_PhysicsTAM`** (Test RMSE: **6.10**): Explicit Domain Knowledge. By injecting the exact differential equation (PDE) of the Damped Harmonic Oscillator directly into the RKHS penalty matrix, it extracts the true physical signal; it has no interaction term, which explains its gap to the ensembles above.
* 🏅 **`OE_HierarchicalTAM`** (Test RMSE: **6.26**): Structural Coherence. Enforcing the strict top-down constraint ($Y = Y_A + Y_B$) during the global convex optimization prevents the sub-models from overfitting their local, partial noise.
* 🚧 **`E_AutoTAM_Champion`** (Test RMSE: **10.02**): **[BETA]** The AutoML meta-model is still under construction. This run uses the script's quick settings (1 expert, population of 2); 5 experts and a population of 20 do better, at a longer run time.

### 💡 Key Takeaways for Practitioners:

1. **Topology Matters:** Choosing the correct mathematical basis (e.g., `phys()` for differential equations) provides a massive performance baseline. Furthermore, properly integrating neural layers (`n()`) helps capture complex residual interactions that classical models miss.
2. **Drift is Inevitable (But Fixable):** Time-series data is inherently non-stationary. Wrapping your base models in **Adaptive** or **Kalman** drift-correction layers significantly reduces error. 
3. **Trust the Aggregation:** You don't have to guess the perfect model. By feeding a diverse portfolio of expert models (Static, Neural, Physics) into **OperaTAM**, the algorithm's real-time regret bounds guarantee that the final ensemble performs close to the best expert in hindsight (here `OOE_GlobalTAM` is within 0.2% of the best sub-ensemble, which it did not know in advance).

---

### 📈 Visualizing the Benchmark (`BenchmarkTracker`)

The performance table above is extracted directly from TAM's built-in `BenchmarkTracker` module, which automatically compiles MLOps diagnostic dashboards. 

Below is the visual output of this exact benchmark. Notice how the dashboard not only ranks the models but also provides a Chronological Forecast to verify stage-by-stage alignment (Train vs. Validation vs. Test) and a Test Set Vulnerability heatmap to identify exactly where specific models struggle across different feature regimes.

<div align="center">
  <img src="docs/source/_static/dashboard_7_OperaTAM_Meta-Learners.png" width="1000" alt="TAM Evaluation Dashboard">
</div>

---

### 🔬 Deep Dive: Inside the Meta-Ensembles

Each Meta-Learner is itself an ensemble of different mathematical bases. To achieve the final scores shown in the benchmark above, the framework uses the `OperaTAM` algorithm internally to dynamically route trust to the best-performing topological components over time. Below is the visual gallery of these internal weight allocations.

**1. The Ultimate Aggregation: GlobalTAM**
<div align="center">
  <img src="docs/source/_static/opera_weights_OOE_GlobalTAM.png" width="800" alt="GlobalTAM Weights">
</div>

**2. Structural Coherence: HierarchicalTAM**
<div align="center">
  <img src="docs/source/_static/opera_weights_OE_HierarchicalTAM.png" width="800" alt="HierarchicalTAM Weights">
</div>

**3. Explicit Domain Knowledge: PhysicsTAM**
<div align="center">
  <img src="docs/source/_static/opera_weights_OE_PhysicsTAM.png" width="800" alt="PhysicsTAM Weights">
</div>

**4. Deep Learning Hybrid: NeuralTAM**
<div align="center">
  <img src="docs/source/_static/opera_weights_OE_NeuralTAM.png" width="800" alt="NeuralTAM Weights">
</div>

**5. State-Space Tracking: KalmanTAM**
<div align="center">
  <img src="docs/source/_static/opera_weights_OE_KalmanTAM.png" width="800" alt="KalmanTAM Weights">
</div>

**6. Sliding-Window Online Learning: AdaptiveTAM**
<div align="center">
  <img src="docs/source/_static/opera_weights_OE_AdaptiveTAM.png" width="800" alt="AdaptiveTAM Weights">
</div>

**7. Pure Mathematical Bases: StaticTAM**
<div align="center">
  <img src="docs/source/_static/opera_weights_OE_StaticTAM.png" width="800" alt="StaticTAM Weights">
</div>

---

## 🧭 Full Documentation Map

TAM enforces a strict **Mirror Architecture** in its documentation: every mathematical concept (The "Why") has a direct PyTorch engineering counterpart (The "How"). 

### ⚙️ The Core Engine
* **The Primal Model:** [🧠 Theory](math/core/01_primal_model.md) | [💻 Architecture](architecture/core/01_additive_api.md)
* **Tensorization & Data:** [🧠 Theory](math/core/02_tensorization.md) | [💻 Architecture](architecture/core/02_data_pipeline.md)
* **Linear Systems:** [🧠 Theory](math/core/03_linear_system.md) | [💻 Architecture](architecture/core/03_math_dispatcher.md)
* **Complexity & Hardware:** [🧠 Theory](math/core/04_complexity.md) | [💻 Architecture](architecture/core/04_hardware_memory.md)
* **GCV & Auto-ML:** [🧠 Theory](math/core/05_gcv_theory.md) | [💻 Architecture](architecture/core/05_gcv_implementation.md)
* **The Spectrum of Effects:** [💻 Architecture](architecture/core/06_the_spectrum_api.md)
* **The Statistics Dictionary:** [🧠 Theory](math/core/07_the_statistics_api.md) | [💻 Architecture](architecture/core/07_the_statistics_api.md)


### 🧩 Estimators
* **User guide:** [📘 `TAM` and `TAMv1`](TAM.md)
* **Multi-Basis Static Estimation:** [🧠 Theory](math/estimators/01_multibasis_static.md) | [💻 Architecture](architecture/estimators/01_multibasis_static_code.md)
* **Simplex Aggregation of the Bases:** [🧠 Theory](math/estimators/02_simplex_aggregation.md) | [💻 Architecture](architecture/estimators/02_simplex_aggregation_code.md)


### 🛡️ Meta-Learners & Inference
* **Adaptive Online Learning:** [🧠 Theory](math/meta/01_adaptive_online.md) | [💻 Architecture](architecture/meta/01_adaptive_code.md)
* **Extended Kalman Filter** (BETA) : [🧠 Theory](math/meta/02_kalman_filter.md) | [💻 Architecture](architecture/meta/02_kalman_torchscript.md)
* **Hierarchical Reconciliation** (BETA) : [🧠 Theory](math/meta/03_hierarchical_joint.md) | [💻 Architecture](architecture/meta/03_hierarchical_code.md)
* **Expert Aggregation (Opera):** [🧠 Theory](math/meta/05_opera_aggregation.md) | [💻 Architecture](architecture/meta/05_opera_gpu.md)
* **Deep-GAM Hybridization** (EXP) : [🧠 Theory](math/meta/06_deep_gam_backfitting.md) | [💻 Architecture](architecture/meta/06_neural_hybrid.md)
* **Statistical Diagnostics** (EXP) : [🧠 Theory](math/meta/07_statistical_diagnostics.md) | [💻 Architecture](architecture/meta/07_diagnostics_utils.md)
* **Evolutionary AutoML (AutoTAM)** (EXP) : [🧠 Theory](math/meta/08_auto_orchestrator.md) | [💻 Architecture](architecture/meta/08_auto_orchestrator_code.md)
* **Data Topology (AutoTAM)** (EXP) : [🧠 Theory](math/meta/09_auto_data_topology.md) | [💻 Architecture](architecture/meta/09_auto_data_topology_code.md)
* **MLOps Evaluation:** [🧠 Theory](math/meta/10_mlops_evaluation.md) | [💻 Architecture](architecture/meta/10_mlops_tracking_code.md)
