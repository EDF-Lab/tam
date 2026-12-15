# TAM (Time series Additive Model)

[📘 `TAMv1 GUIDE`](TAM.md) | [📚 `THEORY & CORE ENGINE`](THEORY.md) | [🧪 `EXAMPLES`](EXAMPLES.md) | [📄 `PAPER`](paper.md)

**Version:** 1.6.3\
**License:** LGPL-3.0-or-later.\
**Copyright (c):** 2023-2026 EDF (Electricité De France).\
**Copyright (c):** 2023-2025 Sorbonne Université.

**Active contributor:** Yann Allioux (2025-2026)\
**Past contributors:** Nathan Doumèche (2023-2025) and Éloi Bedek (2024-2025)\
**Scientific advisor:** Yannig Goude

[![PyPI Version](https://img.shields.io/pypi/v/tam-ml.svg)](https://pypi.org/project/tam-ml/)
[![Powered by PyTorch](https://img.shields.io/badge/PyTorch-Core-ee4c2c.svg)](https://pytorch.org/)
[![Tests](https://github.com/EDF-Lab/tam/actions/workflows/tests.yml/badge.svg)](https://github.com/EDF-Lab/tam/actions/workflows/tests.yml)
[![Documentation](https://github.com/EDF-Lab/tam/actions/workflows/docs.yml/badge.svg)](https://github.com/EDF-Lab/tam/actions/workflows/docs.yml)
[![PyPI Publish](https://github.com/EDF-Lab/tam/actions/workflows/publish.yml/badge.svg)](https://github.com/EDF-Lab/tam/actions/workflows/publish.yml)
[![License: LGPL](https://img.shields.io/badge/License-LGPL-blue.svg)](https://opensource.org/licenses/LGPL-3.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![GitHub Repo stars](https://img.shields.io/github/stars/EDF-Lab/tam?style=social)](https://github.com/EDF-Lab/tam)
[![DOI: TAM](https://zenodo.org/badge/DOI/10.5281/zenodo.20543271.svg)](https://doi.org/10.5281/zenodo.20543271)

**Interpretable, multi-basis additive models in PyTorch — mean, quantile, and distributional forecasts in one call.**

`tam-ml` builds forecasts as a sum of readable effects: trend, seasonality, weather response, interactions, and holidays. `TAMv1` compiles your formula across four classical penalized smooth bases (P-splines, Fourier, Chebyshev polynomials, and wavelets), tunes every smoothing penalty automatically via vectorized primal REML on CPU or GPU, and blends the bases on a leak-free simplex. One call returns point forecasts, calibrated quantiles, a full predictive distribution, and exact additive effect decompositions.

<div align="center">
  <img src="docs/source/_static/tam_v1_light.png" width="960" alt="TAMv1 Architecture: Formula Input, Multi-Basis Primal REML and Simplex Blending, Glass-Box Output">
</div>

---

## 🛠️ Installation

```bash
pip install tam-ml
```

> **Hardware & Threads:** `tam-ml` runs on CPU (double precision by default) and accelerates automatically on NVIDIA CUDA or Apple Silicon (MPS) when the matching PyTorch build is installed. To control CPU threading, set `OMP_NUM_THREADS` and `MKL_NUM_THREADS` before starting Python (see [`architecture/core/04_hardware_memory.md`](architecture/core/04_hardware_memory.md)).

---

## 🚀 Quickstart

Write one readable formula with `e()` for smooth effects; `TAMv1` handles basis expansion, REML smoothing, validation blending, and out-of-distribution scale guarding automatically.

```python
from tam import TAMv1

formula = "load ~ e(temperature) + e(doy, cyclic=True) + holiday"

# Fit mean, quantiles (q_05 ... q_95), and heteroscedastic distribution in one call
model = TAMv1(formula).fit(train)
pred = model.predict(test)              # y_pred, q_05, q_10, q_50, q_90, q_95, sigma

# Inspect every additive effect and the fitted model
effects = model.decompose(test)         # term-by-term contributions summing to the forecast
print(model.describe())                 # readable report (strategy, compiled formulas, blend weights)
```

Common one-line variants:

```python
# Point forecast only (fastest)
model = TAMv1(formula, quantiles=False, distributional=False).fit(train)

# One model per group (e.g. half-hour of day) with chronological splits
model = TAMv1(formula + " | tod", date_col="date").fit(train)

# Let an unseen-validation tournament choose between holdout-refit and cross-validation
model = TAMv1(formula, strategy="select", date_col="date").fit(train)
```

Read the full **`TAMv1` User Guide** in [`TAM.md`](TAM.md) for formula syntax (`e(x, y)`, `e(x):group`, `y ~ .`), knot placement (`placement="quantile"`), target transforms (`log`, `asinh`, `logit`, `boxcox`, `growth`), `scale_guard`, `cdf()`, `crps()`, and `anomaly_score()`.

---

## 🏗️ `TAMv1` and the Unified `TAM` Architecture

`tam-ml` exposes two high-level entry points so scientific reproducibility and future algorithmic evolution never collide:

| Entry Point | Role | Defaults |
| --- | --- | --- |
| **`TAMv1(formula, ...)`** | Frozen scientific preset (`TAM(method="v1", ...)`). Multi-basis penalized additive regression for mean, quantile, and distributional outputs. | **Frozen permanently** — identical model behavior across future releases. |
| **`TAM(method=..., ...)`** | General evolving entry point hosting current and upcoming methods (`"v1"`, `"static"`, and future online/adaptive, state-space, and hierarchical presets). | May improve over time as new methods graduate from the research engine. |

### What `TAMv1` Gives You Out of the Box

* **Four complementary smooth families (`s`, `f`, `p`, `w`):** P-splines, Fourier harmonics, Chebyshev polynomials, and Ricker wavelets — combined per head via leak-free validation simplex weights.
* **Three coherent regression heads:** Exponential-family mean (`gaussian`, `poisson`, `gamma`, `binomial`, `negative_binomial`, `tweedie`), multi-quantile (`expectile` or mixture inversion), and location-scale distributional prediction with `scale_guard=True`.
* **Vectorized primal REML:** Closed-form primal solves with analytic Newton REML on CPU and GPU, avoiding the $\mathcal{O}(T^3)$ dual kernel bottleneck and out-of-memory failures via automatic chunking.
* **Glass-box interpretability:** Exact additive decomposition (`decompose()`), effective degrees of freedom (`edf()`), and plain-text reporting (`describe()`).

---

## ⚙️ Low-Level Core Engine & Research Lab

Need direct control over individual effects, online drift tracking, or experimental research modules? The underlying engine remains directly accessible in `tam.model` and is documented in full in **[`THEORY.md`](THEORY.md)**:

* **Core Primal Solver (`StaticTAM`):** Single-basis primal P-WLS / IRLS solver, custom penalty grids, simultaneous Gaussian location-scale (`solver="joint_efs"`), EM mixtures, copulas, conformal prediction (`ConformalDistributionalTAM`), and extreme-value tails (`fit_gpd_tail`).
* **Meta-Learners & Research Lab:** Online sliding-window adaptation (`AdaptiveTAM`), dynamic expert aggregation (`OperaTAM` / `HierarchicalOperaTAM`), state-space Kalman tracking (`KalmanTAM` [BETA]), hierarchical reconciliation (`HierarchicalTAM` [BETA]), deep backfitting (`NeuralTAM` [EXP]), AutoML (`AutoTAM` [EXP]), and the 35-effect Spectrum (including physics-informed `phys()` PDEs, trees, RBFs, signatures, and spectral operators).

---

## 📂 Documentation & Reproducibility

* **[📘 `TAMv1` User Guide](TAM.md):** Complete reference for `TAMv1` formulas, strategies, transforms, and diagnostics.
* **[📚 Theory, Core Engine & Effects Cheatsheet](THEORY.md):** Primal equations, low-level `StaticTAM`, Meta-Learners, and the full 35-effect Spectrum (the effect classes exported by `tam.model.spectrum`, `BaseEffect` aside).
* **[🧪 Gallery of Examples](EXAMPLES.md):** Runnable scripts across Energy, Finance, Medicine, and Physics.
* **[🧠 Math Proofs](math/core/01_primal_model.md)** | **[💻 PyTorch Architecture](architecture/core/01_additive_api.md)** — strict Mirror Architecture separating theory from engineering.
* **[👥 Authors](AUTHORS.md)** | **[🔬 Acknowledgements](ACKNOWLEDGEMENTS.md)** | **[🤝 Contributing](CONTRIBUTING.md)** | **[🆕 Changelog](CHANGELOG.md)**

---

## Citation

If you use `tam-ml` in your research, please cite the archived release:

* **TAM (All versions):** [https://doi.org/10.5281/zenodo.20543271](https://doi.org/10.5281/zenodo.20543271)

```bibtex
@misc{tam2026package,
  title={TAM: Time series Additive Model (v1.6.3)},
  author={Allioux, Yann and Goude, Yannig},
  year={2026},
  doi={10.5281/zenodo.24801910},
  note={With foundational WeaKL research by Nathan Doumèche, and tensorisation and adaptive model contributions by Éloi Bedek}
}
```

* **FORCE Dataset:** [https://doi.org/10.5281/zenodo.21109133](https://doi.org/10.5281/zenodo.21109133)

```bibtex
@dataset{force2026dataset,
  title={FORCE Dataset: French Open Research Catalogue of Energy - 2026 Snapshot},
  author={Allioux, Yann and Goude, Yannig},
  year={2026},
  publisher={Zenodo},
  doi={10.5281/zenodo.21109134},
  note={With a contribution of Nathan Doumèche during his thesis}
}
```

---

## 🐛 Issues & Support

* Found a bug or VRAM issue? Open an **Issue** on GitHub with a minimal reproducible example.
* Questions about modeling or theory? Check [`TAM.md`](TAM.md), [`THEORY.md`](THEORY.md), or start a **Discussion**.
