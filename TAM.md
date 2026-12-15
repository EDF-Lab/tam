# 📘 TAMv1 User Guide

[⬅️ `README`](README.md) | [📚 `THEORY & CORE ENGINE`](THEORY.md) | [🧪 `EXAMPLES`](EXAMPLES.md) | [🆕 `CHANGELOG`](CHANGELOG.md)

`tam-ml` builds forecasts as a sum of readable effects: trend, daily and yearly shapes, temperature response,
holidays. Each effect can be plotted and explained. `TAMv1` fits each curve written `e()` with four kinds of smooth curves
(splines, Fourier, Chebyshev, wavelets) and blends the four models. One call gives a mean, quantiles and a full predictive
distribution.

```bash
pip install tam-ml
```

## 1. Quickstart

```python
from tam import TAMv1

f = "load ~ e(temperature) + e(doy, cyclic=True) + holiday"

model = TAMv1(f).fit(train)                                   # mean, quantiles and distribution
pred = model.predict(test)                                    # y_pred, q_05 ... q_95, sigma

model = TAMv1(f, quantiles=False, distributional=False).fit(train)   # point forecast only

model = TAMv1(f + " | tod", date_col="date").fit(train)       # one model per time of day

model = TAMv1(f, strategy="select", date_col="date").fit(train)      # let a fair test pick the strategy
```

`print(model)` gives a one-line status, and `print(model.describe())` gives a full readable report.

**The blend comes from `e()` terms only.** A formula without any `e()` is one model, fitted as written. To get the blend,
write `e(x)` where you would write `s(x)`:

```python
mean_ensemble = TAMv1("load ~ e(temperature) + e(doy, cyclic=True) + holiday").fit(train, val_data=val)  # four bases, blended
one_spline    = TAMv1("load ~ s(temperature) + s(doy, cyclic=True) + holiday").fit(train, val_data=val)  # one model
one_fourier   = TAMv1("load ~ e(temperature) + holiday", basis="f").fit(train)                          # one model
```

## 2. `TAMv1` or `TAM`?

`TAMv1` keeps its defaults fixed forever, so a script gives the same model in every future release. `TAM(method=...)`
is the general door: it hosts future methods (online updating, adaptive and Kalman models) whose defaults may improve
over time.

| Use | When |
|---|---|
| `TAMv1(formula, ...)` | Reproducible results. Same as `TAM("v1", formula, ...)`. |
| `TAM(method="static", formula, ...)` | You want the current best defaults. |

## 3. Writing a formula

```text
y ~ x1 + e(x2) + e(x3, x4) + e(x5):x6 | g
```

| You write | You get |
|---|---|
| `e(x)` | A smooth curve in `x`. |
| `e(x3, x4)` | A smooth surface in `x3` and `x4` (one tensor product, also with 3 or more columns). `e(x3):e(x4)` and `te(e(x3), e(x4))` are the same. |
| `e(x5):x6` | A curve in `x5` that changes with `x6`: with its level when `x6` is a category, in proportion to it when it is a number. `te(e(x5), x6)` is the same. |
| `x1` (a bare column) | A category (one effect per level) for text, boolean and categorical columns, 0/1 flags, and integers with few values (at most 50, three rows each) such as a month or a day of week. A straight line for the other numbers, and for integers growing with time such as `year`. |
| `\| g` | One model per level of `g` (for example time of day). |
| `y ~ .` | Every column except the target and the date. |
| `c(region, topo='graph', coords='lat:lon')` | A categorical effect where nearby levels (regions with close coordinates) share information. |
| `l()`, `c()`, `s()`, `f()`, `p()`, `w()`, `te()` | Low-level terms. Used as written. Only `e()` terms vary between the bases, so a formula without any `e()` is one model, with no blend. With a single `basis`, its `s()` terms are rewritten to that basis. |

**Interactions.** `a:b`, `te(a, b)` and `e(a, b)` mean the same thing, and the writings can be mixed:

| You write | Same as |
|---|---|
| `e(x, y, z)` | `te(e(x), e(y), e(z))`, `e(x):e(y):e(z)`, `e(x, y):e(z)` |
| `te(e(x), l(y))`, `te(e(x), c(g))` | `e(x):l(y)`, `e(x):c(g)` |
| `te(e(x), y)` | `e(x):y`: `y` enters as a bare column, so a category gives `c(y)` and a number `l(y)` |
| `te(x, y)` | `x:y` |

A key written on `te()`, such as `d`, goes to its `e()` factors; `ap` stays on the tensor product. An `e()` factor over a
numeric column of more than two values is always a smooth, whole numbers included: write `c(x)`, or the bare column, for
a category (`e(x):day`, not `e(x, day)`, for one curve per level of an integer-coded `day`). A tensor of many columns is
large: `high_dim_strategy="pairwise"` replaces an interaction of 3 or more numeric `e()` columns by all its
pairs. A formula that cannot be read raises.

A category never seen in training gets the average effect.

**Options of `e()`:**

| Option | Default | Meaning |
|---|---|---|
| `d` | 10 | Flexibility of the curve (the number of columns per basis is given below). A column of few distinct values lowers it to that number minus one (at least 2), written or not; a written `d` is also reduced for small data. |
| `cyclic=True` | off | The end joins the start (hour of day, day of year); the period is found automatically. |
| `smoothness` | 2 for splines, 1 for Fourier and Chebyshev | The order of the penalty: higher means smoother. Wavelets have none. |
| `extrapolate` | `'constant'` | Beyond the training range the curve stays flat. Use `'linear'` to extend the trend. |
| `adaptive=True` | off | The curve may be smoother in some places than in others. |

**Columns that `d` gives.** `d` is the size of a curve, and each basis turns it into columns of the design:

| Basis | Curve | Cyclic curve | Notes |
|---|---|---|---|
| splines (`s`) | `d`, at least 6 | `d` | |
| Fourier (`f`) | `d`, plus 1 when `d` is odd | the same | sines and cosines come in pairs |
| Chebyshev (`p`) | `d`, at most 12 | `d`, at most 10 | high polynomial degrees are unstable (see below for interactions) |
| wavelets (`w`) | `2d + 1` | `2d` | two scales of `d` centres, plus one straight line |

With the default `d=10` a wavelet curve therefore has 21 columns, and the other bases 10. The Chebyshev degree is at
most 12 for a curve or a varying slope (`e(x):z` with numeric `z`), and at most 10 in a tensor with a category or a
second curve. A wavelet factor has `2d` columns next to a number (`e(x):z`), and at most 10
(5 centres) in a tensor product with a category or a second curve. The wavelet straight line follows `extrapolate`: with
the default it is held flat beyond the training range, like the rest of the curve. It is part of the one term of
`decompose()`.

**Placement.** The spline knots follow the quantiles of the data, which gives more flexibility where the data are dense.
The wavelet centres are evenly spaced.

- `TAMv1(..., placement="uniform")` spaces the knots evenly too;
- `TAMv1(..., placement="quantile")` also places the wavelet centres (and every other non-cyclic `e()` curve that has
  centres) at quantiles; in a formula without `e()` it acts on its non-cyclic `s()` and `w()` terms;
- `basis="s|f|p|w|wq"` (or the preset `"classic_q"`) adds a wavelet basis with quantile centres (`wq`) next to the even
  one, so that the blend picks between them. `sq` is the spline with quantile knots, which is already what `s` is by
  default; it differs from `s` with `placement="uniform"`. A formula without `e()` is fitted once;
- `placement='quantile'` or `'uniform'` on a single `s(...)` or `w(...)` term. A term written this way is evenly spaced
  unless it says otherwise.

Cyclic curves stay evenly spaced.

## 4. Combining the bases: `strategy` and `split`

The bases are fitted separately and then blended. The blend weights keep the bases within 1.25 times the best
validation loss and give them equal weights (`trim_ratio=1.25`); `weighting="simplex"` instead fits the weights that
minimise the loss of the blend. `weights_` shows them. `strategy` says how the data is used, and `split` says how it is
cut. Shares are normalised, so `(80, 20)` and `(0.8, 0.2)` are the same.

| `strategy` | What it does | Default `split` | Cost |
|---|---|---|---|
| `"auto"` (default) | Small data: `cv`. Point forecast only: `holdout_refit`. Otherwise: `holdout`. | (from the choice) | — |
| `"holdout"` | Fits on the first part and learns the blending weights on the last part. | `(80, 20)` | 1× |
| `"holdout_refit"` | Same, then refits the bases on all the data. | `(80, 20)` | 1.5× |
| `"cv"` | Fits on all the data, then learns the weights from K time blocks. | `5`, the same as `(20, 20, 20, 20, 20)` | ~2–3× |
| `"select"` | A tournament between `holdout_refit` and `cv` (below). | `(70, 15, 15)`, or `(80, 20)` on small data | sum of the two |

Cuts follow time when `date_col` is set, and every group of a panel is cut on the same dates. Instead of `split`, you
can pass the pieces yourself:

```python
model.fit(df_fit, val_data=df_val)                     # holdout: weights learned on df_val
model.fit([fold1, fold2, fold3, fold4, fold5])         # strategy="cv": your own blocks, in time order
```

**`strategy="select"`.** Not sure which strategy fits your data? `select` runs a fair tournament between
`holdout_refit` and `cv` on a validation slice none of them has seen. It picks the best one and refits only
the winner on 100% of your data. The data has three roles:
- `fit`: the candidates learn the effects;
- `dev`: they learn their blending weights;
- `val`: the unseen judge, scored on the same quantity you predict (CRPS for distributions, pinball loss for
  quantiles, squared error for a mean).

```python
model.fit(train, split=(70, 15, 15))                               # fit / dev / val
model.fit(train, split=(80, 20))                                   # smaller data: fit / val
model.fit(df_fit, dev_data=df_dev, val_data=df_val, refit_on_full=True)   # your own pieces
```

- With fewer than 10 validation rows there is no tournament, and `cv` is used.
- `select` ranks static forecasts: each candidate is judged on `val` as it was fitted, with no online updating.
- A candidate that fails is skipped and reported.
- A single frame is refitted on everything. Frames you pass yourself are refitted only with `refit_on_full=True`.
- `select_candidates=("holdout", "holdout_refit", "cv")` adds `holdout`. When it wins, its refit keeps `val` for the
  blending weights: the curves are learned on the rows before it, and `summary()["refit_on_full"]` is then `False`.

`describe()` shows the scores and the winner (`strategy_resolved_`, for example `"select->cv"`). When you pass
`val_data` to `"holdout"`, `"holdout_refit"` or `"auto"`, `strategy_resolved_` is `"val_data"`.

## 5. Outputs, families and transforms

Text, categorical and boolean columns are passed as they are, in training, validation and prediction; an unseen level
gets the mean effect. Integer codes of categories need no `c()`: see
below. A formula without any `e()` term is
fitted once, as written, with no blend: write `e(x)` instead of `s(x)` to blend the bases. A real-valued target of tiny variance (below `1e-4`) is standardised inside the model and every
output is in its own units.

**Which bare columns are categories.** With `auto_categorical=True` (default) the formula below needs no `c()` and no
change of dtype: `month`, `day_type_week` and the two flags are categories, `Load_d7` and `trend` are straight lines.

```text
Load ~ e(temperature, d=10) + e(toy, d=12, cyclic=True) + Load_d7 + trend + day_type_week + month + period_holiday:day_type_jf
```

The choice is made once, on the training rows, and `inferred_categoricals_` lists the numeric columns that became
categories. `l(x)` forces a straight line and `c(x)` a category, even above `max_cat_cardinality` (default 50). A rounded
measurement, such as a temperature in whole degrees, has few values and becomes a category: write `l(x)` or `e(x)` for it.
`auto_categorical=False` keeps text and categorical columns, and integers with 3 to 12 values, as the only categories.

| Parameter | Default | Meaning |
|---|---|---|
| `mean` | `True` | The mean forecast, `y_pred`. |
| `quantiles` | `True` | The 5, 10, 50, 90 and 95% quantiles (`q_05` ... `q_95`), or your own tuple, read from the predictive distribution. With `distributional=False` the default fits no level; levels you give are direct asymmetric-L2 fits, which are expectiles, and a warning says so. |
| `expectiles` | `None` | Levels fitted directly by asymmetric least squares, read with `predict_expectiles`. |
| `distributional` | `True` | A full predictive distribution and its spread, `sigma`. |
| `family` | `"auto"` | Read from the target: yes/no, counts, positive with zeros, or real values. You can also name one, for example `"gamma"`, `"huber"` or `"student_t"`. `"tweedie(1.3)"` sets the Tweedie power; `"tweedie"` estimates it. With a modelled scale, a gamma target has gamma intervals. Case, spaces and `-` for `_` do not matter, and the usual other names are read (`"nb"`, `"normal"`, `"student"`, `"compound_poisson"`). A name that is not supported raises at once, with the list; expectiles and quantiles are asked with `expectiles=` and `quantiles=`. |
| `scale_guard` | `True` | Keeps `sigma` inside the range seen in training, so it cannot explode on unusual inputs. When the scale model of a basis fails or runs away, that basis uses a constant scale, and `summary()["degradations"]` says so. |
| `target_transform` | `"none"` | `"log"`, `"log1p"`, `"asinh"`, `"logit"` or `"boxcox"`, undone automatically in every output. For `"log"` and `"log1p"` the point forecast is the back-transform of the fitted value (a median); `transform_kwargs={"mean_correction": True}` gives the log-normal mean. `"growth"` or `"level"` model the change relative to the column `transform_ref`, which suits trending or cumulative series. |
| `refit_rounds` | 0 | Rounds that refit the mean with weights `1 / sigma^2` and then the scale. A round that lowers the likelihood is dropped. |
| `engine_kwargs` | `None` | Options passed to the low-level model. `{"dist_kwargs": {"solver": "joint_efs"}}` fits the mean and the scale together (real-valued targets, one group); `{"dist_kwargs": {"weight_range": 25}}` (default) bounds the weights of the refit around their median. |

## 6. Predict, evaluate, explain

| Method | Gives |
|---|---|
| `predict(df)` | `y_pred`, the `q_XX` columns and `sigma`. |
| `predict_mean`, `predict_quantiles`, `predict_quantile` | One output at a time. |
| `cdf(df)`, `crps(df)` | The probability below the observed value, and the CRPS per row (for a 0/1 target, the Brier score of the predicted probability). With `distributional=False` both use the constant residual scale of the family. |
| `anomaly_score(df)` | How surprising each observation is, and on which side. |
| `decompose(df)` | One column per formula term, plus the intercept; the columns add up to the forecast. |
| `predict_expectiles(df, taus=...)` | One `e_XX` column per level: the direct fits of `expectiles=`, else the expectiles of the predictive distribution. A model with neither raises, and so does `predict_quantiles` when `distributional=False` and the level was not given in `quantiles`. |
| `edf()` | The effective number of parameters, a float; `edf(by_term=True)` gives `{basis: {term: value}}`. |
| `describe()`, `summary()` | A text report, and the same facts as a dict. `summary()["scale_guard"]` gives per basis `train_clamp_row_share`, `train_clamp_cap_hit`, `constant_fallback` and `fallback_reason`. |

Fitted models can be saved with `pickle`.

**Core parameters:**

| Parameter | Default |
|---|---|
| `formula` | `None` (uses every column) |
| `basis` | `"classic"` (splines, Fourier, Chebyshev and wavelets), `"classic_q"` (Section 3), or for example `"s"` or `"s\|f"`. Several bases are blended only when the formula holds an `e()` term |
| `strategy` | `"auto"` |
| `group_col`, `date_col` | `None`, or `"auto"` to detect them |
| `mean`, `quantiles`, `distributional`, `family` | Section 5 |
| `target_transform`, `transform_ref`, `scale_guard` | Section 5 |
| `promote` | `None`; `"continuous"` turns bare numeric columns into `e()` |
| `auto_categorical`, `max_cat_cardinality` | `True`, 50 (Section 5) |
| `offset_col`, `random_state` | `None`, 42 |

Expert options are listed by `help(TAMv1)`, and changes by `CHANGELOG.md`. The low-level models `StaticTAM`,
`AdaptiveTAM`, `KalmanTAM` and `OperaTAM` remain available in `tam.model` for full control. `val_size` and
`cv_folds` are still accepted as older spellings of `split`.
