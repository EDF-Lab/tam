# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""``sTAM``: the static multi-basis estimator, from the data arguments of ``fit`` to the reports of a fitted model."""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

from ..common.exceptions import ValidationOverlapWarning
from ..common.utils import split_args_respecting_parentheses
from ..evaluation.metrics import unit_deviance
from ..model.additive import StaticTAM
from ..model.statistics.estimation import _target_transform as _engine_transform
from ._expectiles import PREFIX as _EXPECTILE_PREFIX
from ._fitting import (
    _L2_LIKE,
    _FitContext,
    _FitResult,
    _Weights,
    check_carried,
    fit_learners,
    fitted_dispersion,
    fit_single_stam,
    identical_compiled,
    out_of_fold_weights,
    weights_from_validation,
)
from ._prediction import _ModelScalePredictions
from ._preprocessing import _ENGINE_TRANSFORMS, _FrameCodec, _TargetPipeline, auto_detect_columns
from ._protocols import BaseStaticEstimator
from ._splitting import (
    CANDIDATES,
    MIN_ROWS,
    STRATEGIES,
    SplitSpec,
    block_folds,
    make_cv_folds,
    parse_split,
    resolve_frames,
    shortest,
    split_train_val,
    validation_overlap_mask,
)
from ._transforms import (
    ALL_TARGET_TRANSFORMS,
    MOMENT_TRANSFORMS,
    REFERENCE_TRANSFORMS,
    mean_to_response,
    scale_to_response,
    to_model_scale,
)
from ._tweedie import parse_family
from .formula_compiler import (
    _term_has_e,
    check_cyclic_placement,
    promote_continuous_terms,
    split_group_routing,
    synthesize_tam_formula,
    bare_column_routes,
)
from .otam import CRPS_TAUS_19, infer_family, pinball_loss, tau_col

_DEFAULT_TAUS: Tuple[float, ...] = (0.05, 0.10, 0.50, 0.90, 0.95)

#: A Gaussian target whose training variance is below this is fitted standardised.
_SMALL_VARIANCE = 1e-4

_DIRECT_EXPECTILE_MESSAGE = (
    "Direct fitting with `distributional=False` estimates asymmetric-L2 expectiles (narrower than nominal quantiles "
    "and without GLM support bounds). For calibrated quantiles and faster fitting, pass `distributional=True` "
    "(optionally with `{'mu': ..., 'sigma': ...}` for heteroscedastic scale); if expectiles are intended, use "
    "`expectiles=...` explicitly."
)

#: <family_names>
#: The loss the engine fits for each family.
_FAMILY_TO_LOSS = {
    "gaussian": "l2",
    "binomial": "binomial",
    "poisson": "poisson",
    "gamma": "gamma",
    "negative_binomial": "negative_binomial",
    "tweedie": "tweedie",
    "huber": "huber",
    "student_t": "student_t",
}

#: The other names of those families.
_FAMILY_ALIASES = {
    "normal": "gaussian",
    "l2": "gaussian",
    "bernoulli": "binomial",
    "negbin": "negative_binomial",
    "nb": "negative_binomial",
    "compound_poisson": "tweedie",
    "t": "student_t",
    "student": "student_t",
    "studentt": "student_t",
}


def _canonical_family(family: Any) -> str:
    """The one name of ``family``: case, surrounding spaces, ``-`` or a space for ``_``, aliases and the power of
    ``"tweedie(1.5)"`` set aside. A name that is not known is returned in that normal form."""
    name = str(parse_family(family)[0]).strip().lower().replace("-", "_").replace(" ", "_")
    return _FAMILY_ALIASES.get(name, name)
#: </family_names>


def _check_family(family: Any) -> None:
    """Raise ``ValueError`` for a family no basis can fit, before any fit is tried."""
    name = _canonical_family(family)
    if isinstance(family, str) and (name == "auto" or name in _FAMILY_TO_LOSS):
        return
    names = ", ".join(repr(n) for n in [*_FAMILY_TO_LOSS, *_FAMILY_ALIASES])
    message = f"Unknown family {family!r}. Supported: 'auto', {names}, 'tweedie(1.5)'."
    if "expectile" in name:
        message += " An expectile is not a family: ask for levels with expectiles=(0.1, 0.9)."
    elif "quantile" in name or name == "median":
        message += " A quantile is not a family: ask for levels with quantiles=(0.1, 0.9)."
    raise ValueError(message)


#: Largest variance of the mean correction of a log target, as a multiple of the training residual variance.
_CORRECTION_VARIANCE_CAP = 10.0


class sTAM(_ModelScalePredictions, BaseStaticEstimator):
    """Static multi-basis TAM: the formula is fitted with several smooth bases, which are then blended.

    ``strategy`` says how the rows are used: ``"holdout"`` (weights learned on the last part), ``"holdout_refit"``
    (then every basis is refitted on all the rows), ``"cv"`` (weights learned on out-of-fold predictions at the
    smoothing weights of the fit on all the rows),
    ``"select"`` (a tournament between ``select_candidates`` judged on rows none of them saw) and ``"auto"``
    (``"cv"`` when the validation part would hold fewer than 10 rows, else ``"holdout_refit"`` for a point forecast,
    else ``"holdout"``). ``val_size`` and ``cv_folds`` are older spellings of ``split`` in :meth:`fit`. A formula without
    an ``e()`` term has nothing to vary between the bases: it is fitted once, as written.

    ``basis`` names the bases the ``e()`` terms are written in (``"classic"``: splines, Fourier, Chebyshev and
    wavelets). The blend of several bases comes from ``e()`` terms only: write ``e(x)`` rather than ``s(x)`` to get it.
    With a single basis, the ``s()`` terms of a formula without ``e()`` are rewritten to it.

    Text, categorical and boolean columns are used as they are; with ``auto_categorical`` the integer-coded categories
    are read as such too (see :func:`~tam.estimators.formula_compiler.route_bare_column`). ``family`` also takes ``"tweedie(1.3)"``; with
    ``"tweedie"`` the power is estimated from the training rows. ``quantiles`` are read from the predictive distribution
    when ``distributional=True``; with ``distributional=False`` only levels given as a tuple are fitted (``True`` fits
    none); ``expectiles`` asks for direct asymmetric-L2 fits, read with
    :meth:`predict_expectiles`. A Gaussian target whose training variance is below ``1e-4`` is fitted standardised and
    every output is given back in its own units.

    The bases are weighted on the validation rows. With ``weighting="trim"`` (default) the mean, the distribution and the
    quantiles each keep the bases whose loss is at most ``trim_ratio`` times the lowest, with equal weights;
    ``weighting="simplex"`` fits convex weights that minimise the loss of the blend. Direct expectiles use the simplex.
    """

    def __init__(
        self,
        formula: Optional[Union[str, Dict[str, str]]] = None,
        *,
        basis: Union[str, Sequence[str]] = "classic",
        strategy: str = "auto",
        group_col: Optional[str] = None,
        date_col: Optional[str] = None,
        mean: bool = True,
        quantiles: Union[bool, Tuple[float, ...], List[float]] = True,
        distributional: bool = True,
        family: str = "auto",
        target_transform: str = "none",
        transform_ref: Optional[str] = None,
        scale_guard: bool = True,
        promote: Optional[str] = None,
        offset_col: Optional[str] = None,
        random_state: int = 42,
        criterion: str = "reml",
        quantile_method: str = "auto",
        val_size: Optional[float] = None,
        cv_folds: Optional[int] = None,
        cv_embargo: int = 0,
        select_candidates: Sequence[str] = ("holdout_refit", "cv"),
        ordered: Optional[bool] = None,
        min_ls_samples: int = 100,
        transform_kwargs: Optional[Dict[str, Any]] = None,
        scale_by_group: bool = False,
        refit_rounds: int = 0,
        tail_family: str = "auto",
        high_dim_strategy: str = "full",
        max_te_dim: int = 2,
        engine_kwargs: Optional[Dict[str, Any]] = None,
        placement: str = "auto",
        expectiles: Optional[Sequence[float]] = None,
        auto_categorical: bool = True,
        max_cat_cardinality: int = 50,
        weighting: str = "trim",
        trim_ratio: float = 1.25,
    ) -> None:
        self._init_params = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
        levels = tuple(sorted({float(t) for t in expectiles})) if expectiles is not None else ()
        if any(not 0.0 < t < 1.0 for t in levels):
            raise ValueError(f"expectiles are levels in (0, 1); got {expectiles!r}.")
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}; got {strategy!r}.")
        candidates = tuple(select_candidates)
        if not candidates or any(c not in CANDIDATES for c in candidates):
            raise ValueError(f"select_candidates must be taken from {CANDIDATES}; got {select_candidates!r}.")
        if cv_folds is not None and int(cv_folds) < 2:
            raise ValueError("cv_folds must be at least 2.")
        if str(placement).lower() not in ("auto", "uniform", "quantile"):
            raise ValueError(f"placement must be 'auto', 'uniform' or 'quantile'; got {placement!r}.")
        check_cyclic_placement(formula)
        if cv_embargo < 0:
            raise ValueError("cv_embargo must be non-negative.")
        if int(max_cat_cardinality) < 2:
            raise ValueError(f"max_cat_cardinality must be at least 2; got {max_cat_cardinality!r}.")
        self.auto_categorical, self.max_cat_cardinality = bool(auto_categorical), int(max_cat_cardinality)
        clean_formula, routed_group = self._split_routing(formula)
        if routed_group is not None:
            if group_col is not None and group_col != routed_group:
                raise ValueError(f"The formula routes the groups to {routed_group!r} with '| {routed_group}', but group_col={group_col!r}.")
            group_col = routed_group
        self.target_transform = str(target_transform).lower()
        if self.target_transform not in ALL_TARGET_TRANSFORMS:
            raise ValueError(f"Unknown target_transform {target_transform!r}; expected one of {ALL_TARGET_TRANSFORMS}.")
        self.transform_kwargs = dict(transform_kwargs) if transform_kwargs else None
        if self.transform_kwargs:
            if self.target_transform not in _ENGINE_TRANSFORMS:
                raise ValueError(f"transform_kwargs do not apply to target_transform={self.target_transform!r}.")
            _engine_transform.check_kwargs(self.target_transform, self.transform_kwargs)
        if self.target_transform in REFERENCE_TRANSFORMS and not transform_ref:
            raise ValueError(f"target_transform={self.target_transform!r} needs transform_ref, the name of a column known at the forecast origin.")
        if scale_by_group and not group_col:
            raise ValueError("scale_by_group=True needs group_col (or a '| g' at the end of the formula).")
        if promote is not None and str(promote).lower() != "continuous":
            raise ValueError(f"promote must be None or 'continuous'; got {promote!r}.")

        self._formula_clean_ = clean_formula
        self.group_routing_ = {"from_formula": routed_group is not None, "group_col": group_col}
        self.formula, self.basis, self.strategy = formula, basis, strategy
        self.group_col, self.date_col, self.offset_col = group_col, date_col, offset_col
        self.group_col_ = None if group_col == "auto" else group_col
        self.date_col_ = None if date_col == "auto" else date_col
        self.mean, self.quantiles, self.distributional = bool(mean), quantiles, bool(distributional)
        self.family, self.transform_ref, self.scale_by_group = family, transform_ref, bool(scale_by_group)
        self.scale_guard, self.promote = bool(scale_guard), None if promote is None else "continuous"
        self.random_state, self.criterion = int(random_state), criterion.lower()
        self.quantile_method = quantile_method.lower()
        self.val_size, self.cv_folds, self.cv_embargo = val_size, cv_folds, int(cv_embargo)
        self.select_candidates, self.ordered = candidates, ordered
        self.min_ls_samples, self.refit_rounds, self.tail_family = int(min_ls_samples), int(refit_rounds), tail_family
        if weighting not in ("trim", "simplex"):
            raise ValueError(f"weighting={weighting!r}: expected 'trim' or 'simplex'.")
        if not (np.isfinite(trim_ratio) and trim_ratio >= 1.0):
            raise ValueError(f"trim_ratio={trim_ratio!r}: expected a number of at least 1.")
        self.weighting, self.trim_ratio = weighting, float(trim_ratio)
        self.high_dim_strategy, self.max_te_dim = high_dim_strategy, int(max_te_dim)
        self.placement = str(placement).lower()
        self.engine_kwargs = dict(engine_kwargs) if engine_kwargs is not None else {}
        if quantiles is True:
            # The default levels are read from a predictive distribution; without one, no level is fitted unasked.
            self.taus_: Tuple[float, ...] = _DEFAULT_TAUS if self.distributional else ()
        else:
            self.taus_ = () if quantiles is False else tuple(float(t) for t in quantiles)
        self.expectiles_: Tuple[float, ...] = levels
        if not (self.mean or self.taus_ or self.distributional or levels):
            raise ValueError(
                "At least one of mean, quantiles, or distributional must be True (with distributional=False, quantiles=True "
                "fits no level: give the levels, or expectiles=...)."
            )
        if levels and self.target_transform != "none":
            raise ValueError("expectiles do not commute with a target_transform: fit them on the target itself.")
        _check_family(family)
        _, self._family_power_ = parse_family(family)
        if self._family_power_ is not None:
            loss_kwargs = dict(self.engine_kwargs.get("loss_kwargs", None) or {})
            if loss_kwargs.get("power", self._family_power_) != self._family_power_:
                raise ValueError(f"family={family!r} and engine_kwargs give two different Tweedie powers.")
            self.engine_kwargs["loss_kwargs"] = {**loss_kwargs, "power": self._family_power_}

    # --- the data arguments ------------------------------------------------------------------------------------------
    @staticmethod
    def _split_routing(formula: Any) -> Tuple[Any, Optional[str]]:
        """The formula without its top-level ``| g`` and the group column ``g`` (``None`` when there is no bar)."""
        if isinstance(formula, str):
            return split_group_routing(formula)
        if not isinstance(formula, dict):
            return formula, None
        clean: Dict[str, Any] = {}
        found = set()
        for head, text in formula.items():
            clean[head] = text
            if isinstance(text, str):
                clean[head], group = split_group_routing(text)
                if group:
                    found.add(group)
        if len(found) > 1:
            raise ValueError(f"The heads of the formula route the groups to different columns: {sorted(found)}.")
        return clean, (found.pop() if found else None)

    def _normalize_input(self, X: Union[pd.DataFrame, np.ndarray], y: Optional[Any]) -> Tuple[pd.DataFrame, str]:
        if isinstance(X, pd.DataFrame):
            df = X.copy()
            clean = self._formula_clean_["mu"] if isinstance(self._formula_clean_, dict) else self._formula_clean_
            target_col = clean.split("~", 1)[0].strip() if isinstance(clean, str) else "y"
            if y is not None:
                df[target_col] = np.asarray(y)
            return df, target_col
        arr = np.asarray(X)
        if arr.ndim == 1:
            arr = arr[:, None]
        if y is None:
            raise ValueError("y must be provided when X is a numpy array.")
        df = pd.DataFrame(arr, columns=[f"x{i}" for i in range(arr.shape[1])])
        df["y"] = np.asarray(y)
        return df, "y"

    def _resolve_auto(self, df: pd.DataFrame, target_col: str) -> None:
        """Resolve ``date_col="auto"`` and ``group_col="auto"`` into ``date_col_`` and ``group_col_``."""
        resolved = self._init_params.get("_resolved_columns") or auto_detect_columns(
            df, target_col, self.date_col, self.group_col, (self.offset_col, self.transform_ref)
        )
        self.date_col_, self.group_col_, self._pooled_group_term_, self.auto_detection_ = resolved
        self.group_routing_["group_col"] = self.group_col_

    #: <fixed_routes>
    def _fix_routes(self, df: pd.DataFrame, target_col: str) -> None:
        """Route every column once, on all the training rows, so that folds, candidates and refits compile alike.

        A candidate or a refit of ``strategy="select"`` takes the routes of the estimator it was cloned from.
        """
        locked = self._init_params.get("_bare_routes")
        if locked is not None:
            self.bare_routes_: Optional[Dict[str, Tuple[str, int]]] = locked
        elif self.auto_categorical:
            self.bare_routes_ = bare_column_routes(df.drop(columns=[target_col]), self.date_col_, self.max_cat_cardinality)
        else:
            self.bare_routes_ = None
    #: </fixed_routes>

    def _encode(self, frame: pd.DataFrame) -> pd.DataFrame:
        codec = getattr(self, "codec_", None)
        return codec.encode(frame) if codec is not None else frame

    def _decoded(self, frame: pd.DataFrame) -> pd.DataFrame:
        codec = getattr(self, "codec_", None)
        return codec.decode(frame) if codec is not None else frame

    def _expand_dot(self, formula: Any, view: pd.DataFrame, target_col: str) -> Any:
        """Replace a right-hand side ``.`` by the formula synthesized from the dtypes of the training columns."""

        def one(text: Any) -> Any:
            if not isinstance(text, str) or "~" not in text:
                return text
            lhs, rhs = text.split("~", 1)
            if rhs.strip() != ".":
                return text
            full = synthesize_tam_formula(
                view, target_col, group_col=self.group_col_, date_col=self.date_col_, offset_col=None,
                bare_routes=self.bare_routes_,
            )
            rhs = full.split("~", 1)[1].strip()
            return f"{lhs.strip()} ~ {rhs}" if lhs.strip() else f"~ {rhs}"

        return {head: one(text) for head, text in formula.items()} if isinstance(formula, dict) else one(formula)

    # --- the hooks of the base learners ------------------------------------------------------------------------------
    def _fit_single_stam(self, model: StaticTAM, df_tr: pd.DataFrame, df_va: Optional[pd.DataFrame]) -> StaticTAM:
        return fit_single_stam(model, df_tr, df_va, self.criterion, self.engine_kwargs)

    def _identical_compiled_formulas(
        self, bases: Sequence[str], mu_raw: str, sig_raw: Optional[str], view: pd.DataFrame, compile_kwargs: Mapping[str, Any]
    ) -> bool:
        return identical_compiled(bases, mu_raw, sig_raw, view, compile_kwargs)

    def _loss_name(self, y: pd.Series) -> str:
        name = _canonical_family(self.family)
        if name == "auto":
            return infer_family(y.to_numpy(float))
        return _FAMILY_TO_LOSS.get(name, name)

    #: <single_fit_formula>
    def _bases_for(self, df: pd.DataFrame, target_col: str) -> Tuple[str, ...]:
        """The bases of ``basis``; only ``"s"``, which leaves written terms as they are, for a formula without ``e()``."""
        from .registry import resolve_bases

        bases = resolve_bases(self.basis)
        if len(bases) < 2:
            return bases
        view = self._decoded(df)
        formula = self._formula_clean_
        if formula is None:
            formula = synthesize_tam_formula(
                view, target_col, group_col=self.group_col_, date_col=self.date_col_, offset_col=self.offset_col,
                bare_routes=self.bare_routes_,
            )
        else:
            formula = self._expand_dot(formula, view, target_col)
        protected = {c for c in (target_col, self.group_col_, self.date_col_, self.offset_col) if c}
        for text in formula.values() if isinstance(formula, dict) else [formula]:
            if not isinstance(text, str) or "~" not in text:
                return bases
            if self.promote == "continuous":
                text, _ = promote_continuous_terms(text, view, protected, self.date_col_, self.bare_routes_)
            terms = split_args_respecting_parentheses(text.split("~", 1)[1], delimiter="+")
            if any(_term_has_e(term.strip()) for term in terms):
                return bases
        return ("s",)
    #: </single_fit_formula>

    def _context(self, df: pd.DataFrame, target_col: str) -> _FitContext:
        loss_name = self._loss_name(df[target_col])
        from .registry import resolve_bases

        bases = self._bases_for(df, target_col)
        if self.refit_rounds > 0 and loss_name in ("huber", "student_t"):
            raise ValueError(f"refit_rounds > 0 refits the location by weighted least squares, which drops the {loss_name!r} loss.")
        return _FitContext(
            target_col=target_col, bases=bases, loss_name=loss_name,
            formula=self._formula_clean_, pooled_group_term=self._pooled_group_term_, group_col=self.group_col_,
            date_col=self.date_col_, offset_col=self.offset_col, criterion=self.criterion, engine_kwargs=self.engine_kwargs,
            taus=self.taus_, distributional=self.distributional, quantile_method=self.quantile_method,
            refit_rounds=self.refit_rounds, tail_family=self.tail_family, scale_guard=self.scale_guard,
            weighting=self.weighting, trim_ratio=self.trim_ratio,
            min_ls_samples=self.min_ls_samples, promote=self.promote, high_dim_strategy=self.high_dim_strategy,
            max_te_dim=self.max_te_dim, placement=getattr(self, "placement", "uniform"), decode=self._decoded, expand_formula=lambda f, v: self._expand_dot(f, v, target_col),
            fit_single=self._fit_single_stam, identical=self._identical_compiled_formulas,
            expectiles=self.expectiles_, single_fit=len(bases) < len(resolve_bases(self.basis)),
            bare_routes=self.bare_routes_,
        )

    # --- fit ---------------------------------------------------------------------------------------------------------
    #: <stam_fit>
    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray, Sequence[pd.DataFrame]],
        y: Optional[Any] = None,
        *,
        split: Any = None,
        dev_data: Optional[pd.DataFrame] = None,
        val_data: Optional[pd.DataFrame] = None,
        refit_on_full: Optional[bool] = None,
    ) -> "sTAM":
        """Fit the bases as ``strategy`` says.

        Args:
            X: Training frame (or array), or a list of frames: ``[fit, val]``, ``[fit, dev, val]`` (``"select"``), or
                the consecutive blocks of ``strategy="cv"``.
            y: Target when ``X`` is an array.
            split: How ``X`` is cut: shares (normalised) such as ``(80, 20)`` or ``(70, 15, 15)``, or for ``"cv"`` a
                number of folds or one share per fold. Time-ordered rows are cut on the sorted dates.
            dev_data: With ``val_data``, the frame on which the candidates of ``"select"`` learn their weights.
            val_data: Frame the blending weights are learned on, or the frame ``"select"`` judges on.
            refit_on_full: With ``val_data``: refit the learners on all the rows once the weights are learned. The
                weights then come from learners fitted without the rows shared with ``val_data``. ``None`` means ``True``
                for ``"holdout_refit"`` and for ``"select"`` on a single frame, ``False`` otherwise.

        Warns:
            ValidationOverlapWarning: ``val_data`` rows are also rows of ``X`` and the learners are not refitted; the
                weights are then fitted in sample. A row is identified by ``(date_col, group_col)`` when both are set, by
                ``date_col`` alone when only it is set, and otherwise by its values.

        If a base learner cannot be fitted, the formula is made simpler step by step (smaller bases, no interactions,
        linear terms, intercept only) and refitted; ``summary()["degradations"]`` lists the steps.
        """
        X, dev_data, val_data, blocks = resolve_frames(X, y, self.strategy, split, dev_data, val_data)
        self._reset()
        direct = not self.distributional and self.quantile_method in ("auto", "expectile")
        if direct and self.taus_ and not self._init_params.get("_is_clone"):
            warnings.warn(_DIRECT_EXPECTILE_MESSAGE, UserWarning, stacklevel=3)
        if self.strategy == "select":
            return self._fit_select(X, y, split, dev_data, val_data, refit_on_full)
        spec = parse_split(split, self.strategy, self.val_size, self.cv_folds)
        if refit_on_full and val_data is None:
            raise ValueError("refit_on_full=True needs val_data: the simplex weights are fitted on it.")

        df, target_col = self._normalize_input(X, y)
        self._resolve_auto(df, target_col)
        self._fix_routes(df, target_col)
        folds = None if blocks is None else block_folds(blocks, self.date_col_, self.ordered)
        overlap = None if val_data is None else self._shared_rows(df, val_data)
        df_fit = self._preprocess(df, target_col)
        val_fit = None if val_data is None else self._prepared(val_data, target_col, "validation")

        ctx = self._context(df_fit, target_col)
        if val_fit is not None:
            self._fit_with_validation(ctx, df_fit, val_fit, overlap, val_data, df, refit_on_full)
        elif len(ctx.bases) == 1:
            self._fit_all(ctx, df_fit, "none", "single_basis")
        else:
            strategy = self.strategy if self.strategy != "auto" else self._auto_strategy(df_fit, spec)
            if strategy == "cv":
                self._fit_cv(ctx, df_fit, spec if spec.folds else parse_split(None, "cv", None, self.cv_folds), folds)
            else:
                self._fit_holdout(ctx, df, spec, refit=strategy == "holdout_refit")
        return self

    def _preprocess(self, rows: pd.DataFrame, target_col: str) -> pd.DataFrame:
        """Fit the codes of the categories and the target transform on ``rows``, and give ``rows`` back on the model scale."""
        exclude = {c for c in (target_col, self.group_col_, self.date_col_, self.offset_col, self.transform_ref) if c}
        self.codec_ = _FrameCodec.fit(rows, exclude)
        self.units_ = self._small_target_units(rows, target_col)
        self.pipeline_ = _TargetPipeline(
            self.target_transform, self.transform_ref, self.transform_kwargs, self.scale_by_group, self.group_col_
        )
        if self.pipeline_.active:
            self.pipeline_.fit(self._encode(rows), target_col)
            self.transform_params_ = self.pipeline_.params
            self.global_scale_, self.group_scale_ = self.pipeline_.global_scale, self.pipeline_.group_scale
        return self._prepared(rows, target_col, "training")

    #: <small_target_units>
    def _small_target_units(self, rows: pd.DataFrame, target_col: str) -> Optional[Tuple[float, float]]:
        """``(centre, spread)`` of a Gaussian target of tiny variance, else ``None``.

        The ridge of the solver and the penalised intercept of a log-variance are not free of the units of the target: below
        ``_SMALL_VARIANCE`` the target is standardised. Offsets and transforms are in the units of the target, so they keep it.
        """
        formulas = self._formula_clean_.values() if isinstance(self._formula_clean_, dict) else [self._formula_clean_]
        if self.offset_col or self._transforms_target or any("offset(" in str(f) for f in formulas):
            return None
        if self.engine_kwargs.get("dist_kwargs", {}).get("target_transform", "none") != "none":
            return None
        if self._loss_name(rows[target_col]) != "l2":
            return None
        y = rows[target_col].to_numpy(float)
        variance = float(np.var(y))
        if not 0.0 < variance < _SMALL_VARIANCE:
            return None
        return float(np.mean(y)), float(np.sqrt(variance))
    #: </small_target_units>

    def _units(self) -> Tuple[float, float]:
        """``(centre, spread)`` of the model units; ``(0, 1)`` when the target is fitted as it is."""
        return getattr(self, "units_", None) or (0.0, 1.0)

    def _prepared(self, rows: pd.DataFrame, target_col: str, where: str) -> pd.DataFrame:
        """``rows`` encoded and on the model scale, with what :meth:`_preprocess` fitted."""
        encoded = self._encode(rows)
        if getattr(self, "units_", None) is not None and target_col in encoded.columns:
            centre, spread = self.units_
            return encoded.assign(**{target_col: (encoded[target_col].to_numpy(float) - centre) / spread})
        return self._to_model_frame(encoded, target_col, where) if self.pipeline_.active else encoded

    def _shared_rows(self, df: pd.DataFrame, other: pd.DataFrame) -> np.ndarray:
        """The rows of ``df`` that are also rows of ``other``; none when both were cut out of one frame by position."""
        if self._init_params.get("_parts_of_one_frame"):
            return np.zeros(len(df), dtype=bool)
        return validation_overlap_mask(df, other, self.date_col_, self.group_col_)

    def _reset(self) -> None:
        """Forget what an earlier fit left that this one may not set again."""
        self.cv_folds_used_: Optional[int] = None
        self.cv_fold_failures_: Dict[str, List[str]] = {}
        self.selection_scores_: Dict[str, float] = {}
        self.selection_split_sizes_: Dict[str, int] = {}
        self.selection_errors_: Dict[str, str] = {}
        self.refit_on_full_, self.n_val_overlap_ = False, 0
        self._edf_cache_: Any = None

    def _adopt(self, result: _FitResult, weights: _Weights, fitted_on: str, resolved: str) -> None:
        self.__dict__.update(result.attributes())
        self.aggregator_, self.weights_, self.group_weights_ = weights.aggregator, weights.weights, weights.group_weights
        self.weights_fitted_on_, self.strategy_resolved_ = fitted_on, resolved
        self._train_frame_ = result.train_frame
    #: </stam_fit>

    #: <stam_strategies>
    def _fit_all(self, ctx: _FitContext, df: pd.DataFrame, fitted_on: str, resolved: str) -> None:
        """Every learner on every row, with unit weights."""
        result = fit_learners(ctx, df)
        self._adopt(result, _Weights.unit(result), fitted_on, resolved)

    def _auto_strategy(self, df: pd.DataFrame, spec: SplitSpec) -> str:
        if (spec.folds is not None) or round(spec.val_share * shortest(df, self.group_col_)) < MIN_ROWS:
            return "cv"
        return "holdout_refit" if not (self.taus_ or self.expectiles_ or self.distributional) else "holdout"

    def _fit_holdout(self, ctx: _FitContext, raw: pd.DataFrame, spec: SplitSpec, refit: bool) -> None:
        """An internal holdout: the learners behind the weights see nothing of the validation rows, preprocessing included."""
        train, val, bypass = split_train_val(
            raw, ctx.target_col, ctx.loss_name, len(ctx.bases), spec.val_share, self.ordered, self.date_col_,
            self.random_state, None, group_col=self.group_col_,
        )
        train = self._preprocess(train, ctx.target_col)
        val = self._prepared(val, ctx.target_col, "validation")
        first = fit_learners(ctx, train, None if bypass else val)
        weights = weights_from_validation(ctx, first, val)
        resolved = "holdout_refit" if refit else "holdout"
        if not refit:
            self._adopt(first, weights, "internal_split" if first.n_val_ else "none", resolved)
            return
        final = fit_learners(ctx, self._preprocess(raw, ctx.target_col))
        check_carried(weights, final, self.distributional)
        final.n_val_ = first.n_val_
        self._adopt(final, weights, "internal_holdout_refit" if first.n_val_ else "none", resolved)

    def _fit_with_validation(
        self,
        ctx: _FitContext,
        df: pd.DataFrame,
        val: pd.DataFrame,
        overlap: np.ndarray,
        raw_val: pd.DataFrame,
        raw_df: pd.DataFrame,
        refit_on_full: Optional[bool],
    ) -> None:
        """Weights learned on ``val``; with a refit, the learners behind them never saw its rows."""
        refit = self.strategy == "holdout_refit" if refit_on_full is None else bool(refit_on_full)
        n_overlap = int(overlap.sum())
        self.refit_on_full_, self.n_val_overlap_ = refit, n_overlap
        if n_overlap and not refit:
            warnings.warn(
                ValidationOverlapWarning(
                    f"{n_overlap} of {len(val)} validation rows are also training rows; the simplex weights are "
                    "then fitted in sample. Pass refit_on_full=True to fit the weights out of sample."
                ),
                stacklevel=3,
            )
        everything = df
        if refit and self.strategy == "holdout_refit":
            new = ~self._shared_rows(raw_val, raw_df)
            everything = pd.concat([df, val.loc[new]], ignore_index=True)
        if not refit or (n_overlap == 0 and len(everything) == len(df)):
            self.refit_on_full_ = False
            result = fit_learners(ctx, df, val)
            fitted_on = "validation_in_sample" if n_overlap else "validation"
            self._adopt(result, weights_from_validation(ctx, result, val), fitted_on, "val_data")
            return
        clean = df.loc[~overlap]
        if len(clean) == 0:
            raise ValueError("refit_on_full=True: every training row is also a validation row.")
        first = fit_learners(ctx, clean, val)
        weights = weights_from_validation(ctx, first, val)
        final = fit_learners(ctx, everything, val if self.criterion == "grid" else None)
        check_carried(weights, final, self.distributional)
        final.n_val_ = first.n_val_
        self._adopt(final, weights, "validation_out_of_sample", "val_data")

    def _fit_cv(self, ctx: _FitContext, df: pd.DataFrame, spec: SplitSpec, folds: Optional[List[Any]]) -> None:
        df = df.reset_index(drop=True)
        final = fit_learners(ctx, df)
        weights, fitted_on, used = None, "none", None
        if not final.short_circuit_:
            if folds is None:
                folds = make_cv_folds(
                    df, ctx.target_col, ctx.loss_name, spec.folds, self.ordered, self.date_col_, self.random_state,
                    group_col=self.group_col_, embargo=self.cv_embargo, shares=spec.fold_shares,
                )
            weights, used, self.cv_fold_failures_ = out_of_fold_weights(ctx, final, df, folds)
        if weights is not None:
            final.n_val_, fitted_on = len(df), "cv_oof"
        elif not final.short_circuit_:
            reason = next((why[0] for why in self.cv_fold_failures_.values() if why), "no basis predicts every row")
            warnings.warn(
                "cross-validation produced no usable out-of-fold predictions, so no blending weights were learned: "
                f"unit weights are used as a fallback ({reason}).",
                UserWarning,
                stacklevel=3,
            )
        self.cv_folds_used_ = used
        self._adopt(final, weights or _Weights.unit(final), fitted_on, "cv")

    # --- select ------------------------------------------------------------------------------------------------------
    def _clone(self, strategy: str, parts_of_one_frame: bool = False) -> "sTAM":
        """An unfitted copy under ``strategy`` that keeps the columns ``date_col="auto"`` and ``group_col="auto"`` gave here."""
        model = type(self)(**{**self._init_params, "strategy": strategy})
        locked = (self.date_col_, self.group_col_, self._pooled_group_term_, self.auto_detection_)
        model._init_params = {
            **model._init_params, "_resolved_columns": locked, "_parts_of_one_frame": parts_of_one_frame, "_is_clone": True,
            "_bare_routes": self.bare_routes_,
        }
        return model
    #: </stam_strategies>

    def _fit_candidate(
        self, name: str, pool: pd.DataFrame, fit: pd.DataFrame, dev: Optional[pd.DataFrame], one_frame: bool
    ) -> "sTAM":
        """Candidate ``name`` fitted on the rows before ``val``; the holdout ones learn their weights on ``dev``."""
        model = self._clone(name, one_frame)
        if dev is not None and name in ("holdout", "holdout_refit"):
            return model.fit(fit, val_data=dev)
        return model.fit(pool)

    def _refit_winner(self, name: str, pool: pd.DataFrame, val: pd.DataFrame, full: pd.DataFrame, one_frame: bool) -> "sTAM":
        """The winner on all the rows; the holdout ones keep ``val`` as the rows their weights are learned on."""
        model = self._clone(name, one_frame)
        if name == "holdout_refit":
            return model.fit(pool, val_data=val, refit_on_full=True)
        if name == "holdout":
            return model.fit(pool, val_data=val)
        return model.fit(full)

    def _judge(self, model: "sTAM", val: pd.DataFrame, target_col: str, dispersion: Optional[float] = None) -> float:
        """The loss of ``model`` on ``val`` that matches the heads: CRPS (Brier for 0/1), pinball, or unit deviance."""
        if self.distributional:
            return float(np.mean(model.crps(val)))
        y = val[target_col].to_numpy(float)
        if self.taus_:
            q = model.predict_quantiles(val).to_numpy(float)
            return float(np.mean([pinball_loss(y, q[:, i], tau) for i, tau in enumerate(self.taus_)]))
        power = getattr(model, "power_", None) or 1.5
        if dispersion is None:
            dispersion = fitted_dispersion(model.location_models_)
        return float(
            np.mean(unit_deviance(y, model.predict_mean(val), family=model.family_, power=power, dispersion=dispersion))
        )

    def _fit_select(
        self, X: Any, y: Any, split: Any, dev: Optional[pd.DataFrame], val: Optional[pd.DataFrame], refit: Optional[bool]
    ) -> "sTAM":
        spec = parse_split(split, "select", self.val_size)
        df, target_col = self._normalize_input(X, y)
        self._resolve_auto(df, target_col)
        self._fix_routes(df, target_col)
        group = self.group_col_
        one_frame = val is None
        if one_frame:
            refit = True if refit is None else bool(refit)
            fit, dev, val = self._cut_for_selection(df, target_col, spec)
            full = df
        else:
            refit = bool(refit)
            fit, dev = self._unseen_parts(df, dev, val)
            full = pd.concat([f for f in (fit, dev, val) if f is not None], ignore_index=True)
        if dev is not None and shortest(dev, group) < MIN_ROWS:
            warnings.warn(f"select: the dev part holds fewer than {MIN_ROWS} rows; it is folded into the fit part.", UserWarning, stacklevel=3)
            fit, dev = pd.concat([fit, dev], ignore_index=True), None
        pool = fit if dev is None else pd.concat([fit, dev], ignore_index=True)
        sizes = {"fit": len(fit), **({} if dev is None else {"dev": len(dev)}), "val": len(val)}

        scores: Dict[str, float] = {}
        errors: Dict[str, str] = {}
        chosen: Optional[sTAM] = None
        if len(self._bases_for(df, target_col)) == 1:
            winner, resolved = "auto", "single_basis"
        elif shortest(val, group) < MIN_ROWS:
            winner, resolved = "cv", "select->cv"
        else:
            models: Dict[str, sTAM] = {}
            dispersion: Optional[float] = None  # that of the first candidate, so that all are judged by one deviance
            for name in self.select_candidates:
                try:
                    model = self._fit_candidate(name, pool, fit, dev, one_frame)
                    dispersion = fitted_dispersion(model.location_models_) if dispersion is None else dispersion
                    loss = self._judge(model, val, target_col, dispersion)
                    if not np.isfinite(loss):
                        raise ValueError("non-finite loss on the validation rows")
                    scores[name], models[name] = loss, model
                except Exception as exc:
                    errors[name] = str(exc)[:200]
            if not scores:
                raise RuntimeError(f"select: every candidate failed: {errors}")
            winner = min(scores, key=scores.get)
            chosen, resolved = models[winner], f"select->{winner}"
        if chosen is None:
            chosen = self._clone(winner).fit(full if refit else pool)
        elif refit:
            chosen = self._refit_winner(winner, pool, val, full, one_frame)
        keep = {"strategy": self.strategy, "_init_params": self._init_params}
        self.__dict__.update(chosen.__dict__)
        self.__dict__.update(keep)
        self.strategy_resolved_ = resolved
        self.refit_on_full_ = bool(refit) and resolved != "select->holdout"  # a holdout winner keeps val for its weights
        self.selection_scores_, self.selection_errors_, self.selection_split_sizes_ = scores, errors, sizes
        return self

    def _unseen_parts(
        self, fit: pd.DataFrame, dev: Optional[pd.DataFrame], val: pd.DataFrame
    ) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        """``fit`` and ``dev`` without the rows of the later parts, so that no candidate sees the rows it is judged on."""
        if dev is not None:
            dev = dev.loc[~self._shared_rows(dev, val)].reset_index(drop=True)
        seen = self._shared_rows(fit, val)
        if dev is not None:
            seen = seen | self._shared_rows(fit, dev)
        if seen.any():
            fit = fit.loc[~seen].reset_index(drop=True)
        if len(fit) == 0:
            raise ValueError("select: every training row is also a dev or validation row.")
        return fit, dev

    def _cut_for_selection(
        self, df: pd.DataFrame, target_col: str, spec: SplitSpec
    ) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], pd.DataFrame]:
        """``(fit, dev, val)`` of one frame; by default three parts, two when ``dev`` would be too small."""
        loss_name = self._context(df, target_col).loss_name

        def cut(frame: pd.DataFrame, share: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
            head, tail, _ = split_train_val(
                frame, target_col, loss_name, 2, share, self.ordered, self.date_col_, self.random_state, None,
                group_col=self.group_col_,
            )
            return head, tail

        def three(shares: Tuple[float, ...]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
            pool, val = cut(df, shares[2])
            fit, dev = cut(pool, shares[1] / (shares[0] + shares[1]))
            return fit, dev, val

        if spec.shares is None:
            parts = three((0.70, 0.15, 0.15))
            if shortest(parts[1], self.group_col_) >= MIN_ROWS:
                return parts
        elif len(spec.shares) == 3:
            return three(spec.shares)
        fit, val = cut(df, 0.2 if spec.shares is None else spec.val_share)
        return fit, None, val

    # --- predictions -------------------------------------------------------------------------------------------------
    @property
    def _transforms_target(self) -> bool:
        return self.target_transform != "none" or self.scale_by_group

    def _to_model_frame(self, frame: pd.DataFrame, target_col: str, where: str) -> pd.DataFrame:
        return self.pipeline_.to_model_frame(frame, target_col, where)

    def _group_factor(self, frame: pd.DataFrame, warn: bool) -> np.ndarray:
        return self.pipeline_.factor(frame, warn)

    def _training_scale_moment(self, df_new: pd.DataFrame, power: int) -> np.ndarray:
        """Per row, the mean of ``scale ** power`` over the training residual scales of the bases, under the weights of the
        point forecast in the group of the row; 0 where no basis has a weight."""

        def moment(weights: Mapping[str, float]) -> float:
            parts = [(w, float(self.homoscedastic_scale_.get(b, 0.0))) for b, w in weights.items() if w > 0.0]
            total = sum(w for w, _ in parts)
            return sum(w * v**power for w, v in parts) / total if total > 0.0 else 0.0

        out = np.full(len(df_new), moment(self.weights_["mean"]), dtype=float)
        groups = self._extract_groups(df_new)
        group_w = self.group_weights_.get("mean", {}) if groups is not None else {}
        if group_w:
            for g in pd.unique(groups):
                if g in group_w:
                    out[groups == g] = moment(group_w[g])
        return out

    def _moment_scale(self, df_new: pd.DataFrame, factor: np.ndarray) -> np.ndarray:
        """Scale of the transformed target (heteroscedastic head, else the weighted training residual scale)."""
        if self.distributional:
            return self._predict_scale(df_new) * factor
        return self._training_scale_moment(df_new, 1) * factor

    def _mean_correction(self) -> bool:
        """Whether the point forecast of a transformed target adds the correction for the spread on the model scale."""
        default = self.target_transform not in ("log", "log1p")
        return bool((self.transform_kwargs or {}).get("mean_correction", default))

    def _correction_scale(self, df_new: pd.DataFrame, factor: np.ndarray) -> np.ndarray:
        """The scale of the mean correction; for ``log`` and ``log1p`` its square is at most ten times the training residual variance."""
        sigma = self._moment_scale(df_new, factor)
        if self.target_transform not in ("log", "log1p"):
            return sigma
        variance = self._training_scale_moment(df_new, 2)
        return np.where(variance > 0.0, np.minimum(sigma, np.sqrt(_CORRECTION_VARIANCE_CAP * variance) * factor), sigma)

    def predict_mean(self, df_new: pd.DataFrame) -> np.ndarray:
        """Point forecast on the response scale.

        For ``log`` and ``log1p`` it is the back-transformed model-scale mean (``exp(mu)``, ``expm1(mu)``), unless
        ``transform_kwargs={"mean_correction": True}`` asks for the log-normal mean ``exp(mu + sigma^2 / 2)``. For ``asinh``,
        ``logit`` and ``boxcox`` the second-order correction of the mean is applied unless ``mean_correction`` is ``False``.
        """
        df_new = self._encode(df_new)
        if not self._transforms_target:
            mean = self._z_predict_mean(df_new)
            if getattr(self, "units_", None) is None:
                return mean
            return self.units_[0] + self.units_[1] * mean
        ref, factor = self.pipeline_.row_context(df_new)
        mu_z = self._z_predict_mean(df_new) * factor
        sigma_z = None
        if self.target_transform in MOMENT_TRANSFORMS and self._mean_correction():
            sigma_z = self._correction_scale(df_new, factor)
        return mean_to_response(mu_z, sigma_z, ref, self.target_transform, self.transform_params_)

    def predict_quantiles(self, df_new: pd.DataFrame, taus: Optional[Sequence[float]] = None) -> pd.DataFrame:
        """Conditional quantiles on the response scale (non-crossing)."""
        df_new = self._encode(df_new)
        q = self._z_predict_quantiles(df_new, taus)
        if not self._transforms_target:
            if getattr(self, "units_", None) is not None:
                q = self.units_[0] + self.units_[1] * q
            return q
        ref, factor = self.pipeline_.row_context(df_new)
        return pd.DataFrame(self.pipeline_.response_matrix(q.to_numpy(dtype=float), ref, factor), index=q.index, columns=q.columns)

    def predict_quantile(self, df_new: pd.DataFrame, tau: Union[float, Sequence[float]]) -> np.ndarray:
        """Quantiles on the response scale, as ``StaticTAM.predict_quantile``: ``(n,)`` for a level, ``(n, k)`` for ``k`` levels."""
        scalar = bool(np.isscalar(tau))
        levels = [float(tau)] if scalar else [float(t) for t in tau]
        unique = sorted(set(levels))
        table = self.predict_quantiles(df_new, taus=unique).to_numpy(dtype=float)
        stacked = table[:, [unique.index(level) for level in levels]]
        return stacked[:, 0] if scalar else stacked

    def predict_expectiles(self, df_new: pd.DataFrame, taus: Optional[Sequence[float]] = None) -> pd.DataFrame:
        """Conditional expectiles on the response scale (non-crossing), one column ``e_XX`` per level.

        They come from the direct fits when those hold every level asked for (``expectiles=``, or ``quantiles=`` with
        ``distributional=False``), else they are derived from the predictive distribution (``distributional=True``).
        ``taus`` defaults to ``expectiles``, else to the quantile levels.
        """
        self._check_fitted()
        levels = [float(t) for t in (taus if taus is not None else self.expectiles_ or self.taus_)]
        if not levels:
            raise ValueError(
                "predict_expectiles needs levels in (0, 1) and none is configured: pass taus=..., or fit with "
                "expectiles=... or distributional=True."
            )
        if any(not 0.0 < t < 1.0 for t in levels):
            raise ValueError(f"predict_expectiles needs levels in (0, 1); got {levels}.")
        df_new = self._encode(df_new)
        unique = sorted(set(levels))
        fitted = getattr(self, "expectile_levels_", ())
        if all(t in fitted for t in unique):
            matrix = self._z_direct_expectiles(df_new, unique)
            if self._transforms_target:
                ref, factor = self.pipeline_.row_context(df_new)
                matrix = self.pipeline_.response_matrix(matrix, ref, factor)
        elif self.distributional:
            if self._transforms_target:
                ref, factor = self.pipeline_.row_context(df_new)
                to_response = lambda z: self.pipeline_.response_matrix(z, ref, factor)  # noqa: E731
            else:
                to_response = lambda z: z  # noqa: E731
            matrix = self._z_derived_expectiles(df_new, unique, to_response)
        else:
            raise ValueError(
                f"No expectile fit for the levels {unique}: fit with expectiles=..., or with distributional=True to derive them."
            )
        centre, spread = self._units()
        matrix = centre + spread * matrix
        return pd.DataFrame(
            {_EXPECTILE_PREFIX + tau_col(t)[2:]: matrix[:, unique.index(t)] for t in levels}, index=df_new.index
        )

    def _predict_scale_response(self, df_new: pd.DataFrame) -> np.ndarray:
        sigma = self._predict_scale(df_new)
        if not self._transforms_target:
            return sigma * self._units()[1] if getattr(self, "units_", None) is not None else sigma
        ref, factor = self.pipeline_.row_context(df_new)
        mu_z = self._z_predict_mean(df_new) * factor if self.target_transform in MOMENT_TRANSFORMS else None
        return scale_to_response(mu_z, sigma * factor, ref, self.target_transform, self.transform_params_)

    def predict(self, df_new: pd.DataFrame) -> pd.DataFrame:
        df_new = self._encode(df_new)
        out = pd.DataFrame(index=df_new.index)
        if self.mean:
            out["y_pred"] = self.predict_mean(df_new)
        if self.taus_:
            qdf = self.predict_quantiles(df_new, self.taus_)
            for c in qdf.columns:
                out[c] = qdf[c]
        if self.distributional:
            out["sigma"] = self._predict_scale_response(df_new)
        return out

    def cdf(self, df_new: pd.DataFrame, y: Any = None) -> np.ndarray:
        """Predictive distribution function ``F(y | x)`` on the response scale.

        ``y`` defaults to the target column of ``df_new``.
        """
        df_new = self._encode(df_new)
        if y is None:
            y = df_new[self.target_col_].to_numpy(dtype=float)
        if not self._transforms_target:
            if getattr(self, "units_", None) is not None:
                y = (np.asarray(y, dtype=float) - self.units_[0]) / self.units_[1]
            return self._z_cdf(df_new, y)
        y_arr = np.broadcast_to(np.asarray(y, dtype=float), (len(df_new),)).astype(float)
        ref, factor = self.pipeline_.row_context(df_new)
        below = np.zeros(len(df_new), dtype=bool)
        above = np.zeros(len(df_new), dtype=bool)
        if self.target_transform == "log":
            below = y_arr + self.transform_params_.get("shift", 0.0) <= 0.0
        elif self.target_transform == "log1p":
            below = y_arr <= -1.0
        elif self.target_transform == "logit":
            low, high = self.transform_params_["bounds"]
            below, above = y_arr <= low, y_arr >= high
        elif self.target_transform == "boxcox":
            below = y_arr + self.transform_params_["shift"] <= 0.0
        valid = ~(below | above)
        out = np.zeros(len(df_new), dtype=float)
        out[above] = 1.0
        if valid.any():
            ref_valid = None if ref is None else ref[valid]
            z = to_model_scale(y_arr[valid], ref_valid, self.target_transform, self.transform_params_) / factor[valid]
            out[valid] = self._z_cdf(df_new.iloc[np.flatnonzero(valid)], z)
        return out

    def crps(self, df_new: pd.DataFrame, y: Any = None) -> np.ndarray:
        """Continuous ranked probability score on the response scale (from the mapped 19-quantile grid).

        ``y`` defaults to the target column of ``df_new``.
        """
        df_new = self._encode(df_new)
        if y is None:
            y = df_new[self.target_col_].to_numpy(dtype=float)
        if not self._transforms_target:
            if getattr(self, "units_", None) is not None:
                centre, spread = self.units_
                return spread * self._z_crps(df_new, (np.asarray(y, dtype=float) - centre) / spread)
            return self._z_crps(df_new, y)
        y_arr = np.broadcast_to(np.asarray(y, dtype=float), (len(df_new),)).astype(float)
        ref, factor = self.pipeline_.row_context(df_new)
        grids = {
            b: self.pipeline_.response_matrix(self._param_q_grid(b, df_new, CRPS_TAUS_19), ref, factor)
            for b in self._active_bases("distributional")
        }
        return self._blend_crps(grids, y_arr, df_new)

    def anomaly_score(self, df_new: pd.DataFrame) -> pd.DataFrame:
        """Abnormality of each observation of ``df_new`` against its predictive distribution (needs the target column).

        ``z_score`` is the exact normal score of the probability integral transform, ``norm.ppf(clip(F(y), 1e-12, 1 - 1e-12))``;
        ``tail_pvalue`` is ``2 min(F, 1 - F)`` and ``anomaly_score`` its surprisal ``-log``.
        """
        if not self.distributional:
            raise RuntimeError("anomaly_score() needs a distributional sTAM (distributional=True).")
        df_new = self._encode(df_new)
        pit = np.clip(self.cdf(df_new), 1e-12, 1.0 - 1e-12)
        z_score = stats.norm.ppf(pit)
        tail_pvalue = np.clip(2.0 * np.minimum(pit, 1.0 - pit), 1e-9, 1.0)
        return pd.DataFrame(
            {
                "predicted_median": self.predict_quantile(df_new, 0.5),
                "z_score": z_score,
                "tail_pvalue": tail_pvalue,
                "anomaly_score": -np.log(tail_pvalue),
                "side": np.where(z_score >= 0.0, "over", "under"),
            },
            index=df_new.index,
        )

    # The hooks ConformalDistributionalTAM reads. A sTAM works on the response scale throughout, so the "model scale" of the
    # conformal code is the response scale and the two conversions are the identity.
    def _mu_sigma(self, df_new: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        df_new = self._encode(df_new)
        return self.predict_mean(df_new), self._predict_scale_response(df_new)

    @staticmethod
    def _to_model_scale(y: Any) -> np.ndarray:
        return np.asarray(y, dtype=float)

    @staticmethod
    def _from_model_scale(z: Any, quantity: str = "the back-transformed values") -> np.ndarray:
        return np.asarray(z, dtype=float)

    def decompose(self, df_new: pd.DataFrame, head: str = "mu") -> pd.DataFrame:
        """One ``effect_<term>`` column per formula term and the ``intercept``, for the mean or the scale head."""
        df_new = self._encode(df_new)
        if head not in ("mu", "sigma"):
            raise ValueError(f"head must be 'mu' or 'sigma', got {head!r}")
        if head == "sigma":
            if self.scale_mode_ != "heteroscedastic":
                raise RuntimeError("Scale decomposition is only available when scale_mode_ == 'heteroscedastic'.")
            w_key, term_maps, exact = "distributional", self.scale_term_group_maps_, False
            models = {b: m._scale_submodel_ for b, m in self.dist_models_.items()}
        else:
            w_key, term_maps, exact = "mean", self.term_group_maps_, self.loss_name_ in _L2_LIKE
            models = self.location_models_

        out = pd.DataFrame(index=df_new.index)
        groups = self._extract_groups(df_new)
        if groups is not None:
            out[self.group_col_] = groups
        group_w = self.group_weights_.get(w_key, {}) if groups is not None else {}
        global_w = self.weights_[w_key]
        intercept = np.zeros(len(df_new), dtype=float)
        effects: Dict[str, np.ndarray] = {}
        for b in self._active_bases(w_key):
            weight = np.full(len(df_new), float(global_w.get(b, 0.0)), dtype=float)
            if group_w:
                for g in pd.unique(groups):
                    weight[groups == g] = float(group_w.get(g, global_w).get(b, 0.0))
            if not np.any(weight > 0.0):
                continue
            parts = models[b].decompose_prediction(df_new)
            if "effect_offset" in parts.columns:
                intercept += weight * parts["effect_offset"].to_numpy(dtype=float)
            for term, columns in term_maps[b].items():
                total = sum((parts[c].to_numpy(dtype=float) for c in columns if c in parts.columns), np.zeros(len(df_new)))
                effects[term] = effects.get(term, 0.0) + weight * total
        centre, spread = self._units() if head == "mu" else (0.0, 1.0)
        out["intercept"] = centre + spread * intercept
        for term, values in effects.items():
            out[f"effect_{term}"] = spread * values
        out.attrs.update(exact_additive=exact, head=head, target_transform=self.target_transform)
        return out

    # --- reports -----------------------------------------------------------------------------------------------------
    def _check_fitted(self) -> None:
        if not hasattr(self, "location_models_"):
            raise RuntimeError("The model must be fitted first.")

    #: <edf>
    def edf(self, df: Optional[pd.DataFrame] = None, *, by_term: bool = False) -> Union[float, Dict[str, Dict[str, float]]]:
        """Effective degrees of freedom of the point forecast: the sum of the leverages, averaged over the groups.

        The value of a blend is the sum of the values of its bases under the weights of the point forecast. With
        ``by_term=True`` the result is ``{basis: {term: value}}``, whose terms sum to the value of the basis. Without ``df``
        the training rows are used; they are kept in memory only, so a saved model needs ``df`` unless ``edf()`` was called
        before saving.
        """
        self._check_fitted()
        if df is None:
            if self._edf_cache_ is None:
                if getattr(self, "_train_frame_", None) is None:
                    raise RuntimeError("The training rows are not kept in a saved model: pass df.")
                self._edf_cache_ = self._edf_of(self._train_frame_)
            parts = self._edf_cache_
        else:
            parts = self._edf_of(self._encode(df).assign(**{self.target_col_: 0.0}))  # the leverage does not depend on the target
        if by_term:
            return {b: dict(terms) for b, terms in parts.items()}
        per_group = list(self.group_weights_.get("mean", {}).values()) or [self.weights_["mean"]]
        totals = {b: sum(terms.values()) for b, terms in parts.items()}
        return float(np.mean([sum(w.get(b, 0.0) * totals[b] for b in totals) / sum(w.values()) for w in per_group]))

    def _edf_of(self, frame: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        grouped = self.group_col_ is not None and self.group_col_ in frame.columns
        n_groups = frame[self.group_col_].nunique() if grouped else 1
        out: Dict[str, Dict[str, float]] = {}
        for b, model in self.location_models_.items():
            names, values = model._effect_leverage(frame)
            owner = {column: term for term, columns in self.term_group_maps_[b].items() for column in columns}
            terms: Dict[str, float] = {}
            for name, value in zip(names, values):
                term = owner.get(f"effect_{name}", "intercept" if name == "offset" else name)
                terms[term] = terms.get(term, 0.0) + float(value) / n_groups
            out[b] = terms
        return out
    #: </edf>

    def __getstate__(self) -> Dict[str, Any]:
        state = dict(self.__dict__)
        state.pop("_train_frame_", None)
        return state

    def _total_params(self) -> int:
        learners = {id(m): m for m in self.location_models_.values()}  # bases that compile alike share one learner
        return sum(int(m.coefficients_.shape[1]) for m in learners.values())

    def _repr_fields(self) -> str:
        from .registry import resolve_bases

        text = f"basis={'|'.join(resolve_bases(self.basis))!r}"
        fitted = hasattr(self, "location_models_")
        label = self.strategy
        if fitted and self.strategy == "auto":
            label = f"auto->{self.strategy_resolved_}"
        elif fitted and self.strategy == "select":
            label = self.strategy_resolved_
        text += f", strategy={label!r}, fitted={fitted}"
        return text + (f", n_train={self.n_train_}, params={self._total_params()}" if fitted else "")

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._repr_fields()})"

    def describe(self) -> str:
        """A readable report of the fitted model."""
        self._check_fitted()
        heads = [name for name, on in (("mean", self.mean), (f"quantiles {list(self.taus_)}", bool(self.taus_)),
                                       (f"expectiles {list(self.expectiles_)}", bool(self.expectiles_)),
                                       ("distributional", self.distributional)) if on]
        prefixed = self.strategy == "select" and self.strategy_resolved_.startswith("select->")
        label = self.strategy_resolved_ if prefixed else f"{self.strategy} -> {self.strategy_resolved_}"
        lines = [
            f"method:      static ({self.family_}, {self.criterion})",
            f"strategy:    {label} (weights fitted on: {self.weights_fitted_on_})",
            f"bases:       {', '.join(self.bases_)}",
            "formula:",
            *[f"  [{b}] {text}" for b, text in self.compiled_formulas_.items() if b in self.location_models_],
            f"rows:        n_train={self.n_train_}, n_val={self.n_val_}",
            f"heads:       {', '.join(heads)}; scale: {self.scale_mode_}",
        ]
        lines.append("weights:")
        lines += [f"  {head}: " + ", ".join(f"{b}={w:.3f}" for b, w in ws.items()) for head, ws in self.weights_.items()]
        if self.group_weights_:
            lines.append("  (one set of weights per group)")
        if self.selection_scores_:
            lines.append("selection scores (lower is better), rows " + str(self.selection_split_sizes_) + ":")
            lines += [f"  {name}: {value:.6g}" for name, value in sorted(self.selection_scores_.items(), key=lambda kv: kv[1])]
        lines += [f"degradation: basis {d['basis']}: {d['step']} ({d['reason']})" for d in self.degradations_]
        notes = [f"basis {b} failed: {why[:120]}" for b, why in self.failed_bases_.items()]
        notes += [f"candidate {name} failed: {why}" for name, why in self.selection_errors_.items()]
        notes += [f"cross-validation fold failures ({b}): {len(why)}" for b, why in self.cv_fold_failures_.items()]
        if self.n_val_overlap_ and not self.refit_on_full_:
            notes.append(f"{self.n_val_overlap_} validation rows are training rows: the weights are fitted in sample")
        lines += [f"warning:     {note}" for note in notes]
        return "\n".join(lines)

    def _scale_guard_summary(self) -> Dict[str, Any]:
        applicable = self.scale_mode_ == "heteroscedastic"
        info: Dict[str, Any] = {"enabled": self.scale_guard, "applicable": applicable}
        if self.scale_guard and applicable:
            tiny = np.finfo(float).tiny
            info["bases"] = {
                b: {
                    "eta_range": [float(np.log(max(g.lower, tiny))), float(np.log(max(g.upper, tiny)))],
                    "clipped_share_last_predict": g.last_clipped_share,
                    "train_clamp_row_share": getattr(g, "clamp_share", 0.0),
                    "train_clamp_cap_hit": getattr(g, "clamp_share", 0.0) > 0.0,
                    "constant_fallback": getattr(g, "constant_fallback", False),
                    "fallback_reason": getattr(g, "fallback_reason", None),
                }
                for b, g in self.scale_guards_.items()
                if b in self.location_models_
            }
        return info

    def _first_compile_report(self) -> Dict[str, Any]:
        """The compile report of the first basis that was fitted (the router does not depend on the basis)."""
        return next(iter(self.compile_reports_.values()), {})

    def summary(self) -> Dict[str, Any]:
        """Description of the fit.

        ``total_params`` is the sum over the base learners of the number of coefficients of each (the second axis of the
        fitted ``coefficients_``); a learner shared by several bases is counted once. ``weighted_edf`` is ``None``; see :meth:`edf`.
        """
        res = {
            "method": "static",
            "basis": self.basis,
            "bases": self.bases_,
            "family": self.family_,
            "criterion": self.criterion,
            "placement": getattr(self, "placement", "uniform"),
            "formula": self.formula_,
            "n_train": self.n_train_,
            "n_val": self.n_val_,
            "scale_mode": self.scale_mode_,
            "scale_guard": self._scale_guard_summary(),
            "promote": self.promote,
            "promoted_terms": list(self.promoted_terms_),
            "target_transform": self.target_transform,
            "transform_ref": self.transform_ref,
            "transform_params": dict(getattr(self, "transform_params_", {})),
            "scale_by_group": self.scale_by_group,
            "strategy": self.strategy,
            "strategy_resolved": self.strategy_resolved_,
            "refit_on_full": self.refit_on_full_,
            "cv_folds_used": self.cv_folds_used_,
            "cv_fold_failures": {k: list(v) for k, v in self.cv_fold_failures_.items()},
            "selection_scores": dict(self.selection_scores_),
            "selection_split_sizes": dict(self.selection_split_sizes_),
            "selection_errors": dict(self.selection_errors_),
            "weights_fitted_on": self.weights_fitted_on_,
            "n_val_overlap": self.n_val_overlap_,
            "short_circuit": self.short_circuit_,
            "inferred_terms": list(self._first_compile_report().get("inferred_terms", [])),
            "clamped_d": list(self._first_compile_report().get("clamped_d", [])),
            "group_routing": dict(self.group_routing_),
            "auto_detection": {k: dict(v) for k, v in self.auto_detection_.items()},
            "degradations": [dict(entry) for entry in self.degradations_],
            "quantile_method": self.quantile_method_,
            "weights": self.weights_,
            "total_params": self._total_params(),
            "weighted_edf": None,
            "expectiles": list(self.expectiles_),
            "tweedie_power": getattr(self, "power_", None),
            "target_units": None if getattr(self, "units_", None) is None else {"centre": self.units_[0], "spread": self.units_[1]},
        }
        if self.group_weights_:
            res["group_weights"] = self.group_weights_
        return res
