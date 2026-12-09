# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""What happens to the frames before any base learner sees them: column codes, ``"auto"`` columns and target transforms."""

from __future__ import annotations

import warnings
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..model.statistics.estimation import _target_transform as _engine_transform
from ._transforms import (
    PARAMETRIC_TRANSFORMS,
    REFERENCE_TRANSFORMS,
    check_domain,
    to_model_scale,
    to_response_scale,
)

#: Transforms whose parameters the engine module estimates on the training target.
_ENGINE_TRANSFORMS = ("log", "log1p") + PARAMETRIC_TRANSFORMS


class _FrameCodec:
    """Reversible map of string, ``Categorical`` and ``bool`` columns to integer codes.

    Fitted on the training rows only. A level the training rows never held, and a missing value, get the code ``-1``, so
    the ``unseen`` rule of the ``c()`` term applies to it. An ordered Categorical keeps the order of its categories.
    ``encode`` leaves a column that is already numeric alone, so it can be applied twice.
    """

    def __init__(self, maps: Dict[str, Dict[str, Any]]) -> None:
        self.maps = maps

    @classmethod
    def fit(cls, df: pd.DataFrame, exclude: Sequence[str]) -> "_FrameCodec":
        maps: Dict[str, Dict[str, Any]] = {}
        for col in df.columns:
            if col in exclude:
                continue
            series = df[col]
            if pd.api.types.is_bool_dtype(series.dtype):
                maps[col] = {"kind": "bool"}
            elif isinstance(series.dtype, pd.CategoricalDtype):
                maps[col] = {
                    "kind": "categorical",
                    "categories": list(series.dtype.categories),
                    "ordered": bool(series.dtype.ordered),
                }
            elif pd.api.types.is_object_dtype(series.dtype) or pd.api.types.is_string_dtype(series.dtype):
                levels = sorted(pd.unique(series.dropna()).tolist(), key=str)
                maps[col] = {"kind": "string", "categories": levels}
        return cls(maps)

    def _is_raw(self, column: str, dtype: Any) -> bool:
        """Whether a column of this dtype still has to be turned into codes."""
        if self.maps[column]["kind"] == "bool":
            return bool(pd.api.types.is_bool_dtype(dtype))
        return isinstance(dtype, pd.CategoricalDtype) or not pd.api.types.is_numeric_dtype(dtype)

    def encode(self, frame: pd.DataFrame) -> pd.DataFrame:
        todo = [c for c in self.maps if c in frame.columns and self._is_raw(c, frame[c].dtype)]
        if not todo:
            return frame
        out = frame.copy()
        for col in todo:
            entry = self.maps[col]
            series = out[col]
            if entry["kind"] == "bool":
                out[col] = series.astype(np.int64)
                continue
            lookup = {level: i for i, level in enumerate(entry["categories"])}
            codes = series.astype(object).map(lookup)
            out[col] = codes.fillna(-1).astype(np.int64)
        return out

    def decode(self, frame: pd.DataFrame) -> pd.DataFrame:
        todo = [c for c in self.maps if c in frame.columns]
        if not todo:
            return frame
        out = frame.copy()
        for col in todo:
            entry = self.maps[col]
            series = out[col]
            if entry["kind"] == "bool":
                if not pd.api.types.is_bool_dtype(series.dtype):
                    out[col] = series.to_numpy() != 0
                continue
            if not pd.api.types.is_numeric_dtype(series.dtype) or isinstance(series.dtype, pd.CategoricalDtype):
                continue
            codes = series.to_numpy(dtype=np.int64)
            if entry["kind"] == "categorical":
                out[col] = pd.Categorical.from_codes(codes, categories=entry["categories"], ordered=entry["ordered"])
            else:
                values = np.array([*entry["categories"], None], dtype=object)
                out[col] = values[codes]
        return out


def _detect_group(
    df: pd.DataFrame, target_col: str, date_col: Optional[str], reserved: Sequence[Optional[str]]
) -> Tuple[Optional[str], Dict[str, Any], Optional[str]]:
    if date_col is None or date_col not in df.columns:
        return None, {"detected": None, "reason": "no date column: a panel cannot be detected"}, None
    if not df[date_col].duplicated().any():
        return None, {"detected": None, "reason": "the dates are unique, so there is no panel"}, None
    skip = {c for c in (target_col, date_col, *reserved) if c}
    candidates = []
    for col in df.columns:
        if col in skip:
            continue
        dtype = df[col].dtype
        kind_ok = (
            isinstance(dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
            or (pd.api.types.is_integer_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype))
        )
        if kind_ok and 2 <= df[col].nunique(dropna=True) and not df.duplicated([col, date_col]).any():
            candidates.append(col)
    if len(candidates) > 1:
        raise ValueError(
            f"group_col='auto' found several columns that make ({date_col!r}, column) unique: {candidates}. "
            "Name the group column with group_col=."
        )
    if not candidates:
        return None, {"detected": None, "reason": f"no column makes (column, {date_col!r}) unique"}, None
    g = candidates[0]
    counts = df[g].value_counts()
    lo, hi = int(counts.min()), int(counts.max())
    n_design = len([c for c in df.columns if c not in skip and c != g])
    need = max(100, 5 * n_design)
    entry = {"candidate": g, "min_len": lo, "max_len": hi, "n_groups": int(len(counts)), "required_min_len": need}
    if lo / hi >= 0.8 and lo >= need:
        entry.update(detected=g, reason=f"({g!r}, {date_col!r}) is unique and the groups are balanced")
        return g, entry, None
    why = "the groups are unbalanced (shortest / longest < 0.8)" if lo / hi < 0.8 else f"the shortest group has {lo} rows (< {need})"
    entry.update(detected=None, reason=f"pooled: {why}; {g!r} enters as c({g}, unseen='mean')")
    return None, entry, g


def auto_detect_columns(
    df: pd.DataFrame,
    target_col: str,
    date_col: Optional[str],
    group_col: Optional[str],
    reserved: Sequence[Optional[str]],
) -> Tuple[Optional[str], Optional[str], Optional[str], Dict[str, Any]]:
    """Resolve ``date_col="auto"`` and ``group_col="auto"``: ``(date_col, group_col, pooled_group_term, report)``.

    ``date_col`` is the single ``datetime64`` column. ``group_col`` is looked for only when the dates repeat: it is the
    column ``g`` (string, category or integer) for which ``(g, date_col)`` is unique, and it is accepted when the
    shortest group holds at least 80% of the rows of the longest and at least ``max(100, 5 * D)`` rows, ``D`` being the
    number of feature columns. Otherwise the model stays pooled and ``g`` becomes a ``c(g, unseen='mean')`` term.
    """
    report: Dict[str, Any] = {}
    if date_col == "auto":
        found = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c].dtype)]
        if len(found) != 1:
            raise ValueError(
                "date_col='auto' needs exactly one datetime column; found "
                + (", ".join(map(repr, found)) if found else "none")
                + ". Name the column with date_col=."
            )
        date_col = found[0]
        report["date_col"] = {"detected": date_col, "reason": "the only datetime64 column"}
    pooled = None
    if group_col == "auto":
        group_col, entry, pooled = _detect_group(df, target_col, date_col, reserved)
        report["group_col"] = entry
    return date_col, group_col, pooled, report


class _TargetPipeline:
    """The target transform and ``scale_by_group``: fitted on the training rows, applied and undone around the model."""

    def __init__(
        self,
        transform: str,
        ref_col: Optional[str],
        kwargs: Optional[Dict[str, Any]],
        scale_by_group: bool,
        group_col: Optional[str],
    ) -> None:
        self.transform = transform
        self.ref_col = ref_col
        self.kwargs = kwargs
        self.scale_by_group = scale_by_group
        self.group_col = group_col
        self.params: Dict[str, Any] = {}
        self.global_scale = 1.0
        self.group_scale: Dict[Any, float] = {}

    @property
    def active(self) -> bool:
        return self.transform != "none" or self.scale_by_group

    def reference(self, frame: pd.DataFrame, where: str) -> Optional[np.ndarray]:
        """The reference column of ``frame`` as an array, or ``None`` when the transform has no reference."""
        if self.transform not in REFERENCE_TRANSFORMS:
            return None
        if self.ref_col not in frame.columns:
            raise ValueError(f"transform_ref {self.ref_col!r} is not a column of the {where} data.")
        return frame[self.ref_col].to_numpy(dtype=float)

    def check(self, y: np.ndarray, ref: Optional[np.ndarray], where: str) -> None:
        """``check_domain``, except that a ``log`` with a ``shift`` needs ``y + shift > 0`` (the engine checks it on the training target)."""
        shift = float((self.kwargs or {}).get("shift", 0.0)) if self.transform == "log" else 0.0
        if shift:
            if int(np.sum(~(np.asarray(y, dtype=float) + shift > 0.0))):
                raise ValueError(f"target_transform='log' with shift={shift:g} needs y + shift > 0; some {where} row(s) are not.")
            return
        check_domain(y, ref, self.transform, where)

    def fit(self, df: pd.DataFrame, target_col: str) -> "_TargetPipeline":
        """Check the transform on the training rows and fix its parameters and the group factors from them."""
        if self.ref_col is not None and self.ref_col == target_col:
            raise ValueError("transform_ref must not be the target column.")
        ref = self.reference(df, "training")
        y = df[target_col].to_numpy(dtype=float)
        self.check(y, ref, "training")
        self.params = (
            _engine_transform.estimate_params(self.transform, y, self.kwargs) if self.transform in _ENGINE_TRANSFORMS else {}
        )
        z = to_model_scale(y, ref, self.transform, self.params)
        finite = np.abs(z[np.isfinite(z)])
        scale = float(finite.mean()) if finite.size else 1.0
        self.global_scale = scale if scale > 0.0 else 1.0
        self.group_scale = {}
        if self.scale_by_group:
            if self.group_col is None or self.group_col not in df.columns:
                raise ValueError(f"scale_by_group=True needs the group column {self.group_col!r} in the training data.")
            per_group = pd.Series(np.abs(z)).groupby(df[self.group_col].to_numpy()).mean()
            self.group_scale = {g: (float(v) if np.isfinite(v) and v > 0.0 else self.global_scale) for g, v in per_group.items()}
        return self

    def factor(self, frame: pd.DataFrame, warn: bool) -> np.ndarray:
        """Per-row factor the transformed target is divided by (1 without ``scale_by_group``)."""
        if not self.scale_by_group:
            return np.ones(len(frame), dtype=float)
        if self.group_col not in frame.columns:
            raise ValueError(f"scale_by_group=True needs the group column {self.group_col!r} in the data.")
        keys = frame[self.group_col]
        factor = keys.map(self.group_scale)
        unseen = factor.isna().to_numpy()
        if unseen.any() and warn:
            levels = sorted({str(k) for k in keys[unseen]})[:5]
            warnings.warn(
                f"unseen group level(s) {levels} in {self.group_col!r}: the global scale factor is used for them.",
                UserWarning,
                stacklevel=4,
            )
        return factor.fillna(self.global_scale).to_numpy(dtype=float)

    def to_model_frame(self, frame: pd.DataFrame, target_col: str, where: str) -> pd.DataFrame:
        ref = self.reference(frame, where)
        y = frame[target_col].to_numpy(dtype=float)
        self.check(y, ref, where)
        z = to_model_scale(y, ref, self.transform, self.params) / self.factor(frame, warn=False)
        out = frame.copy()
        out[target_col] = z
        return out

    def row_context(self, df_new: pd.DataFrame) -> Tuple[Optional[np.ndarray], np.ndarray]:
        """``(ref, factor)`` of the rows to predict: the reference column and the group factor."""
        ref = self.reference(df_new, "prediction")
        if ref is not None:
            check_domain(np.zeros(len(ref)), ref, self.transform, "prediction")
        return ref, self.factor(df_new, warn=True)

    def response_matrix(self, z_matrix: np.ndarray, ref: Optional[np.ndarray], factor: np.ndarray) -> np.ndarray:
        column_ref = None if ref is None else ref[:, None]
        return to_response_scale(z_matrix * factor[:, None], column_ref, self.transform, self.params)
