# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Trait-based structural formula compiler for the unified TAM API."""

from __future__ import annotations

import itertools
import re
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..common.utils import split_args_respecting_parentheses

SEPARABLE_BASES = {"s", "f", "p", "w"}
# Basis tokens that compile like another basis, with the non-cyclic ``e()`` terms placed at quantiles of the feature.
QUANTILE_TWINS = {"sq": "s", "wq": "w"}
MULTIVARIATE_BASES = {"n", "rbf", "pspec", "kan", "t", "lt"}
_SMOOTH_ONLY_KWARGS = {
    "d", "k", "cyclic", "period", "bounds", "m", "deg", "n_scales", "n_locations", "wavelet", "level",
    "smoothness", "adaptive", "knots", "locations", "placement", "knot_penalty",
}
_CAT_VALID_KWARGS = {"topo", "p_order", "unseen", "ap", "k_neighbors", "n_cat", "s"}
_EXTRA_DROP = {
    "s": {"s", "cyclic_order"},
    "f": {"p", "m_pen", "cyclic_order"},
    "p": {"p", "m_pen"},
    "w": {"p", "m_pen", "s", "cyclic_order"},
}

#: Keys that set the size of a basis: the compiler translates them between bases, so they are never reported as dropped.
_DIMENSION_KWARGS = {"d", "k", "m", "deg", "n_scales", "n_locations"}
#: Keys that place the knots (spline) or the centres (wavelet); the other bases are global and ignore them without a report.
_PLACEMENT_KWARGS = ("knots", "locations", "placement", "knot_penalty")


class _DropLog:
    """Collects the keyword arguments the compiler removes from a term, to report them once per compilation."""

    def __init__(self) -> None:
        self.term = ""
        self.items: List[Tuple[str, str]] = []

    def add(self, key: str) -> None:
        if key not in _DIMENSION_KWARGS and key not in _PLACEMENT_KWARGS and (self.term, key) not in self.items:
            self.items.append((self.term, key))


def _drop_smooth_only(kw_items: Sequence[Tuple[str, str]], drops: Optional["_DropLog"]) -> List[Tuple[str, str]]:
    """Remove the smooth-only keywords for a basis that has none of them (linear, neural, tree, ...)."""
    kept: List[Tuple[str, str]] = []
    for k, v in kw_items:
        if k in _SMOOTH_ONLY_KWARGS:
            if drops is not None:
                drops.add(k)
        else:
            kept.append((k, v))
    return kept


_FUNC_RE = re.compile(r"^\s*(\w+)\s*\((.*)\)\s*$")
_PARAM_RE = re.compile(r"^\s*(\w+)\s*=\s*(.+)\s*$")
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")


def _is_strict_categorical_series(s: pd.Series) -> bool:
    if isinstance(s.dtype, pd.CategoricalDtype):
        return True
    if pd.api.types.is_bool_dtype(s.dtype) or pd.api.types.is_object_dtype(s.dtype):
        return True
    if hasattr(pd.api.types, "is_string_dtype") and pd.api.types.is_string_dtype(s.dtype):
        return True
    return False


#: <bare_router>
def route_bare_column(
    series: pd.Series, date_values: Optional[Any] = None, *, promote: bool = False, max_cat_cardinality: Optional[int] = None
) -> Tuple[str, int]:
    """Route a bare column of a formula to a term kind, by dtype and geometry.

    Returns ``(kind, rule)``; ``kind`` is ``"l"`` (linear), ``"c_ordinal"``, ``"c_nominal"`` or ``"e"`` (smooth). The first
    matching rule wins:

    1. ``bool``, or numeric with exactly the two values ``{0, 1}``: ``"l"``.
    2. Integer with at least 3 values, non-decreasing once the rows are sorted by ``date_values`` (for example ``year``):
       ``"l"``. Needs ``date_values``.
    3. Ordered ``pandas.Categorical``: ``"c_ordinal"``.
    4. Object, string, unordered Categorical, or an integer with 3 to 12 distinct values that repeats: ``"c_nominal"``.
    5. Anything else numeric: ``"l"``, or ``"e"`` when ``promote`` is set.

    A float column whose values are all whole numbers counts as an integer.

    With ``max_cat_cardinality`` (the ``auto_categorical`` option of the estimators) rules 1 and 4 change: a ``bool`` and
    a whole-number column of at most two values are ``"c_nominal"``, and so is an integer with at most
    ``max_cat_cardinality`` distinct values and at least three rows per value. Rule 2 still comes first for an integer.
    """
    wide = max_cat_cardinality is not None
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return ("c_nominal", 4) if wide else ("l", 1)
    if isinstance(dtype, pd.CategoricalDtype):
        return ("c_ordinal", 3) if dtype.ordered else ("c_nominal", 4)
    if pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype):
        return "c_nominal", 4
    if not pd.api.types.is_numeric_dtype(dtype):
        return "l", 5
    numeric = pd.to_numeric(series, errors="coerce")
    present = numeric.notna().to_numpy()
    values = numeric.to_numpy(dtype=float)[present]
    unique = np.unique(values)
    if not wide and len(unique) == 2 and unique[0] == 0.0 and unique[1] == 1.0:
        return "l", 1
    whole = len(values) > 0 and bool(np.all(np.isfinite(values))) and bool(np.allclose(values, np.round(values), atol=1e-9))
    if wide and whole and len(unique) <= 2:
        return "c_nominal", 4  # the levels of a category are whole-number codes
    if whole and len(unique) >= 3:
        if date_values is not None:
            order = np.argsort(np.asarray(date_values)[present], kind="stable")
            if bool(np.all(np.diff(values[order]) >= 0)):
                return "l", 2
        few = (
            len(unique) <= max_cat_cardinality and len(values) >= 3 * len(unique)
            if wide else len(unique) <= 12 and len(unique) < len(values)
        )
        if few:
            return "c_nominal", 4
    return ("e" if promote else "l"), 5
#: </bare_router>


#: The route of each column, ``{column: (kind, rule)}``, as :func:`route_bare_column` gave it on the training rows.
Routes = Mapping[str, Tuple[str, int]]


def bare_column_routes(df: pd.DataFrame, date_col: Optional[str], max_cat_cardinality: int) -> Dict[str, Tuple[str, int]]:
    """The route of every column of ``df`` with the wider categories, to be reused unchanged by every fit on parts of it."""
    dates = _date_values(df, date_col)
    return {
        column: route_bare_column(df[column], dates, max_cat_cardinality=max_cat_cardinality)
        for column in df.columns if column != date_col
    }


def _routed(
    column: str, df: pd.DataFrame, dates: Optional[Any], routes: Optional[Routes], promote: bool = False
) -> Tuple[str, int]:
    """The route of ``column``: the one fixed in ``routes``, else the router on the rows of ``df``."""
    if routes is None or column not in routes:
        return route_bare_column(df[column], dates, promote=promote)
    kind, rule = routes[column]
    if promote and (kind, rule) == ("l", 5) and pd.api.types.is_numeric_dtype(df[column].dtype):
        return "e", rule
    return kind, rule


def _is_te_categorical(series: pd.Series, date_values: Optional[Any] = None) -> bool:
    """Whether an ``e()`` factor of an interaction is a category: the column is not a number, or is binary.

    A numeric column of more than two values is a smooth, as ``e()`` on its own: the router is for bare columns.
    """
    if _is_strict_categorical_series(series):
        return True
    if series.nunique(dropna=True) > 2:
        return False
    kind, rule = route_bare_column(series, date_values)
    return kind in ("c_ordinal", "c_nominal") or rule == 1


def _unquote(value: str) -> str:
    v = str(value).strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
        return v[1:-1]
    return v


def _format_cat_term(
    col: str,
    df: pd.DataFrame,
    kw_items: Sequence[Tuple[str, str]] = (),
    *,
    drops: Optional["_DropLog"] = None,
) -> str:
    """The ``c(...)`` term the compiler writes for a categorical column.

    The topology is the one in ``kw_items``, else ``'ordinal'`` for an ordered Categorical and
    ``'nominal'`` otherwise. ``unseen='mean'`` is added unless ``kw_items`` sets ``unseen``. ``smoothness`` becomes ``s`` on
    ``topo='fourier'`` and ``extrapolate='mean' | 'zero' | 'edge'`` becomes ``unseen``; ``adaptive`` and any other
    ``extrapolate`` are dropped (and reported in ``drops``).
    """
    kws = list(kw_items)
    topo_given = next((v for k, v in kws if k == "topo"), None)
    ordered = col in df.columns and isinstance(df[col].dtype, pd.CategoricalDtype) and bool(df[col].dtype.ordered)
    if topo_given is not None:
        topo_val = topo_given
    else:
        topo_val = "'ordinal'" if ordered else "'nominal'"
    out: List[Tuple[str, str]] = [("topo", topo_val)]
    unseen_from_extrapolate: Optional[str] = None
    for k, v in kws:
        if k == "topo":
            continue
        if k == "extrapolate":
            word = _unquote(v).lower()
            if word in ("mean", "zero", "edge"):
                unseen_from_extrapolate = f"'{word}'"
            elif drops is not None:
                drops.add("extrapolate")
            continue
        if k == "smoothness":
            if "fourier" in _unquote(topo_val).lower():
                out.append(("s", v))
            elif drops is not None:
                drops.add("smoothness")
            continue
        if k == "adaptive":
            if drops is not None:
                drops.add("adaptive")
            continue
        if k in _CAT_VALID_KWARGS:
            out.append((k, v))
    if not any(k == "unseen" for k, _ in out):
        out.append(("unseen", unseen_from_extrapolate or "'mean'"))
    return f"c({col}, {', '.join(f'{k}={v}' for k, v in out)})"


def _date_values(df: pd.DataFrame, date_col: Optional[str]) -> Optional[Any]:
    if date_col and date_col in df.columns:
        return df[date_col].to_numpy()
    return None


def synthesize_tam_formula(
    df: pd.DataFrame,
    target_col: str,
    group_col: Optional[str] = None,
    date_col: Optional[str] = None,
    offset_col: Optional[str] = None,
    bare_routes: Optional[Routes] = None,
) -> str:
    """Synthesize a structural formula from DataFrame dtypes, with the bare-term router (smooth when numeric)."""
    exclude = {target_col}
    if group_col:
        exclude.add(group_col)
    if date_col:
        exclude.add(date_col)
    if offset_col:
        exclude.add(offset_col)

    dates = _date_values(df, date_col)
    terms: List[str] = []
    for col in df.columns:
        if col in exclude:
            continue
        kind, _ = _routed(col, df, dates, bare_routes, promote=True)
        if kind == "e":
            terms.append(f"e({col})")
        elif kind == "l":
            terms.append(f"l({col})")
        else:
            terms.append(_format_cat_term(col, df))

    if not terms:
        terms.append("1")
    if offset_col:
        terms.append(f"offset({offset_col})")
    return f"{target_col} ~ " + " + ".join(terms)


def split_group_routing(formula: str) -> Tuple[str, Optional[str]]:
    """Split ``"y ~ terms | g"`` into ``("y ~ terms", "g")``; the bar must be at top level.

    A ``|`` inside parentheses, brackets or quotes (``others='a|b'``) is not a group bar. Without a
    top-level bar the formula is returned unchanged with ``None``.
    """
    depth = 0
    quote: Optional[str] = None
    bars: List[int] = []
    for i, ch in enumerate(formula):
        if quote:
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "|" and depth == 0:
            bars.append(i)
    if not bars:
        return formula, None
    if len(bars) > 1:
        raise ValueError(f"A formula takes at most one top-level '|' (the group column): {formula!r}")
    left, right = formula[: bars[0]].rstrip(), formula[bars[0] + 1:].strip()
    if not _IDENT_RE.match(right):
        raise ValueError(f"After '|' a single column name is expected, got {right!r} in {formula!r}")
    return left, right


def promote_continuous_terms(
    formula: str, df: pd.DataFrame, protected: Optional[set] = None, date_col: Optional[str] = None,
    bare_routes: Optional[Routes] = None,
) -> Tuple[str, List[str]]:
    """Rewrite each bare continuous column of a formula as ``e(column)``.

    A term is promoted when it is a bare column name that the bare-term router sends to a smooth term (rule 5: numeric,
    not binary, not categorical, not a date-ordered integer), it takes more than two distinct values, and it is not in
    ``protected`` (the target, group, date and offset columns). Terms inside a function (``l(x)``, ``s(x)``, ``c(g)``,
    ``offset(o)``), the factors of a colon interaction and the intercept are left alone.

    Returns the new formula (scale formulas such as ``"~ x"`` are accepted) and the promoted column names in order.
    """
    if "~" not in formula:
        return formula, []
    protected = protected or set()
    dates = _date_values(df, date_col)
    lhs, rhs = formula.split("~", 1)
    terms = [t.strip() for t in split_args_respecting_parentheses(rhs, delimiter="+") if t.strip()]
    promoted: List[str] = []
    out: List[str] = []
    for t in terms:
        if (
            _IDENT_RE.match(t)
            and t not in protected
            and t in df.columns
            and pd.api.types.is_numeric_dtype(df[t].dtype)
            and not pd.api.types.is_bool_dtype(df[t].dtype)
            and _routed(t, df, dates, bare_routes, promote=True)[0] == "e"
            and df[t].nunique(dropna=True) > 2
        ):
            out.append(f"e({t})")
            promoted.append(t)
        else:
            out.append(t)
    return _join_formula(lhs, out), promoted


def _parse_others(raw: Any) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return [str(x).strip() for x in raw if str(x).strip()]
    s = str(raw).strip()
    if (s.startswith("'") and s.endswith("'")) or (s.startswith('"') and s.endswith('"')):
        s = s[1:-1]
    s = s.replace("[", "").replace("]", "").replace("'", "").replace('"', "").replace(",", "|")
    return [p.strip() for p in s.split("|") if p.strip()]


def _strip_smooth_kwargs(args: Sequence[str]) -> Tuple[List[str], List[Tuple[str, str]]]:
    """Split positional feature names and non-smooth keyword args."""
    feats: List[str] = []
    kws: List[Tuple[str, str]] = []
    for arg in args:
        pm = _PARAM_RE.match(arg)
        if pm:
            k_str = pm.group(1).strip()
            if k_str not in _SMOOTH_ONLY_KWARGS:
                kws.append((k_str, pm.group(2).strip()))
        else:
            feats.append(arg.strip())
    return feats, kws


def _extract_k_hint(kw_items: Sequence[Tuple[str, str]]) -> Optional[int]:
    for k, v in kw_items:
        if k == "k":
            try:
                return int(v)
            except ValueError:
                return None
        if k == "m":
            try:
                return max(4, 2 * int(v))
            except ValueError:
                return None
        if k == "deg":
            try:
                return max(4, int(v))
            except ValueError:
                return None
    return None


def _extract_d_hint(kw_items: Sequence[Tuple[str, str]]) -> Optional[int]:
    for k, v in kw_items:
        if k == "d":
            try:
                return int(v)
            except ValueError:
                return None
    return None


def _translate_separable_kwargs(
    kw_items: Sequence[Tuple[str, str]],
    target_basis: str,
    inside_te: bool,
    *,
    default_d: Optional[int] = None,
    constant_extrapolation: bool = False,
    drops: Optional["_DropLog"] = None,
    e_context: Optional[Dict[str, Any]] = None,
    layout: str = "alone",
) -> List[Tuple[str, str]]:
    """Translate the keywords of one separable term to ``target_basis``.

    ``constant_extrapolation`` is set for the terms written as ``e(...)``: a non-cyclic term then gets
    ``extrapolate='constant'`` unless the user wrote an ``extrapolate=`` of their own. Terms written as
    ``s``, ``f``, ``p`` or ``w`` keep the defaults of the basis. Keywords the target basis ignores are
    recorded in ``drops``.

    The terms written as ``e(...)`` also take the sizes and orders of :func:`_translate_e_sizes`; ``layout`` says what the
    margin is part of: ``"alone"`` (a one-dimensional curve), ``"slope"`` (every other factor of the interaction is one
    linear column) or ``"tensor"`` (another factor has several columns).
    """
    kws = list(kw_items)
    smoothness: Optional[str] = None
    adaptive = False
    if constant_extrapolation:
        kws, smoothness, adaptive = _prepare_e_keys(kws, e_context)
    out = _translate_separable_core(
        kws, target_basis, inside_te, default_d=default_d, drops=drops,
        layout=layout if constant_extrapolation else None,
        n_unique=(e_context or {}).get("n_unique"),
    )
    if constant_extrapolation and target_basis in SEPARABLE_BASES:
        is_cyclic = any(k == "cyclic" and v.lower() == "true" for k, v in out)
        if not is_cyclic and not any(k == "extrapolate" for k, _ in out):
            out = [*out, ("extrapolate", "'constant'")]
        if smoothness is not None:
            if target_basis == "s":
                out = [*out, ("p", smoothness)]
            elif target_basis in ("f", "p"):
                out = [*out, ("s", smoothness)]
            elif drops is not None:
                drops.add("smoothness")
        elif target_basis in ("f", "p") and not any(k == "s" for k, _ in out):
            out = [*out, ("s", str(_E_SOBOLEV_ORDER))]
        if target_basis == "w" and layout == "alone" and not is_cyclic:
            out = [*out, ("backbone", "True")]
        if adaptive:
            out = [*out, ("adaptive", "True")]
    return out


#: Keywords that give the size of a smooth term.
_SIZE_KEYS = ("d", "k", "m", "deg", "n_scales", "n_locations")


def _prepare_e_keys(
    kws: List[Tuple[str, str]], ctx: Optional[Dict[str, Any]]
) -> Tuple[List[Tuple[str, str]], Optional[str], bool]:
    """Resolve the keys of ``e()`` that are not translated key by key.

    * ``d`` given as an integer or ``'auto'`` is clamped to ``min(d, n_unique - 1, max(4, n_train // 8))`` (at least 2),
      and the given and used values are reported. ``'auto'`` is the clamp of the default 10.
    * An ``e()`` term that gives no size takes the default 10, clamped to the distinct values only:
      ``min(10, n_unique - 1)`` (at least 2). It is reported when that is less than 10.
    * ``smoothness`` and ``adaptive`` are taken out; the caller maps them once the basis size is known.
    * ``cyclic=True`` without a ``period`` or ``bounds`` gets ``period='auto'``.
    """
    out: List[Tuple[str, str]] = []
    smoothness: Optional[str] = None
    adaptive = False
    for k, v in kws:
        if k == "smoothness":
            smoothness = v
        elif k == "adaptive":
            adaptive = v.strip().lower() in ("true", "1", "t", "y", "yes")
        elif k == "d" and ctx is not None and ctx.get("n_unique") is not None:
            raw = v.strip()
            if _unquote(raw).lower() == "auto":
                base: Optional[int] = 10
            else:
                try:
                    base = int(raw)
                except ValueError:
                    base = None
            if base is None:
                out.append((k, v))
                continue
            used = max(2, min(base, int(ctx["n_unique"]) - 1, max(4, int(ctx["n_train"]) // 8)))
            if used != base or _unquote(raw).lower() == "auto":
                entry = {"term": ctx["label"], "given": raw, "used": used}
                if ctx.get("report") is not None and entry not in ctx["report"]["clamped_d"]:
                    ctx["report"]["clamped_d"].append(entry)
            out.append(("d", str(used)))
        else:
            out.append((k, v))
    _clamp_default_size(out, ctx)
    if any(k == "cyclic" and v.lower() == "true" for k, v in out) and not any(k in ("period", "bounds") for k, _ in out):
        out.append(("period", "'auto'"))
    return out, smoothness, adaptive


#: <default_size_clamp>
def _clamp_default_size(out: List[Tuple[str, str]], ctx: Optional[Dict[str, Any]]) -> None:
    """Add ``d`` to the keywords of an ``e()`` term that gives no size, when the feature has too few distinct values for the
    default 10."""
    if ctx is None or ctx.get("n_unique") is None or any(k in _SIZE_KEYS for k, _ in out):
        return
    used = max(2, int(ctx["n_unique"]) - 1)
    if used >= 10:
        return
    out.append(("d", str(used)))
    entry = {"term": ctx["label"], "given": "10", "used": used}
    if ctx.get("report") is not None and entry not in ctx["report"]["clamped_d"]:
        ctx["report"]["clamped_d"].append(entry)
#: </default_size_clamp>


def _cap_pairwise(kws: List[Tuple[str, str]], basis: str) -> List[Tuple[str, str]]:
    """Cap a pairwise margin at 6 coefficients (``get_n_coeffs``): spline ``k`` 3, Fourier ``m`` 3, Chebyshev ``deg`` 6,
    wavelet 2 scales of 3 locations."""
    caps = {
        "s": {"k": 3},
        "f": {"m": 3},
        "p": {"deg": 6},
        "w": {"n_scales": 2, "n_locations": 3},
    }[basis]
    cyclic = any(k == "cyclic" and v.lower() == "true" for k, v in kws)
    out: List[Tuple[str, str]] = []
    seen = set()
    for k, v in kws:
        if k in caps and v.strip().isdigit():
            cap = max(caps[k], 4) if (basis == "s" and cyclic) else caps[k]
            out.append((k, str(min(int(v), cap))))
            seen.add(k)
        else:
            out.append((k, v))
    for k, cap in caps.items():
        if k not in seen:
            out.insert(0, (k, str(max(cap, 4) if (basis == "s" and cyclic) else cap)))
    return out


def _resolve_adaptive(kws: List[Tuple[str, str]], basis: str, drops: Optional["_DropLog"]) -> List[Tuple[str, str]]:
    """Apply ``adaptive=True`` once the basis size is known: spline ``m_pen = min(4, k - p)`` when ``k - p >= 2``
    (``k`` when cyclic), wavelet one more scale; dropped with the ignored-keyword warning otherwise."""
    if not any(k == "adaptive" for k, _ in kws):
        return kws
    rest = [(k, v) for k, v in kws if k != "adaptive"]
    values = dict(rest)
    if basis == "s":
        try:
            k_val = int(values.get("k", 10))
            p_val = int(values.get("p", 2))
        except ValueError:
            k_val, p_val = 0, 0
        n_diff = k_val if values.get("cyclic", "").lower() == "true" else k_val - p_val
        if n_diff >= 2:
            return [*rest, ("m_pen", str(min(4, n_diff)))]
    elif basis == "w":
        try:
            n_scales = int(values.get("n_scales", 5))
        except ValueError:
            n_scales = None
        if n_scales is not None:
            replaced = [(k, str(n_scales + 1)) if k == "n_scales" else (k, v) for k, v in rest]
            if "n_scales" not in values:
                replaced.append(("n_scales", str(n_scales + 1)))
            return replaced
    if drops is not None:
        drops.add("adaptive")
    return rest


def _bare(value: str) -> str:
    return str(value).strip().strip("'\"").lower()


def _is_cyclic(kws: Sequence[Tuple[str, str]]) -> bool:
    return any(k == "cyclic" and _bare(v) in ("true", "1", "t", "y", "yes") for k, v in kws)


_CYCLIC_PLACEMENT_MESSAGE = "quantile placement is not available for a cyclic term; drop cyclic=True or placement='quantile'."


def _asks_cyclic_quantiles(kws: Sequence[Tuple[str, str]]) -> bool:
    return _is_cyclic(kws) and any(k in ("knots", "locations", "placement") and _bare(v) == "quantile" for k, v in kws)


def check_cyclic_placement(formula: Any) -> None:
    """Raise ``ValueError`` when a smooth term of ``formula`` (a string or a ``{head: string}`` dict) asks both for a cycle and
    for quantile placement. A choice the user wrote is refused before any fit, so that no fallback formula replaces it."""
    texts = formula.values() if isinstance(formula, dict) else [formula]
    for text in (t for t in texts if isinstance(t, str)):
        for call in re.finditer(r"(?<![\w.])[esfpw]\(", text):
            depth, end = 1, call.end()
            while end < len(text) and depth:
                depth += {"(": 1, ")": -1}.get(text[end], 0)
                end += 1
            inside = text[call.end(): end - 1]
            kws = [(k.strip(), v) for k, v in re.findall(r"(\w+)\s*=\s*('[^']*'|\"[^\"]*\"|[^,()]+)", inside)]
            if _asks_cyclic_quantiles(kws):
                raise ValueError(_CYCLIC_PLACEMENT_MESSAGE)


def _translate_placement(kw_items: Sequence[Tuple[str, str]], target_basis: str) -> List[Tuple[str, str]]:
    """``knots=`` (spline) and ``locations=`` (wavelet) become ``placement=`` on the other of the two; ``f`` and ``p`` take none.

    Raises ``ValueError`` for a term that asks both for a cycle and for quantile placement, whatever the basis.
    """
    if _asks_cyclic_quantiles(kw_items):
        raise ValueError(_CYCLIC_PLACEMENT_MESSAGE)
    own = {"s": "knots", "w": "locations"}.get(target_basis)
    out: List[Tuple[str, str]] = []
    for key, value in kw_items:
        if key not in _PLACEMENT_KWARGS:
            out.append((key, value))
        elif own is not None:
            if key == "knot_penalty":
                if target_basis == "s":
                    out.append((key, value))
            else:
                out.append((key if key == own else "placement", value))
    return out


def _add_placement(kws: List[Tuple[str, str]], basis: str, placement: str) -> List[Tuple[str, str]]:
    """The default placement of an ``e()`` term compiled to ``s`` or ``w``: not for a cyclic term, nor over a choice of the term.
    With ``placement="auto"`` only the splines are placed at quantiles."""
    if placement == "auto":
        placement = "quantile" if basis == "s" else "uniform"
    if placement != "quantile" or basis not in ("s", "w"):
        return kws
    if any(k in ("knots", "locations", "placement") for k, _ in kws):
        return kws
    if _is_cyclic(kws):
        return kws
    return [*kws, ("placement", "'quantile'")]


def _translate_separable_core(
    kw_items: Sequence[Tuple[str, str]],
    target_basis: str,
    inside_te: bool,
    *,
    default_d: Optional[int] = None,
    drops: Optional["_DropLog"] = None,
    layout: Optional[str] = None,
    n_unique: Optional[int] = None,
) -> List[Tuple[str, str]]:
    """The sizes of a separable term in ``target_basis``; ``layout`` is given for the terms written as ``e(...)``."""
    kw_items = _translate_placement(kw_items, target_basis)
    extra_drop = _EXTRA_DROP.get(target_basis, set())
    if drops is not None:
        removed = extra_drop | {"wavelet", "level"}
        for k, _ in kw_items:
            if k in removed:
                drops.add(k)
    d_val = _extract_d_hint(kw_items)
    has_explicit_dim = any(k in {"d", "k", "m", "deg", "n_scales", "n_locations"} for k, _ in kw_items)
    if d_val is None and default_d is not None and not has_explicit_dim:
        d_val = default_d

    if d_val is not None:
        drop = {"d", "k", "m", "deg", "n_scales", "n_locations", "wavelet", "level"} | extra_drop
        kept = [(k, v) for k, v in kw_items if k not in drop]
        is_cyclic = any(k == "cyclic" and v.lower() == "true" for k, v in kept)
        if target_basis == "s":
            k_s = max(_cyclic_floor("s", kept), d_val) if is_cyclic else max(3, d_val - 3)
            return [("k", str(k_s)), *kept]
        if target_basis == "f":
            m_f = max(1, (d_val + 1) // 2)
            return [("m", str(m_f)), *kept]
        if target_basis == "p":
            deg_p = d_val + 2 if is_cyclic else d_val
            if layout is not None:
                deg_p = min(deg_p, _E_TENSOR_DEGREE if layout == "tensor" else _E_DEGREE)
            deg_p = max(_cyclic_floor("p", kept), deg_p) if is_cyclic else max(2, deg_p)
            return [("deg", str(deg_p)), *kept]
        if target_basis == "w":
            if layout is not None:
                return [("n_scales", "2"), ("n_locations", str(_e_wavelet_locations(d_val, layout, n_unique))), *kept]
            if d_val <= 3:
                return [("n_scales", "1"), ("n_locations", str(max(2, d_val))), *kept]
            n_loc = max(2, (d_val + 1) // 2)
            return [("n_scales", "2"), ("n_locations", str(n_loc)), *kept]
        return kept

    if target_basis == "s":
        return [(k, v) for k, v in kw_items if k not in extra_drop]
    k_val = _extract_k_hint(kw_items)
    drop = {"d", "k", "m", "deg", "n_scales", "n_locations", "wavelet", "level"} | extra_drop
    kept = [(k, v) for k, v in kw_items if k not in drop]
    is_cyclic = any(k == "cyclic" and v.lower() == "true" for k, v in kept)
    if target_basis == "w":
        n_loc = 3 if inside_te else max(3, min((k_val or 8) // 2, 6))
        return [("n_scales", "2"), ("n_locations", str(n_loc)), *kept]
    if target_basis == "p":
        deg_val = min(k_val or 5, 6) if inside_te else max(3, min(k_val or 6, 10))
        if is_cyclic:
            deg_val = max(_cyclic_floor("p", kept), deg_val)
        return [("deg", str(deg_val)), *kept]
    if target_basis == "f":
        m_val = min(max(2, (k_val or 6) // 2), 4) if inside_te else max(2, min((k_val or 8) // 2, 8))
        return [("m", str(m_val)), *kept]
    return kept


#: <e_basis_sizes>
#: Sobolev order of an ``e()`` term compiled to Fourier or Chebyshev, unless the term gives ``s=`` or ``smoothness=``.
_E_SOBOLEV_ORDER = 1
#: Largest Chebyshev degree that ``d`` gives an ``e()`` curve, and a margin of a tensor product.
_E_DEGREE, _E_TENSOR_DEGREE = 12, 10
#: Most wavelet locations of a margin of a tensor product (two scales each).
_E_TENSOR_LOCATIONS = 5


def _e_wavelet_locations(d: int, layout: str, n_unique: Optional[int]) -> int:
    """Wavelet locations of an ``e()`` term of size ``d`` (two scales each): ``d``, at most 5 for a margin of a tensor
    product, and never more than the distinct values of the feature."""
    locations = max(2, d)
    if layout == "tensor":
        locations = min(locations, _E_TENSOR_LOCATIONS)
    return locations if n_unique is None else min(locations, max(2, int(n_unique)))
#: </e_basis_sizes>


def _cyclic_floor(basis: str, kw_items: Sequence[Tuple[str, str]]) -> int:
    """The smallest dimension a cyclic term of ``basis`` (``"p"`` or ``"s"``) can be built with, given its keywords.

    A Chebyshev term of continuity ``C^q`` needs ``deg >= q + 3``; a spline needs ``k >= max(deg + 1, p + 1)``. The
    defaults are those of the two effects: ``cyclic_order=1``, ``deg=3`` and ``p=2``.
    """
    given = {key: int(value) for key, value in kw_items if key in ("cyclic_order", "deg", "p") and str(value).isdigit()}
    if basis == "p":
        return given.get("cyclic_order", 1) + 3
    return max(given.get("deg", 3), given.get("p", 2)) + 1


def _place_written_term(term: str, placement: str) -> str:
    """The default placement on an ``s(...)`` or ``w(...)`` term as written, or on the margins of a ``te(...)``; the text of
    any other term, of a cyclic term and of a term with its own choice is returned unchanged."""
    m = _FUNC_RE.match(term)
    if placement != "quantile" or not m:
        return term
    ttype, args = m.group(1).lower(), split_args_respecting_parentheses(m.group(2))
    if ttype == "te":
        placed = [a.strip() if _PARAM_RE.match(a) else _place_written_term(a.strip(), placement) for a in args]
        return term if placed == [a.strip() for a in args] else f"te({', '.join(placed)})"
    if ttype not in ("s", "w"):
        return term
    _, kws = _strip_smooth_kwargs_keep_all(args)
    if _add_placement(kws, ttype, placement) == kws:
        return term
    return f"{term.rstrip()[:-1]}, placement='quantile')"


def _rewrite_smooth_s_to_basis(
    term_str: str, target_basis: str, *, inside_te: bool = False, drops: Optional["_DropLog"] = None
) -> str:
    """Rewrite ``s(...)`` tokens (including inside ``te(...)``) to ``target_basis``."""
    if target_basis == "s":
        return term_str
    m = _FUNC_RE.match(term_str)
    if not m:
        return term_str
    ttype = m.group(1).lower()
    args = split_args_respecting_parentheses(m.group(2))
    if ttype == "te" and target_basis in SEPARABLE_BASES:
        new_args = []
        for a in args:
            if _PARAM_RE.match(a):
                new_args.append(a.strip())
            else:
                new_args.append(_rewrite_smooth_s_to_basis(a.strip(), target_basis, inside_te=True, drops=drops))
        return f"te({', '.join(new_args)})"
    if ttype in SEPARABLE_BASES:
        feats, kws = _strip_smooth_kwargs_keep_all(args)
        if not feats:
            return term_str
        if target_basis in SEPARABLE_BASES:
            out_kws = _translate_separable_kwargs(kws, target_basis, inside_te, drops=drops)
        else:
            out_kws = _drop_smooth_only(kws, drops)
        kw_suffix = (", " + ", ".join(f"{k}={v}" for k, v in out_kws)) if out_kws else ""
        return f"{target_basis}({feats[0]}{kw_suffix})"
    return term_str


def _strip_smooth_kwargs_keep_all(args: Sequence[str]) -> Tuple[List[str], List[Tuple[str, str]]]:
    feats: List[str] = []
    kws: List[Tuple[str, str]] = []
    for arg in args:
        pm = _PARAM_RE.match(arg)
        if pm:
            kws.append((pm.group(1).strip(), pm.group(2).strip()))
        else:
            feats.append(arg.strip())
    return feats, kws


#: Steps of the short-history ladder, applied one at a time (each on the result of the previous) when a base learner
#: cannot be fitted: smaller bases, no interactions, linear terms, intercept only.
DEGRADATION_STEPS = ("halve_dimensions", "drop_interactions", "linearize_smooths", "intercept_only")
_DIMENSION_FLOORS = {"d": 4, "k": 4, "m": 1, "deg": 2, "n_locations": 2}
_SMOOTH_FUNCTIONS = {"e", "s", "f", "p", "w"}
_CALL_RE = re.compile(r"\b([A-Za-z_]\w*)\(([^()]*)\)")
_E_CALL_RE = re.compile(r"\be\(([^()]*)\)")
_DIMENSION_ARG_RE = re.compile(r"\b(d|k|m|deg|n_scales|n_locations)\s*=")


def _smooth_term_features(term: str) -> Optional[List[str]]:
    """Feature names of a ``e``, ``s``, ``f``, ``p`` or ``w`` term, or ``None`` for any other term."""
    m = _FUNC_RE.match(term)
    if not m or m.group(1).lower() not in _SMOOTH_FUNCTIONS:
        return None
    features: List[str] = []
    for arg in split_args_respecting_parentheses(m.group(2)):
        pm = _PARAM_RE.match(arg)
        if pm:
            if pm.group(1).strip() in ("others", "additional_features"):
                features.extend(_parse_others(pm.group(2).strip()))
        else:
            features.append(arg.strip())
    return features


def _is_interaction_term(term: str) -> bool:
    m = _FUNC_RE.match(term)
    if m and m.group(1).lower() == "te":
        return True
    if len(split_args_respecting_parentheses(term, delimiter=":")) > 1:
        return True
    features = _smooth_term_features(term)
    return features is not None and len(features) > 1


def _halve_call(call: "re.Match[str]") -> str:
    """One ``name(...)`` call with its sizes halved down to their floors, which are higher for a cyclic ``p`` or ``s``."""
    name, body = call.group(1), call.group(2)
    kind = name.lower()
    cyclic = kind in ("p", "s") and re.search(r"\bcyclic\s*=\s*True\b", body) is not None

    def halved(text: str, key: str, floor: int) -> str:
        def halve(m: "re.Match[str]") -> str:
            value = int(m.group(2))
            return f"{key}={max(floor, value // 2) if value > floor else value}"

        return re.sub(rf"\b({key})=(\d+)", halve, text)

    floors = dict(_DIMENSION_FLOORS)
    if cyclic and kind == "p":
        floors["deg"] = _cyclic_floor("p", re.findall(r"\b(cyclic_order)\s*=\s*(\d+)", body))
    for key, floor in floors.items():
        if not (cyclic and kind == "s" and key == "k"):
            body = halved(body, key, floor)
    if cyclic and kind == "s":  # the floor of ``k`` follows the degree, which was just halved
        body = halved(body, "k", _cyclic_floor("s", re.findall(r"\b(deg|p)\s*=\s*(\d+)", body)))
    return f"{name}({body})"


def _halve_term_dimensions(term: str) -> str:
    out = _CALL_RE.sub(_halve_call, term)

    def add_default_dimension(m: "re.Match[str]") -> str:
        if _DIMENSION_ARG_RE.search(m.group(1)):
            return m.group(0)
        return f"e({m.group(1)}, d=5)"

    return _E_CALL_RE.sub(add_default_dimension, out)


def _linearize_term(term: str) -> List[str]:
    m = _FUNC_RE.match(term)
    if (m and m.group(1).lower() == "te") or len(split_args_respecting_parentheses(term, delimiter=":")) > 1:
        return []
    features = _smooth_term_features(term)
    if features is None:
        return [term]
    return [f"l({f})" for f in features]


def _join_formula(lhs: str, terms: Sequence[str]) -> str:
    prefix = f"{lhs.strip()} ~ " if lhs.strip() else "~ "
    return prefix + " + ".join(terms if terms else ["1"])


def normalize_formula(formula: str) -> str:
    """The formula as :func:`degrade_formula` writes it (terms joined by plus signs), to tell whether a step changed it."""
    if "~" not in formula:
        return formula
    lhs, rhs = formula.split("~", 1)
    return _join_formula(lhs, [t.strip() for t in split_args_respecting_parentheses(rhs, delimiter="+") if t.strip()])


def degrade_formula(formula: str, step: str) -> str:
    """Make a formula simpler by one ``step`` of :data:`DEGRADATION_STEPS`.

    - ``halve_dimensions``: halve every basis size (``d``, ``k``, ``m``, ``deg``, ``n_locations``) down to a floor, and give
      an ``e(...)`` without a size ``d=5`` (half of the default 10);
    - ``drop_interactions``: remove ``te(...)``, colon interactions and ``e(...)`` of several features;
    - ``linearize_smooths``: write every remaining ``e``, ``s``, ``f``, ``p`` and ``w`` term as ``l(...)``, and the
      features of a multi-feature ``e(...)`` as separate ``l(...)`` terms;
    - ``intercept_only``: keep only the intercept and the ``offset(...)`` terms.

    A scale formula (``"~ ..."``) is handled the same way. A formula the step does not change is returned in the
    normalized form of :func:`normalize_formula`.
    """
    if step not in DEGRADATION_STEPS:
        raise ValueError(f"Unknown degradation step {step!r}; expected one of {DEGRADATION_STEPS}.")
    if "~" not in formula:
        return formula
    lhs, rhs = formula.split("~", 1)
    terms = [t.strip() for t in split_args_respecting_parentheses(rhs, delimiter="+") if t.strip()]
    out: List[str] = []
    for t in terms:
        if t == "1":
            out.append(t)
        elif step == "halve_dimensions":
            out.append(_halve_term_dimensions(t))
        elif step == "drop_interactions":
            if not _is_interaction_term(t):
                out.append(t)
        elif step == "linearize_smooths":
            out.extend(_linearize_term(t))
        elif t.startswith("offset("):
            out.append(t)
    if step == "intercept_only":
        out = ["1", *[t for t in out if t != "1"]]
    return _join_formula(lhs, out)


def _expected_effect_cols_for_explicit(term_str: str) -> List[str]:
    m = _FUNC_RE.match(term_str)
    if not m:
        return []
    ttype = m.group(1).lower()
    args = split_args_respecting_parentheses(m.group(2))
    if ttype == "offset" and args:
        return [f"effect_offset_{args[0].strip()}"]
    if ttype == "te":
        feats: List[str] = []
        for a in args:
            if _PARAM_RE.match(a):
                continue
            sm = _FUNC_RE.match(a.strip())
            if sm:
                sub_args = split_args_respecting_parentheses(sm.group(2))
                if sub_args:
                    feats.append(sub_args[0].strip())
        if feats:
            return [f"effect_te_{'_x_'.join(feats)}"]
        return []
    if args:
        return [f"effect_{args[0].strip()}"]
    return []


def _e_call_args(term: str) -> Optional[List[str]]:
    """The arguments of ``term`` when it is a call to ``e(...)``, else ``None``."""
    m = _FUNC_RE.match(term.strip())
    if m and m.group(1).lower() == "e":
        return split_args_respecting_parentheses(m.group(2))
    return None


def _term_has_e(term: str) -> bool:
    """Whether a term is, or holds as a factor of a colon interaction or of ``te(...)``, a call to ``e(...)``."""
    for part in split_args_respecting_parentheses(term, delimiter=":"):
        if _e_call_args(part) is not None:
            return True
        m = _FUNC_RE.match(part.strip())
        if m and m.group(1).lower() == "te":
            if any(_term_has_e(a) for a in split_args_respecting_parentheses(m.group(2)) if not _PARAM_RE.match(a)):
                return True
    return False


def _record_route(report: Optional[Dict[str, Any]], term: str, column: str, rule: int, compiled: str) -> None:
    if report is not None:
        report["inferred_terms"].append({"term": term, "column": column, "rule": rule, "compiled": compiled})


def _route_bare_term(st: "_Compilation", col: str, term: str) -> str:
    """Compile a bare column with the router and record the rule that produced it."""
    df, drops, report = st.df, st.drops, st.report
    if col in df.columns:
        kind, rule = _routed(col, df, st.dates, st.bare_routes)
    else:
        kind, rule = "l", 5
    compiled = f"l({col})" if kind == "l" else _format_cat_term(col, df, drops=drops)
    _record_route(report, term, col, rule, compiled)
    return compiled


def _n_unique(df: pd.DataFrame, features: Sequence[str]) -> Optional[int]:
    counts = [int(df[f].nunique(dropna=True)) for f in features if f in df.columns]
    return min(counts) if counts else None


def compile_tam_formula(
    formula: str,
    df: pd.DataFrame,
    target_basis: str,
    *,
    high_dim_strategy: str = "full",
    max_te_dim: int = 2,
    offset_col: Optional[str] = None,
    date_col: Optional[str] = None,
    report: Optional[Dict[str, Any]] = None,
    placement: str = "auto",
    bare_routes: Optional[Routes] = None,
) -> Tuple[str, Dict[str, List[str]]]:
    """Compile a structural ``TAM`` formula into a ``StaticTAM`` formula for ``target_basis``.

    Returns ``(compiled_formula, term_group_map)`` where ``term_group_map`` maps
    each logical user term (e.g. ``"x1"``, ``"e(x2)"``, ``"e(x1, x2)"``) to the
    list of ``effect_*`` column names produced by ``StaticTAM.decompose_prediction``.

    ``e(a, b, c)``, ``te(e(a), e(b), e(c))`` and ``e(a):e(b):e(c)`` are the same interaction, one tensor product of the
    factors; a factor of ``te()`` or of a colon may also be a bare column (``te(e(a), b)`` is ``e(a):b``) or a term as written
    (``te(e(a), c(g))``). The keys of a ``te()`` that size or shape a margin go to its ``e()`` factors, the others stay on
    the tensor product. ``high_dim_strategy="pairwise"`` writes an interaction of more than ``max_te_dim`` continuous ``e()``
    factors as all its pairs instead.

    A bare column is routed by dtype and geometry (:func:`route_bare_column`); ``date_col`` lets a date-ordered integer
    such as ``year`` be a linear term. ``bare_routes`` fixes the routes of the bare columns (:func:`bare_column_routes`), so
    that parts of one frame compile alike. A non-cyclic ``e(...)`` term compiled to ``s``, ``f``, ``p`` or ``w`` extrapolates
    as a constant (``extrapolate='constant'``) unless the term sets ``extrapolate=`` itself; terms written directly as
    ``s(...)``, ``f(...)``, ``p(...)`` or ``w(...)`` keep the defaults of their basis.

    ``placement="auto"`` (the default) places the knots of the non-cyclic ``e()`` splines at quantiles of the feature and
    leaves everything else evenly spaced. ``placement="quantile"`` places the knots or centres of the non-cyclic ``e()``
    terms compiled to ``s`` or ``w`` at quantiles, and in a formula without ``e()`` those of its non-cyclic ``s`` and ``w``
    terms; ``placement="uniform"`` spaces all of them evenly. A term that says otherwise (``placement=``, ``knots=`` or
    ``locations=``) keeps its choice. The targets ``"sq"`` and ``"wq"`` are ``"s"`` and ``"w"`` with quantile placement;
    cyclic terms stay evenly spaced.

    An ``e()`` term compiled to ``f`` or ``p`` has Sobolev order 1. ``d`` gives ``p`` a degree of at most 12 (10 in a tensor
    product) and ``w`` two scales of ``d`` locations (at most 5 in a tensor product), with one clamped linear column on a
    non-cyclic curve.

    The keys of ``e()`` are ``d`` (an integer, or ``'auto'``: clamped by the number of distinct values and rows),
    ``smoothness``, ``extrapolate``, ``cyclic`` with ``period`` (``'auto'`` by default) and ``adaptive``.

    If ``report`` is a dict it is filled with ``inferred_terms`` (each bare column with the router rule that produced its
    term) and ``clamped_d`` (each ``d`` that was clamped or given as ``'auto'``, with the given and the used value) and ``term_positions`` (the
    positions of the effects of each user term among those of the model). The names of ``term_group_map`` are those of a
    model where no two terms read the same feature; otherwise the model prefixes them, and the positions find them.

    Warns:
        UserWarning: once per call, when a keyword argument of a term is ignored by ``target_basis``
            (for example ``m_pen`` on a Chebyshev term). Keywords that set the basis size (``d``, ``k``,
            ``m``, ``deg``, ``n_scales``, ``n_locations``) are translated between bases and never reported.
    """
    compiled_formula, term_group_map, dropped = _compile_tam_formula(
        formula,
        df,
        target_basis,
        high_dim_strategy=high_dim_strategy,
        max_te_dim=max_te_dim,
        offset_col=offset_col,
        date_col=date_col,
        report=report,
        placement=placement,
        bare_routes=bare_routes,
    )
    if dropped:
        details = "; ".join(f"{key} in {term!r}" for term, key in dropped)
        warnings.warn(
            f"compile_tam_formula: basis {target_basis!r} ignores {details}.",
            UserWarning,
            stacklevel=2,
        )
    return compiled_formula, term_group_map


@dataclass
class _Compilation:
    """What the compilation of one formula reads, and the terms it has produced so far."""

    formula: str
    df: pd.DataFrame
    target_basis: str
    dates: Optional[Any]
    n_train: int
    high_dim_strategy: str
    max_te_dim: int
    has_generic_e: bool
    drops: "_DropLog"
    report: Optional[Dict[str, Any]]
    placement: str = "auto"
    bare_routes: Optional[Routes] = None
    compiled_terms: List[str] = field(default_factory=list)
    #: ``(user term, index in compiled_terms)`` of every compiled term that a user term wrote.
    claims: List[Tuple[str, int]] = field(default_factory=list)
    term_group_map: Dict[str, List[str]] = field(default_factory=dict)

    def claim(self, key: str, column: str) -> None:
        """The compiled term appended last belongs to the user term ``key``, which reads the effect ``column``."""
        self.term_group_map.setdefault(key, []).append(column)
        self.claims.append((key, len(self.compiled_terms) - 1))


def _effect_positions(claims: List[Tuple[str, int]], terms: List[str], kept: List[int]) -> Dict[str, List[int]]:
    """For each user term, the positions of its effects among the effects of the compiled model, the offsets excluded.

    ``terms`` are the compiled terms before duplicates were dropped and ``kept`` the indices of those that stayed. A user
    term whose only compiled term repeats an earlier one has no effect of its own: the earlier term holds it.
    """
    with_effect = [i for i in kept if terms[i] != "1" and not terms[i].startswith("offset(")]
    position = {index: n for n, index in enumerate(with_effect)}
    positions: Dict[str, List[int]] = {}
    for key, index in claims:
        if index < len(terms) and not terms[index].startswith("offset("):
            positions.setdefault(key, [])
            if index in position:
                positions[key].append(position[index])
    return positions


def _drop_coords(kw_items: List[Tuple[str, str]], drops: "_DropLog") -> List[Tuple[str, str]]:
    """``coords=`` belongs to ``c(x, topo='graph', coords=...)``; on ``e()`` it is ignored, and reported."""
    if any(key == "coords" for key, _ in kw_items):
        drops.items.append((drops.term, "coords"))
    return [(key, value) for key, value in kw_items if key != "coords"]


#: <interaction_terms>
#: Keys of a margin: written on a ``te(...)`` they are handed to each of its ``e()`` factors that does not set them itself.
_MARGIN_KEYS = _SMOOTH_ONLY_KWARGS | {"extrapolate", "coords"}


@dataclass
class _Factor:
    """One factor of an interaction: a feature of ``e()``, a bare column, or a term as written."""

    kind: str  # "e", "bare" or "written"
    text: str  # the feature, the column, or the term
    kws: List[Tuple[str, str]] = field(default_factory=list)
    label: str = ""


def _holds_generic_factor(part: str) -> bool:
    """Whether a factor is, or holds inside ``te(...)``, a call to ``e()`` or a bare column."""
    text = part.strip()
    m = _FUNC_RE.match(text)
    if not m:
        return bool(_IDENT_RE.match(text))
    name = m.group(1).lower()
    if name == "e":
        return True
    if name != "te":
        return False
    return any(_holds_generic_factor(a) for a in split_args_respecting_parentheses(m.group(2)) if not _PARAM_RE.match(a))


def _interaction_factors(
    part: str, inherited: Sequence[Tuple[str, str]], st: "_Compilation", te_kws: List[Tuple[str, str]]
) -> List[_Factor]:
    """The factors of ``part`` in the order written: nested ``te()`` and colons are opened, ``e(a, b)`` gives one factor per
    feature. The keys of a ``te()`` that are not margin keys are collected in ``te_kws``."""
    colon = [p.strip() for p in split_args_respecting_parentheses(part, delimiter=":") if p.strip()]
    if len(colon) > 1:
        return [f for p in colon for f in _interaction_factors(p, inherited, st, te_kws)]
    text = part.strip()
    m = _FUNC_RE.match(text)
    if not m:
        if not _IDENT_RE.match(text):
            raise ValueError(f"Malformed interaction factor {text!r} in {st.formula!r}")
        return [_Factor("bare", text)]
    name, args = m.group(1).lower(), split_args_respecting_parentheses(m.group(2))
    positional = [a.strip() for a in args if not _PARAM_RE.match(a)]
    keywords = [(pm.group(1).strip(), pm.group(2).strip()) for a in args if (pm := _PARAM_RE.match(a))]
    if name == "e":
        others = [f for k, v in keywords if k in ("others", "additional_features") for f in _parse_others(v)]
        features = positional + [f for f in others if f not in positional]
        if not features:
            raise ValueError(f"Generic term {text!r} requires at least one feature.")
        own = [(k, v) for k, v in keywords if k not in ("others", "additional_features")]
        merged = own + [(k, v) for k, v in inherited if k not in {key for key, _ in own}]
        merged = _drop_coords(merged, st.drops)
        return [_Factor("e", feature, merged, text) for feature in features]
    if name == "te":
        margin = [(k, v) for k, v in keywords if k in _MARGIN_KEYS]
        te_kws.extend((k, v) for k, v in keywords if k not in _MARGIN_KEYS)
        handed = margin + [(k, v) for k, v in inherited if k not in {key for key, _ in margin}]
        factors = [f for a in positional for f in _interaction_factors(a, handed, st, te_kws)]
        if not any(f.kind == "e" for f in factors):
            for key, _ in margin:
                st.drops.add(key)
        return factors
    return [_Factor("written", text)]


def _has_several_columns(st: "_Compilation", factor: _Factor) -> bool:
    """Whether a factor of an interaction enters with more than one column (anything but a linear column)."""
    if factor.kind == "e":
        return True
    if factor.kind == "bare":
        return factor.text in st.df.columns and _routed(factor.text, st.df, st.dates, st.bare_routes)[0] != "l"
    return _FUNC_RE.match(factor.text).group(1).lower() != "l"


def _e_margin_kwargs(
    st: "_Compilation", factor: _Factor, n_unique: Optional[int], pairwise: bool, layout: str
) -> List[Tuple[str, str]]:
    """The keywords of the continuous margin of an ``e()`` factor, in the basis compiled for."""
    if st.target_basis not in SEPARABLE_BASES:
        return _drop_smooth_only(factor.kws, st.drops)
    context = {"n_unique": n_unique, "n_train": st.n_train, "label": factor.label, "report": st.report}
    kws = _translate_separable_kwargs(
        factor.kws, st.target_basis, inside_te=True, default_d=10, constant_extrapolation=True,
        drops=st.drops, e_context=context, layout=layout,
    )
    if pairwise:
        kws = _cap_pairwise(kws, st.target_basis)
    return _add_placement(_resolve_adaptive(kws, st.target_basis, st.drops), st.target_basis, st.placement)


def _with_kwargs(name: str, first: str, kws: Sequence[Tuple[str, str]]) -> str:
    suffix = "".join(f", {k}={v}" for k, v in kws)
    return f"{name}({first}{suffix})"


def _compile_interaction(st: "_Compilation", t: str, logical_key: str) -> None:
    """An interaction, however it is written: ``a:b``, ``te(a, b)`` or ``e(a, b)``. Its factors are ``e()`` features, bare
    columns (routed by dtype and geometry) and terms as written; they give one tensor product in the basis compiled for."""
    df, dates, drops, target_basis = st.df, st.dates, st.drops, st.target_basis
    te_kws: List[Tuple[str, str]] = []
    factors = _interaction_factors(t, [], st, te_kws)
    if len(factors) < 2:
        raise ValueError(f"An interaction needs at least two factors: {t!r} in {st.formula!r}")

    categorical = [f.kind == "e" and f.text in df.columns and _is_te_categorical(df[f.text], dates) for f in factors]
    smooth_only = all(f.kind == "e" and not cat for f, cat in zip(factors, categorical))
    n_unique = [_n_unique(df, [f.text]) for f in factors]

    # A multivariate basis writes a joint term of continuous features that share their keys.
    if target_basis in MULTIVARIATE_BASES and smooth_only and all(f.kws == factors[0].kws for f in factors):
        kws = _drop_smooth_only(factors[0].kws, drops) + te_kws
        others = "|".join(f.text for f in factors[1:])
        st.compiled_terms.append(_with_kwargs(target_basis, f"{factors[0].text}, others='{others}'", kws))
        st.claim(logical_key, f"effect_{factors[0].text}")
        return

    pairwise = (
        st.high_dim_strategy == "pairwise" and target_basis in SEPARABLE_BASES and smooth_only and len(factors) > st.max_te_dim
    )
    margins: List[str] = []
    names: List[str] = []
    several = [_has_several_columns(st, f) for f in factors]
    for index, (factor, is_category, count) in enumerate(zip(factors, categorical, n_unique)):
        if factor.kind == "bare":
            margins.append(_route_bare_term(st, factor.text, t))
            names.append(factor.text)
        elif factor.kind == "e":
            if is_category:
                margins.append(_format_cat_term(factor.text, df, factor.kws, drops=drops))
            else:
                layout = "tensor" if any(several[:index] + several[index + 1:]) else "slope"
                margins.append(_with_kwargs(target_basis, factor.text, _e_margin_kwargs(st, factor, count, pairwise, layout)))
            names.append(factor.text)
        else:
            if st.has_generic_e:
                margins.append(factor.text)
            else:
                rewritten = _rewrite_smooth_s_to_basis(factor.text, target_basis, inside_te=True, drops=drops)
                margins.append(_place_written_term(rewritten, st.placement))
            features, _ = _strip_smooth_kwargs(split_args_respecting_parentheses(_FUNC_RE.match(factor.text).group(2)))
            if features:
                names.append(features[0])

    # A linear basis has no tensor of smooth factors: each factor enters on its own.
    if target_basis == "l" and (_term_has_e(t) or not st.has_generic_e):
        for margin, name in zip(margins, names):
            if te_kws and margin.startswith("l("):
                margin = margin[:-1] + "".join(f", {k}={v}" for k, v in te_kws) + ")"
            st.compiled_terms.append(margin)
            st.claim(logical_key, f"effect_{name}")
        return

    for indices in itertools.combinations(range(len(margins)), 2) if pairwise else [range(len(margins))]:
        parts = [margins[i] for i in indices] + [f"{k}={v}" for k, v in te_kws]
        st.compiled_terms.append(f"te({', '.join(parts)})")
        st.claim(logical_key, f"effect_te_{'_x_'.join(names[i] for i in indices)}")
#: </interaction_terms>


def _compile_bare_term(st: _Compilation, t: str) -> None:
    """A bare column, routed by its dtype and geometry."""
    if not _IDENT_RE.match(t):
        raise ValueError(f"Malformed formula term {t!r} in {st.formula!r}")
    st.compiled_terms.append(_route_bare_term(st, t, t))
    st.claim(t, f"effect_{t}")


def _compile_e_term(st: _Compilation, t: str, args: List[str]) -> None:
    """A generic ``e()`` term in the basis compiled for; with several features it is their interaction."""
    df = st.df
    drops = st.drops
    target_basis = st.target_basis
    pos_feats: List[str] = []
    kw_items: List[Tuple[str, str]] = []
    others_feats: List[str] = []
    for arg in args:
        pm = _PARAM_RE.match(arg)
        if pm:
            k_str = pm.group(1).strip()
            v_str = pm.group(2).strip()
            if k_str in ("others", "additional_features"):
                others_feats.extend(_parse_others(v_str))
            else:
                kw_items.append((k_str, v_str))
        else:
            pos_feats.append(arg.strip())

    features = pos_feats + [f for f in others_feats if f not in pos_feats]
    if not features:
        raise ValueError(f"Generic term {t!r} requires at least one feature.")
    logical_key = f"e({', '.join(features)})"
    if len(features) > 1:
        _compile_interaction(st, t, logical_key)
        return

    feature = features[0]
    kw_items = _drop_coords(kw_items, drops)
    if feature in df.columns and _is_strict_categorical_series(df[feature]):
        st.compiled_terms.append(_format_cat_term(feature, df, kw_items, drops=drops))
    else:
        if target_basis in SEPARABLE_BASES:
            context = {"n_unique": _n_unique(df, features), "n_train": st.n_train, "label": t, "report": st.report}
            kws = _translate_separable_kwargs(
                kw_items, target_basis, inside_te=False, default_d=10, constant_extrapolation=True,
                drops=drops, e_context=context,
            )
            kws = _add_placement(_resolve_adaptive(kws, target_basis, drops), target_basis, st.placement)
        else:
            kws = _drop_smooth_only(kw_items, drops)
        st.compiled_terms.append(_with_kwargs(target_basis, feature, kws))
    st.claim(logical_key, f"effect_{feature}")


def _compile_explicit_term(st: _Compilation, t: str, ttype: str, args: List[str]) -> None:
    """An explicitly written term, rewritten to the basis only in a formula without ``e()``."""
    drops = st.drops
    target_basis = st.target_basis
    compiled_terms = st.compiled_terms
    has_generic_e = st.has_generic_e
    if has_generic_e:
        compiled = t
    elif ttype == "te" and target_basis not in SEPARABLE_BASES:
        smooth_margins: List[Tuple[str, List[Tuple[str, str]]]] = []
        other_margins: List[str] = []
        te_kws: List[Tuple[str, str]] = []
        for a in args:
            pm = _PARAM_RE.match(a)
            if pm:
                if pm.group(1).strip() not in _SMOOTH_ONLY_KWARGS:
                    te_kws.append((pm.group(1).strip(), pm.group(2).strip()))
                continue
            sm = _FUNC_RE.match(a.strip())
            if sm and sm.group(1).lower() in SEPARABLE_BASES:
                s_feats, s_kws = _strip_smooth_kwargs(split_args_respecting_parentheses(sm.group(2)))
                if s_feats:
                    smooth_margins.append((s_feats[0], s_kws))
            else:
                other_margins.append(a.strip())

        if other_margins:
            rebuilt_margins = []
            for sf, s_kws in smooth_margins:
                merged_kws = s_kws + [kv for kv in te_kws if kv[0] not in {k for k, _ in s_kws}]
                kw_suf = (", " + ", ".join(f"{k}={v}" for k, v in merged_kws)) if merged_kws else ""
                rebuilt_margins.append(f"{target_basis}({sf}{kw_suf})")
            rebuilt_margins.extend(other_margins)
            compiled = f"te({', '.join(rebuilt_margins)})"
            compiled_terms.append(compiled)
            for ec in _expected_effect_cols_for_explicit(compiled):
                st.claim(t, ec)
            return

        if target_basis == "l" and smooth_margins:
            for sf, s_kws in smooth_margins:
                merged_kws = s_kws + [kv for kv in te_kws if kv[0] not in {k for k, _ in s_kws}]
                kw_suf = (", " + ", ".join(f"{k}={v}" for k, v in merged_kws)) if merged_kws else ""
                compiled_terms.append(f"l({sf}{kw_suf})")
                st.claim(t, f"effect_{sf}")
            return
        if target_basis in MULTIVARIATE_BASES and smooth_margins:
            first_f, first_kws = smooth_margins[0]
            merged_kws = first_kws + [kv for kv in te_kws if kv[0] not in {k for k, _ in first_kws}]
            kw_suf = (", " + ", ".join(f"{k}={v}" for k, v in merged_kws)) if merged_kws else ""
            if len(smooth_margins) == 1:
                compiled = f"{target_basis}({first_f}{kw_suf})"
            else:
                others_joined = "|".join(sf for sf, _ in smooth_margins[1:])
                compiled = f"{target_basis}({first_f}, others='{others_joined}'{kw_suf})"
            compiled_terms.append(compiled)
            st.claim(t, f"effect_{first_f}")
            return
        compiled = _rewrite_smooth_s_to_basis(t, target_basis, drops=drops)
    else:
        compiled = _rewrite_smooth_s_to_basis(t, target_basis, drops=drops)
    if not has_generic_e:
        compiled = _place_written_term(compiled, st.placement)
    compiled_terms.append(compiled)
    for ec in _expected_effect_cols_for_explicit(compiled):
        st.claim(t, ec)


def _compile_tam_formula(
    formula: str,
    df: pd.DataFrame,
    target_basis: str,
    *,
    high_dim_strategy: str = "full",
    max_te_dim: int = 2,
    offset_col: Optional[str] = None,
    date_col: Optional[str] = None,
    report: Optional[Dict[str, Any]] = None,
    placement: str = "auto",
    bare_routes: Optional[Routes] = None,
) -> Tuple[str, Dict[str, List[str]], List[Tuple[str, str]]]:
    """Implementation of :func:`compile_tam_formula`; also returns the ``(term, keyword)`` pairs that were ignored."""
    if target_basis in QUANTILE_TWINS:
        target_basis, placement = QUANTILE_TWINS[target_basis], "quantile"
    drops = _DropLog()
    if report is not None:
        report.clear()
        report["inferred_terms"] = []
        report["clamped_d"] = []
    if "~" not in formula:
        raise ValueError(f"Invalid formula (expected '~'): {formula!r}")
    target_col, rhs = [s.strip() for s in formula.split("~", 1)]
    if not rhs:
        raise ValueError(f"Empty RHS in formula: {formula!r}")

    dates = _date_values(df, date_col)
    n_train = len(df)
    raw_terms = split_args_respecting_parentheses(rhs, delimiter="+")
    has_generic_e = any(_term_has_e(t) for t in raw_terms)

    st = _Compilation(
        formula=formula, df=df, target_basis=target_basis, dates=dates, n_train=n_train,
        high_dim_strategy=high_dim_strategy, max_te_dim=max_te_dim, has_generic_e=has_generic_e, drops=drops, report=report,
        placement=placement, bare_routes=bare_routes,
    )
    compiled_terms, term_group_map = st.compiled_terms, st.term_group_map
    has_offset = False

    for term in raw_terms:
        t = term.strip()
        drops.term = t
        if t == "1":
            compiled_terms.append("1")
            continue
        colon_parts = split_args_respecting_parentheses(t, delimiter=":")
        if len(colon_parts) >= 2:
            _compile_interaction(st, t, t)
            continue
        m = _FUNC_RE.match(t)
        if not m:
            _compile_bare_term(st, t)
            continue
        ttype = m.group(1).lower()
        args = split_args_respecting_parentheses(m.group(2))
        if ttype == "e":
            _compile_e_term(st, t, args)
            continue
        if ttype == "te" and _holds_generic_factor(t):
            _compile_interaction(st, t, t)
            continue
        has_offset = has_offset or ttype == "offset"
        _compile_explicit_term(st, t, ttype, args)


    written = list(compiled_terms)
    kept = list(range(len(written)))
    if target_basis == "l":
        seen_linear: set[str] = set()
        deduped_terms: List[str] = []
        kept = []
        for index, ct in enumerate(written):
            cm = _FUNC_RE.match(ct)
            if cm and cm.group(1).lower() == "l":
                c_feats, _ = _strip_smooth_kwargs(split_args_respecting_parentheses(cm.group(2)))
                if c_feats:
                    if c_feats[0] in seen_linear:
                        continue
                    seen_linear.add(c_feats[0])
            deduped_terms.append(ct)
            kept.append(index)
        compiled_terms = deduped_terms

    if offset_col and not has_offset:
        compiled_terms.append(f"offset({offset_col})")
        st.claim(f"offset({offset_col})", f"effect_offset_{offset_col}")

    if report is not None:
        report["term_positions"] = _effect_positions(st.claims, written, kept)
    compiled_formula = f"{target_col} ~ " + " + ".join(compiled_terms)
    return compiled_formula, term_group_map, drops.items
