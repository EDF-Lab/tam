# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

"""How the rows of a fit are cut: the validation split, the cross-validation folds, ``split=`` and frame lists."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

STRATEGIES: Tuple[str, ...] = ("auto", "holdout", "holdout_refit", "cv", "select")
CANDIDATES: Tuple[str, ...] = ("holdout", "holdout_refit", "cv")
#: Validation sets, development sets and groups smaller than this are too small to rank anything on.
MIN_ROWS = 10


def _blocks(units: np.ndarray, k: int, shares: Optional[Sequence[float]]) -> List[np.ndarray]:
    """``units`` cut into ``k`` consecutive blocks, equal or proportional to ``shares``."""
    if shares is None:
        return np.array_split(units, k)
    weights = np.asarray(shares, dtype=float)[:k]
    edges = np.round(np.cumsum(weights) / weights.sum() * len(units)).astype(int)
    return np.split(units, edges[:-1])


def _fold_labels(n: int, k: int, shares: Optional[Sequence[float]]) -> np.ndarray:
    if shares is None:
        return np.arange(n) % k
    return np.concatenate([np.full(len(blk), i) for i, blk in enumerate(_blocks(np.arange(n), k, shares))]).astype(int)


def _date_cut(df: pd.DataFrame, date_col: Optional[str], val_size: float) -> Optional[Any]:
    """The first validation date of an ordered split, whatever the order of the rows; ``None`` without two dates."""
    if date_col is None or date_col not in df.columns:
        return None
    series = df[date_col]
    unique = np.sort(pd.unique(series.to_numpy()))
    if len(unique) < 2:
        return None
    n_val = max(1, int(round(val_size * len(unique))))
    return unique[max(1, len(unique) - n_val)]


@dataclass(frozen=True)
class SplitSpec:
    """A parsed ``split=``: normalised shares for a validation cut, or a number of folds (with optional shares)."""

    shares: Optional[Tuple[float, ...]] = None
    folds: Optional[int] = None
    fold_shares: Optional[Tuple[float, ...]] = None

    @property
    def val_share(self) -> float:
        return self.shares[-1] if self.shares else 0.2


def parse_split(split: Any, strategy: str, val_size: Optional[float] = None, cv_folds: Optional[int] = None) -> SplitSpec:
    """Read ``split=`` for ``strategy``. ``val_size`` and ``cv_folds`` are the older spellings, ``None`` when not given.

    Raises:
        ValueError: the form does not fit the strategy, or an older spelling disagrees with ``split``.
    """
    default_shares = None if val_size is None else (1.0 - float(val_size), float(val_size))
    if split is None:
        if strategy == "cv":
            return SplitSpec(folds=int(cv_folds or 5))
        if strategy == "select":
            return SplitSpec(shares=default_shares)
        return SplitSpec(shares=default_shares or (0.8, 0.2), folds=None)
    if isinstance(split, Integral) and not isinstance(split, bool):
        if strategy not in ("cv", "auto") or int(split) < 2:
            raise ValueError(f"split={split!r}: a number of folds (at least 2) is for strategy='cv'.")
        spec = SplitSpec(folds=int(split))
    else:
        if isinstance(split, (str, bytes)) or not hasattr(split, "__len__") or not all(isinstance(v, Real) for v in split):
            raise ValueError(f"split must be a number of folds or a sequence of positive shares; got {split!r}.")
        values = np.asarray(split, dtype=float)
        if values.size < 2 or not np.all(np.isfinite(values) & (values > 0.0)):
            raise ValueError(f"split needs at least two positive shares; got {split!r}.")
        shares = tuple(float(v) for v in values / values.sum())
        if strategy == "cv":
            spec = SplitSpec(folds=len(shares), fold_shares=shares)
        elif len(shares) == 2 or (strategy == "select" and len(shares) == 3):
            spec = SplitSpec(shares=shares)
        else:
            raise ValueError(f"split={split!r} has {len(shares)} shares: strategy={strategy!r} takes 2" + (" or 3." if strategy == "select" else "."))
    if val_size is not None and spec.shares is not None and abs(spec.shares[-1] - float(val_size)) > 1e-9:
        raise ValueError(f"val_size={val_size} disagrees with split={split!r}; give one of them.")
    if cv_folds is not None and spec.folds is not None and spec.folds != int(cv_folds):
        raise ValueError(f"cv_folds={cv_folds} disagrees with split={split!r}; give one of them.")
    return spec


def resolve_frames(
    X: Any, y: Any, strategy: str, split: Any, dev_data: Optional[pd.DataFrame], val_data: Optional[pd.DataFrame]
) -> Tuple[Any, Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[List[pd.DataFrame]]]:
    """``(X, dev_data, val_data, blocks)`` from the data arguments of ``fit``; a list of frames is unpacked.

    ``blocks`` is set for ``strategy="cv"`` with a list: the frames are the cross-validation blocks.
    """
    blocks = None
    if isinstance(X, (list, tuple)) and len(X) and all(isinstance(f, pd.DataFrame) for f in X):
        if split is not None or dev_data is not None or val_data is not None or y is not None:
            raise ValueError("A list of frames already says how the data is cut: give no split, y, dev_data or val_data.")
        if len(X) < 2:
            raise ValueError("A list of frames needs at least two of them.")
        if strategy == "cv":
            blocks, X = list(X), pd.concat(list(X), ignore_index=True)
        elif len(X) == 2:
            X, val_data = X
        elif len(X) == 3 and strategy == "select":
            X, dev_data, val_data = X
        else:
            raise ValueError(f"A list of {len(X)} frames is for strategy='cv' (blocks) or, with three, strategy='select'.")
    if split is not None and (dev_data is not None or val_data is not None):
        raise ValueError("split cuts one frame: it cannot be given with dev_data or val_data.")
    if dev_data is not None and val_data is None:
        raise ValueError("dev_data needs val_data, the frame the candidates are judged on.")
    if dev_data is not None and strategy != "select":
        raise ValueError("dev_data is only used by strategy='select'.")
    for name, frame in (("val_data", val_data), ("dev_data", dev_data)):
        if frame is not None and len(frame) == 0:
            raise ValueError(f"{name} has no row. Check the dates or the filter that cut it.")
    return X, dev_data, val_data, blocks


def block_folds(blocks: Sequence[pd.DataFrame], date_col: Optional[str], ordered: Optional[bool]) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Folds of the concatenation of ``blocks``: each block is validated on once.

    Raises:
        ValueError: with dates and ordered data, a block does not start after the one before it ends.
    """
    if date_col is not None and ordered is not False:
        for before, after in zip(blocks, blocks[1:]):
            if not before[date_col].max() < after[date_col].min():
                raise ValueError("The cross-validation frames must follow each other in time, without overlap.")
    edges = np.cumsum([0] + [len(b) for b in blocks])
    every = np.arange(edges[-1])
    return [(np.concatenate([every[:lo], every[hi:]]), every[lo:hi]) for lo, hi in zip(edges, edges[1:])]


def shortest(df: pd.DataFrame, group_col: Optional[str]) -> int:
    """Rows of the shortest group (all the rows without a group column)."""
    if group_col is not None and group_col in df.columns and len(df):
        return int(df[group_col].value_counts().min())
    return len(df)


def _split_single_df(
    df_part: pd.DataFrame,
    target_col: str,
    loss_name: str,
    val_size: float,
    is_ord: bool,
    rng: np.random.Generator,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    n = len(df_part)
    if n < 2:
        return df_part, df_part.iloc[0:0]
    n_val = max(1, int(round(val_size * n)))
    n_tr = max(1, n - n_val)
    if is_ord:
        return df_part.iloc[:n_tr], df_part.iloc[n_tr:]
    if loss_name == "binomial":
        y_arr = df_part[target_col].to_numpy(float)
        idx_tr, idx_va = [], []
        for cls in np.unique(y_arr):
            c_idx = np.where(y_arr == cls)[0].copy()
            rng.shuffle(c_idx)
            nv_c = max(1, int(round(val_size * len(c_idx)))) if len(c_idx) > 2 else 0
            idx_va.extend(c_idx[:nv_c].tolist())
            idx_tr.extend(c_idx[nv_c:].tolist())
        return df_part.iloc[idx_tr], df_part.iloc[idx_va]
    perm = rng.permutation(n)
    return df_part.iloc[perm[:n_tr]], df_part.iloc[perm[n_tr:]]


def validation_overlap_mask(
    df: pd.DataFrame,
    val_data: pd.DataFrame,
    date_col: Optional[str] = None,
    group_col: Optional[str] = None,
) -> np.ndarray:
    """Flag the rows of ``df`` that also appear in ``val_data``.

    A row is identified by ``(date_col, group_col)`` when both are set, by ``date_col`` alone when only it is set, and
    otherwise by every column the two frames share (features and target).
    """
    if len(df) == 0 or len(val_data) == 0:
        return np.zeros(len(df), dtype=bool)
    if date_col and date_col in df.columns and date_col in val_data.columns:
        keys = [date_col]
        if group_col and group_col in df.columns and group_col in val_data.columns:
            keys.append(group_col)
    else:
        keys = [c for c in df.columns if c in val_data.columns]
    if not keys:
        return np.zeros(len(df), dtype=bool)
    marker = val_data[keys].drop_duplicates().assign(_tam_in_val=True)
    merged = df[keys].merge(marker, on=keys, how="left")
    return merged["_tam_in_val"].notna().to_numpy()


def split_train_val(
    df: pd.DataFrame,
    target_col: str,
    loss_name: str,
    n_bases: int,
    val_size: float,
    ordered: Optional[bool],
    date_col: Optional[str],
    random_state: int,
    val_data: Optional[pd.DataFrame],
    group_col: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, bool]:
    """Create leak-free train/validation split (bypassing split for single-basis fits)."""
    if val_data is not None:
        return df.reset_index(drop=True), val_data.reset_index(drop=True), False
    if n_bases == 1:
        return df.reset_index(drop=True), df.reset_index(drop=True), True

    is_ord = ordered if ordered is not None else (
        date_col is not None or isinstance(df.index, pd.DatetimeIndex)
    )
    rng = np.random.default_rng(random_state)
    cut = _date_cut(df, date_col, val_size) if is_ord else None

    def one(part: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        if cut is not None:
            late = part[date_col].to_numpy() >= cut
            if late.any() and not late.all():
                return part[~late], part[late]
        # no date cut, or a group lying entirely on one side of it: that group is cut on its own rows, in date order
        if is_ord and date_col in part.columns:
            part = part.sort_values(date_col, kind="stable")
        return _split_single_df(part, target_col, loss_name, val_size, is_ord, rng)

    if group_col is not None and group_col in df.columns:
        tr_parts: List[pd.DataFrame] = []
        va_parts: List[pd.DataFrame] = []
        for _, g_df in df.groupby(group_col, sort=False):
            g_tr, g_va = one(g_df)
            if len(g_tr) > 0:
                tr_parts.append(g_tr)
            if len(g_va) > 0:
                va_parts.append(g_va)
        df_tr = pd.concat(tr_parts, axis=0).reset_index(drop=True) if tr_parts else df.iloc[0:0].copy()
        df_va = pd.concat(va_parts, axis=0).reset_index(drop=True) if va_parts else df.iloc[0:0].copy()
        return df_tr, df_va, False

    df_tr, df_va = one(df)
    return df_tr.reset_index(drop=True), df_va.reset_index(drop=True), False


def _every_group_trains(groups: np.ndarray, folds: Sequence[Tuple[np.ndarray, np.ndarray]]) -> bool:
    """Whether every group has rows in the training part of every fold."""
    n_groups = len(pd.unique(groups))
    return all(len(train) > 0 and len(pd.unique(groups[train])) == n_groups for train, _ in folds)


#: <cv_folds>
def make_cv_folds(
    df: pd.DataFrame,
    target_col: str,
    loss_name: str,
    n_splits: int,
    ordered: Optional[bool],
    date_col: Optional[str],
    random_state: int,
    group_col: Optional[str] = None,
    embargo: int = 0,
    shares: Optional[Sequence[float]] = None,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Return ``(train_idx, val_idx)`` positional index arrays whose validation parts cover all of ``df`` once.

    - Ordered data (``ordered=True``, a ``date_col`` or a ``DatetimeIndex``): contiguous chronological blocks. With
      ``date_col`` the blocks are cut on the sorted unique dates, so every group shares the same time blocks. ``embargo``
      drops that many time steps on each side of the validation block from the training fold (kept at 0 when the fold
      would become empty). When a group starts late, or is too short, to be in every training fold, every group is cut
      into chronological blocks of its own dates instead.
    - Unordered data: random K-fold, stratified by class for ``binomial`` and cut inside each group when ``group_col``
      is set, so every group stays in every training fold.
    - ``shares`` (one positive number per fold) gives blocks of unequal size; ``n_splits`` is then their number.

    Raises:
        ValueError: a group holds fewer than 2 rows, so it cannot be both trained on and validated on.
    """
    n = len(df)
    if n < 2:
        return []
    is_ord = ordered if ordered is not None else (date_col is not None or isinstance(df.index, pd.DatetimeIndex))
    embargo = max(0, int(embargo))
    rng = np.random.default_rng(random_state)
    all_pos = np.arange(n, dtype=int)
    if shares is not None:
        n_splits = len(shares)
    if group_col is not None and group_col in df.columns:
        counts = df[group_col].value_counts()
        if int(counts.min()) < 2:
            raise ValueError(f"Cross-validation needs at least 2 rows in every group; {counts.idxmin()!r} has {int(counts.min())}.")

    if is_ord:
        if date_col is not None and date_col in df.columns:
            dates = df[date_col].to_numpy()
            uniq_dates = np.sort(pd.unique(dates))
            n_u = len(uniq_dates)
            k = max(2, min(int(n_splits), n_u))
            rank_map = pd.Series(np.arange(n_u, dtype=int), index=uniq_dates)
            row_ranks = rank_map.loc[dates].to_numpy(dtype=int)
            folds: List[Tuple[np.ndarray, np.ndarray]] = []
            for blk in (b for b in _blocks(np.arange(n_u, dtype=int), k, shares) if len(b) > 0):
                lo, hi = int(blk[0]), int(blk[-1])
                va_mask = (row_ranks >= lo) & (row_ranks <= hi)
                tr_mask = (row_ranks < lo - embargo) | (row_ranks > hi + embargo)
                if not np.any(tr_mask):
                    tr_mask = ~va_mask
                folds.append((all_pos[tr_mask], all_pos[va_mask]))
            if group_col is None or group_col not in df.columns or _every_group_trains(df[group_col].to_numpy(), folds):
                return folds
            # a late or short group would be missing from a training fold: every group is then cut on its own dates

        if group_col is not None and group_col in df.columns:
            g_vals = df[group_col].to_numpy()
            min_g = int(df[group_col].value_counts().min())
            k = max(2, min(int(n_splits), min_g))
            fold_tr: List[List[np.ndarray]] = [[] for _ in range(k)]
            fold_va: List[List[np.ndarray]] = [[] for _ in range(k)]
            for g in pd.unique(g_vals):
                g_pos = all_pos[g_vals == g]
                if date_col is not None and date_col in df.columns:
                    g_pos = g_pos[np.argsort(df[date_col].to_numpy()[g_pos], kind="stable")]
                local = np.arange(len(g_pos), dtype=int)
                for fi, blk in enumerate(_blocks(local, k, shares)):
                    if len(blk) == 0:
                        continue
                    lo, hi = int(blk[0]), int(blk[-1])
                    tr_m = (local < lo - embargo) | (local > hi + embargo)
                    if not np.any(tr_m):
                        tr_m = ~((local >= lo) & (local <= hi))
                    fold_va[fi].append(g_pos[blk])
                    fold_tr[fi].append(g_pos[tr_m])
            return [
                (np.concatenate(fold_tr[fi]), np.concatenate(fold_va[fi]))
                for fi in range(k)
                if fold_va[fi] and fold_tr[fi]
            ]

        k = max(2, min(int(n_splits), n))
        folds = []
        for blk in (b for b in _blocks(all_pos, k, shares) if len(b) > 0):
            lo, hi = int(blk[0]), int(blk[-1])
            tr_mask = (all_pos < lo - embargo) | (all_pos > hi + embargo)
            if not np.any(tr_mask):
                tr_mask = ~((all_pos >= lo) & (all_pos <= hi))
            folds.append((all_pos[tr_mask], blk))
        return folds

    def _iid_assign(pos: np.ndarray, k_eff: int) -> np.ndarray:
        fold_id = np.empty(len(pos), dtype=int)
        if loss_name == "binomial":
            y_sub = df[target_col].to_numpy(float)[pos]
            for cls in np.unique(y_sub):
                c_loc = np.where(y_sub == cls)[0].copy()
                rng.shuffle(c_loc)
                fold_id[c_loc] = _fold_labels(len(c_loc), k_eff, shares)
        else:
            perm = rng.permutation(len(pos))
            fold_id[perm] = _fold_labels(len(pos), k_eff, shares)
        return fold_id

    if group_col is not None and group_col in df.columns:
        g_vals = df[group_col].to_numpy()
        min_g = int(df[group_col].value_counts().min())
        k = max(2, min(int(n_splits), min_g))
        fold_id = np.empty(n, dtype=int)
        for g in pd.unique(g_vals):
            g_pos = all_pos[g_vals == g]
            fold_id[g_pos] = _iid_assign(g_pos, k)
    else:
        k = max(2, min(int(n_splits), n))
        fold_id = _iid_assign(all_pos, k)
    return [(all_pos[fold_id != fi], all_pos[fold_id == fi]) for fi in range(k) if np.any(fold_id == fi)]
#: </cv_folds>
