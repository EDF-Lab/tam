# SPDX-FileCopyrightText: 2023-2026 EDF (Electricité De France)
# SPDX-FileCopyrightText: 2023-2025 Sorbonne Université
# SPDX-FileContributor: Yann Allioux
# SPDX-FileContributor: Nathan Doumèche
# SPDX-FileContributor: Amaury Durand
# SPDX-License-Identifier: LGPL-3.0-or-later

r"""
Utility functions for data loading, preprocessing, and formula parsing.

This module contains shared constants, helper functions for formula interpretation,
and data manipulation routines required by the TAM models.
"""

import importlib.resources as resources
import re
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
import torch

#: <config>
from .hardware import hw
TORCH_DEVICE = hw.device

if hw.supports_float64:
    torch.set_default_dtype(torch.float64)
    NUMPY_DTYPE = np.float64
else:
    torch.set_default_dtype(torch.float32)
    NUMPY_DTYPE = np.float32
#: </config>


def split_args_respecting_parentheses(args_str: str, delimiter: str = ",") -> List[str]:
    r"""
    Splits a delimited string while respecting nested parentheses.

    Ensures that delimiters inside function calls (e.g., commas or pluses inside
    nested terms) do not cause incorrect splitting.

    Validates delimiter integrity (rejects leading, trailing, or consecutive delimiters)
    and verifies parenthesis balance (depth never negative and ends at zero).

    Args:
        args_str: The raw arguments or formula terms string.
        delimiter: Single-character delimiter to split on (defaults to ',').

    Returns:
        A list of separated and stripped token strings. Empty or all-whitespace
        input returns an empty list.

    Raises:
        ValueError: If delimiter is not a single character, if parentheses are
            unbalanced, or if delimiter integrity is violated (leading, trailing,
            or consecutive delimiters producing empty tokens).
    """
    if not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError(
            f"Delimiter must be a single character, got: {delimiter!r}"
        )

    parts: List[str] = []
    current_chars: List[str] = []
    paren_count = 0

    for i, char in enumerate(args_str):
        if char == "(":
            paren_count += 1
            current_chars.append(char)
        elif char == ")":
            paren_count -= 1
            if paren_count < 0:
                raise ValueError(
                    f"Unbalanced parentheses in '{args_str}': unexpected closing parenthesis at position {i}."
                )
            current_chars.append(char)
        elif char == delimiter and paren_count == 0:
            token = "".join(current_chars).strip()
            if not token:
                if not parts:
                    raise ValueError(
                        f"Delimiter integrity error in '{args_str}': leading delimiter '{delimiter}'."
                    )
                else:
                    raise ValueError(
                        f"Delimiter integrity error in '{args_str}': consecutive delimiters '{delimiter}'."
                    )
            parts.append(token)
            current_chars = []
        else:
            current_chars.append(char)

    if paren_count != 0:
        raise ValueError(
            f"Unbalanced parentheses in '{args_str}': unclosed opening parenthesis (depth {paren_count})."
        )

    token = "".join(current_chars).strip()
    if parts:
        if not token:
            raise ValueError(
                f"Delimiter integrity error in '{args_str}': trailing delimiter '{delimiter}'."
            )
        parts.append(token)
    elif token:
        parts.append(token)
    else:
        return []

    return parts

#: <parsing>
def parse_formula_to_terms(formula_str: str) -> Tuple[str, List[Dict]]:
    r"""
    Parses an R-style formula string into a target variable and term definitions.

    Supports standard terms (splines, linear, fourier) and nested interactions
    such as tensor products.

    Syntax Example:
        'Y ~ s(X1, k=10) + l(X2) + te(s(X1), s(X2))'

    Args:
        formula_str: The formula string to parse.

    Returns:
        A tuple containing:
        - target_col (str): The name of the target variable.
        - parsed_terms (List[Dict]): A list of dictionaries defining each term:
          {'feature': str,  # Feature name or 'interaction'
          'type': str,     # Term type (e.g., 's', 'l', 'te')
          'params': dict   # Parameters extracted from arguments}

    Raises:
        ValueError: If the formula format is invalid or terms are malformed.
    """
    try:
        target_col, terms_part = [s.strip() for s in formula_str.split('~')]
    except ValueError:
        raise ValueError(f"Invalid formula. Must contain exactly one '~'. Received: {formula_str}")
        
    if not terms_part:
         raise ValueError(f"Invalid formula. No terms found after '~'. Received: {formula_str}")
         
    terms_list_str = split_args_respecting_parentheses(terms_part, delimiter='+')
    parsed_terms = []
    
    func_regex = re.compile(r'^\s*(\w+)\s*\((.*?)\)\s*$')
    param_regex = re.compile(r'^\s*(\w+)\s*=\s*(.+)\s*$')

    for term_str in terms_list_str:
        if term_str == '1':
            continue
        
        func_match = func_regex.match(term_str)
        
        if func_match:
            term_type_key = func_match.group(1).lower()
            args_str = func_match.group(2)
            
            args_parts = split_args_respecting_parentheses(args_str)
            
            params = {}
            feature_name = "unknown"

            if term_type_key == 'te':
                feature_name = "interaction"
                for i, arg in enumerate(args_parts):
                    param_match = param_regex.match(arg)
                    if param_match:
                        key = param_match.group(1)
                        value_str = param_match.group(2).strip()
                        
                        if (value_str.startswith("'") and value_str.endswith("'")) or \
                           (value_str.startswith('"') and value_str.endswith('"')):
                            value = value_str[1:-1]
                        elif value_str == 'True':
                            value = True
                        elif value_str == 'False':
                            value = False
                        elif value_str == 'None':
                            value = None
                        else:
                            try:
                                value = int(value_str)
                            except ValueError:
                                try:
                                    value = float(value_str)
                                except ValueError:
                                    value = value_str
                        params[key] = value
                    else:
                        unique_arg = arg + " " * i
                        params[unique_arg] = None 
                        try:
                            _, sub_parsed = parse_formula_to_terms(f"DUMMY ~ {arg}")
                            for j, st in enumerate(sub_parsed):
                                for sub_k, sub_v in st['params'].items():
                                    params[f"__sub_{st['feature']}_{sub_k}_{i}_{j}"] = sub_v
                        except ValueError:
                            pass
            
            else:
                if not args_parts:
                    raise ValueError(f"Term '{term_str}' has no arguments.")
                
                feature_name = args_parts[0].strip()
                
                if len(args_parts) > 1:
                    for arg in args_parts[1:]:
                        if not arg:
                            continue
                        
                        param_match = param_regex.match(arg)
                        if param_match:
                            key = param_match.group(1)
                            value_str = param_match.group(2).strip()
                            
                            # Handle quoted strings, booleans, ints, and floats natively
                            if (value_str.startswith("'") and value_str.endswith("'")) or \
                               (value_str.startswith('"') and value_str.endswith('"')):
                                value = value_str[1:-1]
                            elif value_str == 'True':
                                value = True
                            elif value_str == 'False':
                                value = False
                            elif value_str == 'None':
                                value = None
                            else:
                                try:
                                    value = int(value_str)
                                except ValueError:
                                    try:
                                        value = float(value_str)
                                    except ValueError:
                                        value = value_str
                                
                            params[key] = value
                        else:
                            raise ValueError(f"Malformed argument '{arg}' in term '{term_str}'")
                        
            parsed_terms.append({
                'feature': feature_name,
                'type': term_type_key,
                'params': params
            })
        
        else:
            raise ValueError(
                f"Term '{term_str}' is malformed. "
                f"All terms must be function calls (e.g., 'l({term_str})')."
            )
            
    return target_col, parsed_terms
#: </parsing>

#: <dataset>
def load_national_dataset() -> pd.DataFrame:
    r"""
    Loads and preprocesses the national French electricity consumption dataset.

    Performs feature engineering to encode historical events (COVID-19 lockdowns,
    energy crisis) and creates a normalized time feature.

    Returns:
        pd.DataFrame: The preprocessed dataset.
    """
    path = resources.files('tam.data').joinpath('dataset_national.csv')
    with path.open('r') as f:
        data = pd.read_csv(f)

    data = data.copy()
    data["date"] = pd.to_datetime(data["date"], utc=True)
    data['day_type_week'] = data['day_type_week'].astype(np.float64)

    # --- Feature Engineering: Events ---
    data["confinement_covid"] = 0
    data["crise_covid"] = 0
    data["crise_energie"] = 0

    # COVID-19 Lockdowns
    lockdowns = [
        (20200317, 20200511),
        (20201030, 20201215),
        (20210403, 20210503)
    ]
    for start, end in lockdowns:
        mask = ((data["Date"] >= start) & (data["Date"] < end))
        data.loc[mask, "confinement_covid"] = 1

    # Post-lockdown Crisis
    mask_covid = ((data["Date"] >= 20200511) & (data["Date"] < 20221006))
    data.loc[mask_covid, "crise_covid"] = data.loc[mask_covid, "day_type_week"] + 1
    
    jf_mask = (mask_covid) & (data["day_type_jf"] == 1)
    data.loc[jf_mask, "crise_covid"] = 10 * data.loc[jf_mask, "day_type_jf"] + 1

    # Energy Crisis
    mask_energy = data["Date"] >= 20221006
    data.loc[mask_energy, "crise_energie"] = data.loc[mask_energy, "day_type_week"] + 1
    
    jf_energy_mask = (mask_energy) & (data["day_type_jf"] == 1)
    data.loc[jf_energy_mask, "crise_energie"] = 10 * data.loc[jf_energy_mask, "day_type_jf"] + 1

    # Normalized Time (0 to pi)
    n = len(data)
    data['time'] = np.array([i / n * np.pi for i in range(n)], dtype=NUMPY_DTYPE)

    return data
#: </dataset>


def _check_features(dataset: pd.DataFrame, required_features: List[str]) -> None:
    r"""
    Ensures all required feature columns exist in the dataset.

    Args:
        dataset: The DataFrame to validate.
        required_features: List of mandatory column names.

    Raises:
        KeyError: If any features are missing.
    """
    missing_features = set(required_features) - set(dataset.columns)
    if missing_features:
        raise KeyError(f"Missing required features: {list(missing_features)}")

#: <balance>
def _balance_groups(
    dataset: pd.DataFrame,
    group_col: str,
    date_col: str,
    method: str = 'drop'
) -> Tuple[pd.Series, pd.DataFrame]:
    r"""
    Balances groups in a DataFrame to ensure consistent sizes.

    Args:
        dataset: The source DataFrame.
        group_col: Column defining the groups.
        date_col: Date column used for padding logic.
        method: Strategy to use ('drop' to truncate, 'fill' to pad).

    Returns:
        Tuple[pd.Series, pd.DataFrame]: A boolean mask indicating original rows,
        and the balanced DataFrame.
    """    
    if method not in ['drop', 'fill']:
        raise ValueError("Method must be 'drop' or 'fill'.")

    if dataset.empty:
        return pd.Series(dtype=bool), dataset.copy()

    if group_col == "__dummy_group__" and "__dummy_group__" in dataset.columns:
        return pd.Series(True, index=dataset.index), dataset.copy()

    group_counts = dataset[group_col].value_counts()
    
    if group_counts.empty:
        return pd.Series(dtype=bool), dataset.copy()

    min_count, max_count = group_counts.min(), group_counts.max()

    if min_count == max_count:
        return pd.Series(True, index=dataset.index), dataset.copy()

    if method == 'drop':
        balanced_df = dataset.sort_values(date_col).groupby(group_col).head(min_count)
        mask = dataset.index.isin(balanced_df.index)
        return mask, balanced_df.copy()

    if method == 'fill':
        groups_to_fill = group_counts[group_counts < max_count].index
        if len(groups_to_fill) == 0:
            return pd.Series(True, index=dataset.index), dataset.copy()

        date_ser = dataset[date_col]
        date_min = date_ser.min()
        date_max = date_ser.max()
        if len(dataset) > 1 and date_max != date_min:
            delta = (date_max - date_min) / len(dataset)
        else:
            delta = pd.Timedelta(1, unit="D")

        fake_date = date_max + delta
        grouped_indices = dataset.groupby(group_col, sort=False).indices
        has_na = bool(date_ser.isna().any())
        if not has_na and pd.api.types.is_datetime64_any_dtype(date_ser):
            date_arr = pd.Index(date_ser).asi8
        elif not has_na and pd.api.types.is_numeric_dtype(date_ser):
            date_arr = date_ser.to_numpy(copy=False)
        else:
            date_arr = None

        all_positions = []
        all_dates = []
        for value in groups_to_fill:
            pos = grouped_indices.get(value)
            if pos is None or len(pos) == 0:
                continue
            num_missing = int(max_count - group_counts[value])

            if date_arr is not None:
                d_g = date_arr[pos]
                last_pos = int(pos[len(pos) - 1 - int(np.argmax(d_g[::-1]))])
            else:
                df_g = pd.DataFrame({"__pos": pos, "__date": date_ser.iloc[pos].to_numpy()})
                last_pos = int(df_g.sort_values("__date")["__pos"].iloc[-1])

            all_positions.extend([last_pos] * num_missing)
            for _ in range(num_missing):
                all_dates.append(fake_date)
                fake_date += delta

        if not all_positions:
            return pd.Series(True, index=dataset.index), dataset.copy()

        new_rows_df = dataset.iloc[all_positions].reset_index(drop=True)
        new_rows_df[date_col] = pd.Series(all_dates, index=new_rows_df.index)
        balanced_df = pd.concat([dataset, new_rows_df], ignore_index=True)

        original_mask = pd.Series(True, index=dataset.index)
        new_mask = pd.Series(False, index=new_rows_df.index)

        mask = pd.concat([original_mask, new_mask])

        return mask.reset_index(drop=True), balanced_df.reset_index(drop=True)
#: </balance>

#: The group column and the value that stand for "one series" when the user gives no group column. One definition: the fit and the frozen
#: forecast of the aggregators must read and write the weights under the same key.
DUMMY_GROUP_COL = "__dummy_group__"
DUMMY_GROUP_VALUE = "global_group"


def _ensure_dummies(df: pd.DataFrame, group_col: str, date_col: str) -> pd.DataFrame:
    r"""Injects dummy grouping and temporal columns if they are absent."""
    df_out = df.copy()
    if group_col == DUMMY_GROUP_COL and DUMMY_GROUP_COL not in df_out.columns:
        df_out[DUMMY_GROUP_COL] = DUMMY_GROUP_VALUE
    if date_col == "__dummy_date__" and "__dummy_date__" not in df_out.columns:
        # Second-spaced (not daily) so large row counts can't overflow the pandas
        # datetime bound (year 2262): daily spacing overflows past ~95k rows.
        df_out["__dummy_date__"] = pd.Timestamp("2000-01-01") + pd.to_timedelta(np.arange(len(df_out)), unit="s")
    return df_out

def _cleanup_dummies(df: pd.DataFrame, group_col: str, date_col: str) -> pd.DataFrame:
    r"""Removes the dummy columns before returning the DataFrame to the user."""
    cols_to_drop = [
        c for c in [group_col, date_col] 
        if c in ["__dummy_group__", "__dummy_date__"] and c in df.columns
    ]
    if cols_to_drop:
        return df.drop(columns=cols_to_drop)
    return df