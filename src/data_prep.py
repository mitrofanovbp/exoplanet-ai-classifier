from __future__ import annotations
import pandas as pd
import numpy as np
from typing import List, Iterable, Optional

DEFAULT_DROP_COLS = ["rowid", "name", "planet_name", "hostname", "disc_refname"]

# Leakage columns typical for KOI/Kepler tables
DEFAULT_LEAKY_COLS = [
    "koi_disposition", "koi_pdisposition", "koi_score",
    "koi_fpflag_nt", "koi_fpflag_ss", "koi_fpflag_co", "koi_fpflag_ec",
]


def basic_clean(df: pd.DataFrame, drop_cols: List[str] | None = None) -> pd.DataFrame:
    drop_cols = drop_cols or DEFAULT_DROP_COLS
    cols_to_drop = [c for c in drop_cols if c in df.columns]
    df = df.drop(columns=cols_to_drop, errors="ignore")
    df = df.drop_duplicates()
    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def coerce_numeric(df: pd.DataFrame, exclude: Optional[Iterable[str]] = None) -> pd.DataFrame:
    exclude = set(exclude or [])
    out = df.copy()
    for col in out.columns:
        if col in exclude:
            continue
        if out[col].dtype == "object":
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def ensure_binary_target(
        df: pd.DataFrame,
        target: str,
        *,
        label_col: str = "koi_disposition",
        candidate_as: Optional[int] = 0,
        mapping: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Create the binary target if missing.
    Default mapping for KOI:
      CONFIRMED -> 1; FALSE POSITIVE -> 0; CANDIDATE -> candidate_as (or drop if None)
    You can pass a custom mapping if using other catalogs.
    """
    if target in df.columns:
        return df

    if label_col not in df.columns:
        raise ValueError(f"Target '{target}' not found and cannot be derived: missing '{label_col}'.")

    base_map = mapping or {"CONFIRMED": 1, "FALSE POSITIVE": 0}
    out = df.copy()
    if candidate_as is None:
        out = out[out[label_col].isin(base_map.keys())]
        out[target] = out[label_col].map(base_map).astype("float")
    else:
        use_map = {**base_map, "CANDIDATE": int(candidate_as)}
        out[target] = out[label_col].map(use_map).astype("float")
    return out


def drop_leaky(df: pd.DataFrame, extra_leaky: Optional[Iterable[str]] = None) -> pd.DataFrame:
    to_drop = set(DEFAULT_LEAKY_COLS)
    if extra_leaky:
        to_drop.update([c for c in extra_leaky if c])
    keep = [c for c in df.columns if c not in to_drop]
    return df[keep]


def simple_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "pl_orbper" in out.columns:
        out["pl_orbper_log"] = np.log1p(out["pl_orbper"].clip(lower=0))
    if all(c in out.columns for c in ["pl_bmasse", "pl_rade"]):
        out["mass_radius_ratio"] = out["pl_bmasse"] / out["pl_rade"].replace(0, np.nan)
    return out


def finalize_for_model(df: pd.DataFrame, target: str) -> pd.DataFrame:
    return df.dropna(subset=[target])


def keep_numeric_plus_target(df: pd.DataFrame, target: str) -> pd.DataFrame:
    if target not in df.columns:
        raise ValueError(f"Target '{target}' not found")
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    cols = [c for c in numeric_cols if c != target] + [target]
    return df[cols]


# -------- Training/inference convenience --------

def prepare_training_frame(
        df: pd.DataFrame,
        target: str,
        *,
        drop_meta: bool = True,
        label_col: str = "koi_disposition",
        candidate_as: Optional[int] = 0,
        drop_candidates_entirely: bool = False,
        extra_leaky: Optional[Iterable[str]] = None,
        coerce_numeric_first: bool = True,
) -> pd.DataFrame:
    out = df.copy()
    if drop_meta:
        out = basic_clean(out)

    out = ensure_binary_target(out, target, label_col=label_col, candidate_as=candidate_as)

    if drop_candidates_entirely and label_col in out.columns:
        allowed = {"CONFIRMED", "FALSE POSITIVE"}
        out = out[out[label_col].isin(allowed)]

    out = drop_leaky(out, extra_leaky=extra_leaky)
    if coerce_numeric_first:
        out = coerce_numeric(out, exclude=[target])
    out = simple_features(out)
    out = finalize_for_model(out, target)
    out = keep_numeric_plus_target(out, target)
    out[target] = out[target].astype(int)
    return out


def prepare_inference_frame(
        df: pd.DataFrame,
        *,
        drop_meta: bool = True,
        extra_leaky: Optional[Iterable[str]] = None,
        coerce_numeric_first: bool = True,
) -> pd.DataFrame:
    """Same cleaning/features as training, but without target creation."""
    out = df.copy()
    if drop_meta:
        out = basic_clean(out)
    out = drop_leaky(out, extra_leaky=extra_leaky)
    if coerce_numeric_first:
        out = coerce_numeric(out)
    out = simple_features(out)
    return out.select_dtypes(include=["number"])
