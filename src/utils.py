from __future__ import annotations
import os, json
from typing import List, Tuple 
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

_NUMERIC_KINDS = {"i", "u", "f"}

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_json(obj, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def infer_task_type(y: pd.Series, explicit: str | None = None) -> str:
    """
    Bestäm om vi gör 'classification' eller 'regression'.
    - Om explicit är satt -> använd den
    - Annars: numerisk target med många unika -> regression, annars classification
    """
    if explicit in {"classification", "regression"}:
        return explicit

    if np.issubdtype(y.dtype, np.number):
        nunique = y.nunique(dropna=True)
        return "regression" if nunique > 10 else "classification"
    return "classification"

def get_feature_lists(df: pd.DataFrame, target: str) -> Tuple[List[str], List[str]]:
    """Returnera (numeriska_funktioner, kategoriska_funktioner) utan target."""
    features = [c for c in df.columns if c != target]
    numeric_features = [c for c in features if df[c].dtype.kind in _NUMERIC_KINDS]
    categorical_features = [c for c in features if c not in numeric_features]
    return numeric_features, categorical_features

def is_binary_classification(y: pd.Series) -> bool:
    return y.nunique(dropna=True) == 2

def compute_cramers_v_matrix(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """
    Cramér's V för alla par av kategoriska kolumner (bias-korrigerad).
    """
    def cramers_v(x, y):
        table = pd.crosstab(x, y)
        if table.size == 0:
            return np.nan
        chi2, _, _, _ = chi2_contingency(table)
        n = table.values.sum()
        if n == 0:
            return np.nan
        phi2 = chi2 / n
        r, k = table.shape
        phi2corr = max(0, phi2 - ((k - 1)*(r - 1))/(n - 1))
        rcorr = r - ((r - 1)**2)/(n - 1)
        kcorr = k - ((k - 1)**2)/(n - 1)
        denom = min((kcorr - 1), (rcorr - 1))
        return np.sqrt(phi2corr / denom) if denom > 0 else np.nan

    m = pd.DataFrame(index=cols, columns=cols, dtype=float)
    for i, c1 in enumerate(cols):
        for j, c2 in enumerate(cols):
            if j < i:
                continue
            v = cramers_v(df[c1], df[c2])
            m.loc[c1, c2] = v
            m.loc[c2, c1] = v
    return m

