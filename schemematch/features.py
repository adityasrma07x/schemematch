"""Feature engineering for clustering."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["age", "log_income", "household_size", "land_acres", "education"]
CATEGORICAL = ["gender", "occupation", "area"]
BINARY = ["disability", "owns_house"]
AREA_WEIGHT = 2.5


def build_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    d = df.copy()
    d["log_income"] = np.log1p(d["monthly_income"])
    for c in BINARY:
        d[c] = d[c].astype(float)
    ct = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("bin", "passthrough", BINARY),
    ])
    X = np.asarray(ct.fit_transform(d), dtype=float)
    names = list(ct.get_feature_names_out())
    # Where someone lives drives which schemes reach them; give it extra pull in the clustering.
    w = np.array([AREA_WEIGHT if n.startswith("cat__area_") else 1.0 for n in names])
    return X * w, names
