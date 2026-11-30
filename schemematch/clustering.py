"""Beneficiary clustering: pick k by silhouette, fit KMeans, describe clusters."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

_OCC_LABEL = {
    "farmer": "farmers", "daily_wage": "daily-wage workers", "self_employed": "self-employed",
    "salaried": "salaried workers", "student": "students", "unemployed": "job seekers",
    "homemaker": "homemakers",
}


def choose_k(X: np.ndarray, k_range=range(4, 11), seed: int = 0) -> tuple[int, dict[int, float]]:
    scores: dict[int, float] = {}
    sample = min(2000, len(X))
    for k in k_range:
        if k >= len(X):
            break
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
        if len(set(labels)) < 2:
            continue
        scores[k] = float(silhouette_score(X, labels, sample_size=sample, random_state=seed))
    best = max(scores, key=scores.get)
    return best, scores


def fit_clusters(X: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)


def _name(row: pd.Series) -> str:
    age = "Young" if row["age_median"] < 30 else "Senior" if row["age_median"] >= 55 else "Working-age"
    area = "rural" if row["rural_share"] > 0.65 else "urban" if row["rural_share"] < 0.35 else "mixed-area"
    inc = row["income_median"]
    band = "very low income" if inc < 9_000 else "low income" if inc < 15_000 else "middle income" if inc < 25_000 else "higher income"
    return f"{age} {area} {_OCC_LABEL.get(row['top_occupation'], row['top_occupation'])} ({band})"


def profile_clusters(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    d = df.assign(cluster=np.asarray(labels))
    g = d.groupby("cluster")
    prof = pd.DataFrame({
        "size": g.size(),
        "age_median": g["age"].median(),
        "income_median": g["monthly_income"].median(),
        "household_median": g["household_size"].median(),
        "rural_share": g["area"].apply(lambda s: (s == "rural").mean()),
        "disabled_share": g["disability"].mean(),
        "owns_house_share": g["owns_house"].mean(),
        "top_occupation": g["occupation"].agg(lambda s: s.value_counts().idxmax()),
    })
    prof["top_occupation_share"] = g["occupation"].apply(lambda s: s.value_counts(normalize=True).iloc[0])
    names = prof.apply(_name, axis=1)
    prof["name"] = [f"C{i}: {n}" for i, n in names.items()]
    return prof
