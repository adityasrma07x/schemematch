"""Scheme matching: hard eligibility + cluster-informed ranking of unclaimed schemes."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .schemes import SCHEMES, Scheme

DEFAULT_WEIGHTS = (0.6, 0.25, 0.15)  # (similar-people uptake, benefit value, need)


def eligibility_matrix(df: pd.DataFrame, schemes: list[Scheme] = SCHEMES) -> pd.DataFrame:
    return pd.DataFrame({s.id: s.rule(df).astype(bool) for s in schemes}, index=df.index)


def cluster_uptake(elig: pd.DataFrame, enrolled: pd.DataFrame, labels, smoothing: float = 5.0) -> pd.DataFrame:
    """Share of *eligible* people in each cluster already enrolled, shrunk toward the global rate."""
    lab = pd.Series(np.asarray(labels), index=elig.index)
    enr = (enrolled & elig).astype(float)
    el = elig.astype(float)
    glob = (enr.sum() / el.sum().replace(0, np.nan)).fillna(0.0)
    return (enr.groupby(lab).sum() + smoothing * glob) / (el.groupby(lab).sum() + smoothing)


def score_matrix(df, elig, enrolled, labels, schemes: list[Scheme] = SCHEMES,
                 weights=DEFAULT_WEIGHTS, smoothing: float = 5.0):
    """Score every (person, scheme). Ineligible or already-enrolled pairs score 0."""
    uptake = cluster_uptake(elig, enrolled, labels, smoothing)
    U = uptake.loc[np.asarray(labels)].to_numpy()
    benefit = np.array([s.benefit for s in schemes])[None, :]
    need = (1 - df["monthly_income"].rank(pct=True)).to_numpy()[:, None]
    raw = weights[0] * U + weights[1] * benefit + weights[2] * need
    open_mask = elig.to_numpy() & ~enrolled.to_numpy()
    scores = pd.DataFrame(np.where(open_mask, raw, 0.0), index=df.index, columns=[s.id for s in schemes])
    return scores, uptake


def top_recommendations(df, scores, uptake, labels, cluster_names, schemes: list[Scheme] = SCHEMES,
                        top_n: int = 3) -> pd.DataFrame:
    S = scores.to_numpy()
    order = np.argsort(-S, axis=1)[:, :top_n]
    labels = np.asarray(labels)
    ids = df["id"].to_numpy()
    rows = []
    for i in range(len(S)):
        for rank, j in enumerate(order[i], 1):
            if S[i, j] <= 0:
                break
            s = schemes[j]
            share = float(uptake.iloc[:, j].loc[labels[i]])
            rows.append({
                "id": ids[i], "rank": rank, "scheme_id": s.id, "scheme": s.name,
                "score": round(float(S[i, j]), 4), "cluster": cluster_names[labels[i]],
                "reason": f"Eligible ({s.rule_text}); {share:.0%} of similar eligible people already use it.",
            })
    return pd.DataFrame(rows, columns=["id", "rank", "scheme_id", "scheme", "score", "cluster", "reason"])


def scheme_gaps(elig: pd.DataFrame, enrolled: pd.DataFrame, schemes: list[Scheme] = SCHEMES) -> pd.DataFrame:
    el = elig.sum()
    en = (enrolled & elig).sum()
    out = pd.DataFrame({
        "scheme": [s.name for s in schemes], "eligible": el.to_numpy(), "enrolled": en.to_numpy(),
    }, index=el.index)
    out["gap"] = out["eligible"] - out["enrolled"]
    out["coverage"] = (out["enrolled"] / out["eligible"].replace(0, np.nan)).fillna(0.0)
    return out.sort_values("gap", ascending=False)
