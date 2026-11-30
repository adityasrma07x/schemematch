"""End-to-end pipeline: features -> clusters -> eligibility -> recommendations -> report."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .clustering import choose_k, fit_clusters, profile_clusters
from .evaluation import holdout_evaluation
from .features import build_features
from .matching import eligibility_matrix, scheme_gaps, score_matrix, top_recommendations
from .report import render_report
from .schemes import SCHEMES, REQUIRED_COLUMNS


def load_beneficiaries(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read a CSV with REQUIRED_COLUMNS and optional `enrolled_<scheme_id>` 0/1 columns."""
    raw = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"Input CSV is missing columns: {missing}")
    df = raw[REQUIRED_COLUMNS].copy()
    df["disability"] = df["disability"].astype(bool)
    df["owns_house"] = df["owns_house"].astype(bool)
    enrolled = pd.DataFrame(
        {s.id: raw.get(f"enrolled_{s.id}", pd.Series(0, index=raw.index)).astype(bool) for s in SCHEMES},
        index=df.index,
    )
    return df, enrolled


def run_pipeline(df: pd.DataFrame, enrolled: pd.DataFrame, out_dir: str | Path,
                 k: int | None = None, seed: int = 0, top_n: int = 3) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = df.reset_index(drop=True)
    enrolled = enrolled.reset_index(drop=True)

    X, _ = build_features(df)
    if k is None:
        k, k_scores = choose_k(X, seed=seed)
    else:
        k_scores = {}
    labels = fit_clusters(X, k, seed=seed)
    profiles = profile_clusters(df, labels)
    names = profiles["name"].to_dict()

    elig = eligibility_matrix(df)
    scores, uptake = score_matrix(df, elig, enrolled, labels)
    recs = top_recommendations(df, scores, uptake, labels, names, top_n=top_n)
    gaps = scheme_gaps(elig, enrolled)
    evaluation = holdout_evaluation(df, elig, enrolled, labels, top_n=1, seed=seed)

    recs.to_csv(out / "recommendations.csv", index=False)
    profiles.to_csv(out / "cluster_profiles.csv")
    gaps.to_csv(out / "scheme_gaps.csv")
    pd.DataFrame({"id": df["id"], "cluster": labels, "cluster_name": [names[c] for c in labels]}).to_csv(
        out / "beneficiary_clusters.csv", index=False)

    metrics = {
        "beneficiaries": len(df), "k": int(k),
        "silhouette_by_k": {str(a): round(b, 4) for a, b in k_scores.items()},
        "people_with_open_eligibility": int((scores.to_numpy() > 0).any(axis=1).sum()),
        "total_unclaimed_eligibilities": int((scores.to_numpy() > 0).sum()),
        "evaluation": evaluation,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "report.html").write_text(render_report(profiles, uptake, gaps, recs, metrics), encoding="utf-8")
    return metrics
