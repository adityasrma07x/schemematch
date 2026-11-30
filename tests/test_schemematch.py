import numpy as np
import pandas as pd
import pytest

from schemematch.clustering import choose_k, fit_clusters, profile_clusters
from schemematch.data import generate_beneficiaries, simulate_enrollment
from schemematch.features import build_features
from schemematch.matching import eligibility_matrix, score_matrix, top_recommendations
from schemematch.pipeline import run_pipeline


@pytest.fixture(scope="module")
def world():
    df = generate_beneficiaries(600, seed=1)
    enrolled = simulate_enrollment(df, seed=2)
    X, _ = build_features(df)
    labels = fit_clusters(X, 5, seed=0)
    return df, enrolled, labels


def test_eligibility_rules():
    df = pd.DataFrame([{
        "id": 1, "age": 65, "gender": "female", "monthly_income": 8000, "household_size": 3,
        "occupation": "farmer", "land_acres": 2.0, "disability": False, "area": "rural",
        "education": 1, "owns_house": False,
    }])
    e = eligibility_matrix(df).iloc[0]
    assert e["farmer_income_support"] and e["old_age_pension"] and e["health_cover"]
    assert e["affordable_housing"] and not e["merit_scholarship"] and not e["disability_support"]


def test_recommendations_only_eligible_and_unenrolled(world):
    df, enrolled, labels = world
    elig = eligibility_matrix(df)
    scores, uptake = score_matrix(df, elig, enrolled, labels)
    names = {c: f"C{c}" for c in set(labels)}
    recs = top_recommendations(df, scores, uptake, labels, names)
    idx = {i: n for n, i in enumerate(df["id"])}
    for r in recs.itertuples():
        row = idx[r.id]
        assert elig.iloc[row][r.scheme_id]
        assert not enrolled.iloc[row][r.scheme_id]
    assert recs.groupby("id")["rank"].max().le(3).all()


def test_clustering_and_profiles(world):
    df, _, labels = world
    assert len(labels) == len(df) and len(set(labels)) == 5
    prof = profile_clusters(df, labels)
    assert prof["size"].sum() == len(df)
    assert prof["name"].is_unique


def test_choose_k_in_range():
    df = generate_beneficiaries(400, seed=3)
    X, _ = build_features(df)
    k, scores = choose_k(X, range(3, 6))
    assert k in scores and 3 <= k <= 5


def test_pipeline_outputs(tmp_path, world):
    df, enrolled, _ = world
    m = run_pipeline(df, enrolled, tmp_path, k=4)
    for f in ["recommendations.csv", "cluster_profiles.csv", "scheme_gaps.csv", "report.html", "metrics.json"]:
        assert (tmp_path / f).exists()
    assert m["k"] == 4
