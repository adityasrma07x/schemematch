"""Synthetic beneficiary data + enrollment simulation (for demos and tests)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .schemes import SCHEMES, Scheme

OCCUPATIONS = ["farmer", "daily_wage", "self_employed", "salaried", "student", "unemployed", "homemaker"]

_INCOME_BASE = {
    "farmer": 9_000, "daily_wage": 8_000, "self_employed": 16_000, "salaried": 28_000,
    "student": 10_000, "unemployed": 6_000, "homemaker": 9_000,
}

# How well-known each scheme is (baseline probability an eligible person enrolls).
_SCHEME_AWARENESS = {
    "farmer_income_support": 0.55, "health_cover": 0.45, "old_age_pension": 0.60,
    "disability_support": 0.30, "merit_scholarship": 0.40, "skill_training": 0.18,
    "women_enterprise_loan": 0.22, "affordable_housing": 0.25, "rural_employment": 0.50,
}


def _pick_occupation(rng: np.random.Generator, age: int, area: str) -> str:
    if age < 18:
        return "student"
    if age < 25:
        p = {"student": 0.45, "unemployed": 0.2, "daily_wage": 0.15, "self_employed": 0.05,
             "salaried": 0.05, "farmer": 0.08, "homemaker": 0.02}
    elif age < 60:
        if area == "rural":
            p = {"farmer": 0.38, "daily_wage": 0.25, "self_employed": 0.12, "salaried": 0.07,
                 "unemployed": 0.08, "homemaker": 0.10, "student": 0.0}
        else:
            p = {"farmer": 0.03, "daily_wage": 0.18, "self_employed": 0.25, "salaried": 0.32,
                 "unemployed": 0.07, "homemaker": 0.15, "student": 0.0}
    else:
        p = {"farmer": 0.35 if area == "rural" else 0.05, "self_employed": 0.2, "homemaker": 0.2,
             "daily_wage": 0.1, "unemployed": 0.1, "salaried": 0.05, "student": 0.0}
    keys = list(p)
    probs = np.array([p[k] for k in keys], dtype=float)
    return str(rng.choice(keys, p=probs / probs.sum()))


def generate_beneficiaries(n: int = 3000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    area = rng.choice(["rural", "urban"], n, p=[0.6, 0.4])
    gender = rng.choice(["female", "male"], n)
    age = np.clip(rng.normal(37, 18, n), 5, 90).astype(int)
    occupation = np.array([_pick_occupation(rng, a, ar) for a, ar in zip(age, area)])

    base = np.array([_INCOME_BASE[o] for o in occupation], dtype=float)
    income = np.round(base * rng.lognormal(0, 0.45, n), -2)
    land = np.where(occupation == "farmer", np.round(rng.gamma(1.5, 1.8, n), 1), 0.0)
    household = np.clip(rng.poisson(3.2, n) + 1, 1, 9)
    disability = rng.random(n) < (0.03 + 0.001 * np.maximum(age - 40, 0))
    edu = rng.choice(5, n, p=[0.12, 0.25, 0.30, 0.20, 0.13])
    edu = np.clip(edu - ((area == "rural") & (rng.random(n) < 0.35)), 0, 4)
    owns_house = rng.random(n) < np.where(area == "rural", 0.70, 0.45)

    return pd.DataFrame({
        "id": np.arange(1, n + 1), "age": age, "gender": gender, "monthly_income": income,
        "household_size": household, "occupation": occupation, "land_acres": land,
        "disability": disability, "area": area, "education": edu, "owns_house": owns_house,
    })


# Outreach differs by place: (rural multiplier, urban multiplier) per scheme.
_AREA_REACH = {
    "skill_training": (0.4, 2.2), "women_enterprise_loan": (0.4, 2.0), "merit_scholarship": (0.6, 1.8),
    "health_cover": (1.6, 0.6), "rural_employment": (1.5, 0.3), "farmer_income_support": (1.5, 0.3),
    "affordable_housing": (0.5, 1.8),
}


def simulate_enrollment(df: pd.DataFrame, schemes: list[Scheme] = SCHEMES, seed: int = 7) -> pd.DataFrame:
    """Eligible people enroll with a probability driven by awareness (education, urban, scheme)."""
    rng = np.random.default_rng(seed)
    awareness = 0.6 + 0.12 * df["education"].to_numpy() + np.where(df["area"] == "urban", 0.25, 0.0)
    out = {}
    for s in schemes:
        rural_m, urban_m = _AREA_REACH.get(s.id, (1.0, 1.0))
        reach = np.where(df["area"] == "rural", rural_m, urban_m)
        p = np.clip(_SCHEME_AWARENESS.get(s.id, 0.3) * awareness * reach, 0.02, 0.95)
        out[s.id] = s.rule(df).to_numpy() & (rng.random(len(df)) < p)
    return pd.DataFrame(out, index=df.index)
