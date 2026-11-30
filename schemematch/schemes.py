"""Scheme catalog: each scheme has a hard eligibility rule over beneficiary columns.

The catalog is illustrative. Replace it with real scheme criteria for your
jurisdiction; nothing else in the pipeline needs to change.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd


@dataclass(frozen=True)
class Scheme:
    id: str
    name: str
    benefit: float  # relative value of the benefit to a household, 0..1
    rule_text: str  # human-readable eligibility, shown in recommendations
    rule: Callable[[pd.DataFrame], pd.Series]


SCHEMES: list[Scheme] = [
    Scheme(
        "farmer_income_support", "Farmer Income Support", 0.6,
        "farmer with up to 5 acres",
        lambda d: (d["occupation"] == "farmer") & (d["land_acres"] > 0) & (d["land_acres"] <= 5),
    ),
    Scheme(
        "health_cover", "Family Health Cover", 0.8,
        "monthly income up to 12,000",
        lambda d: d["monthly_income"] <= 12_000,
    ),
    Scheme(
        "old_age_pension", "Old-Age Pension", 0.7,
        "age 60+ and monthly income up to 12,000",
        lambda d: (d["age"] >= 60) & (d["monthly_income"] <= 12_000),
    ),
    Scheme(
        "disability_support", "Disability Support Allowance", 0.7,
        "person with disability, income up to 25,000",
        lambda d: d["disability"].astype(bool) & (d["monthly_income"] <= 25_000),
    ),
    Scheme(
        "merit_scholarship", "Merit Scholarship", 0.5,
        "student, household income up to 30,000",
        lambda d: (d["occupation"] == "student") & (d["monthly_income"] <= 30_000),
    ),
    Scheme(
        "skill_training", "Skill Training Stipend", 0.4,
        "age 18-35, unemployed or daily-wage",
        lambda d: d["age"].between(18, 35) & d["occupation"].isin(["unemployed", "daily_wage"]),
    ),
    Scheme(
        "women_enterprise_loan", "Women Entrepreneur Loan", 0.5,
        "woman aged 21-60, self-employed",
        lambda d: (d["gender"] == "female") & (d["occupation"] == "self_employed") & d["age"].between(21, 60),
    ),
    Scheme(
        "affordable_housing", "Affordable Housing Aid", 0.9,
        "no owned house, income up to 20,000",
        lambda d: (~d["owns_house"].astype(bool)) & (d["monthly_income"] <= 20_000),
    ),
    Scheme(
        "rural_employment", "Rural Employment Guarantee", 0.5,
        "rural adult, unemployed or daily-wage",
        lambda d: (d["area"] == "rural") & (d["age"] >= 18) & d["occupation"].isin(["unemployed", "daily_wage"]),
    ),
]

SCHEME_BY_ID = {s.id: s for s in SCHEMES}

REQUIRED_COLUMNS = [
    "id", "age", "gender", "monthly_income", "household_size", "occupation",
    "land_acres", "disability", "area", "education", "owns_house",
]
