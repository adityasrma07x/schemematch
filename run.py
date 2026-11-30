#!/usr/bin/env python3
"""SchemeMatch CLI.

  python run.py --demo                      # synthetic data end to end
  python run.py --input people.csv          # your own data
  python run.py --demo --export-demo-csv demo_beneficiaries.csv
"""
import argparse

from schemematch.data import generate_beneficiaries, simulate_enrollment
from schemematch.pipeline import load_beneficiaries, run_pipeline
from schemematch.schemes import SCHEMES


def main() -> None:
    ap = argparse.ArgumentParser(description="Cluster beneficiaries and match them to schemes.")
    ap.add_argument("--input", help="CSV of beneficiaries (see README for columns)")
    ap.add_argument("--demo", action="store_true", help="use synthetic data")
    ap.add_argument("--n", type=int, default=3000, help="demo population size")
    ap.add_argument("--k", type=int, help="number of clusters (default: pick by silhouette)")
    ap.add_argument("--top-n", type=int, default=3, help="recommendations per person")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="output")
    ap.add_argument("--export-demo-csv", help="write the synthetic data to this CSV and continue")
    a = ap.parse_args()

    if a.input:
        df, enrolled = load_beneficiaries(a.input)
    elif a.demo:
        df = generate_beneficiaries(a.n, seed=42)
        enrolled = simulate_enrollment(df)
        if a.export_demo_csv:
            exp = df.copy()
            for s in SCHEMES:
                exp[f"enrolled_{s.id}"] = enrolled[s.id].astype(int)
            exp.to_csv(a.export_demo_csv, index=False)
    else:
        ap.error("pass --input FILE or --demo")

    m = run_pipeline(df, enrolled, a.out, k=a.k, seed=a.seed, top_n=a.top_n)
    print(f"{m['beneficiaries']:,} beneficiaries -> {m['k']} clusters; "
          f"{m['people_with_open_eligibility']:,} people have unclaimed schemes "
          f"({m['total_unclaimed_eligibilities']:,} eligibilities).")
    for name, v in m["evaluation"].get("recall", {}).items():
        print(f"  recall@{m['evaluation']['top_n']}  {name:<30} {v:.1%}")
    print(f"Outputs in ./{a.out}/ (open report.html)")


if __name__ == "__main__":
    main()
