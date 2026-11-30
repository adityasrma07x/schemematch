# SchemeMatch: Beneficiary Clustering for Scheme Matching

SchemeMatch groups beneficiaries into segments of similar people, then uses those segments to find
**which schemes each person is eligible for but hasn't claimed**, ranked by how likely and how valuable
each match is.

## How it works

1. **Features** (`features.py`): age, log income, household size, land, education, gender, occupation,
   area, disability, house ownership. Numbers are scaled, categories one-hot encoded.
2. **Clustering** (`clustering.py`): KMeans, with k picked by silhouette score (4 to 10). Each cluster gets a
   readable name such as "Senior rural farmers (low income)".
3. **Eligibility** (`schemes.py`, `matching.py`): every scheme is a hard rule. Nobody is recommended a scheme
   they don't qualify for or already use.
4. **Ranking**: for each eligible, unenrolled (person, scheme) pair:
   `score = 0.60 * uptake + 0.25 * benefit + 0.15 * need`
   - *uptake*: share of eligible people **in the same cluster** already using the scheme (shrunk toward the global rate)
   - *benefit*: relative value of the scheme (set in the catalog)
   - *need*: lower income gives a higher value
5. **Evaluation** (`evaluation.py`): hides 25% of real enrollments and checks whether each method
   recommends them back (recall@1, averaged over 10 rounds, only for people with 2+ candidate schemes),
   against random, benefit-only and global-popularity baselines.

## Run it

```bash
pip install -r requirements.txt
python run.py --demo                       # synthetic data, writes ./output
python run.py --input people.csv --out out # your own data
python tests/run_tests.py                  # tests (or: pytest)
```

Outputs: `report.html` (open in a browser), `recommendations.csv` (top-N per person with reasons),
`beneficiary_clusters.csv`, `cluster_profiles.csv`, `scheme_gaps.csv`, `metrics.json`.

## Input CSV

Required columns: `id, age, gender (female/male), monthly_income, household_size,
occupation (farmer/daily_wage/self_employed/salaried/student/unemployed/homemaker),
land_acres, disability (0/1), area (rural/urban), education (0-4), owns_house (0/1)`.

Optional: one `enrolled_<scheme_id>` 0/1 column per scheme (ids are in `schemes.py`). Without them, nobody
counts as enrolled and the cluster-uptake signal is flat.
`demo_beneficiaries.csv` is an example.

## Adapting it

- **Real schemes**: edit `SCHEMES` in `schemes.py` (id, name, benefit weight, rule). Nothing else changes.
- **Different columns**: edit `features.py` and the rules.
- **Ranking weights**: `DEFAULT_WEIGHTS` in `matching.py`.

## Caveats

- The scheme catalog and the demo data are **synthetic and illustrative**. The demo's enrollment
  behavior was designed so that uptake depends on where people live, which is why clustering helps
  there. On real data the gain over "global popularity" may be larger or smaller, so check the
  hold-out table before trusting the ranking.
- Eligibility rules here are simplified. Verify against official criteria before acting on matches.
- Beneficiary data is personal data. Keep protected attributes out of the features unless you have a
  clear, lawful reason to use them, and review clusters for unfair patterns.
