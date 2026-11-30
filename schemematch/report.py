"""Self-contained HTML report."""
from __future__ import annotations

from html import escape

import pandas as pd

from .schemes import SCHEMES

_CSS = """
:root{--bg:#fafaf9;--fg:#1c1917;--muted:#78716c;--card:#fff;--line:#e7e5e4;--acc:37,99,235}
@media (prefers-color-scheme:dark){:root{--bg:#1c1917;--fg:#f5f5f4;--muted:#a8a29e;--card:#292524;--line:#44403c;--acc:96,165,250}}
body{font:15px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--fg);margin:0;padding:24px;max-width:1100px;margin-inline:auto}
h1{margin:0 0 4px}h2{margin:32px 0 8px;font-size:18px}.sub{color:var(--muted);margin:0 0 20px}
.cards{display:flex;gap:12px;flex-wrap:wrap}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px;min-width:150px}
.card b{display:block;font-size:24px}.card span{color:var(--muted);font-size:13px}
.wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;background:var(--card);border:1px solid var(--line);border-radius:10px}
th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;font-size:13px;white-space:nowrap}th{color:var(--muted);font-weight:600}
.bar{display:inline-block;height:8px;border-radius:4px;background:rgb(var(--acc));vertical-align:middle;margin-right:6px}
"""


def _table(headers: list[str], rows: list[list[str]], raw_cols: set[int] = frozenset()) -> str:
    th = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td{(' style=' + chr(34) + v[0] + chr(34)) if isinstance(v, tuple) else ''}>"
                         f"{escape(str(v[1] if isinstance(v, tuple) else v))}</td>" for v in r) + "</tr>"
        for r in rows)
    return f'<div class="wrap"><table><tr>{th}</tr>{body}</table></div>'


def render_report(profiles: pd.DataFrame, uptake: pd.DataFrame, gaps: pd.DataFrame,
                  recs: pd.DataFrame, metrics: dict) -> str:
    ev = metrics["evaluation"]
    cards = "".join(f'<div class="card"><b>{v}</b><span>{escape(l)}</span></div>' for l, v in [
        ("beneficiaries", f"{metrics['beneficiaries']:,}"), ("clusters", metrics["k"]),
        ("people with unclaimed schemes", f"{metrics['people_with_open_eligibility']:,}"),
        ("unclaimed eligibilities", f"{metrics['total_unclaimed_eligibilities']:,}"),
    ])

    prof_rows = [[r["name"], f"{int(r['size']):,}", f"{r['age_median']:.0f}", f"{r['income_median']:,.0f}",
                  f"{r['rural_share']:.0%}", f"{r['disabled_share']:.0%}", f"{r['owns_house_share']:.0%}"]
                 for _, r in profiles.iterrows()]
    prof = _table(["Cluster", "Size", "Median age", "Median income", "Rural", "Disability", "Owns house"], prof_rows)

    mx = max(int(gaps["gap"].max()), 1)
    gap_rows = [[r["scheme"], f"{int(r['eligible']):,}", f"{int(r['enrolled']):,}", f"{r['coverage']:.0%}",
                 ("", f"{int(r['gap']):,}")] for _, r in gaps.iterrows()]
    gap_html = _table(["Scheme", "Eligible", "Enrolled", "Coverage", "Unclaimed"], gap_rows)

    names = {s.id: s.name for s in SCHEMES}
    heat_rows = []
    for c, row in uptake.iterrows():
        cells = [profiles.loc[c, "name"]]
        for sid, v in row.items():
            cells.append((f"background:rgba(var(--acc),{min(v, 1) * 0.55:.2f})", f"{v:.0%}"))
        heat_rows.append(cells)
    heat = _table(["Cluster"] + [names[s] for s in uptake.columns], heat_rows)

    rec = recs["rank"].eq(1)
    sample = recs[rec].sort_values("score", ascending=False).head(15)
    sample_rows = [[int(r["id"]), r["scheme"], f"{r['score']:.2f}", r["cluster"]] for _, r in sample.iterrows()]
    sample_html = _table(["Beneficiary ID", "Top recommendation", "Score", "Cluster"], sample_rows)

    ev_rows = [[n, f"{v:.1%}"] for n, v in ev.get("recall", {}).items()]
    ev_html = _table([f"Method (recall@{ev.get('top_n', 3)})", "Hidden enrollments recovered"], ev_rows)

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>SchemeMatch report</title>
<style>{_CSS}</style></head><body>
<h1>SchemeMatch</h1><p class="sub">Beneficiary clustering for scheme matching</p>
<div class="cards">{cards}</div>
<h2>Beneficiary clusters</h2>{prof}
<h2>Unclaimed eligibility by scheme</h2>{gap_html}
<h2>Uptake among eligible people, by cluster</h2>
<p class="sub">Darker cells mean a larger share of eligible people in that cluster already use the scheme.</p>{heat}
<h2>Hold-out evaluation</h2>
<p class="sub">About {ev.get('hidden_enrollments', 0):,} real enrollments were hidden per round (people with 2+ candidate schemes only, averaged over {ev.get('repeats', 1)} rounds); each method tries to recommend them back.</p>{ev_html}
<h2>Highest-priority matches (sample)</h2>{sample_html}
</body></html>"""
