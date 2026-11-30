"""Hold-out evaluation: hide some real enrollments and see whether we recommend them back."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .matching import score_matrix
from .schemes import SCHEMES


def holdout_evaluation(df, elig, enrolled, labels, schemes=SCHEMES, frac: float = 0.25,
                       top_n: int = 1, seed: int = 0, repeats: int = 10) -> dict:
    """Mean recall@top_n over `repeats` random hold-outs.

    Only people with 2+ candidate schemes are judged: with a single candidate any method wins.
    """
    rng = np.random.default_rng(seed)
    real = enrolled & elig
    sums: dict[str, float] = {}
    hidden_total = 0
    for _ in range(repeats):
        hide = pd.DataFrame(rng.random(real.shape) < frac, index=real.index, columns=real.columns)
        visible = real & ~hide
        contested = (elig & ~visible).sum(axis=1).to_numpy() >= 2
        hidden = (real & hide).to_numpy() & contested[:, None]
        n_hidden = int(hidden.sum())
        if n_hidden == 0:
            continue
        hidden_total += n_hidden
        open_mask = (elig & ~visible).to_numpy()
        methods = {
            "random eligible": rng.random(open_mask.shape) * open_mask,
            "benefit value only": score_matrix(df, elig, visible, labels, schemes, (0, 1, 0))[0].to_numpy(),
            "global popularity": score_matrix(df, elig, visible, np.zeros(len(df), dtype=int), schemes, (1, 0, 0))[0].to_numpy(),
            "cluster-based (SchemeMatch)": score_matrix(df, elig, visible, labels, schemes)[0].to_numpy(),
        }
        for name, S in methods.items():
            top = np.argsort(-S, axis=1)[:, :top_n]
            sums[name] = sums.get(name, 0.0) + hidden[np.arange(len(S))[:, None], top].sum()
    return {
        "hidden_enrollments": hidden_total // max(repeats, 1), "top_n": top_n, "repeats": repeats,
        "recall": {n: round(v / hidden_total, 4) for n, v in sums.items()} if hidden_total else {},
    }
