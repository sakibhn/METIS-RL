# PARKED - not part of the thesis draft (Ch. 3-4). Kept for later decisions; NOT used by METIS-RL.ipynb or
# iotsec/experiments/thesis_pipeline.py. See docs/SCOPE.md.
"""Aggregate metrics: IQM + stratified bootstrap CIs (as in rliable, Agarwal et al. 2021), without the dependency.
Runs are grouped by seed; the bootstrap resamples episodes within each seed (stratified)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def iqm(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, float).ravel())
    n = len(x)
    if n == 0:
        return float("nan")
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return float(x[lo:hi].mean()) if hi > lo else float(x.mean())


def bootstrap_ci(groups: list[np.ndarray], stat=iqm, reps: int = 2000, alpha: float = 0.05, seed: int = 0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        sample = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups if len(g)])
        vals.append(stat(sample))
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def summarise(df: pd.DataFrame, metrics: list[str], by: list[str], seed_col: str = "seed", reps: int = 2000):
    rows = []
    for key, sub in df.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key))
        for m in metrics:
            groups = [g[m].to_numpy(float) for _, g in sub.groupby(seed_col)]
            allv = np.concatenate(groups)
            lo, hi = bootstrap_ci(groups, reps=reps)
            mlo, mhi = bootstrap_ci(groups, stat=np.mean, reps=reps)
            row[f"{m}_iqm"], row[f"{m}_lo"], row[f"{m}_hi"] = iqm(allv), lo, hi
            row[f"{m}_mean"], row[f"{m}_mean_lo"], row[f"{m}_mean_hi"] = float(allv.mean()), mlo, mhi
        row["n_episodes"] = len(sub)
        rows.append(row)
    return pd.DataFrame(rows)
