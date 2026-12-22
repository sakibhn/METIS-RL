# PARKED - not part of the thesis draft (Ch. 3-4). Kept for later decisions; NOT used by METIS-RL.ipynb or
# iotsec/experiments/thesis_pipeline.py. See docs/SCOPE.md.
"""Tier 2: deep inspection of one device-window with a heavier flow-level model (Random Forest on
BoT-IoT flow features). A device is flagged infected if any of its current-window flows is flagged.

Pool verdicts are out-of-fold (cross_val_predict), so the simulator never uses in-sample predictions.
The verdict becomes visible to the agent at the next observation (CLAUDE.md §4, Tier 2).
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict

from ..emission.emitter import pool_matrix


def train_tier2(pool_attack, pool_normal, cfg: dict, seed: int = 0):
    scan = list(cfg["data"]["scan_ports"])
    A, B = pool_matrix(pool_attack, scan), pool_matrix(pool_normal, scan)
    X = np.vstack([A, B])
    y = np.concatenate([np.ones(len(A)), np.zeros(len(B))]).astype(int)
    rf = RandomForestClassifier(n_estimators=int(cfg["profiling"]["tier2_trees"]), max_depth=None,
                                class_weight="balanced", n_jobs=-1, random_state=seed)
    oof = cross_val_predict(rf, X, y, cv=3)
    rf.fit(X, y)
    from sklearn.metrics import balanced_accuracy_score, f1_score
    metrics = {"oof_macro_f1": float(f1_score(y, oof, average="macro")),
               "oof_balanced_accuracy": float(balanced_accuracy_score(y, oof)),
               "n_attack": int(len(A)), "n_normal": int(len(B))}
    rf.set_params(n_jobs=1)   # inference on a gateway = one core
    return rf, oof[: len(A)].astype(bool), oof[len(A):].astype(bool), metrics
